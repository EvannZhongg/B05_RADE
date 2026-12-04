"""5B file history through the real R1 SQLite and 5A.1 verification chain."""

from __future__ import annotations

import json
import multiprocessing
import os
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from rade_memory import (AuditRecordError, AuditStorageError, GraphService,
                         KnowledgeVerificationAuditService)
from test_graph_evidence import add_allocation, archive, tables
from test_graph_service import PipelineFakeProvider


def _graph(path: Path):
    assert GraphService(path).build_memory_graph("m", PipelineFakeProvider()).status == "completed"
    return {item.relation_type: item for item in GraphService(path).query_graph(
        memory_id="m", memory_version=1, include_hypotheses=True, limit=100)}


def _process_record(database: str, directory: str, relation_id: str, queue) -> None:
    try:
        record = KnowledgeVerificationAuditService(Path(database), Path(directory)).verify_and_record(
            memory_id="m", relation_id=relation_id)
        queue.put((record.record_id, record.verdict))
    except Exception as error:
        queue.put(("ERROR", type(error).__name__))


@pytest.mark.parametrize("kind,verdict,level", [
    ("EVALUATED_IN", "evidence_consistent", "not_applicable"),
    ("PRODUCED", "evidence_consistent", "reported_completed"),
    ("SUPPORTS", "insufficient_evidence", "not_applicable"),
])
def test_real_verification_is_recorded_and_read_back(archive, tmp_path, kind, verdict, level):
    views = _graph(archive)
    before = tables(archive)
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    record = service.verify_and_record(memory_id="m", relation_id=views[kind].relation_id)
    assert record.record_id.startswith("audit_") and len(record.record_id) == 38
    assert record.schema_version == 1 and record.memory_id == "m" and record.memory_version == 1
    assert record.relation_id == views[kind].relation_id
    assert record.verdict == verdict and record.result_verification_level == level
    assert record.reason_codes and record.verification_scope != "none"
    assert record.source_fingerprint and record.evidence_refs
    assert record.claim_semantics_verified is False
    assert service.get_record(record.record_id) == record
    assert service.reverify_record(record.record_id).verdict == verdict
    assert tables(archive) == before
    with pytest.raises(FrozenInstanceError):
        record.verdict = "validated"


def test_recomputed_level_and_unverifiable_record(archive, tmp_path):
    add_allocation(archive)
    views = _graph(archive)
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    confirmed = service.verify_and_record(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    assert confirmed.result_verification_level == "result_recomputed"
    assert service.get_record(confirmed.record_id).result_verification_level == "result_recomputed"
    missing = service.verify_and_record(memory_id="m", relation_id="missing-relation")
    assert missing.verdict == "unverifiable"
    assert missing.evidence_refs == () and missing.source_fingerprint is None
    assert missing.result_verification_level == "not_applicable"
    assert service.get_record(missing.record_id) == missing


@pytest.mark.parametrize("field,value", [
    ("verdict", "conflict_detected"),
    ("reason_codes", ["forged"]),
    ("evidence_refs", []),
    ("source_fingerprint", "0" * 64),
    ("schema_version", 2),
    ("result_verification_level", "result_recomputed"),
])
def test_modified_record_is_rejected(archive, tmp_path, field, value):
    views = _graph(archive)
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    record = service.verify_and_record(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    path = tmp_path / "audit" / "records" / f"{record.record_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data[field] = value
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    with pytest.raises(AuditRecordError):
        service.get_record(record.record_id)
    with pytest.raises(AuditRecordError):
        service.reverify_record(record.record_id)


@pytest.mark.parametrize("tamper", ["truncated", "extra", "duplicate", "nonfinite", "bad_type", "bad_hash"])
def test_malformed_record_is_rejected(archive, tmp_path, tamper):
    views = _graph(archive)
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    record = service.verify_and_record(memory_id="m", relation_id=views["EVALUATED_IN"].relation_id)
    path = tmp_path / "audit" / "records" / f"{record.record_id}.json"
    text = path.read_text(encoding="utf-8")
    if tamper == "truncated":
        text = text[:-5]
    elif tamper == "duplicate":
        text = text[:-1] + ',"verdict":"evidence_consistent"}'
    elif tamper == "nonfinite":
        text = text.replace('"schema_version":1', '"schema_version":NaN')
    else:
        data = json.loads(text)
        if tamper == "extra":
            data["untrusted"] = "x"
        elif tamper == "bad_type":
            data["memory_version"] = True
        else:
            data["record_sha256"] = "0" * 64
        text = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
    with pytest.raises(AuditRecordError):
        service.get_record(record.record_id)


def test_reverification_does_not_reuse_historical_verdict(archive, tmp_path):
    views = _graph(archive)
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    historical = service.verify_and_record(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE graph_relations SET status='rejected' WHERE relation_id=?",
                   (views["PRODUCED"].relation_id,))
    before = tables(archive)
    current = service.reverify_record(historical.record_id)
    assert historical.verdict == "evidence_consistent"
    assert current.verdict == "unverifiable"
    assert service.get_record(historical.record_id) == historical
    assert tables(archive) == before


def test_historical_version_remains_bound_when_latest_changes(archive, tmp_path):
    views = _graph(archive)
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    historical = service.verify_and_record(memory_id="m", relation_id=views["EVALUATED_IN"].relation_id)
    with sqlite3.connect(archive) as db:
        db.execute("INSERT INTO memory_versions SELECT memory_id,2,content_json,change_reason,evidence_json,created_at "
                   "FROM memory_versions WHERE memory_id='m' AND version=1")
    current = service.reverify_record(historical.record_id)
    assert historical.memory_version == 1
    assert current.memory_version == 1 and current.verdict == "evidence_consistent"


def test_threads_create_distinct_complete_files(archive, tmp_path):
    views = _graph(archive)
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(lambda _: service.verify_and_record(
            memory_id="m", relation_id=views["EVALUATED_IN"].relation_id), range(12)))
    assert len({item.record_id for item in records}) == 12
    assert all(service.get_record(item.record_id) == item for item in records)


def test_processes_create_distinct_complete_files(archive, tmp_path):
    views = _graph(archive)
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    audit = tmp_path / "audit"
    jobs = [ctx.Process(target=_process_record,
                        args=(str(archive), str(audit), views["PRODUCED"].relation_id, queue))
            for _ in range(2)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join(15)
    assert all(job.exitcode == 0 for job in jobs)
    outputs = [queue.get(timeout=2) for _ in jobs]
    assert len({item[0] for item in outputs}) == 2
    service = KnowledgeVerificationAuditService(archive, audit)
    assert all(service.get_record(item[0]).verdict == "evidence_consistent" for item in outputs)


def test_existing_final_file_is_never_overwritten(archive, tmp_path, monkeypatch):
    views = _graph(archive)
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    first = service.verify_and_record(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    original = (tmp_path / "audit" / "records" / f"{first.record_id}.json").read_bytes()
    import rade_memory.knowledge_verification_audit as module
    real_uuid = module.uuid.uuid4
    calls = 0

    def collide_once():
        nonlocal calls
        calls += 1
        return type("FixedUUID", (), {"hex": first.record_id[6:]})() if calls == 1 else real_uuid()

    monkeypatch.setattr(module.uuid, "uuid4", collide_once)
    second = service.verify_and_record(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    assert second.record_id != first.record_id
    assert (tmp_path / "audit" / "records" / f"{first.record_id}.json").read_bytes() == original


def test_invalid_id_and_temporary_file_are_not_read(archive, tmp_path):
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    for bad in ("../outside", "audit_../../x", "audit_" + "0" * 31 + "/", "C:\\secret"):
        with pytest.raises(AuditRecordError):
            service.get_record(bad)
    (tmp_path / "audit" / "records").mkdir(parents=True)
    (tmp_path / "audit" / "records" / (".audit_" + "0" * 32 + ".tmp")).write_text("partial")
    with pytest.raises(AuditRecordError):
        service.get_record("audit_" + "0" * 32)


def test_symbolic_link_record_is_rejected(archive, tmp_path):
    views = _graph(archive)
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    record = service.verify_and_record(memory_id="m", relation_id=views["EVALUATED_IN"].relation_id)
    path = tmp_path / "audit" / "records" / f"{record.record_id}.json"
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_bytes(path.read_bytes())
    path.unlink()
    try:
        path.symlink_to(elsewhere)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation unavailable in this Windows environment")
    with pytest.raises(AuditRecordError):
        service.get_record(record.record_id)


def test_storage_failure_is_not_a_verification_verdict(archive, tmp_path):
    views = _graph(archive)
    invalid = tmp_path / "not-directory"
    invalid.write_text("x", encoding="utf-8")
    service = KnowledgeVerificationAuditService(archive, invalid)
    with pytest.raises(AuditStorageError):
        service.verify_and_record(memory_id="m", relation_id=views["PRODUCED"].relation_id)


def test_failed_atomic_publication_leaves_no_valid_record(archive, tmp_path, monkeypatch):
    views = _graph(archive)
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    import rade_memory.knowledge_verification_audit as module

    def fail_link(*args, **kwargs):
        raise OSError("injected publication failure")

    if os.name == "nt":
        from rade_memory.knowledge_verification_audit_windows import WindowsAuditDirectory

        monkeypatch.setattr(WindowsAuditDirectory, "publish", fail_link)
    else:
        monkeypatch.setattr(module.os, "link", fail_link)
    with pytest.raises(AuditStorageError):
        service.verify_and_record(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    assert list((tmp_path / "audit" / "records").iterdir()) == []


def test_unavailable_version_is_preserved_as_none(archive, tmp_path):
    missing = tmp_path / "missing.sqlite3"
    service = KnowledgeVerificationAuditService(missing, tmp_path / "audit")
    record = service.verify_and_record(memory_id="m", relation_id="unknown")
    assert record.verdict == "unverifiable" and record.memory_version is None
    assert service.get_record(record.record_id).memory_version is None
    assert service.reverify_record(record.record_id).memory_version is None
    assert not missing.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows junction test")
def test_windows_junction_audit_directory_is_rejected(archive, tmp_path):
    views = _graph(archive)
    outside = tmp_path / "outside"
    outside.mkdir()
    junction = tmp_path / "junction"
    created = subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(outside)],
                             capture_output=True, text=True)
    if created.returncode:
        pytest.skip("Windows junction creation unavailable")
    service = KnowledgeVerificationAuditService(archive, junction)
    with pytest.raises(AuditStorageError):
        service.verify_and_record(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    assert list(outside.iterdir()) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows directory handle test")
def test_windows_audit_directory_cannot_move_during_publication(archive, tmp_path, monkeypatch):
    views = _graph(archive)
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    records = tmp_path / "audit" / "records"
    relocated = tmp_path / "relocated"
    from rade_memory.knowledge_verification_audit_windows import WindowsAuditDirectory

    real_publish = WindowsAuditDirectory.publish
    checked = False

    def displaced_publish(directory, descriptor, final_name):
        nonlocal checked
        checked = True
        try:
            records.rename(relocated)
        except OSError:
            real_publish(directory, descriptor, final_name)
            return
        records.mkdir()
        try:
            real_publish(directory, descriptor, final_name)
            assert (relocated / final_name).is_file()
            assert list(records.iterdir()) == []
        finally:
            records.rmdir()
            relocated.rename(records)

    monkeypatch.setattr(WindowsAuditDirectory, "publish", displaced_publish)
    record = service.verify_and_record(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    assert checked and service.get_record(record.record_id) == record


@pytest.mark.skipif(os.name != "nt", reason="Windows directory handle test")
def test_windows_audit_directory_cannot_move_during_read(archive, tmp_path, monkeypatch):
    views = _graph(archive)
    service = KnowledgeVerificationAuditService(archive, tmp_path / "audit")
    record = service.verify_and_record(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    records = tmp_path / "audit" / "records"
    relocated = tmp_path / "relocated"
    from rade_memory.knowledge_verification_audit_windows import WindowsAuditDirectory

    real_open = WindowsAuditDirectory.open_record
    checked = False

    def displaced_open(directory, name):
        nonlocal checked
        checked = True
        records.rename(relocated)
        records.mkdir()
        descriptor = real_open(directory, name)
        assert list(records.iterdir()) == []
        return descriptor

    monkeypatch.setattr(WindowsAuditDirectory, "open_record", displaced_open)
    try:
        assert service.get_record(record.record_id) == record
    finally:
        records.rmdir()
        relocated.rename(records)
    assert checked
