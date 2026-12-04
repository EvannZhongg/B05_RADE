"""Non-authoritative, integrity-checked file history for 5A.1 decisions.

The digest detects accidental changes. It is not a signature or proof of who
created a record. Current trust always comes from a fresh KnowledgeVerifier call.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import uuid
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .knowledge_verification import KnowledgeVerifier
from .knowledge_verification_audit_models import (
    AUDIT_SCHEMA_VERSION, KnowledgeVerificationAuditRecord,
)
from .knowledge_verification_models import (
    RESULT_LEVELS, VERDICTS, KnowledgeVerificationDecision,
)


class KnowledgeVerificationAuditError(RuntimeError):
    """An audit record cannot be stored safely or read reliably."""


class AuditRecordError(KnowledgeVerificationAuditError):
    """A requested historical record is missing, unsafe, or damaged."""


class AuditStorageError(KnowledgeVerificationAuditError):
    """A completed verification could not be durably recorded."""


_ID_PATTERN = re.compile(r"audit_[0-9a-f]{32}\Z")
_SHA_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_MAX_RECORD_BYTES = 65536
_FIELDS = frozenset(KnowledgeVerificationAuditRecord.__dataclass_fields__)


def _json_bytes(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(body: dict) -> str:
    return hashlib.sha256(_json_bytes(body)).hexdigest()


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise AuditRecordError("audit record has duplicate JSON keys")
        result[key] = value
    return result


def _invalid_constant(value: str):
    raise AuditRecordError("audit record contains a non-finite number")


@contextmanager
def _records_directory(path: Path, *, create: bool):
    """Pin the selected directory before using it for record operations."""
    absolute = path.absolute()
    with ExitStack() as stack:
        try:
            if ".." in absolute.parts:
                raise KnowledgeVerificationAuditError("audit path contains a parent traversal")
            if os.name == "nt":
                from .knowledge_verification_audit_windows import WindowsAuditDirectory

                directory_fd = WindowsAuditDirectory(absolute, create=create)
                stack.callback(directory_fd.close)
            else:
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                directory_fd = os.open(absolute.anchor, flags)
                stack.callback(os.close, directory_fd)
                for part in (*absolute.parts[1:], "records"):
                    if create:
                        try:
                            os.mkdir(part, dir_fd=directory_fd)
                        except FileExistsError:
                            pass
                    directory_fd = os.open(part, flags, dir_fd=directory_fd)
                    stack.callback(os.close, directory_fd)
        except (OSError, ValueError, KnowledgeVerificationAuditError) as error:
            kind = AuditStorageError if create else AuditRecordError
            raise kind("audit directory is unavailable or unsafe") from error
        yield directory_fd


def _check_identifier(record_id: str) -> None:
    if not isinstance(record_id, str) or _ID_PATTERN.fullmatch(record_id) is None:
        raise AuditRecordError("invalid audit record ID")


def _validate_record(value: object, *, filename_id: str) -> KnowledgeVerificationAuditRecord:
    if not isinstance(value, dict) or set(value) != _FIELDS:
        raise AuditRecordError("audit record fields differ from schema")
    if value["record_id"] != filename_id or type(value["schema_version"]) is not int or value["schema_version"] != AUDIT_SCHEMA_VERSION:
        raise AuditRecordError("audit record identity or schema differs")
    if not isinstance(value["created_at_utc"], str) or not value["created_at_utc"].endswith("Z"):
        raise AuditRecordError("invalid audit timestamp")
    try:
        datetime.fromisoformat(value["created_at_utc"].replace("Z", "+00:00"))
    except ValueError:
        raise AuditRecordError("invalid audit timestamp") from None
    for name in ("memory_id", "relation_id", "verification_scope"):
        if not isinstance(value[name], str) or not value[name].strip():
            raise AuditRecordError("invalid audit identity or scope")
    version = value["memory_version"]
    if version is not None and (type(version) is not int or version < 1):
        raise AuditRecordError("invalid audit memory version")
    if value["original_status"] is not None and value["original_status"] not in {"observed", "hypothesis"}:
        raise AuditRecordError("invalid audit relation status")
    if value["verdict"] not in VERDICTS or value["result_verification_level"] not in RESULT_LEVELS:
        raise AuditRecordError("invalid audit verdict or result level")
    if type(value["claim_semantics_verified"]) is not bool:
        raise AuditRecordError("invalid audit claim flag")
    reasons = value["reason_codes"]
    if not isinstance(reasons, list) or not reasons or any(not isinstance(item, str) or not item for item in reasons):
        raise AuditRecordError("invalid audit reason codes")
    refs = value["evidence_refs"]
    if not isinstance(refs, list) or any(not isinstance(item, list) or len(item) != 2 or
                                         item[0] not in {"raw_document", "interaction_event"} or
                                         not isinstance(item[1], str) or not item[1] for item in refs):
        raise AuditRecordError("invalid audit evidence references")
    fingerprint = value["source_fingerprint"]
    if fingerprint is not None and (not isinstance(fingerprint, str) or _SHA_PATTERN.fullmatch(fingerprint) is None):
        raise AuditRecordError("invalid audit source fingerprint")
    if value["verdict"] == "unverifiable" and (refs or value["claim_semantics_verified"] or
                                               fingerprint is not None or value["result_verification_level"] != "not_applicable"):
        raise AuditRecordError("unverifiable audit record claims certified evidence")
    actual = value["record_sha256"]
    if not isinstance(actual, str) or _SHA_PATTERN.fullmatch(actual) is None:
        raise AuditRecordError("invalid audit digest")
    body = {key: item for key, item in value.items() if key != "record_sha256"}
    if _digest(body) != actual:
        raise AuditRecordError("audit record SHA-256 mismatch")
    return KnowledgeVerificationAuditRecord(
        value["record_id"], value["schema_version"], value["created_at_utc"],
        value["memory_id"], version, value["relation_id"], value["verdict"],
        tuple(reasons), value["original_status"], value["verification_scope"],
        value["result_verification_level"], value["claim_semantics_verified"],
        tuple((item[0], item[1]) for item in refs), fingerprint, actual)


class KnowledgeVerificationAuditService:
    """Persist historical 5A.1 outcomes without altering SQLite or graph state."""

    def __init__(self, database: Path, audit_directory: Path) -> None:
        self.database = Path(database)
        self.audit_directory = Path(audit_directory)

    def verify_and_record(self, *, memory_id: str, relation_id: str,
                          memory_version: int | None = None) -> KnowledgeVerificationAuditRecord:
        decision = KnowledgeVerifier(self.database).verify_relation(
            memory_id=memory_id, relation_id=relation_id, memory_version=memory_version)
        if not isinstance(decision, KnowledgeVerificationDecision):
            raise AuditStorageError("verifier returned an invalid decision")
        with _records_directory(self.audit_directory, create=True) as directory_fd:
            for _ in range(4):
                record_id = "audit_" + uuid.uuid4().hex
                body = {
                    "record_id": record_id, "schema_version": AUDIT_SCHEMA_VERSION,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
                    "memory_id": decision.memory_id, "memory_version": decision.memory_version,
                    "relation_id": decision.relation_id, "verdict": decision.verdict,
                    "reason_codes": list(decision.reason_codes), "original_status": decision.original_status,
                    "verification_scope": decision.verification_scope,
                    "result_verification_level": decision.result_verification_level,
                    "claim_semantics_verified": decision.claim_semantics_verified,
                    "evidence_refs": [list(item) for item in decision.evidence_refs],
                    "source_fingerprint": decision.source_fingerprint,
                }
                body["record_sha256"] = _digest(body)
                record = _validate_record(body, filename_id=record_id)
                payload = _json_bytes(body)
                if len(payload) > _MAX_RECORD_BYTES:
                    raise AuditStorageError("audit record exceeds size limit")
                temporary_name = "." + record_id + "." + uuid.uuid4().hex + ".tmp"
                final_name = record_id + ".json"
                try:
                    if os.name == "nt":
                        descriptor = directory_fd.create_temp(temporary_name)
                    else:
                        descriptor = os.open(temporary_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                             0o600, dir_fd=directory_fd)
                    with os.fdopen(descriptor, "wb") as stream:
                        try:
                            stream.write(payload)
                            stream.flush()
                            os.fsync(stream.fileno())
                            # Publication is atomic and fails if the final name exists.
                            if os.name == "nt":
                                directory_fd.publish(stream.fileno(), final_name)
                            else:
                                os.link(temporary_name, final_name, src_dir_fd=directory_fd,
                                        dst_dir_fd=directory_fd, follow_symlinks=False)
                        finally:
                            if os.name == "nt":
                                directory_fd.discard_temp(stream.fileno())
                    return record
                except FileExistsError:
                    continue
                except (OSError, ValueError) as error:
                    raise AuditStorageError("cannot publish audit record") from error
                finally:
                    try:
                        if os.name != "nt":
                            os.unlink(temporary_name, dir_fd=directory_fd)
                    except FileNotFoundError:
                        pass
                    except OSError:
                        pass
        raise AuditStorageError("could not allocate a unique audit record ID")

    def get_record(self, record_id: str) -> KnowledgeVerificationAuditRecord:
        _check_identifier(record_id)
        with _records_directory(self.audit_directory, create=False) as directory_fd:
            try:
                if os.name == "nt":
                    descriptor = directory_fd.open_record(record_id + ".json")
                else:
                    descriptor = os.open(record_id + ".json", os.O_RDONLY | os.O_NOFOLLOW,
                                         dir_fd=directory_fd)
                with os.fdopen(descriptor, "rb") as stream:
                    opened = os.fstat(stream.fileno())
                    if not stat.S_ISREG(opened.st_mode) or opened.st_size > _MAX_RECORD_BYTES:
                        raise AuditRecordError("audit record is unsafe or too large")
                    payload = stream.read(_MAX_RECORD_BYTES + 1)
                if len(payload) > _MAX_RECORD_BYTES:
                    raise AuditRecordError("audit record is too large")
                value = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_object,
                                   parse_constant=_invalid_constant)
                if _json_bytes(value) != payload:
                    raise AuditRecordError("audit record is not canonical JSON")
                return _validate_record(value, filename_id=record_id)
            except FileNotFoundError:
                raise AuditRecordError("audit record does not exist") from None
            except (UnicodeError, ValueError, TypeError):
                raise AuditRecordError("audit record is malformed") from None
            except OSError as error:
                raise AuditRecordError("cannot read audit record") from error

    def reverify_record(self, record_id: str) -> KnowledgeVerificationDecision:
        historical = self.get_record(record_id)
        return KnowledgeVerifier(self.database).verify_relation(
            memory_id=historical.memory_id, relation_id=historical.relation_id,
            memory_version=historical.memory_version)
