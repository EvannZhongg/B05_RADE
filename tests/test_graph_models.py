"""Immutable graph input records preserve database values verbatim."""

from dataclasses import FrozenInstanceError, fields

import pytest

from rade_memory.graph_models import (
    EvidenceReference, EvidenceResolution, GraphInputBundle, InteractionEventRecord,
    KnowledgeEvidenceRecord, MemoryRecord, MemoryVersionRecord, RawDocumentRecord,
    SceneRunRecord,
)


def records():
    memory = MemoryRecord("m", "strategy_lesson", None, None, "title", None, None, None,
                          None, None, None, '{ "x": 1 }', "{}", None, "rejected",
                          "llm_extended", "created", "updated")
    version = MemoryVersionRecord("m", 2, '{ "evidence": [] }', None, None, "created")
    run = SceneRunRecord("r", "s", None, None, None, None, None, None, None,
                         None, None, None, None)
    document = RawDocumentRecord("d", None, None, "scene", "\ufeff{\r\n}\r\n", "wrong",
                                 "missing.file", '{"unknown":true}', "created")
    event = InteractionEventRecord("e", None, "s", 3, "other", None, None,
                                   '{ "a":  1 }', None)
    reference = EvidenceReference('{ "source_type":"alien", "extra":1 }', "alien", None, None)
    link = KnowledgeEvidenceRecord("k", "memory", "m", "alien", "x", None, "created")
    resolution = EvidenceResolution(reference, document, event)
    bundle = GraphInputBundle(memory, version, run, (document,), (event,),
                              (reference,), (resolution,), (link,))
    return memory, version, run, document, event, reference, link, resolution, bundle


@pytest.mark.parametrize("index,field,value", [
    (0, "source_scene_run_id", None), (0, "status", "rejected"),
    (0, "scenario_features_json", '{ "x": 1 }'),
    (1, "evidence_json", None), (1, "content_json", '{ "evidence": [] }'),
    (2, "baseline_experiment_id", None), (3, "content", "\ufeff{\r\n}\r\n"),
    (3, "content_hash", "wrong"), (4, "payload_json", '{ "a":  1 }'),
    (5, "raw_json", '{ "source_type":"alien", "extra":1 }'),
    (6, "source_type", "alien"), (7, "raw_document", RawDocumentRecord(
        "d", None, None, "scene", "\ufeff{\r\n}\r\n", "wrong", "missing.file",
        '{"unknown":true}', "created")),
    (8, "evidence_links", (KnowledgeEvidenceRecord("k", "memory", "m", "alien", "x", None, "created"),)),
])
def test_records_keep_original_fields(index, field, value):
    assert getattr(records()[index], field) == value


@pytest.mark.parametrize("index", range(9))
def test_every_record_is_frozen(index):
    item = records()[index]
    with pytest.raises(FrozenInstanceError):
        setattr(item, fields(item)[0].name, "changed")


def test_resolution_supports_missing_and_successful_records():
    *_, reference, _, resolved, bundle = records()
    assert resolved.raw_document is bundle.run_documents[0]
    assert resolved.interaction_event is bundle.run_events[0]
    assert EvidenceResolution(reference, None, None).raw_document is None
