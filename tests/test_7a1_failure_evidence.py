"""Failure states never become positive experiment results."""

import pytest
import sqlite3
import json

from rade_memory import classify_experiment_status, load_graph_input, validate_graph_evidence
from test_graph_evidence import archive


@pytest.mark.parametrize("status,expected", [
    ("failed", "failure_evidence"), ("timed_out", "timeout_evidence"),
    ("timeout", "timeout_evidence"), ("interrupted", "interruption_evidence"),
    ("cancelled", "cancellation_evidence"), ("running", "incomplete"),
    ("submitted", "incomplete"), ("completed", "completed"),
])
def test_status_classification(status, expected):
    assert classify_experiment_status(status) == expected


def test_failed_archived_experiment_is_only_failure_evidence(archive):
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE interaction_events SET event_type='job_failed',payload_json=? "
                   "WHERE event_id='completed'",
                   (json.dumps({"job_id": "candidate", "kind": "experiment", "status": "failed"}),))
    evidence = validate_graph_evidence(load_graph_input(archive, "m"), reflections_database=archive)
    fact, = evidence.experiment_facts
    assert fact.status == "failed" and fact.expected_value is None
    assert classify_experiment_status(fact.status) == "failure_evidence"
