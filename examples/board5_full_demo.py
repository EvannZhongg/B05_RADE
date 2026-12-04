"""Run Board 5's verified knowledge, conflict, governance and recovery loop.

This uses a deterministic local model stand-in and a temporary SQLite database.
Approval credentials use a temporary demo key and are not production identity.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from hashlib import sha256
from pathlib import Path

_source_root = Path(__file__).resolve().parent.parent
if (_source_root / "rade_memory").is_dir():
    sys.path.insert(0, str(_source_root))

from agent_core import Session, Workspace
from agent_core.llm import LLMProvider, LLMResponse
from agent_runtime.host import RuntimeHost
from agent_runtime.scene_input import prepare_scene_input
from rade_memory import (
    GovernanceAdjudicationService, GovernanceRecoveryService, GovernanceWriteService,
    GraphService, KnowledgeClaimSource, KnowledgeConflictDetector,
    KnowledgeGovernanceService, load_graph_input, validate_graph_evidence,
)
from rade_memory.collector import collect_scene_run
from rade_memory.knowledge_local_approval import LocalApprovalIssuer, LocalApprovalVerifier
from rade_memory.migrations import initialize_database
from rade_memory.summarizer import MemorySummarizer
from rade_tasks.evaluation import evaluate
from rade_tasks.experiments import ExperimentRecord
from rade_tasks.knowledge import KnowledgeService, ReflectionProposal, ReflectionSource
from rade_tasks.scene import SceneState


SCENE = '{"P":[[1,0],[0,1]],"v":[10,5]}'


class DemoProvider(LLMProvider):
    @property
    def max_context_tokens(self) -> int:
        return 100000

    @property
    def max_output_tokens(self) -> int:
        return 4096

    def count_input_tokens(self, request) -> int:
        return len(request.messages[0].content) // 4

    def stream(self, request, on_text_delta, on_reasoning_delta=None):
        context = json.loads(request.messages[0].content)
        if request.system_prompt.startswith("# RADE 长期经验"):
            references = [{"source_type": item["source_type"], "source_id": item["source_id"],
                           "description": "archived scene evidence"} for item in context["evidence"]]
            memory = {"memory_type": "strategy_lesson", "title": "Observed comparison",
                      "summary": "Two completed allocation experiments were compared",
                      "problem": None, "cause": None, "strategy": None, "outcome": None,
                      "experience_rule": "Retest the comparison in its scene scope",
                      "scenario_features": {}, "applicable_conditions": {},
                      "confidence": 0.5, "status": "candidate", "evidence": references}
            return LLMResponse(json.dumps({"memories": [memory]}))
        if request.system_prompt.startswith("You are the RADE knowledge graph"):
            anchors = context["anchors"]

            def local(kind, experiment_id=None, strategy_id=None):
                return next(item["local_id"] for item in anchors
                            if item["entity_type"] == kind
                            and (experiment_id is None or item["anchor"].get("experiment_id") == experiment_id)
                            and (strategy_id is None or item["anchor"].get("strategy_id") == strategy_id))

            relations = []
            for fact in context["experiment_facts"]:
                if not fact["submission_event_id"] or not fact["completion_event_id"]:
                    continue
                relations.extend([
                    {"source_local_id": local("Strategy", strategy_id=fact["strategy_id"]),
                     "target_local_id": local("Experiment", experiment_id=fact["experiment_id"]),
                     "relation_type": "EVALUATED_IN", "rationale": "recorded submission",
                     "evidence_refs": [{"source_type": "interaction_event",
                                        "source_id": fact["submission_event_id"]}]},
                    {"source_local_id": local("Experiment", experiment_id=fact["experiment_id"]),
                     "target_local_id": local("Outcome", experiment_id=fact["experiment_id"]),
                     "relation_type": "PRODUCED", "rationale": "recorded completion",
                     "evidence_refs": [{"source_type": "interaction_event",
                                        "source_id": fact["completion_event_id"]}]},
                ])
            return LLMResponse(json.dumps({"entities": [], "relations": relations}))
        raise ValueError("unsupported demo model prompt")


def create_memory(database: Path, workspace: Path, index: int, effect: str,
                  provider: DemoProvider) -> KnowledgeClaimSource:
    run_id, session_id = f"demo-run-{index}", f"demo-session-{index}"
    run_root = workspace / run_id
    input_dir = run_root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "scene1_1.json").write_text(SCENE, encoding="utf-8")
    (run_root / "files").mkdir()
    files = Workspace(run_root / "files")
    scene_input = prepare_scene_input(input_dir.resolve(), "scene1_1.json", files)
    scene = SceneState(SCENE)
    allocations = ([None, 1], [0, None]) if effect == "improved" else ([0, None], [None, 1])
    session = Session(session_id=session_id)
    records = {}
    task = {"task_id": run_id, "filename": "scene1_1.json", "mode": "rethink",
            "scene_digest": scene_input.digest, "status": "running"}
    session.record_application_event("scene_task", task)
    for position, allocation in enumerate(allocations):
        experiment_id = f"{run_id}-{'reference' if position == 0 else 'alternative'}"
        strategy_id = "strategy-a" if position == 0 else "strategy-b"
        config_id = "config-a" if position == 0 else "config-b"
        result_ref = f"experiments/{experiment_id}/allocation.json"
        raw = json.dumps({"allocation": allocation}, separators=(",", ":")).encode("utf-8")
        target = files.resolve_path(result_ref)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        metrics = evaluate(scene.snapshot, allocation)
        record = ExperimentRecord(experiment_id, strategy_id, config_id, "1", 7, 30,
                                  scene_input.digest, run_id, "completed", 1.0, 1.0, True,
                                  metrics, None, result_ref, sha256(raw).hexdigest())
        records[experiment_id] = (record, allocation)
        session.job_submitted(experiment_id, "experiment", run_id,
                              details={"task_id": run_id, "strategy_id": strategy_id,
                                       "config_id": config_id, "version": "1", "seed": "7"})
        session.job_finished(experiment_id, "experiment", "completed", turn_id=run_id,
                             elapsed_seconds=1, result_summary={"status": "completed",
                             "valid": True, "metrics": metrics, "result_ref": result_ref,
                             "allocation_digest": record.allocation_digest}, progress=None)
    first, second = tuple(records)
    proposal = ReflectionProposal("comparison", "observed allocation result", first, second, effect)
    source = ReflectionSource(session_id, run_id, "scene1_1.json", scene_input.digest,
                              scene_input.source_path)
    reflection = KnowledgeService(database).propose(proposal, source, scene, records.__getitem__)
    assert reflection["status"] == "verified"
    task = dict(task, status="completed", baseline_experiment_id=first,
                experiment_id=second, baseline_expected_value=records[first][0].metrics["expected_value"],
                expected_value=records[second][0].metrics["expected_value"])
    session.record_application_event("scene_task", task)
    collect_scene_run(database, session, task, files=files, scene=scene_input,
                      reflections_database=database)
    summary = MemorySummarizer(provider).summarize(database, run_id)
    assert summary.status == "completed" and len(summary.memory_ids) == 1, summary
    memory_id = summary.memory_ids[0]
    evidence = validate_graph_evidence(load_graph_input(database, memory_id, version=1),
                                       reflections_database=database)
    assert len([fact for fact in evidence.experiment_facts
                if fact.level == "result_recomputed" and fact.status == "completed"]) == 2
    return KnowledgeClaimSource(memory_id, 1)


def sign_governance(issuer, plan):
    targets = tuple((item.memory_id, item.memory_version) for item in plan.targets)
    return issuer.sign_request("governance", {
        "actor_id": "demo-operator", "action_digest": plan.action_digest,
        "database_instance_id": plan.database_instance_id,
        "scopes": ("decision:" + plan.decision,
                   *("memory:" + mid + ":" + str(version) for mid, version in targets)),
        "target_memory_versions": targets})


def sign_adjudication(issuer, plan):
    targets = plan.target_memory_versions
    return issuer.sign_request("adjudication", {
        "actor_id": "demo-operator", "adjudication_digest": plan.adjudication_digest,
        "database_instance_id": plan.database_instance_id,
        "case_id": plan.case.case_id, "case_digest": plan.case.case_digest,
        "decision": plan.decision.decision, "target_memory_versions": targets,
        "scopes": ("decision:" + plan.decision.decision,
                   *("memory:" + mid + ":" + str(version) for mid, version in targets))})


def sign_recovery(issuer, plan):
    return issuer.sign_request("recovery", {
        "actor_id": "demo-operator", "plan_digest": plan.plan_digest,
        "database_instance_id": plan.database_instance_id,
        "original_memory_id": plan.original_memory_id,
        "original_memory_version": plan.original_memory_version,
        "successor_memory_id": plan.successor_memory_id,
        "successor_memory_version": plan.successor_memory_version,
        "scopes": ("recovery:commit",)})


def run(workspace: Path) -> dict:
    workspace.mkdir(parents=True, exist_ok=True)
    database = workspace / "knowledge.sqlite3"
    if database.exists():
        raise FileExistsError("demo workspace must not contain an existing knowledge database")
    initialize_database(database)
    (workspace / "graph_pipeline.json").write_text('{"enabled":true}', encoding="utf-8")
    provider = DemoProvider()
    first = create_memory(database, workspace, 1, "improved", provider)
    second = create_memory(database, workspace, 2, "regressed", provider)
    print("MEMORY_CREATED")
    for source in (first, second):
        evidence = validate_graph_evidence(load_graph_input(database, source.memory_id, version=1),
                                           reflections_database=database)
        assert evidence.authoritative_reflections[0].authority_verified
    print("EVIDENCE_VERIFIED")
    graph = GraphService(database)
    for source in (first, second):
        assert graph.build_memory_graph(source.memory_id, provider).status == "completed"
    print("GRAPH_BUILT")
    assessment = KnowledgeConflictDetector(database).assess_conflicts((first, second))
    assert assessment.verdict == "conflict_detected"
    print("CONFLICT_DETECTED")

    key = workspace / "demo-operator.key"
    policy = workspace / "demo-operators.json"
    key.write_bytes(os.urandom(32))
    policy.write_text(json.dumps({"demo-operator": ["governance:flag_conflict",
        "adjudication:confirm_conflict", "recovery:commit"]}), encoding="utf-8")
    issuer = LocalApprovalIssuer(key, policy, issuer="temporary-demo-issuer")
    verifier = LocalApprovalVerifier(key, policy, issuer="temporary-demo-issuer")
    governance = KnowledgeGovernanceService(database)
    review = governance.review_conflict((first, second))
    assert review.verdict == "conflict_detected"
    writer = GovernanceWriteService._from_trusted_application(database, verifier, governance)
    writer.initialize()
    action_plan = writer.prepare_action(review, "flag_conflict", "demo operator reviewed")
    action = writer.commit_action(action_plan, sign_governance(issuer, action_plan))
    print("GOVERNANCE_COMMITTED")
    host = RuntimeHost(workspace)
    try:
        assert host.query_graph(memory_id=first.memory_id) == ()
        assert host.query_graph(memory_id=second.memory_id) == ()
        adjudicator = GovernanceAdjudicationService._from_trusted_application(database, verifier)
        adjudicator.initialize()
        case = adjudicator.prepare_case(first.memory_id, 1)
        decision = adjudicator.prepare_decision(case, "confirm_conflict", "demo operator confirmed")
        adjudication = adjudicator.commit_adjudication(decision,
                                                        sign_adjudication(issuer, decision))
        print("ADJUDICATION_COMMITTED")
        successor = create_memory(database, workspace, 3, "improved", provider)
        print("NEW_MEMORY_VERIFIED")
        recovery = GovernanceRecoveryService._from_trusted_application(database, verifier)
        recovery.initialize()
        plan = recovery.prepare_recovery(
            adjudication_id=adjudication.adjudication_id,
            original_memory_id=first.memory_id, original_memory_version=1,
            successor_memory_id=successor.memory_id, successor_memory_version=1,
            reason="new independent experiment")
        record = recovery.commit_recovery(plan, sign_recovery(issuer, plan))
        assert record.status == "pending_graph"
        print("RECOVERY_COMMITTED")
        completed = recovery.run_graph_build(record.recovery_id, provider)
        assert completed.status == "completed", completed
        print("SUCCESSOR_GRAPH_VERIFIED")
        visible = host.query_governed_graph(memory_id=successor.memory_id,
                                            memory_version=1, limit=100)
        assert visible.governance_snapshot_verified and visible.relations
        assert {item.relation.relation_type for item in visible.relations} >= {
            "EVALUATED_IN", "PRODUCED"}
        assert host.query_graph(memory_id=successor.memory_id, memory_version=1)
        print("RUNTIME_QUERY_PASS")

        retry_source = create_memory(database, workspace, 4, "improved", provider)
        retry_plan = recovery.prepare_recovery(
            adjudication_id=adjudication.adjudication_id,
            original_memory_id=first.memory_id, original_memory_version=1,
            successor_memory_id=retry_source.memory_id, successor_memory_version=1,
            reason="demonstrate completion event retry")
        retry_record = recovery.commit_recovery(retry_plan, sign_recovery(issuer, retry_plan))
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("CREATE TRIGGER demo_fail_completion BEFORE INSERT ON knowledge_recovery_events "
                       "WHEN NEW.state='completed' BEGIN SELECT RAISE(ABORT,'demo completion failure'); END")
        try:
            try:
                recovery.run_graph_build(retry_record.recovery_id, provider)
            except sqlite3.IntegrityError:
                pass
            else:
                raise AssertionError("fault injection did not block completion event")
        finally:
            with closing(sqlite3.connect(database)) as db, db:
                db.execute("DROP TRIGGER demo_fail_completion")
        assert recovery.get_recovery_record(retry_record.recovery_id).status == "pending_graph"
        assert graph.query_governed_graph(memory_id=retry_source.memory_id,
                                          memory_version=1).relations
        retried = recovery.run_graph_build(retry_record.recovery_id, object())
        assert retried.status == "completed"
        print("RECOVERY_RETRY_PASS")
        assert writer.get_current_state(first.memory_id, 1) == "conflict_flagged"
        assert adjudicator.get_adjudication(adjudication.adjudication_id) == adjudication
        assert recovery.get_successor(first.memory_id, 1)
        with closing(sqlite3.connect(database)) as db:
            assert db.execute("SELECT COUNT(*) FROM memories WHERE memory_id IN (?,?)",
                              (first.memory_id, successor.memory_id)).fetchone()[0] == 2
        result = {"success": True, "original_memory_id": first.memory_id,
                  "original_memory_version": 1, "conflict_memory_id": second.memory_id,
                  "successor_memory_id": successor.memory_id, "successor_memory_version": 1,
                  "scene_run_ids": ["demo-run-1", "demo-run-2", "demo-run-3", "demo-run-4"],
                  "governance_action_id": action.action_id,
                  "adjudication_id": adjudication.adjudication_id,
                  "recovery_id": completed.recovery_id,
                  "retry_recovery_id": retried.recovery_id,
                  "graph_relation_count": len(graph.query_graph(memory_id=successor.memory_id,
                                                                 memory_version=1)),
                  "runtime_relation_count": len(visible.relations),
                  "retry_result": retried.status,
                  "scope": "verified structured facts; no general experience or causal proof"}
        (workspace / "board5_demo_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("BOARD5_E2E_PASS")
        return result
    finally:
        host.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path,
                        help="new directory for this disposable demonstration")
    args = parser.parse_args()
    if args.workspace is None:
        with tempfile.TemporaryDirectory(prefix="rade-board5-demo-") as directory:
            run(Path(directory))
    else:
        run(args.workspace.resolve())


if __name__ == "__main__":
    main()
