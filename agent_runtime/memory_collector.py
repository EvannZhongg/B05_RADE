"""Read authentic Session and run files for the scene evidence archive."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Iterable

from agent_core.session import JournalEvent, Session
from agent_core.workspace import Workspace
from rade_tasks.evaluation import evaluate
from rade_tasks.knowledge import scene_scope
from rade_tasks.results import SceneResult
from rade_tasks.memory.collector import archive_scene_run, make_document, resolve_task_snapshot
from rade_tasks.memory.database import encode_json as _json

from .scene_input import SCENE_FILENAME, SceneInput, validate_scene_mode


def _allocation_bytes(files: Workspace, summary: dict[str, object]) -> bytes:
    result_ref = summary.get("result_ref")
    allocation_digest = summary.get("allocation_digest")
    if not isinstance(result_ref, str) or not isinstance(allocation_digest, str):
        raise ValueError("completed experiment needs an allocation file and SHA256")
    data = files.resolve_path(result_ref).read_bytes()
    if sha256(data).hexdigest() != allocation_digest:
        raise ValueError(f"allocation SHA256 mismatch: {result_ref}")
    return data


def _scene_document(task_id: str, task: dict[str, object], scene: SceneInput, files: Workspace) -> tuple[object, ...]:
    source_path = scene.source_path
    digest = scene.digest
    filename = scene.filename
    data = files.resolve_path(source_path).read_bytes()
    actual = sha256(data).hexdigest()
    if actual != digest or (task.get("scene_digest") is not None and task["scene_digest"] != digest):
        raise ValueError("scene snapshot SHA256 does not match SceneInput or task")
    return make_document(task_id, "scene", source_path, data.decode("utf-8"), digest=digest,
                     source_path=source_path, metadata={"filename": filename, "digest": digest,
                                                        "source": "SceneInput.source_path"})


def _experiment_documents(task_id: str, digest: str | None, events: tuple[JournalEvent, ...],
                          files: Workspace | None) -> list[tuple[object, ...]]:
    documents = []
    for event in events:
        if event.turn_id != task_id or not event.event_type.startswith("job_") or event.payload.get("kind") != "experiment":
            continue
        job_id = event.payload.get("job_id")
        if not isinstance(job_id, str):
            continue
        summary = event.payload.get("result_summary")
        if event.event_type != "job_completed" or not isinstance(summary, dict) or summary.get("valid") is not True:
            continue
        if files is None:
            continue
        data = _allocation_bytes(files, summary)
        result_ref, allocation_digest = summary["result_ref"], summary["allocation_digest"]
        documents.append(make_document(task_id, "experiment", f"allocation:{job_id}:{result_ref}",
                                   data.decode("utf-8"), digest=digest, source_path=result_ref,
                                   metadata={"source": "ExperimentRunner allocation", "experiment_id": job_id,
                                             "allocation_digest": allocation_digest}))
    return documents


def _outcome_documents(task_id: str, task: dict[str, object], digest: str | None,
                       output_directory: Path | None, events: tuple[JournalEvent, ...],
                       files: Workspace | None, scene: SceneInput | None) -> list[tuple[object, ...]]:
    documents = []
    if task.get("status") in {"completed", "timed_out"} and task.get("output_path") is not None and output_directory is not None:
        if files is None or scene is None:
            raise ValueError("SceneInput and Workspace are required to verify a final result")
        validate_scene_mode(task.get("mode"))
        if not isinstance(task.get("filename"), str) or not SCENE_FILENAME.fullmatch(task["filename"]):
            raise ValueError("final result needs a valid scene filename")
        output = Path(str(task["output_path"])).resolve()
        expected = (output_directory / str(task["mode"]) / str(task["filename"])).resolve()
        if output != expected:
            raise ValueError("result path is outside the expected output location")
        content = output.read_bytes().decode("utf-8")
        selected = [event.payload.get("result_summary") for event in events
                    if event.event_type == "job_completed" and event.turn_id == task_id
                    and event.payload.get("kind") == "experiment"
                    and event.payload.get("job_id") == task.get("experiment_id")]
        if not selected or not isinstance(selected[-1], dict) or selected[-1].get("valid") is not True:
            raise ValueError("final result needs a completed experiment from this scene task")
        summary = selected[-1]
        allocation = json.loads(_allocation_bytes(files, summary))
        value = evaluate(scene.state.snapshot, allocation["allocation"])["expected_value"]
        result = SceneResult(str(task["experiment_id"]), allocation["allocation"], float(value))
        if _json(json.loads(content)) != _json(result.to_dict()):
            raise ValueError("final result does not match this task's selected experiment")
        metrics = summary.get("metrics")
        if value != task.get("expected_value") or not isinstance(metrics, dict) or value != metrics.get("expected_value"):
            raise ValueError("final result expected value does not match the original scene")
        documents.append(make_document(task_id, "final_result", str(output), content, digest=digest,
                                   source_path=str(output), metadata={"source": "task.output_path",
                                   "experiment_id": task.get("experiment_id"),
                                   "expected_value": task.get("expected_value")}))
    if task.get("error") is not None:
        documents.append(make_document(task_id, "error", "task.error", _json(task["error"]), digest=digest,
                                   metadata={"source": "task.error"}))
    reflection_error = (task.get("reflection") or {}).get("error")
    if reflection_error is not None:
        documents.append(make_document(task_id, "error", "task.reflection.error", _json(reflection_error), digest=digest,
                                       metadata={"source": "task.reflection.error"}))
    return documents


def collect_scene_run(database: Path, session: Session, task: dict[str, object], *,
                      events: Iterable[JournalEvent] | None = None, files: Workspace | None = None,
                      scene: SceneInput | None = None, reflections_database: Path | None = None,
                      output_directory: Path | None = None) -> dict[str, int]:
    """Archive one task and its authentic evidence; caller initializes the memory schema first.

    Pass an unrecovered Session or a snapshot loaded with ``recover=False``. Events from
    other scene tasks in the same Session are left for their own collection call.
    """
    snapshot = tuple(event for event in (session.journal if events is None else events)
                     if event.event_type not in {"turn_recovered", "tool_recovered", "job_interrupted"})
    task = resolve_task_snapshot(task, snapshot)
    task_id, digest = task.get("task_id"), task.get("scene_digest")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id is required for a scene run")
    documents = []
    if scene is not None:
        if files is None:
            raise ValueError("Workspace is required to read SceneInput.source_path")
        documents.append(_scene_document(task_id, task, scene, files))
        task = {**task, "scene_scope": scene_scope(scene.state)}
    documents.extend(_experiment_documents(task_id, digest, snapshot, files))
    documents.extend(_outcome_documents(task_id, task, digest, output_directory, snapshot, files, scene))
    return archive_scene_run(database, session.session_id, task, snapshot, documents,
                             reflections_database=reflections_database)
