"""Bound scene exploration using current budget and independently evaluated gains."""

from time import monotonic

from agent_core import Session

from .experiments import ExperimentRunner, MAX_ACTIVE_EXPERIMENTS


class SceneSearch:
    # A 0.01 percentage-point gain in Ptotal contributes 0.00025 effect points at lambda=1.
    MIN_GAIN_FRACTION = 0.0001
    MAX_BATCHES = 2

    def __init__(self, experiments: ExperimentRunner, session: Session, task_id: str,
                 deadline: float, total_value: float) -> None:
        self.experiments = experiments
        self.session = session
        self.task_id = task_id
        self.deadline = deadline
        self.total_value = total_value
        self.batches: list[tuple[list[str], float]] = []

    def progress(self) -> dict:
        records = [self.experiments.get(job.job_id) for job in self.session.jobs.values()
                   if job.kind == "experiment" and job.turn_id == self.task_id]
        valid = [record for record in records if record["valid"] and record["metrics"]]
        best = max(valid, key=lambda record: record["metrics"]["expected_value"], default=None)
        pending = sum(record["status"] in {"submitted", "running"} for record in records)
        remaining = max(0.0, self.deadline - monotonic())
        last_gain = None
        if self.batches:
            ids, before = self.batches[-1]
            batch = [self.experiments.get(experiment_id) for experiment_id in ids]
            if all(record["status"] not in {"submitted", "running"} for record in batch):
                last_gain = max([before, *[record["metrics"]["expected_value"] for record in batch
                                          if record["valid"] and record["metrics"]]]) - before
        reason = ("search_budget_reserved_for_delivery" if remaining <= 0 else
                  "marginal_gain_below_threshold" if last_gain is not None and
                  last_gain <= self.MIN_GAIN_FRACTION * self.total_value else
                  "batch_limit_reached" if len(self.batches) >= self.MAX_BATCHES else None)
        return {"remaining_search_seconds": remaining, "pending_experiments": pending,
                "available_slots": max(0, MAX_ACTIVE_EXPERIMENTS - pending),
                "best_experiment_id": best["experiment_id"] if best else None,
                "best_expected_value": best["metrics"]["expected_value"] if best else None,
                "last_batch_gain": last_gain, "minimum_gain": self.MIN_GAIN_FRACTION * self.total_value,
                "batches_remaining": max(0, self.MAX_BATCHES - len(self.batches)),
                "stop_reason": reason,
                "next_action": "wait_for_feedback" if pending else "record_reflection_and_finish" if reason else "test_one_hypothesis"}

    def submit(self, requests: list[dict], scene, *, registrations, baseline_experiment_id) -> dict:
        progress = self.progress()
        if progress["stop_reason"] or progress["pending_experiments"] or len(requests) > progress["available_slots"]:
            return {"status": "not_submitted", "search": progress,
                    "reason": progress["stop_reason"] or "Submit only available slots after pending jobs complete"}
        result = self.experiments.submit_batch(
            requests, scene, self.task_id, deadline=self.deadline,
            registrations=registrations, baseline_experiment_id=baseline_experiment_id,
        )
        ids = [item["experiment_id"] for item in result["experiments"] if "experiment_id" in item]
        if ids:
            self.batches.append((ids, progress["best_expected_value"]))
        return {**result, "search": self.progress()}
