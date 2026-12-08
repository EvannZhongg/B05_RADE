"""Bound scene exploration using current budget and independently evaluated gains."""

from time import monotonic

from agent_core import Session

from .experiments import ExperimentRunner, MAX_ACTIVE_EXPERIMENTS


class SceneSearch:
    # A 0.01 percentage-point gain in Ptotal contributes 0.0004 preliminary effect points at lambda=1.
    MIN_GAIN_FRACTION = 0.0001
    MAX_BATCHES = 4
    MAX_IDLE_SECONDS = 45.0

    def __init__(self, experiments: ExperimentRunner, session: Session, task_id: str,
                 deadline: float, total_value: float, *, upper_bound: dict | None = None) -> None:
        self.experiments = experiments
        self.session = session
        self.task_id = task_id
        self.deadline = deadline
        self.total_value = total_value
        self.batches: list[tuple[list[str], float]] = []
        self.family_switch_used = False
        self.upper_bound = upper_bound
        self._idle_since = monotonic()
        self._observed = ()

    def progress(self) -> dict:
        records = [self.experiments.get(job.job_id) for job in self.session.jobs.values()
                   if job.kind == "experiment" and job.turn_id == self.task_id]
        valid = [record for record in records if record["valid"] and record["metrics"]]
        best = max(valid, key=lambda record: record["metrics"]["expected_value"], default=None)
        pending = sum(record["status"] in {"submitted", "running"} for record in records)
        remaining = max(0.0, self.deadline - monotonic())
        observed = tuple((record["experiment_id"], record["status"]) for record in records)
        if observed != self._observed or pending:
            self._observed = observed
            self._idle_since = monotonic()
        idle = monotonic() - self._idle_since
        last_gain = None
        repeated_family = False
        by_id = {record["experiment_id"]: record for record in records}
        batch_ids = {experiment_id for ids, _ in self.batches for experiment_id in ids}
        comparisons = []
        seen_families = {record["strategy_id"] for record in records if record["experiment_id"] not in batch_ids}
        for ids, before in self.batches:
            batch = [by_id[experiment_id] for experiment_id in ids]
            families = {record["strategy_id"] for record in batch}
            if all(record["status"] not in {"submitted", "running"} for record in batch):
                after = max([before, *[record["metrics"]["expected_value"] for record in batch
                                      if record["valid"] and record["metrics"]]])
                elapsed = max((record.get("elapsed_seconds") or 0 for record in batch), default=0)
                comparisons.append({"experiment_ids": ids, "before": before, "after": after,
                                    "gain": after - before, "elapsed_seconds": elapsed,
                                    "gain_per_second": (after - before) / elapsed if elapsed > 0 else None})
            if ids == self.batches[-1][0] and all(record["status"] not in {"submitted", "running"} for record in batch):
                last_gain = max([before, *[record["metrics"]["expected_value"] for record in batch
                                          if record["valid"] and record["metrics"]]]) - before
                # A failed solve cannot establish convergence of a strategy family.
                repeated_family = families <= seen_families and all(record["valid"] for record in batch)
            seen_families.update(families)
        stalled = repeated_family and last_gain is not None and last_gain <= self.MIN_GAIN_FRACTION * self.total_value
        gap = max(0.0, self.upper_bound["value"] - best["metrics"]["expected_value"]) if self.upper_bound and best else None
        reason = ("search_budget_reserved_for_delivery" if remaining <= 0 else
                  "certified_gap_below_threshold" if gap is not None and gap <= self.MIN_GAIN_FRACTION * max(1.0, self.total_value) else
                  "batch_limit_reached" if len(self.batches) >= self.MAX_BATCHES else
                  "marginal_gain_below_threshold" if stalled and self.family_switch_used else
                  "no_experiment_progress" if idle >= self.MAX_IDLE_SECONDS else None)
        switch_required = stalled and not self.family_switch_used and reason is None
        return {"remaining_search_seconds": remaining, "pending_experiments": pending,
                "available_slots": max(0, MAX_ACTIVE_EXPERIMENTS - pending),
                "best_experiment_id": best["experiment_id"] if best else None,
                "best_expected_value": best["metrics"]["expected_value"] if best else None,
                "upper_bound": self.upper_bound, "certified_absolute_gap": gap,
                "idle_seconds": idle,
                "comparisons": comparisons,
                "last_batch_gain": last_gain, "minimum_gain": self.MIN_GAIN_FRACTION * self.total_value,
                "last_batch_repeated_family": repeated_family,
                "tested_strategy_families": sorted(seen_families),
                "family_switch_required": switch_required,
                "family_switches_remaining": int(not self.family_switch_used),
                "batches_remaining": max(0, self.MAX_BATCHES - len(self.batches)),
                "stop_reason": reason,
                "next_action": "wait_for_feedback" if pending else "runtime_delivery" if reason else
                               "test_new_strategy_family" if switch_required else "test_one_hypothesis"}

    def submit(self, requests: list[dict], scene, *, registrations, baseline_experiment_id) -> dict:
        progress = self.progress()
        if progress["stop_reason"] or progress["pending_experiments"] or len(requests) > progress["available_slots"]:
            return {"status": "not_submitted", "search": progress,
                    "reason": progress["stop_reason"] or "Submit only available slots after pending jobs complete"}
        if progress["family_switch_required"] and any(
            item["strategy_id"] in progress["tested_strategy_families"] for item in requests
        ):
            return {"status": "not_submitted", "search": progress,
                    "reason": "The tested family stalled; use an untested strategy_id or finish"}
        result = self.experiments.submit_batch(
            requests, scene, self.task_id, deadline=self.deadline,
            registrations=registrations, baseline_experiment_id=baseline_experiment_id,
        )
        ids = [item["experiment_id"] for item in result["experiments"] if "experiment_id" in item]
        if ids:
            self.batches.append((ids, progress["best_expected_value"]))
            if progress["family_switch_required"]:
                self.family_switch_used = True
        return {**result, "search": self.progress()}
