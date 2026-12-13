"""Task-local controller for the bounded HAS controlled-research loop.

The controller is deliberately small and deterministic.  It owns scheduling,
resume state, validation-only training routes, and paired Parent/Child evidence.
It never starts a training process and never writes formal experience memory.
"""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class ControlledResearchV1Settings:
    enabled: bool = False
    mode: str = "dry_run"
    training_authorized: bool = False
    max_children: int = 2
    max_depth: int = 2
    g6_epochs: int = 1

    @classmethod
    def from_constraints(
        cls,
        constraints: Optional[Mapping[str, Any]],
    ) -> "ControlledResearchV1Settings":
        raw = dict((constraints or {}).get("controlled_research_v1") or {})
        if not raw:
            return cls()
        mode = str(raw.get("mode") or "dry_run").strip().lower()
        if mode not in {"dry_run", "active"}:
            raise ValueError("controlled_research_v1.mode must be dry_run or active")
        max_children = _bounded_int(raw.get("max_children"), default=2, low=1, high=2)
        max_depth = _bounded_int(raw.get("max_depth"), default=2, low=1, high=2)
        g6_epochs = _bounded_int(raw.get("g6_epochs"), default=1, low=1, high=1)
        return cls(
            enabled=bool(raw.get("enabled", False)),
            mode=mode,
            training_authorized=bool(raw.get("training_authorized", False)),
            max_children=max_children,
            max_depth=max_depth,
            g6_epochs=g6_epochs,
        )

    @property
    def execution_allowed(self) -> bool:
        return bool(
            self.enabled
            and self.mode == "active"
            and self.training_authorized
        )


class ControlledResearchV1Store:
    """Atomic, idempotent task-local queue and evidence ledger."""

    SCHEMA_VERSION = 1

    def __init__(self, state_path: Path, report_path: Path):
        self.state_path = Path(state_path)
        self.report_path = Path(report_path)
        self.state = self._load()

    def enqueue(
        self,
        *,
        schedule: Mapping[str, Any],
        runtime_packages: Mapping[str, Mapping[str, Any]],
        parent_architecture: Mapping[str, Any],
        parent_evaluation: Optional[Mapping[str, Any]] = None,
        depth: int,
        settings: ControlledResearchV1Settings,
    ) -> dict[str, Any]:
        """Add at most two audited children for one exact shared Parent."""

        if not settings.enabled:
            return {"status": "disabled", "enqueued": 0, "deduplicated": 0}
        if int(depth) < 1 or int(depth) > settings.max_depth:
            return {
                "status": "depth_limit_reached",
                "enqueued": 0,
                "deduplicated": 0,
            }
        schedule = dict(schedule or {})
        parent = dict(schedule.get("shared_parent") or {})
        shared_parent_id = str(parent.get("shared_parent_id") or "").strip()
        if not shared_parent_id:
            raise ValueError("controlled research schedule lacks shared_parent_id")
        if schedule.get("status") not in {
            "engineering_admission_required",
            "ready_for_explicit_authorization",
        }:
            return {
                "status": str(schedule.get("status") or "schedule_not_eligible"),
                "enqueued": 0,
                "deduplicated": 0,
            }

        existing_for_parent = [
            item
            for item in self.state["children"]
            if item.get("shared_parent_id") == shared_parent_id
        ]
        existing_hashes = {
            str(item.get("canonical_graph_hash") or "")
            for item in self.state["children"]
        }
        remaining = max(0, settings.max_children - len(existing_for_parent))
        enqueued = 0
        deduplicated = 0
        for child in list(schedule.get("children") or []):
            candidate_id = str(child.get("candidate_graph_id") or "")
            graph_hash = str(child.get("canonical_graph_hash") or "")
            package = dict(runtime_packages.get(candidate_id) or {})
            architecture = package.get("architecture")
            if not candidate_id or not graph_hash or not isinstance(architecture, Mapping):
                continue
            if graph_hash in existing_hashes:
                deduplicated += 1
                continue
            if remaining <= 0:
                break
            child_id = "controlled_child_" + _stable_hash(
                {
                    "schedule_id": schedule.get("schedule_id"),
                    "candidate_graph_id": candidate_id,
                    "canonical_graph_hash": graph_hash,
                }
            )[:24]
            action = {
                "action_id": child.get("source_action_id"),
                "action_type": "hydrograph_functional_action",
                "action_family": child.get("action_family"),
                "candidate_graph_id": candidate_id,
                "mutation_id": child.get("mutation_id"),
                "parent_graph_hash": child.get("parent_graph_hash"),
                "canonical_graph_hash": graph_hash,
                "target_module_ids": list(child.get("target_module_ids") or []),
                "support_module_ids": list(child.get("support_module_ids") or []),
                "attribution_scope": child.get("attribution_scope") or "bundle",
                "tested_hypotheses": list(child.get("tested_hypotheses") or []),
                "declared_change_axes": ["hydrograph_mutation"],
            }
            self.state["children"].append(
                {
                    "child_id": child_id,
                    "schedule_id": schedule.get("schedule_id"),
                    "shared_parent_id": shared_parent_id,
                    "depth": int(depth),
                    "candidate_graph_id": candidate_id,
                    "canonical_graph_hash": graph_hash,
                    "parent_graph_hash": child.get("parent_graph_hash"),
                    "action_family": child.get("action_family"),
                    "action": action,
                    "architecture": deepcopy(dict(architecture)),
                    "runtime_manifest": deepcopy(dict(package.get("manifest") or {})),
                    "parent_anchor": {
                        **deepcopy(parent),
                        "architecture": deepcopy(dict(parent_architecture or {})),
                        "evaluation": deepcopy(dict(parent_evaluation or {})),
                    },
                    "gates": {
                        "g4_g5": "passed",
                        "g6": "pending",
                        "full_run": "pending",
                    },
                    "runs": {"g6": None, "full_run": None},
                    "paired_result": None,
                    "created_at": _utc_now(),
                    "updated_at": _utc_now(),
                }
            )
            existing_hashes.add(graph_hash)
            remaining -= 1
            enqueued += 1

        if schedule.get("schedule_id") not in self.state["schedule_ids"]:
            self.state["schedule_ids"].append(schedule.get("schedule_id"))
        self._refresh_status(settings)
        self._save()
        return {
            "status": self.state["status"],
            "enqueued": enqueued,
            "deduplicated": deduplicated,
            "state_path": str(self.state_path),
            "report_path": str(self.report_path),
        }

    def next_route(
        self,
        settings: ControlledResearchV1Settings,
    ) -> Optional[dict[str, Any]]:
        """Return the next deterministic training route without mutating state."""

        if not settings.enabled or not settings.execution_allowed:
            return None
        for child in self.state["children"]:
            if int(child.get("depth") or 0) > settings.max_depth:
                continue
            gates = child.get("gates") or {}
            if gates.get("g4_g5") != "passed":
                continue
            if gates.get("g6") in {"pending", "running"}:
                return self._route(child, stage="g6", epochs=settings.g6_epochs)
            if gates.get("g6") == "passed" and gates.get("full_run") in {
                "pending",
                "running",
            }:
                target_epochs = _target_full_epochs(child)
                return self._route(child, stage="full_run", epochs=target_epochs)
        return None

    def prepare_next_route(
        self,
        settings: ControlledResearchV1Settings,
    ) -> Optional[dict[str, Any]]:
        """Reserve the next route once and account for one attempted run."""

        route = self.next_route(settings)
        if route is None:
            self._refresh_status(settings)
            self._save()
            return None
        child = self._child(route["child_id"])
        gate_key = "g6" if route["stage"] == "g6" else "full_run"
        if child["gates"][gate_key] == "pending":
            child["gates"][gate_key] = "running"
            child["updated_at"] = _utc_now()
            self.state["budget"]["training_runs_started"] += 1
            self.state["active_route"] = {
                key: route[key]
                for key in (
                    "child_id",
                    "schedule_id",
                    "shared_parent_id",
                    "stage",
                    "epochs",
                )
            }
        self._refresh_status(settings)
        self._save()
        return route

    def record_result(
        self,
        *,
        child_id: str,
        stage: str,
        experiment_output: Mapping[str, Any],
        evaluation: Optional[Mapping[str, Any]] = None,
        succeeded: bool,
        settings: ControlledResearchV1Settings,
    ) -> dict[str, Any]:
        """Close one G6/full route with fail-closed validation evidence."""

        child = self._child(child_id)
        stage = str(stage).strip().lower()
        if stage not in {"g6", "full_run"}:
            raise ValueError("controlled research stage must be g6 or full_run")
        output = deepcopy(dict(experiment_output or {}))
        evaluation_payload = deepcopy(dict(evaluation or {}))
        gate_key = "g6" if stage == "g6" else "full_run"
        existing_run = child.get("runs", {}).get(gate_key)
        if isinstance(existing_run, Mapping) and existing_run.get("status") in {
            "passed",
            "failed",
        }:
            return {
                "status": existing_run.get("status"),
                "reason_codes": list(existing_run.get("reason_codes") or []),
                "child_id": child_id,
                "stage": stage,
                "already_recorded": True,
                "state_path": str(self.state_path),
                "report_path": str(self.report_path),
                "paired_result": deepcopy(child.get("paired_result")),
            }
        expected_epochs = (
            _target_full_epochs(child) if stage == "full_run" else None
        )
        reasons = self._result_reasons(
            stage,
            output,
            succeeded=succeeded,
            expected_epochs=expected_epochs,
        )
        passed = not reasons
        child["gates"][gate_key] = "passed" if passed else "failed"
        child["runs"][gate_key] = {
            "status": "passed" if passed else "failed",
            "reason_codes": reasons,
            "experiment_output": output,
            "evaluation": evaluation_payload,
            "recorded_at": _utc_now(),
        }
        child["updated_at"] = _utc_now()
        self.state["budget"]["training_runs_completed"] += int(passed)
        self.state["budget"]["training_runs_failed"] += int(not passed)
        if stage == "full_run" and passed:
            child["paired_result"] = self._paired_result(child, output, evaluation_payload)
        self.state["active_route"] = None
        self._refresh_status(settings)
        self._save()
        return {
            "status": "passed" if passed else "failed",
            "reason_codes": reasons,
            "child_id": child_id,
            "stage": stage,
            "state_path": str(self.state_path),
            "report_path": str(self.report_path),
            "paired_result": deepcopy(child.get("paired_result")),
        }

    def child_snapshot(self, child_id: str) -> dict[str, Any]:
        return deepcopy(self._child(child_id))

    def summary(self) -> dict[str, Any]:
        return deepcopy(self.state)

    def _route(
        self,
        child: Mapping[str, Any],
        *,
        stage: str,
        epochs: int,
    ) -> dict[str, Any]:
        architecture = deepcopy(dict(child.get("architecture") or {}))
        execution = dict(architecture.get("hydrograph_execution") or {})
        execution.update(
            {
                "controlled_research_stage": stage,
                "controlled_research_child_id": child.get("child_id"),
                "controlled_research_v1": True,
                "fresh_training_required": True,
                "test_access": "forbidden",
            }
        )
        architecture["hydrograph_execution"] = execution
        if isinstance(architecture.get("architecture"), dict):
            architecture["architecture"] = dict(architecture["architecture"])
            architecture["architecture"]["hydrograph_execution"] = execution
        budget = {
            "level": "full_run",
            "budget_stage": "full_run",
            "target_full_epochs": int(epochs),
            # The ceiling is frozen for Parent/Child fairness, while the
            # global-best stopper may finish normally after the absolute
            # floor.  For an unusually small ceiling, cap the floor so the
            # generated config remains internally consistent.
            "min_epochs": min(20, int(epochs)),
            "max_epochs": int(epochs),
            "early_stopping": stage == "full_run",
            "early_stopping_floor_epochs": min(20, int(epochs)),
            "evaluation_period": "validation",
            "resume_run_dir": None,
            "checkpoint_path": None,
            "stage_promotion_continuation": False,
        }
        if stage == "full_run":
            budget.update(
                {
                    "patience_early_stopping": 10,
                    "early_stopping_mode": "global_best",
                    "early_stopping_metric": "loss",
                }
            )
        else:
            budget["min_epochs"] = int(epochs)
            budget.pop("early_stopping_floor_epochs", None)
        return {
            "child_id": child.get("child_id"),
            "schedule_id": child.get("schedule_id"),
            "shared_parent_id": child.get("shared_parent_id"),
            "stage": stage,
            "epochs": int(epochs),
            "architecture": architecture,
            "constraints_patch": {
                "experiment_budget": budget,
                "comparison_evaluation_period": "validation",
                "comparison_resource_unit_limit": "controlled_research_v1",
                "comparison_full_run_epoch_budget": int(epochs),
                "latest_evaluator_decision": "controlled_research_v1",
                "controlled_research_v1_active_route": {
                    "child_id": child.get("child_id"),
                    "stage": stage,
                    "schedule_id": child.get("schedule_id"),
                },
            },
        }

    @staticmethod
    def _result_reasons(
        stage: str,
        output: Mapping[str, Any],
        *,
        succeeded: bool,
        expected_epochs: Optional[int] = None,
    ) -> list[str]:
        reasons: list[str] = []
        split = str(output.get("metric_split") or output.get("evaluation_period") or "").lower()
        if not succeeded or output.get("error") or output.get("failure"):
            reasons.append("training_failed")
        if output.get("repeat_config_blocked") or output.get("duplicate_experiment"):
            reasons.append("historical_duplicate_not_fresh_evidence")
        if split == "test":
            reasons.append("test_split_forbidden")
        elif split not in {"validation", "val"}:
            reasons.append("validation_split_not_verified")
        if output.get("checkpoint_reused") is True:
            reasons.append("fresh_training_not_verified")
        if str(output.get("execution_mode") or "").lower() != "fresh_training":
            reasons.append("fresh_training_not_verified")
        metrics = output.get("metrics")
        if not isinstance(metrics, Mapping) or not any(
            _finite_number(value) for value in metrics.values()
        ):
            reasons.append("finite_validation_metrics_missing")
        observed = _observed_epochs(output)
        required = (
            1
            if stage == "g6"
            else _positive_int(
                expected_epochs or output.get("target_full_epochs"), 1
            )
        )
        if observed is None:
            reasons.append(
                "g6_epoch_not_completed"
                if stage == "g6"
                else "full_epoch_budget_not_completed"
            )
        elif stage == "full_run" and observed < required:
            # A short full run is complete only when the runner explicitly
            # marked a normal global-best early stop and the configured
            # absolute floor was reached.  Missing markers remain failures.
            if output.get("early_stopped") is not True:
                reasons.append("full_epoch_budget_not_completed")
            else:
                floor = _finite_positive_int(
                    output.get("early_stopping_floor_epochs")
                )
                if floor is None:
                    reasons.append("early_stopping_floor_not_verified")
                elif observed < floor:
                    reasons.append("full_epoch_budget_not_completed")
        elif stage == "g6" and observed < required:
            reasons.append("g6_epoch_not_completed")
        return sorted(set(reasons))

    @staticmethod
    def _paired_result(
        child: Mapping[str, Any],
        output: Mapping[str, Any],
        evaluation: Mapping[str, Any],
    ) -> dict[str, Any]:
        parent = dict(child.get("parent_anchor") or {})
        parent_metrics = _numeric_mapping(parent.get("metrics") or {})
        child_metrics = _numeric_mapping(output.get("metrics") or {})
        deltas = {
            key: round(child_metrics[key] - parent_metrics[key], 10)
            for key in sorted(set(parent_metrics) & set(child_metrics))
        }
        return {
            "schema_version": 1,
            "comparison_role": "task_local_candidate_evidence",
            "authoritative": False,
            "formal_memory_written": False,
            "test_access": "forbidden",
            "shared_parent_id": child.get("shared_parent_id"),
            "child_id": child.get("child_id"),
            "candidate_graph_id": child.get("candidate_graph_id"),
            "parent_graph_hash": child.get("parent_graph_hash"),
            "child_graph_hash": child.get("canonical_graph_hash"),
            "depth": child.get("depth"),
            "action_family": child.get("action_family"),
            "parent_metrics": parent_metrics,
            "child_metrics": child_metrics,
            "metric_deltas_child_minus_parent": deltas,
            "negative_transfer_nse": (
                deltas.get("NSE") < 0.0 if "NSE" in deltas else None
            ),
            "direct_mechanism_endpoints": deepcopy(
                dict(output.get("direct_mechanism_endpoints") or {})
            ),
            "mechanism_participation": deepcopy(
                dict(output.get("mechanism_participation") or {})
            ),
            "evaluator_decision": evaluation.get("effective_decision")
            or evaluation.get("decision"),
            "scientific_boundary": (
                "One validation Parent/Child pair is candidate evidence only; "
                "multi-seed, multi-basin, LOBO and permutation admission remain external."
            ),
        }

    def _child(self, child_id: str) -> dict[str, Any]:
        for child in self.state["children"]:
            if child.get("child_id") == child_id:
                return child
        raise KeyError(f"Unknown controlled research child {child_id!r}")

    def _refresh_status(self, settings: ControlledResearchV1Settings) -> None:
        children = self.state["children"]
        if not settings.enabled:
            status = "disabled"
        elif not children:
            status = "awaiting_eligible_parent"
        elif not settings.execution_allowed:
            status = "ready_but_not_authorized"
        elif any(
            (item.get("gates") or {}).get("g6") == "running"
            or (item.get("gates") or {}).get("full_run") == "running"
            for item in children
        ):
            status = "running"
        elif self.next_route(settings) is not None:
            status = "ready"
        elif all(
            (item.get("gates") or {}).get("full_run") in {"passed", "failed"}
            or (item.get("gates") or {}).get("g6") == "failed"
            for item in children
        ):
            status = "completed"
        else:
            status = "waiting"
        self.state["status"] = status
        self.state["updated_at"] = _utc_now()

    def _load(self) -> dict[str, Any]:
        if self.state_path.is_file():
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            if int(payload.get("schema_version") or 0) != self.SCHEMA_VERSION:
                raise ValueError("unsupported controlled research state schema")
            payload.setdefault("children", [])
            payload.setdefault("schedule_ids", [])
            payload.setdefault("budget", {})
            payload["budget"].setdefault("training_runs_started", 0)
            payload["budget"].setdefault("training_runs_completed", 0)
            payload["budget"].setdefault("training_runs_failed", 0)
            return payload
        now = _utc_now()
        return {
            "schema_version": self.SCHEMA_VERSION,
            "controller": "has_controlled_research_loop_v1",
            "status": "disabled",
            "authoritative": False,
            "formal_memory_written": False,
            "test_access": "forbidden",
            "schedule_ids": [],
            "children": [],
            "active_route": None,
            "budget": {
                "training_runs_started": 0,
                "training_runs_completed": 0,
                "training_runs_failed": 0,
            },
            "created_at": now,
            "updated_at": now,
        }

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.state_path)
        self._write_report()

    def _write_report(self) -> None:
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        budget = self.state.get("budget") or {}
        lines = [
            "# HAS Controlled Research Loop V1",
            "",
            f"- 状态：`{self.state.get('status')}`",
            "- 证据边界：任务内候选证据，不自动写入正式 Memory（经验记忆）。",
            "- 数据边界：仅 validation（验证集），禁止 test（测试集）。",
            "- 训练账本："
            f"started={budget.get('training_runs_started', 0)}, "
            f"completed={budget.get('training_runs_completed', 0)}, "
            f"failed={budget.get('training_runs_failed', 0)}",
            "",
            "## Parent–Child 结果",
            "",
        ]
        if not self.state["children"]:
            lines.append("暂无符合门控条件的 Child（子架构）。")
        for child in self.state["children"]:
            gates = child.get("gates") or {}
            lines.extend(
                [
                    f"### {child.get('child_id')}",
                    "",
                    f"- action_family: `{child.get('action_family')}`",
                    f"- depth: `{child.get('depth')}`",
                    f"- G4/G5: `{gates.get('g4_g5')}`; G6: `{gates.get('g6')}`; full: `{gates.get('full_run')}`",
                ]
            )
            paired = child.get("paired_result") or {}
            if paired:
                lines.append(
                    "- metric deltas (Child-Parent): `"
                    + json.dumps(
                        paired.get("metric_deltas_child_minus_parent") or {},
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "`"
                )
            lines.append("")
        lines.extend(
            [
                "## 科学解释边界",
                "",
                "单个验证集 Parent–Child 配对只能形成候选经验；跨种子、跨流域、LOBO（留一流域验证）和标签置换审计仍需在独立阶段完成。",
                "",
            ]
        )
        self.report_path.write_text("\n".join(lines), encoding="utf-8")


def _target_full_epochs(child: Mapping[str, Any]) -> int:
    parent = dict(child.get("parent_anchor") or {})
    return _positive_int(
        parent.get("target_full_epochs")
        or parent.get("observed_epochs")
        or (parent.get("training_setup") or {}).get("epochs"),
        30,
    )


def _observed_epochs(output: Mapping[str, Any]) -> Optional[int]:
    value = output.get("observed_epochs")
    if value in (None, ""):
        value = (output.get("training_curve_summary") or {}).get("final_epoch")
    if value in (None, ""):
        value = output.get("selected_checkpoint_epoch")
    try:
        return int(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _numeric_mapping(raw: Mapping[str, Any]) -> dict[str, float]:
    return {
        str(key): float(value)
        for key, value in dict(raw or {}).items()
        if _finite_number(value)
    }


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _positive_int(value: Any, default: int) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return int(default)


def _finite_positive_int(value: Any) -> Optional[int]:
    """Return a positive integer, or ``None`` for an absent/invalid value."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _bounded_int(value: Any, *, default: int, low: int, high: int) -> int:
    parsed = _positive_int(value, default)
    if parsed < low or parsed > high:
        raise ValueError(f"controlled research value must be between {low} and {high}")
    return parsed


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
