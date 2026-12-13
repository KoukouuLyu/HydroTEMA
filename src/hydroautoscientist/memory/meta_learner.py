"""Structured meta-learner dataset outputs."""

from __future__ import annotations

import json
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from hydroautoscientist.artifacts import ArtifactPaths
from hydroautoscientist.domain.task import Task
from hydroautoscientist.memory.scientific_memory import normalize_architecture_signature
from hydroautoscientist.memory.file_store import locked_append_jsonl, locked_append_jsonl_unique


class MetaLearnerStore:
    """Append compact learning records for future meta-learner training."""

    def __init__(self, workspace_root: Path):
        self.workspace_root = Path(workspace_root)

    def append_iteration_record(
        self,
        *,
        task: Task,
        architecture: Dict[str, Any],
        evidence: Dict[str, Any],
        value_output: Dict[str, Any],
        eval_result: Dict[str, Any],
        action: Dict[str, Any],
        experiment_fingerprint: Optional[str],
    ) -> Dict[str, Any]:
        paths = ArtifactPaths.for_task(task.workspace_path, workspace_root=self.workspace_root)
        record = self.build_iteration_record(
            task=task,
            architecture=architecture,
            evidence=evidence,
            value_output=value_output,
            eval_result=eval_result,
            action=action,
            experiment_fingerprint=experiment_fingerprint,
        )
        self._append_jsonl_unique(paths.meta_learner_records_path(), record)
        self._append_jsonl_unique(paths.global_meta_learner_records_path(), record)
        return record

    def build_iteration_record(
        self,
        *,
        task: Task,
        architecture: Dict[str, Any],
        evidence: Dict[str, Any],
        value_output: Dict[str, Any],
        eval_result: Dict[str, Any],
        action: Dict[str, Any],
        experiment_fingerprint: Optional[str],
    ) -> Dict[str, Any]:
        data_config = task.config.data_config
        basin_regime_profile = _record_basin_regime_profile(task, evidence)
        failure_attribution = (
            evidence.get("failure_attribution")
            if isinstance(evidence.get("failure_attribution"), dict) and evidence.get("failure_attribution")
            else eval_result.get("failure_attribution") if isinstance(eval_result.get("failure_attribution"), dict) else {}
        )
        run_dir = evidence.get("run_dir") or (evidence.get("artifacts") or {}).get("run_dir")
        execution_mode = str(evidence.get("execution_mode") or "unknown")
        independent_sample = bool(
            evidence.get("independent_sample")
            if "independent_sample" in evidence
            else execution_mode not in {"reused_evidence", "historical_duplicate"} and bool(run_dir)
        )
        evidence_id = str(evidence.get("evidence_id") or self._derive_evidence_id(
            run_dir=run_dir,
            effective_config_hash=evidence.get("effective_config_hash"),
            budget_stage=evidence.get("budget_stage"),
            metrics=evidence.get("metric_snapshot") or eval_result.get("metrics") or {},
        ))
        quality_flags = list(evidence.get("quality_flags") or [])
        if not run_dir:
            quality_flags.append("missing_run_provenance")
        if not independent_sample:
            quality_flags.append("non_independent_evidence")
        return {
            "schema_version": 2,
            "evidence_id": evidence_id,
            "source_evidence_id": evidence.get("source_evidence_id"),
            "parent_evidence_id": evidence.get("parent_evidence_id"),
            "recommended_action": evidence.get("recommended_action"),
            "executed_action": evidence.get("executed_action"),
            "intervention_executed": bool(evidence.get("intervention_executed", False)),
            "execution_mode": execution_mode,
            "independent_sample": independent_sample,
            "effective_config_hash": evidence.get("effective_config_hash"),
            "quality_flags": list(dict.fromkeys(quality_flags)),
            "created_at": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
            "task": {
                "task_id": task.id,
                "task_name": task.name,
                "task_type": task.config.task_type,
                "dataset": data_config.dataset,
                "time_scale": task.config.time_scale,
                "basin_file": str(data_config.basin_file) if data_config.basin_file else None,
                "dynamic_inputs": list(data_config.dynamic_inputs or []),
                "static_attributes": list(data_config.static_attributes or []),
                "periods": {
                    "train": {"start": data_config.train_start_date, "end": data_config.train_end_date},
                    "validation": {
                        "start": data_config.validation_start_date,
                        "end": data_config.validation_end_date,
                    },
                    "test": {"start": data_config.test_start_date, "end": data_config.test_end_date},
                },
            },
            "basin_regime_profile": basin_regime_profile,
            "architecture": _compact_architecture_signature(architecture),
            "action": dict(action or {}),
            "evidence": {
                "run_level": evidence.get("run_level"),
                "budget_stage": evidence.get("budget_stage"),
                "path_id": evidence.get("path_id"),
                "metric_snapshot": evidence.get("metric_snapshot") or {},
                "curve_series": evidence.get("curve_series") or {},
                "curve_features": evidence.get("curve_features") or {},
                "physics_diagnostics": evidence.get("physics_diagnostics") or {},
                "failure_observations": evidence.get("failure_observations") or {},
                "failure_attribution": failure_attribution,
                "failure_intervention_targets": list((failure_attribution or {}).get("intervention_targets") or []),
                "future_performance": evidence.get("future_performance") or {},
                "promotion": evidence.get("promotion") or {},
                "failure": evidence.get("failure") or {},
            },
            "outcome": {
                "metrics": eval_result.get("metrics") or {},
                "decision": eval_result.get("decision"),
                "effective_decision": eval_result.get("effective_decision"),
            },
            "value": {
                "path_value": value_output.get("path_value"),
                "value_confidence": value_output.get("value_confidence"),
                "decision": value_output.get("decision"),
                "main_reason": value_output.get("main_reason"),
            },
            "experiment_fingerprint": experiment_fingerprint,
            "source_refs": {
                "run_dir": run_dir,
                "config_path": (evidence.get("artifacts") or {}).get("config_path"),
            },
        }

    @staticmethod
    def _derive_evidence_id(
        *,
        run_dir: Any,
        effective_config_hash: Any,
        budget_stage: Any,
        metrics: Dict[str, Any],
    ) -> str:
        payload = {
            "run_dir": str(run_dir or ""),
            "effective_config_hash": str(effective_config_hash or ""),
            "budget_stage": str(budget_stage or ""),
            "metrics": metrics or {},
        }
        encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)
        return "evidence_" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]

    def _append_jsonl_unique(self, path: Path, payload: Dict[str, Any]) -> None:
        if not payload.get("evidence_id"):
            locked_append_jsonl(path, payload)
            return
        locked_append_jsonl_unique(path, payload, unique_fields=("evidence_id",))


def _compact_architecture_signature(architecture: Dict[str, Any]) -> Dict[str, Any]:
    body = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
    normalized = normalize_architecture_signature(body)
    return {
        "architecture_type": normalized["architecture_family"],
        "model_name": body.get("model_name") or architecture.get("model_name"),
        "data_driven_backbone": normalized["data_driven_backbone"],
        "conceptual_module": normalized["conceptual_module"],
        "physics_module": normalized["physics_module_type"],
        "coupling_strategy": normalized["coupling_strategy"],
        "generation_mode": body.get("generation_mode") or ((body.get("module_plan") or {}).get("generation_mode") if isinstance(body.get("module_plan"), dict) else None),
    }


def _record_basin_regime_profile(task: Task, evidence: Dict[str, Any]) -> Dict[str, Any]:
    profile = evidence.get("basin_regime_profile")
    if isinstance(profile, dict) and profile:
        return dict(profile)
    constraints = task.config.constraints if task and task.config else {}
    if isinstance(constraints, dict):
        packet = constraints.get("memory_evidence_packet")
        if isinstance(packet, dict):
            profile = packet.get("basin_regime_profile")
            if isinstance(profile, dict) and profile:
                return dict(profile)
        profile = constraints.get("basin_regime_profile")
        if isinstance(profile, dict) and profile:
            return dict(profile)
    return {}
