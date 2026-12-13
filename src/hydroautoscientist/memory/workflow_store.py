"""
Global memory store for iterative workflow optimization.
"""

import json
import re
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.data.basin_files import resolve_task_basin_file
from hydroautoscientist.domain.task import Task
from hydroautoscientist.domain.mechanism_graph import architecture_graph_hash
from hydroautoscientist.experimentation.protocol import (
    experiment_protocol_from_constraints,
)
from hydroautoscientist.memory.file_store import interprocess_file_lock


class GlobalMemoryStore:
    """Append-only JSONL store for workflow quadruplets, grouped by task demand."""

    DEFAULT_PATH_TYPE_CANDIDATES = [
        "pure_data_driven",
        "pure_conceptual",
        "hybrid",
        "physics_guided",
    ]

    DEFAULT_BRANCH_TAG_CANDIDATES = [
        "serial_cascade",
        "residual_correction",
        "parallel_fusion",
        "physics_constraint_loss",
        "differentiable_embedding",
        "constraint",
        "structure",
        "state",
        "prediction",
        "water_balance",
        "pde_residual",
        "conservation",
        "residual",
        "consistency",
    ]

    def __init__(self, memory_root: Path):
        self.memory_root = memory_root
        self.memory_root.mkdir(parents=True, exist_ok=True)

    def load_entries(self, task: Task) -> List[Dict[str, Any]]:
        memory_path = self.get_memory_file_path(task)
        try:
            with interprocess_file_lock(memory_path):
                if not memory_path.exists():
                    return []
                raw_text = memory_path.read_text(encoding="utf-8").strip()
        except (TimeoutError, OSError):
            return []
        return self._scope_entries(task, self._parse_entries(raw_text))

    def _scope_entries(
        self,
        task: Task,
        entries: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Keep shared workflow history out of isolated experiment arms."""

        config = getattr(task, "config", None)
        constraints = getattr(config, "constraints", {}) or {}
        protocol = experiment_protocol_from_constraints(constraints)
        if protocol.enabled:
            shared_history_allowed = (
                protocol.historical_memory_mode != "disabled"
                and protocol.memory_scope == "combined"
            )
        else:
            planner_constraints = (
                constraints.get("planner")
                if isinstance(constraints.get("planner"), dict)
                else {}
            )
            historical_mode = str(
                constraints.get("historical_memory_mode")
                or planner_constraints.get("historical_memory_mode")
                or "advisory"
            ).strip().lower()
            shared_history_allowed = historical_mode != "disabled"
        if shared_history_allowed:
            return entries

        task_id = str(getattr(task, "id", "") or "").strip()
        if not task_id:
            return []
        return [
            entry
            for entry in entries
            if str(entry.get("task_id") or "").strip() == task_id
        ]
    def _load_entries_unlocked(self, memory_path: Path) -> List[Dict[str, Any]]:
        if not memory_path.exists():
            return []
        return self._parse_entries(memory_path.read_text(encoding="utf-8").strip())

    def _parse_entries(self, raw_text: str) -> List[Dict[str, Any]]:
        if not raw_text:
            return []

        entries: List[Dict[str, Any]] = []
        decoder = json.JSONDecoder()
        index = 0
        while index < len(raw_text):
            while index < len(raw_text) and raw_text[index].isspace():
                index += 1
            if index >= len(raw_text):
                break
            try:
                entry, offset = decoder.raw_decode(raw_text, index)
                entries.append(entry)
                index = offset
            except json.JSONDecodeError:
                break
        return entries

    def append_entry(
        self,
        task: Task,
        architecture: Dict[str, Any],
        experiment_settings: Dict[str, Any],
        evaluation: Dict[str, Any],
        tuning_metadata: Optional[Dict[str, Any]] = None,
        path_info: Optional[Dict[str, Any]] = None,
    ) -> Path:
        memory_path = self.get_memory_file_path(task)
        entry = {
            "timestamp": datetime.now().isoformat(),
            "task_name": task.name,
            "task_id": task.id,
            "task_requirements": task.config.model_dump(mode="json"),
            "architecture": architecture,
            "experiment_settings": experiment_settings,
            "evaluation": evaluation,
        }
        if tuning_metadata:
            entry["tuning_metadata"] = tuning_metadata
        if path_info:
            entry["path_info"] = path_info
        entry["task_condition_signature"] = self.build_task_condition_signature(task)
        entry["experiment_signature"] = self.build_experiment_signature(
            architecture=architecture,
            experiment_settings=experiment_settings,
            path_info=path_info,
        )

        with interprocess_file_lock(memory_path):
            with memory_path.open("a", encoding="utf-8") as f:
                if memory_path.stat().st_size > 0:
                    f.write("\n")
                f.write(json.dumps(entry, ensure_ascii=False, indent=2))
                f.write("\n")

        return memory_path

    def finalize_task_selection_status(self, task: Task) -> Optional[Dict[str, Any]]:
        """Mark the best evaluated result for this task condition in the memory file."""
        memory_path = self.get_memory_file_path(task)
        with interprocess_file_lock(memory_path):
            all_entries = self._load_entries_unlocked(memory_path)
            entries = self._scope_entries(task, all_entries)
            if not entries:
                return None

            task_signature = self.build_task_condition_signature(task)
            best_index: Optional[int] = None
            best_key = None

            for index, entry in enumerate(entries):
                path_info = entry.get("path_info") or {}
                evaluation = entry.get("evaluation") or {}
                metrics = evaluation.get("metrics") or {}
                outcome = str(path_info.get("path_outcome") or "").strip().lower()
                if outcome in {"engineering_failed", "aborted", "skipped_duplicate"}:
                    continue
                if not metrics or metrics.get("NSE") is None:
                    continue
                key = self._metric_rank_key(metrics)
                if best_key is None or key > best_key:
                    best_key = key
                    best_index = index

            for index, entry in enumerate(entries):
                path_info = dict(entry.get("path_info") or {})
                outcome = str(path_info.get("path_outcome") or "").strip().lower()
                if outcome == "skipped_duplicate":
                    status = "skipped_duplicate"
                elif outcome in {"engineering_failed", "aborted"}:
                    status = "invalid"
                elif best_index is not None and index == best_index:
                    status = "task_best"
                else:
                    status = "superseded"
                path_info["selection_status"] = status
                entry["path_info"] = path_info
                entry["task_condition_signature"] = entry.get("task_condition_signature") or task_signature

            self._write_entries(memory_path, all_entries)
        if best_index is None:
            return None
        best_entry = entries[best_index]
        return {
            "path_id": (best_entry.get("path_info") or {}).get("path_id"),
            "iteration": (best_entry.get("path_info") or {}).get("iteration"),
            "metrics": (best_entry.get("evaluation") or {}).get("metrics") or {},
            "task_condition_signature": task_signature,
        }

    def build_task_condition_signature(self, task: Task) -> Dict[str, Any]:
        data_config = task.config.data_config
        basin_sig = self._build_basin_identity_hash(task)
        return {
            "task_type": task.config.task_type,
            "dataset_id": str(data_config.dataset or ""),
            "basin_signature": basin_sig,
            "basin_hash_algorithm": "sha256:first12",
            "target_variable": "QObs(mm/d)",
            "temporal_resolution": task.config.time_scale,
            "train_period": f"{data_config.train_start_date or ''}:{data_config.train_end_date or ''}",
            "validation_period": f"{data_config.validation_start_date or ''}:{data_config.validation_end_date or ''}",
            "test_period": f"{data_config.test_start_date or ''}:{data_config.test_end_date or ''}",
            "input_feature_signature": ",".join(self._normalize_list(data_config.dynamic_inputs)),
        }

    def build_experiment_signature(
        self,
        architecture: Optional[Dict[str, Any]],
        experiment_settings: Optional[Dict[str, Any]],
        path_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a stable fingerprint for the actual experiment configuration."""
        settings = experiment_settings or {}
        body = (architecture or {}).get("architecture") if isinstance((architecture or {}).get("architecture"), dict) else (architecture or {})
        coupling = body.get("coupling") or {}
        path_coupling = (path_info or {}).get("coupling_info") or {}

        payload = {
            "model": self._normalize_scalar(settings.get("model") or body.get("model_name")),
            "dataset": self._normalize_scalar(settings.get("dataset")),
            "basin_file": self._normalize_path(settings.get("train_basin_file") or settings.get("basin_file")),
            "validation_basin_file": self._normalize_path(settings.get("validation_basin_file")),
            "test_basin_file": self._normalize_path(settings.get("test_basin_file")),
            "train_start_date": self._normalize_scalar(settings.get("train_start_date")),
            "train_end_date": self._normalize_scalar(settings.get("train_end_date")),
            "validation_start_date": self._normalize_scalar(settings.get("validation_start_date")),
            "validation_end_date": self._normalize_scalar(settings.get("validation_end_date")),
            "test_start_date": self._normalize_scalar(settings.get("test_start_date")),
            "test_end_date": self._normalize_scalar(settings.get("test_end_date")),
            "dynamic_inputs": self._normalize_list(settings.get("dynamic_inputs")),
            "static_attributes": self._normalize_list(settings.get("static_attributes")),
            "target_variables": self._normalize_list(settings.get("target_variables")),
            "seq_length": self._normalize_number(settings.get("seq_length")),
            "predict_last_n": self._normalize_number(settings.get("predict_last_n")),
            "hidden_size": self._normalize_number(settings.get("hidden_size")),
            "batch_size": self._normalize_number(settings.get("batch_size")),
            "epochs": self._normalize_number(settings.get("epochs")),
            "learning_rate": self._normalize_mapping(settings.get("learning_rate")),
            "output_dropout": self._normalize_number(settings.get("output_dropout")),
            "initial_forget_bias": self._normalize_number(settings.get("initial_forget_bias")),
            "optimizer": self._normalize_scalar(settings.get("optimizer")),
            "loss": self._normalize_scalar(settings.get("loss")),
            "regularization": self._normalize_generic(settings.get("regularization")),
            "architecture_type": self._normalize_scalar(
                body.get("architecture_type") or body.get("architecture_family") or body.get("type")
            ),
            "coupling_strategy": self._normalize_scalar(coupling.get("strategy") or path_coupling.get("strategy")),
            "coupling_level": self._normalize_scalar(coupling.get("level") or path_coupling.get("level")),
            "coupling_object": self._normalize_scalar(coupling.get("object") or path_coupling.get("object")),
            "coupling_constraint_type": self._normalize_scalar(
                coupling.get("constraint_type") or path_coupling.get("constraint_type")
            ),
        }
        graph_hash = architecture_graph_hash(architecture or {})
        if graph_hash:
            payload["canonical_graph_hash"] = graph_hash
            # Native proxy runs copy the same basin list into each experiment
            # directory. Those paths must not make identical training look new.
            payload["graph_training_signature_version"] = 3
            payload["seed"] = self._normalize_number(settings.get("seed"))
            payload["training_origin"] = self._normalize_generic(settings.get("_has_training_origin") or {"kind": "fresh"})
            basin_paths = {"basin_file": settings.get("train_basin_file") or settings.get("basin_file"),
                           "validation_basin_file": settings.get("validation_basin_file"),
                           "test_basin_file": settings.get("test_basin_file")}
            for key in ("basin_file", "validation_basin_file", "test_basin_file"):
                # Read the original case-sensitive path, not _normalize_path's
                # legacy lower-case identity (Projects != projects on Linux).
                value = basin_paths[key]
                if value:
                    try:
                        basin_ids = Path(value).read_text(encoding="utf-8-sig").split()
                    except (OSError, UnicodeError):
                        continue  # Keep the explicit path when content is unavailable.
                    if basin_ids:
                        encoded_basins = json.dumps(basin_ids, ensure_ascii=False, separators=(",", ":"))
                        payload[key] = "basin_ids_sha256:" + hashlib.sha256(encoded_basins.encode()).hexdigest()
        payload = {key: value for key, value in payload.items() if value not in (None, "", [], {})}
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return {
            "fingerprint": hashlib.sha1(encoded.encode("utf-8")).hexdigest()[:16],
            "payload": payload,
        }

    def find_duplicate_experiment(
        self,
        task: Task,
        experiment_signature: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Find a previous memory entry with the same canonical experiment fingerprint."""
        target_fingerprint = (experiment_signature or {}).get("fingerprint")
        if not target_fingerprint:
            return None

        for entry in reversed(self.load_entries(task)):
            signature = entry.get("experiment_signature")
            if not signature:
                signature = self.build_experiment_signature(
                    architecture=entry.get("architecture") or {},
                    experiment_settings=entry.get("experiment_settings") or {},
                    path_info=entry.get("path_info") or {},
                )
            if signature.get("fingerprint") == target_fingerprint:
                return entry
        return None

    def get_best_entry(self, task: Task) -> Optional[Dict[str, Any]]:
        entries = self.load_entries(task)
        if not entries:
            return None

        task_signature = self.build_task_condition_signature(task)
        basin_sig = (task_signature.get("basin_signature") or "").strip()
        if basin_sig:
            filtered = [
                entry
                for entry in entries
                if self._entry_matches_basin(entry, basin_sig)
            ]
            if filtered:
                entries = filtered
        return max(entries, key=self._score_entry)

    def _entry_matches_basin(self, entry: Dict[str, Any], basin_sig: str) -> bool:
        entry_sig = entry.get("task_condition_signature") or {}
        entry_basin = (entry_sig.get("basin_signature") or "").strip()
        if not entry_basin:
            return True
        return entry_basin == basin_sig

    def classify_duplicate_experiment(
        self,
        task: Task,
        duplicate_entry: Optional[Dict[str, Any]],
        experiment_signature: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Classify a duplicate so callers can seed from historical best without retraining it."""
        if not duplicate_entry:
            return {
                "duplicate_class": "duplicate_blocked",
                "seeded_from_historical_best": False,
                "source_fingerprint": (experiment_signature or {}).get("fingerprint"),
                "source_path_id": None,
                "source_metrics": {},
            }

        path_info = duplicate_entry.get("path_info") or {}
        evaluation = duplicate_entry.get("evaluation") or {}
        source_signature = duplicate_entry.get("experiment_signature") or {}
        source_fingerprint = source_signature.get("fingerprint") or (experiment_signature or {}).get("fingerprint")
        best_entry = self.get_best_entry(task)
        best_signature = (best_entry or {}).get("experiment_signature") or {}
        best_fingerprint = best_signature.get("fingerprint")
        is_historical_best = (
            path_info.get("selection_status") == "task_best"
            or (source_fingerprint and best_fingerprint and source_fingerprint == best_fingerprint)
        )
        return {
            "duplicate_class": "historical_best_seed" if is_historical_best else "historical_duplicate",
            "seeded_from_historical_best": bool(is_historical_best),
            "source_fingerprint": source_fingerprint,
            "source_path_id": path_info.get("path_id"),
            "source_iteration": path_info.get("iteration"),
            "source_experiment_id": duplicate_entry.get("experiment_id") or duplicate_entry.get("exp_id"),
            "source_metrics": evaluation.get("metrics") or {},
        }

    def summarize_entries(self, task: Task, limit: int = 3) -> str:
        entries = self.load_entries(task)
        if not entries:
            return "No historical memory available for this demand yet."

        ranked = sorted(entries, key=self._score_entry, reverse=True)[:limit]
        lines = []
        for index, entry in enumerate(ranked, start=1):
            evaluation = entry.get("evaluation") or {}
            metrics = evaluation.get("metrics") or {}
            architecture = entry.get("architecture") or {}
            experiment_settings = entry.get("experiment_settings") or {}
            path_info = entry.get("path_info") or {}
            coupling = (architecture.get("coupling") or {}).get("strategy")
            data_driven_model = (architecture.get("data_driven_model") or {}).get("model_type")
            suggestions = evaluation.get("suggestions") or []
            tuning_metadata = entry.get("tuning_metadata") or {}
            tuning_desc = ""
            if tuning_metadata.get("sanitized_parameter_updates"):
                tuning_desc = f", tuned={tuning_metadata['sanitized_parameter_updates']}"
            path_desc = ""
            if path_info:
                tags = ", ".join(path_info.get("branch_tags") or []) or "none"
                coupling_info = path_info.get("coupling_info") or {}
                coupling_desc = " / ".join(
                    [
                        value
                        for value in [
                            coupling_info.get("level"),
                            coupling_info.get("object"),
                            coupling_info.get("constraint_type"),
                        ]
                        if value
                    ]
                )
                path_desc = (
                    f", path={path_info.get('path_id', 'unknown')}"
                    f", path_type={path_info.get('path_type', 'unknown')}"
                    f", tags={tags}"
                )
                if coupling_desc:
                    path_desc += f", coupling={coupling_desc}"
            lines.append(
                f"{index}. decision={evaluation.get('decision', 'unknown')}, "
                f"NSE={metrics.get('NSE', 'N/A')}, KGE={metrics.get('KGE', 'N/A')}, "
                f"architecture={architecture.get('architecture_type', 'unknown')}, "
                f"model={data_driven_model or architecture.get('model_name', 'unknown')}, "
                f"coupling={coupling or 'none'}, "
                f"settings={{hidden_size={experiment_settings.get('hidden_size', 'N/A')}, "
                f"seq_length={experiment_settings.get('seq_length', 'N/A')}}}{path_desc}{tuning_desc}, "
                f"suggestions={'; '.join(suggestions[:2]) or 'None'}"
            )
        return "\n".join(lines)

    def summarize_path_history(self, task: Task, limit: int = 5) -> str:
        """Summarize recent path-level history for Planner/Evaluator prompts."""
        entries = self.load_entries(task)
        if not entries:
            return "No explicit path history available yet."

        recent = entries[-limit:]
        lines = []
        for index, entry in enumerate(recent, start=1):
            path_info = entry.get("path_info") or {}
            if not path_info:
                continue

            evaluation = entry.get("evaluation") or {}
            tags = ", ".join(path_info.get("branch_tags") or []) or "none"
            coupling_info = path_info.get("coupling_info") or {}
            coupling_desc = " / ".join(
                [
                    value
                    for value in [
                        coupling_info.get("level"),
                        coupling_info.get("object"),
                        coupling_info.get("constraint_type"),
                    ]
                    if value
                ]
            ) or "none"
            lines.append(
                f"{index}. "
                f"path_id={path_info.get('path_id', 'unknown')}, "
                f"type={path_info.get('path_type', 'unknown')}, "
                f"decision_type={path_info.get('decision_type', 'unknown')}, "
                f"tags={tags}, "
                f"coupling={coupling_desc}, "
                f"outcome={path_info.get('path_outcome', 'unknown')}, "
                f"selection={path_info.get('selection_status', 'candidate')}, "
                f"failure_category={path_info.get('failure_category', 'none')}, "
                f"failure_reason={path_info.get('failure_reason', 'none')}, "
                f"eval_decision={evaluation.get('decision', 'unknown')}"
            )

        return "\n".join(lines) if lines else "No explicit path history available yet."

    def get_recent_paths(self, task: Task, limit: int = 5) -> List[Dict[str, Any]]:
        """Return recent path records in chronological order."""
        entries = self.load_entries(task)
        records: List[Dict[str, Any]] = []
        for entry in entries:
            path_info = entry.get("path_info") or {}
            if not path_info:
                continue
            records.append(
                {
                    "path_info": path_info,
                    "evaluation": entry.get("evaluation") or {},
                    "architecture": entry.get("architecture") or {},
                }
            )
        return records[-limit:]

    def get_path_landscape(
        self,
        task: Task,
        candidate_path_types: Optional[List[str]] = None,
        candidate_branch_tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Aggregate branch-level signals from explicit path history."""
        records = self.get_recent_paths(task, limit=1000)
        path_type_candidates = candidate_path_types or self.DEFAULT_PATH_TYPE_CANDIDATES
        branch_tag_candidates = candidate_branch_tags or self.DEFAULT_BRANCH_TAG_CANDIDATES

        branch_stats: Dict[str, Dict[str, Any]] = {}
        tried_path_types = set()
        tried_branch_tags = set()

        for record in records:
            path_info = record.get("path_info") or {}
            evaluation = record.get("evaluation") or {}
            metrics = evaluation.get("metrics") or {}

            path_type = str(path_info.get("path_type") or "unknown")
            tags = [
                str(tag).strip().lower()
                for tag in (path_info.get("branch_tags") or [])
                if str(tag).strip()
            ]
            tried_path_types.add(path_type)
            tried_branch_tags.update(tags)

            branch_key = self._build_branch_key(path_type, tags)
            stats = branch_stats.setdefault(
                branch_key,
                {
                    "branch_key": branch_key,
                    "path_type": path_type,
                    "branch_tags": tags,
                    "attempts": 0,
                    "task_best_attempts": 0,
                    "redirected_attempts": 0,
                    "best_nse": None,
                    "avg_nse": 0.0,
                },
            )

            nse = metrics.get("NSE")
            nse_value = float(nse or 0.0)
            stats["attempts"] += 1
            stats["avg_nse"] += nse_value
            if path_info.get("selection_status") == "task_best":
                stats["task_best_attempts"] += 1
            if path_info.get("path_outcome") in {"redirected", "aborted", "engineering_failed"} or path_info.get("was_successful") is False:
                stats["redirected_attempts"] += 1

            if stats["best_nse"] is None or nse_value > stats["best_nse"]:
                stats["best_nse"] = nse_value

        for stats in branch_stats.values():
            attempts = max(1, stats["attempts"])
            stats["avg_nse"] = round(stats["avg_nse"] / attempts, 4)
            stats["best_nse"] = round(float(stats["best_nse"] or 0.0), 4)
            stats["task_best_rate"] = round(stats["task_best_attempts"] / attempts, 4)

        branch_list = list(branch_stats.values())
        high_failure_branches = sorted(
            branch_list,
            key=lambda item: (-item["redirected_attempts"], item["best_nse"], -item["attempts"]),
        )[:3]
        high_success_branches = sorted(
            branch_list,
            key=lambda item: (-item["task_best_rate"], -item["best_nse"], -item["attempts"]),
        )[:3]

        unexplored_path_types = [
            path_type for path_type in path_type_candidates if path_type not in tried_path_types
        ]
        unexplored_branch_tags = [
            tag for tag in branch_tag_candidates if tag not in tried_branch_tags
        ]

        return {
            "tried_path_types": sorted(tried_path_types),
            "tried_branch_tags": sorted(tried_branch_tags),
            "high_failure_branches": high_failure_branches,
            "high_success_branches": high_success_branches,
            "unexplored_path_types": unexplored_path_types,
            "unexplored_branch_tags": unexplored_branch_tags,
        }

    def summarize_path_landscape(
        self,
        task: Task,
        candidate_path_types: Optional[List[str]] = None,
        candidate_branch_tags: Optional[List[str]] = None,
    ) -> str:
        """Summarize branch-level path statistics for prompts."""
        landscape = self.get_path_landscape(
            task,
            candidate_path_types=candidate_path_types,
            candidate_branch_tags=candidate_branch_tags,
        )

        if not landscape["tried_path_types"] and not landscape["tried_branch_tags"]:
            return "No path landscape statistics available yet."

        lines = [
            f"Tried path types: {', '.join(landscape['tried_path_types']) or 'none'}",
            f"Tried branch tags: {', '.join(landscape['tried_branch_tags']) or 'none'}",
        ]

        if landscape["high_failure_branches"]:
            lines.append("Highest-failure branches:")
            for branch in landscape["high_failure_branches"]:
                lines.append(
                    f"- {branch['branch_key']} | redirected={branch['redirected_attempts']} | "
                    f"attempts={branch['attempts']} | best_nse={branch['best_nse']}"
                )

        if landscape["high_success_branches"]:
            lines.append("Highest-success branches:")
            for branch in landscape["high_success_branches"]:
                lines.append(
                    f"- {branch['branch_key']} | task_best_rate={branch['task_best_rate']} | "
                    f"attempts={branch['attempts']} | best_nse={branch['best_nse']}"
                )

        lines.append(
            f"Unexplored path types: {', '.join(landscape['unexplored_path_types']) or 'none'}"
        )
        lines.append(
            f"Unexplored branch tags: {', '.join(landscape['unexplored_branch_tags']) or 'none'}"
        )
        return "\n".join(lines)

    def summarize_tuning_history(self, task: Task, limit: int = 5) -> str:
        """Summarize recent fine-tuning actions and their outcomes."""
        entries = self.load_entries(task)
        tuning_entries = [entry for entry in entries if entry.get("tuning_metadata")]
        if not tuning_entries:
            return "No tuning history available yet."

        recent = tuning_entries[-limit:]
        lines: List[str] = []
        for index, entry in enumerate(recent, start=1):
            tuning = entry.get("tuning_metadata") or {}
            outcome = tuning.get("tuning_outcome") or {}
            updates = tuning.get("sanitized_parameter_updates") or {}
            curve = tuning.get("training_curve_summary") or {}
            lines.append(
                f"{index}. source={tuning.get('source', 'unknown')}, "
                f"primary={outcome.get('primary_parameter', 'unknown')}, "
                f"updates={updates or 'none'}, "
                f"verdict={outcome.get('verdict', 'unknown')}, "
                f"delta_nse={outcome.get('delta_nse', 'N/A')}, "
                f"curve={curve.get('diagnosis', 'unknown')}"
            )
        return "\n".join(lines)

    def get_recent_tuning_outcomes(
        self,
        task: Task,
        limit: int = 5,
        path_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return recent tuning outcomes, optionally filtered by path id."""
        entries = self.load_entries(task)
        outcomes: List[Dict[str, Any]] = []
        for entry in entries:
            tuning = entry.get("tuning_metadata") or {}
            outcome = tuning.get("tuning_outcome") or {}
            if not outcome:
                continue

            entry_path_info = entry.get("path_info") or {}
            entry_path_id = entry_path_info.get("path_id")
            if path_id and entry_path_id != path_id:
                continue

            outcomes.append(
                {
                    "path_id": entry_path_id,
                    "verdict": outcome.get("verdict"),
                    "delta_nse": outcome.get("delta_nse"),
                    "primary_parameter": outcome.get("primary_parameter"),
                    "changed_parameters": list(outcome.get("changed_parameters") or []),
                    "source": tuning.get("source"),
                }
            )

        return outcomes[-limit:]

    def get_memory_file_path(self, task: Task) -> Path:
        protocol = experiment_protocol_from_constraints(task.config.constraints)
        if (
            protocol.enabled
            and (
                protocol.historical_memory_mode == "disabled"
                or protocol.memory_scope in {"task_local", "frozen_vector"}
            )
            and task.workspace_path is not None
        ):
            return Path(task.workspace_path) / "memory" / "workflow_entries.jsonl"
        slug = self._build_demand_slug(task)
        return self.memory_root / f"{slug}.jsonl"

    def _build_demand_slug(self, task: Task) -> str:
        task_type = task.config.task_type or "task"
        research_notes = task.config.research_notes or "auto"
        dataset = task.config.data_config.dataset or "dataset"
        time_scale = task.config.time_scale or "time"
        raw = f"{task_type}_{dataset}_{time_scale}_{research_notes}".lower()
        slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
        return slug[:120] or "memory"

    def _score_entry(self, entry: Dict[str, Any]) -> float:
        metrics = (entry.get("evaluation") or {}).get("metrics", {})
        nse = float(metrics.get("NSE", 0.0) or 0.0)
        kge = float(metrics.get("KGE", 0.0) or 0.0)
        bias = metrics.get("Bias")
        if bias is None:
            bias = metrics.get("Beta-NSE", 0.0)
        bias = abs(float(bias or 0.0))
        return nse * 0.5 + kge * 0.3 + max(0.0, 1.0 - bias) * 0.2

    def _metric_rank_key(self, metrics: Dict[str, Any]) -> tuple[float, float, float]:
        nse = float(metrics.get("NSE", 0.0) or 0.0)
        kge = float(metrics.get("KGE", 0.0) or 0.0)
        bias = metrics.get("Bias")
        if bias is None:
            bias = metrics.get("Beta-NSE", 0.0)
        return (nse, kge, -abs(float(bias or 0.0)))

    def _write_entries(self, memory_path: Path, entries: List[Dict[str, Any]]) -> None:
        memory_path.parent.mkdir(parents=True, exist_ok=True)
        with memory_path.open("w", encoding="utf-8") as f:
            for index, entry in enumerate(entries):
                if index:
                    f.write("\n")
                f.write(json.dumps(entry, ensure_ascii=False, indent=2))
                f.write("\n")

    def _build_branch_key(self, path_type: str, tags: List[str]) -> str:
        if not tags:
            return path_type
        return f"{path_type} | {' + '.join(tags)}"

    def _normalize_scalar(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip().lower()
        return text or None

    def _build_basin_identity_hash(self, task: Task) -> str:
        """Hash the actual basin IDs to produce a compact, stable basin signature."""
        basin_ids = self._read_basin_ids(task)
        if not basin_ids:
            return self._normalize_path(task.config.data_config.basin_file) or "unknown"
        content = ",".join(sorted(basin_ids))
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]

    def _read_basin_ids(self, task: Task) -> List[str]:
        basin_file = task.config.data_config.basin_file
        if basin_file is None:
            return []
        path = resolve_task_basin_file(task, basin_file, settings=get_settings())
        if not path.exists():
            return []
        try:
            ids = [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
        except Exception:
            return []
        return ids

    def _normalize_path(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        return str(value).replace("\\", "/").strip().lower() or None

    def _normalize_number(self, value: Any) -> Any:
        if value is None:
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return self._normalize_scalar(value)
        if numeric.is_integer():
            return int(numeric)
        return round(numeric, 12)

    def _normalize_list(self, value: Any) -> List[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            value = [value]
        return sorted(str(item).strip().lower() for item in value if str(item).strip())

    def _normalize_mapping(self, value: Any) -> Dict[str, Any]:
        if not isinstance(value, dict):
            normalized = self._normalize_number(value)
            return {"0": normalized} if normalized is not None else {}
        return {
            str(key).strip(): self._normalize_number(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if self._normalize_number(item) is not None
        }

    def _normalize_generic(self, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, dict):
            return {
                str(key).strip().lower(): self._normalize_generic(item)
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            }
        if isinstance(value, list):
            return [self._normalize_generic(item) for item in value]
        number = self._normalize_number(value)
        return number if not isinstance(number, str) else number.strip().lower()
