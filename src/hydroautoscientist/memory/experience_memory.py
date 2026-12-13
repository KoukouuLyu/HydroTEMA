"""JSONL-backed experience replay memory."""

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from hydroautoscientist.memory.similarity import compute_experience_similarity
from hydroautoscientist.memory.file_store import (
    locked_append_jsonl,
    locked_append_jsonl_unique,
)


POSITIVE_FULL_NSE_FLOOR = 0.1
SUCCESS_LABELS = {
    "successful_continuation",
    "successful_redesign",
    "task_best",
    "validated_full_positive",
}
CALIBRATION_SCOPE_KEYS = ("dataset_profile", "basin_signature", "basin_hash_algorithm")
CALIBRATION_SCOPE_KEYS = ("dataset_profile", "basin_signature", "basin_hash_algorithm")

# Physical consistency metrics tracked by the mechanism evidence ledger.
# Values are signed; the ledger compares absolute deviations, so smaller is
# better for every tracked metric.
PHYSICS_METRIC_KEYS = (
    "low_flow_bias",
    "peak_flow_bias",
    "water_balance_error",
    "seasonal_bias",
)

# Evaluator deficit signatures (failure_attribution.primary_cause) mapped to the
# mechanism ledger metric dimension. Only same-type (对症) evidence participates
# in the deficit-driven mechanism memory recommendation.
DEFICIT_TO_METRIC = {
    "weak_low_flow_response": "abs_low_flow_bias",
    "weak_peak_flow_response": "abs_peak_flow_bias",
    "water_balance_violation": "abs_water_balance_error",
    "peak_timing_mismatch": "abs_peak_timing_bias",
    "seasonal_bias_deficit": "abs_seasonal_bias",
    "physical_constraint_insufficient": None,  # any constraint metric; handled by caller
}

# Deterministic physics-diagnostic observation tags -> deficit signatures.
# ``failure_attribution.supporting_observations`` carries these tags even when
# the primary cause is coarse (e.g. ``missing_process_representation``), so the
# deficit-driven recommendation derives the specific process deficit from the
# observed physics signal rather than the LLM's coarse cause label.
OBSERVATION_TAG_TO_DEFICIT = {
    "peak_flow_bias": "weak_peak_flow_response",
    "peak_timing_bias": "peak_timing_mismatch",
    "low_flow_bias": "weak_low_flow_response",
    "zero_flow_frequency_mismatch": "weak_low_flow_response",
    "water_balance_error": "water_balance_violation",
    "seasonal_bias": "seasonal_bias_deficit",
}

# Deficit signatures that do not map to a specific ledger metric are still
# recognized as "process deficits" for structural-expansion decisions, but they
# cannot drive mechanism recommendation.
STRUCTURAL_DEFICIT_SIGNATURES = {
    "missing_process_representation",
    "physical_constraint_insufficient",
}

# Mechanism arm canonicalization. gr4j and differentiable_gr4j share the same
# implementation (asset code is identical), so they collapse to one arm.
# hbv/xaj reference and differentiable versions are structurally different
# models and stay distinct.
MECHANISM_ARM_ALIASES = {
    "gr4j": "gr4j",
    "differentiable_gr4j": "gr4j",
    "gr4j_differentiable": "gr4j",
    "dgr4j": "gr4j",
    "diffgr4j": "gr4j",
    "muskingum": "differentiable_muskingum",
    "muskingum_cunge": "differentiable_muskingum",
    "snow_melt": "snow_process",
    "snow17": "snow_process",
    "temperature_index_snow": "snow_process",
}
CONCEPTUAL_ARM_TOKENS = {
    "gr4j",
    "hbv",
    "differentiable_hbv",
    "muskingum",
    "differentiable_muskingum",
    "snow_process",
    "snow_melt",
    "snow17",
    "temperature_index_snow",
    "xaj",
    "differentiable_xaj",
    "dryland_bucket",
    "shm",
}
CONCEPTUAL_COUPLING_ARM_SUFFIXES = {
    "differentiable_embedding": "embedding",
    "serial_cascade": "serial_cascade",
    "residual_correction": "residual_correction",
    "parallel_fusion": "parallel_fusion",
    "dynamic_parameterization": "dynamic_parameterization",
}
PHYSICS_ARM_TOKENS = {
    "baseflow_separation": "baseflow",
    "water_balance": "water_balance",
    "water_balance_residual": "water_balance",
    "water_balance_pde_residual": "water_balance",
    "momentum_conservation": "momentum",
    "peak_flow_weighted": "peak_flow",
    "storage_conservation_residual": "storage_conservation",
}
PHYSICS_CONSTRAINT_COUPLINGS = {
    "physics_constraint_loss",
    "physics_constraint_baseflow_separation",
    "physics_constraint_momentum_conservation",
    "physics_constraint_pde_residual",
}

# Default verification thresholds for the mechanism evidence ledger. These are
# written into each evidence row so aggregation stays auditable per cohort.
DEFAULT_MECHANISM_LABEL_RULE = {
    "min_seeds": 3,
    "min_improved_ratio": 2.0 / 3.0,
    "max_improved_ratio": 1.0 / 3.0,
    "group_min_basins": 3,
    "group_min_improved_ratio": 2.0 / 3.0,
    "group_max_improved_ratio": 1.0 / 3.0,
    "group_consensus_threshold": 0.6,
}


def derive_mechanism_arm(architecture: Dict[str, Any]) -> str:
    """Return a canonical mechanism-arm token, or ``""`` when the architecture
    carries no identifiable mechanism intervention.

    Conceptual arms are ``{module}_{coupling}`` (e.g. ``gr4j_embedding``,
    ``differentiable_hbv_serial_cascade``); physics-constraint arms are
    ``{physics}_constraint`` (e.g. ``baseflow_constraint``).
    """
    source = (
        architecture.get("architecture")
        if isinstance(architecture, dict) and isinstance(architecture.get("architecture"), dict)
        else architecture
    )
    source = source if isinstance(source, dict) else {}
    conceptual_value = (
        source.get("conceptual_module") or source.get("conceptual_model_type")
    )
    conceptual_obj = source.get("conceptual_model")
    if not conceptual_value and isinstance(conceptual_obj, dict):
        conceptual_value = conceptual_obj.get("model_type")
    conceptual = str(conceptual_value or "").strip().lower()
    physics = str(
        source.get("physics_module")
        or source.get("physics_module_type")
        or ""
    ).strip().lower()
    coupling = str(
        source.get("coupling_strategy")
        or ""
    ).strip().lower()
    coupling_obj = source.get("coupling")
    if not coupling and isinstance(coupling_obj, dict):
        coupling = str(coupling_obj.get("strategy") or "").strip().lower()
    if isinstance(source.get("physics_module"), dict):
        physics_source = source.get("physics_module") or {}
        physics = str(
            physics_source.get("module_type")
            or physics_source.get("model_type")
            or physics
        ).strip().lower()

    conceptual = MECHANISM_ARM_ALIASES.get(conceptual, conceptual)
    if conceptual in CONCEPTUAL_ARM_TOKENS:
        suffix = CONCEPTUAL_COUPLING_ARM_SUFFIXES.get(coupling, "")
        return f"{conceptual}_{suffix}" if suffix else conceptual
    physics = PHYSICS_ARM_TOKENS.get(physics, physics)
    if physics and coupling in PHYSICS_CONSTRAINT_COUPLINGS:
        return f"{physics}_constraint"
    return ""


def _finite_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed != parsed or parsed in {float("inf"), float("-inf")}:
        return None
    return parsed


def _mechanism_label_rule(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    for row in rows:
        rule = row.get("label_rule")
        if isinstance(rule, dict) and rule:
            return {
                **DEFAULT_MECHANISM_LABEL_RULE,
                **{str(key): value for key, value in rule.items()},
            }
    return dict(DEFAULT_MECHANISM_LABEL_RULE)


def _three_way_label(
    seeds: int,
    improved: int,
    min_seeds: int,
    min_ratio: float,
    max_ratio: float,
) -> str:
    ratio = improved / seeds if seeds else 0.0
    if seeds >= min_seeds and ratio >= min_ratio:
        return "verified"
    if seeds >= min_seeds and ratio <= max_ratio:
        return "excluded"
    return "candidate"


def _mapping_rank(value: Any) -> int:
    return {"verified": 2, "excluded": 1, "candidate": 0}.get(
        str(value or "").strip().lower(), 0
    )



def outcome_label_is_success(value: Any) -> bool:
    """Return whether an outcome label denotes independently positive evidence."""
    return str(value or "").strip().lower() in SUCCESS_LABELS


class ExperienceMemory:
    """Task-level or global experience replay store."""

    def __init__(self, experience_path: Path, fingerprint_path: Optional[Path] = None):
        self.experience_path = Path(experience_path)
        self.legacy_experience_path = self._legacy_sibling(self.experience_path)
        self.mechanism_evidence_path = self.experience_path.with_name(
            "mechanism_evidence.jsonl"
        )
        self.mechanism_status_path = self.experience_path.with_name(
            "mechanism_mapping_status.json"
        )
        self.fingerprint_path = Path(fingerprint_path) if fingerprint_path else self.experience_path.with_name(
            "experiment_fingerprints.jsonl"
        )
        self.legacy_fingerprint_path = self._legacy_sibling(self.fingerprint_path)
        index_dir = self.experience_path.parent / "indexes" if self.experience_path.parent.name == "memory" else self.experience_path.parent
        self.path_statistics_path = index_dir / "path_statistics.json"
        self.retrieval_index_path = index_dir / "retrieval_index.json"
        self.proxy_full_pairs_path = self.experience_path.with_name("proxy_full_pairs.jsonl")
        self.legacy_proxy_full_pairs_path = self._legacy_sibling(self.proxy_full_pairs_path)

    def add_experience(self, experience: Dict[str, Any]) -> str:
        """Append one experience to JSONL and return its id."""
        entry = dict(experience or {})
        content_hash = canonical_experience_hash(entry)
        experience_id = entry.get("experience_id") or f"exp_{content_hash[:24]}"
        entry["experience_id"] = experience_id
        entry["canonical_experience_hash"] = content_hash
        entry.setdefault("created_at", datetime.utcnow().replace(microsecond=0).isoformat() + "Z")
        appended = locked_append_jsonl_unique(
            self.experience_path,
            entry,
            key_builder=experience_identity_key,
        )
        if not appended:
            for existing in self.load_experiences():
                if experience_identity_key(existing) == content_hash:
                    return str(existing.get("experience_id") or experience_id)
        if appended or not self.retrieval_index_path.exists():
            self.rebuild_indexes()
        return str(experience_id)

    def record_mechanism_evidence(self, evidence: Dict[str, Any]) -> None:
        """Append one mechanism-metric evidence row and rebuild labels."""
        row = dict(evidence or {})
        required = ("basin_id", "arm", "metric", "seed")
        missing = [key for key in required if not row.get(key)]
        if missing:
            raise ValueError(
                f"Mechanism evidence requires {missing}: {sorted(row)}"
            )
        row.setdefault("stage", "full_run")
        row.setdefault(
            "created_at",
            datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        )
        locked_append_jsonl_unique(
            self.mechanism_evidence_path,
            row,
            key_builder=lambda payload: (
                payload.get("basin_id"),
                payload.get("arm"),
                payload.get("metric"),
                payload.get("seed"),
                str(payload.get("stage") or "full_run"),
                str(payload.get("config_family_hash") or ""),
            ),
        )
        self._rebuild_mechanism_mapping_status()

    def record_mechanism_evidence_batch(self, rows: Iterable[Dict[str, Any]]) -> int:
        """Append many mechanism evidence rows and rebuild labels once.

        Calling :meth:`record_mechanism_evidence` per row rebuilds the status
        table O(rows) times; bulk historical backfill needs a single rebuild.
        """
        appended = 0
        for evidence in rows:
            row = dict(evidence or {})
            required = ("basin_id", "arm", "metric", "seed")
            missing = [key for key in required if not row.get(key)]
            if missing:
                raise ValueError(
                    f"Mechanism evidence requires {missing}: {sorted(row)}"
                )
            row.setdefault("stage", "full_run")
            row.setdefault(
                "created_at",
                datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
            )
            written = locked_append_jsonl_unique(
                self.mechanism_evidence_path,
                row,
                key_builder=lambda payload: (
                    payload.get("basin_id"),
                    payload.get("arm"),
                    payload.get("metric"),
                    payload.get("seed"),
                    str(payload.get("stage") or "full_run"),
                    str(payload.get("config_family_hash") or ""),
                ),
            )
            appended += int(bool(written))
        self._rebuild_mechanism_mapping_status()
        return appended

    def _rebuild_mechanism_mapping_status(self) -> Dict[str, Any]:
        """Aggregate evidence rows into same-basin and response-cluster labels.

        - ``pairings``: same-basin cells keyed by ``basin|arm|metric``. Seeds
          are counted within each configuration family (``config_family_hash``)
          so different protocols are never pooled as repeated seeds.
        - ``group_pairings``: response-cluster cells keyed by
          ``arm|metric|response_cluster``. Each basin casts one vote (majority
          of its seeds); basins with cluster consensus below the threshold are
          excluded from group aggregation.
        """
        from collections import defaultdict

        rows = self._load_jsonl(self.mechanism_evidence_path)
        full_rows = [
            row
            for row in rows
            if str(row.get("stage") or "full_run").strip().lower() == "full_run"
        ]
        rule = _mechanism_label_rule(full_rows)
        min_seeds = int(rule.get("min_seeds", 3))
        min_ratio = float(rule.get("min_improved_ratio", 2.0 / 3.0))
        max_ratio = float(rule.get("max_improved_ratio", 1.0 / 3.0))
        group_min_basins = int(rule.get("group_min_basins", 3))
        group_min_ratio = float(rule.get("group_min_improved_ratio", 2.0 / 3.0))
        group_max_ratio = float(rule.get("group_max_improved_ratio", 1.0 / 3.0))
        consensus_threshold = float(rule.get("group_consensus_threshold", 0.6))

        # ---- same-basin cells: (basin, arm, metric, config_family) ----
        family_cells: Dict[tuple, Dict[str, Any]] = defaultdict(
            lambda: {"seeds": set(), "improved": 0}
        )
        for row in full_rows:
            family = str(row.get("config_family_hash") or "unknown_family")
            key = (
                str(row.get("basin_id")),
                str(row.get("arm")),
                str(row.get("metric")),
                family,
            )
            seed = str(row.get("seed"))
            improved = bool(row.get("improved", False))
            cell = family_cells[key]
            if seed not in cell["seeds"]:
                cell["seeds"].add(seed)
                if improved:
                    cell["improved"] += 1

        pairings: Dict[str, Any] = {}
        family_index: Dict[tuple, Dict[str, Any]] = {}
        for (basin, arm, metric, family), cell in sorted(family_cells.items()):
            seeds = len(cell["seeds"])
            improved = cell["improved"]
            label = _three_way_label(seeds, improved, min_seeds, min_ratio, max_ratio)
            family_index[(basin, arm, metric, family)] = {
                "config_family_hash": family,
                "seeds": seeds,
                "improved_seeds": improved,
                "improved_ratio": round(improved / seeds, 4) if seeds else 0.0,
                "mapping_status": label,
            }
            key = f"{basin}|{arm}|{metric}"
            current = pairings.get(key)
            if current is None or _mapping_rank(label) > _mapping_rank(
                current.get("mapping_status")
            ):
                pairings[key] = {
                    "basin_id": basin,
                    "arm": arm,
                    "metric": metric,
                    "seeds": seeds,
                    "improved_seeds": improved,
                    "improved_ratio": round(improved / seeds, 4) if seeds else 0.0,
                    "mapping_status": label,
                    "config_family": family,
                }
        for key, entry in pairings.items():
            entry["families"] = {
                family: dict(family_index[(entry["basin_id"], entry["arm"], entry["metric"], family)])
                for family in sorted(
                    k[3]
                    for k in family_index
                    if f"{k[0]}|{k[1]}|{k[2]}" == key
                )
            }

        # ---- group cells: (arm, metric, response_cluster) ----
        group_cells: Dict[tuple, Dict[str, Dict[str, Any]]] = defaultdict(
            lambda: defaultdict(lambda: {"seeds": set(), "improved": 0})
        )
        basin_response_cluster: Dict[str, str] = {}
        for row in full_rows:
            cluster = str(row.get("response_cluster") or "").strip()
            if not cluster:
                continue
            consensus = _finite_float(row.get("cluster_consensus"))
            if consensus is None or consensus < consensus_threshold:
                continue
            key = (str(row.get("arm")), str(row.get("metric")), cluster)
            seed = str(row.get("seed"))
            improved = bool(row.get("improved", False))
            basin = str(row.get("basin_id"))
            cell = group_cells[key][basin]
            if seed not in cell["seeds"]:
                cell["seeds"].add(seed)
                if improved:
                    cell["improved"] += 1
            basin_response_cluster[basin] = cluster

        group_pairings: Dict[str, Any] = {}
        for (arm, metric, cluster), basins in sorted(group_cells.items()):
            votes: Dict[str, Dict[str, Any]] = {}
            for basin, cell in basins.items():
                seeds = len(cell["seeds"])
                improved = cell["improved"]
                votes[basin] = {
                    "seeds": seeds,
                    "improved_seeds": improved,
                    "vote": bool(seeds and improved / seeds > 0.5),
                }
            improved_basins = sum(1 for item in votes.values() if item["vote"])
            basin_count = len(votes)
            ratio = improved_basins / basin_count if basin_count else 0.0
            if basin_count >= group_min_basins and ratio >= group_min_ratio:
                label = "verified"
            elif basin_count >= group_min_basins and ratio <= group_max_ratio:
                label = "excluded"
            else:
                label = "candidate"
            group_pairings[f"{arm}|{metric}|{cluster}"] = {
                "arm": arm,
                "metric": metric,
                "response_cluster": cluster,
                "basin_count": basin_count,
                "improved_basins": improved_basins,
                "improved_ratio": round(ratio, 4),
                "mapping_status": label,
                "basin_votes": {
                    basin: dict(item) for basin, item in sorted(votes.items())
                },
            }

        payload = {
            "schema_version": 2,
            "min_seeds": min_seeds,
            "min_improved_ratio": min_ratio,
            "max_improved_ratio": max_ratio,
            "group_min_basins": group_min_basins,
            "group_min_improved_ratio": group_min_ratio,
            "group_max_improved_ratio": group_max_ratio,
            "group_consensus_threshold": consensus_threshold,
            "pairings": pairings,
            "group_pairings": group_pairings,
            "basin_response_cluster": dict(sorted(basin_response_cluster.items())),
            "updated_at": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        }
        self.mechanism_status_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return payload

    def mechanism_mapping_status(self) -> Dict[str, Any]:
        """Return the rebuilt mechanism mapping status table."""
        if not self.mechanism_status_path.exists():
            return self._rebuild_mechanism_mapping_status()
        try:
            loaded = json.loads(self.mechanism_status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return self._rebuild_mechanism_mapping_status()
        return loaded if isinstance(loaded, dict) else {}

    def pairing_mapping_status(
        self,
        basin_id: str,
        arm: str,
        metric: Optional[str] = None,
    ) -> str:
        """Return the aggregated status for one basin-arm pairing.

        Same-basin verification wins over response-cluster group verification;
        a ``candidate`` same-basin result is overridden by a stronger group
        result when the basin belongs to a verified/excluded cluster.
        """
        status = self.mechanism_mapping_status()
        pairings = status.get("pairings") if isinstance(status.get("pairings"), dict) else {}
        candidates = [
            value
            for key, value in pairings.items()
            if (
                str(value.get("basin_id")) == str(basin_id)
                and str(value.get("arm")) == str(arm)
                and (metric is None or str(value.get("metric")) == str(metric))
            )
        ]
        best = max(
            candidates,
            key=lambda value: _mapping_rank(value.get("mapping_status")),
            default=None,
        )
        if best is not None and _mapping_rank(best.get("mapping_status")) >= 1:
            return str(best.get("mapping_status") or "candidate")
        basin_cluster = status.get("basin_response_cluster") or {}
        cluster = str(basin_cluster.get(str(basin_id)) or "").strip()
        if cluster:
            groups = [
                value
                for value in (status.get("group_pairings") or {}).values()
                if (
                    str(value.get("arm")) == str(arm)
                    and str(value.get("response_cluster")) == cluster
                    and (metric is None or str(value.get("metric")) == str(metric))
                )
            ]
            best_group = max(
                groups,
                key=lambda value: _mapping_rank(value.get("mapping_status")),
                default=None,
            )
            if best_group is not None and _mapping_rank(best_group.get("mapping_status")) >= 1:
                return str(best_group.get("mapping_status") or "candidate")
        return str(best.get("mapping_status") or "candidate") if best is not None else "candidate"

    def _entry_mapping_status(self, entry: Dict[str, Any]) -> str:
        """Resolve the mapping status for an experience entry.

        The entry may carry an explicit ``mapping_status``; otherwise it is
        derived from the mechanism evidence ledger via basin/arm fields
        when available. Unknown pairings default to ``candidate``.
        """
        explicit = str(entry.get("mapping_status") or "").strip().lower()
        if explicit in {"verified", "excluded", "candidate"}:
            return explicit
        basin_id = str(entry.get("basin_id") or "").strip()
        arm = str(entry.get("arm") or "").strip()
        if not basin_id or not arm:
            return "candidate"
        return self.pairing_mapping_status(basin_id, arm)


    def find_similar_experiences(
        self,
        task_profile: Dict[str, Any],
        architecture: Dict[str, Any],
        curve_features: Optional[Dict[str, Any]] = None,
        top_k: int = 5,
        mapping_status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve similar historical experiences by rule similarity."""
        query = {
            "task_profile": task_profile or {},
            "architecture": architecture or {},
            "curve_features": curve_features or {},
        }
        scored = []
        for entry in self.load_experiences():
            if mapping_status:
                entry_status = self._entry_mapping_status(entry)
                if entry_status != str(mapping_status).strip().lower():
                    continue
            score = compute_experience_similarity(query, entry)
            scored.append((score, entry))
        return [
            {**entry, "similarity": score}
            for score, entry in sorted(scored, key=lambda pair: pair[0], reverse=True)[: max(0, top_k)]
        ]

    def find_similar_by_vector(
        self,
        query: Dict[str, Any],
        top_k: int = 5,
        mapping_status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve similar experiences using deterministic token-vector cosine similarity."""
        query_tokens = _tokens_from_payload(query or {})
        query_vector = _token_vector(query_tokens)
        index = self._load_retrieval_index()
        scored = []
        experiences_by_id = {entry.get("experience_id"): entry for entry in self.load_experiences()}
        for item in index.get("items") or []:
            if mapping_status:
                experience = experiences_by_id.get(item.get("experience_id"), {})
                entry_status = self._entry_mapping_status(experience)
                if entry_status != str(mapping_status).strip().lower():
                    continue
            item_vector = item.get("vector") or []
            score = _cosine_similarity(query_vector, item_vector)
            experience = experiences_by_id.get(item.get("experience_id"), {})
            scored.append((score, {**experience, **item, "vector_similarity": round(score, 6)}))
        return [
            item for _, item in sorted(scored, key=lambda pair: pair[0], reverse=True)[: max(0, top_k)]
        ]

    def get_action_success_rate(
        self,
        action_type: str,
        task_profile: Optional[Dict[str, Any]] = None,
        architecture_family: Optional[str] = None,
        mapping_status: Optional[str] = None,
    ) -> float:
        """Estimate historical success rate for an action."""
        action = str(action_type or "").strip().lower()
        matches = []
        for entry in self.load_experiences():
            if mapping_status:
                entry_status = self._entry_mapping_status(entry)
                if entry_status != str(mapping_status).strip().lower():
                    continue
            entry_action = (entry.get("action") or {}).get("action_type")
            if str(entry_action or "").strip().lower() != action:
                continue
            if architecture_family:
                family = (entry.get("architecture") or {}).get("architecture_family")
                if str(family or "").strip().lower() != str(architecture_family).strip().lower():
                    continue
            if task_profile:
                entry_profile = entry.get("task_profile") or {}
                if any(str(entry_profile.get(key)) != str(value) for key, value in task_profile.items()):
                    continue
            matches.append(entry)
        if not matches:
            return 0.5
        successes = sum(
            1 for entry in matches
            if outcome_label_is_success(entry.get("outcome_label"))
        )
        return round(successes / len(matches), 4)

    def is_duplicate_experiment(self, experiment_fingerprint: str) -> bool:
        """Return whether the experiment fingerprint has already been registered."""
        fingerprint = str(experiment_fingerprint or "").strip()
        if not fingerprint:
            return False
        return any(entry.get("fingerprint") == fingerprint for entry in self._load_jsonl_all(self.fingerprint_path, self.legacy_fingerprint_path))

    def find_fingerprint(
        self,
        experiment_fingerprint: str,
        *,
        fingerprint_kind: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return the newest task-local fingerprint entry matching the query."""
        fingerprint = str(experiment_fingerprint or "").strip()
        expected_kind = str(fingerprint_kind or "").strip()
        if not fingerprint:
            return None
        entries = self._load_jsonl_all(self.fingerprint_path, self.legacy_fingerprint_path)
        for entry in reversed(entries):
            if str(entry.get("fingerprint") or "").strip() != fingerprint:
                continue
            metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
            if expected_kind and str(metadata.get("fingerprint_kind") or "").strip() != expected_kind:
                continue
            return entry
        return None

    def add_fingerprint(self, fingerprint: str, metadata: Dict[str, Any]) -> None:
        """Register an experiment fingerprint."""
        if not fingerprint:
            return
        locked_append_jsonl_unique(
            self.fingerprint_path,
            {
                "fingerprint": fingerprint,
                "metadata": metadata or {},
                "created_at": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
            },
            unique_fields=("fingerprint",),
        )

    def load_experiences(self) -> List[Dict[str, Any]]:
        """Load all experiences from disk."""
        return dedupe_experiences(
            self._load_jsonl_all(self.experience_path, self.legacy_experience_path)
        )

    def add_proxy_full_pair(self, pair: Dict[str, Any]) -> None:
        """Persist one proxy/full calibration pair unless it already exists."""
        entry = dict(pair or {})
        locked_append_jsonl_unique(
            self.proxy_full_pairs_path, entry, key_builder=proxy_full_pair_key,
        )

    def load_proxy_full_pairs(self) -> List[Dict[str, Any]]:
        """Load proxy/full calibration pairs from disk."""
        return self._dedupe_by_key(self._load_jsonl_all(self.proxy_full_pairs_path, self.legacy_proxy_full_pairs_path))

    def find_proxy_full_pairs(
        self,
        architecture_signature: str,
        proxy_stage: str,
        calibration_scope: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return comparable calibration pairs for the requested architecture and proxy stage."""
        exact = [
            item for item in self.load_proxy_full_pairs()
            if item.get("architecture_signature") == architecture_signature and item.get("proxy_stage") == proxy_stage
        ]
        if _calibration_scope_payload(calibration_scope or {}):
            return [item for item in exact if _matches_calibration_scope(item, calibration_scope or {})]
        if exact:
            return exact
        return [item for item in self.load_proxy_full_pairs() if item.get("proxy_stage") == proxy_stage]

    def rebuild_indexes(self) -> None:
        """Rebuild lightweight statistics and lexical retrieval index files."""
        experiences = self.load_experiences()
        statistics = self._build_path_statistics(experiences)
        retrieval_index = self._build_retrieval_index(experiences)
        self._write_json(self.path_statistics_path, statistics)
        self._write_json(self.retrieval_index_path, retrieval_index)

    def _build_path_statistics(self, experiences: List[Dict[str, Any]]) -> Dict[str, Any]:
        action_counts: Dict[str, int] = {}
        action_successes: Dict[str, int] = {}
        outcome_counts: Dict[str, int] = {}
        path_counts: Dict[str, int] = {}
        for entry in experiences:
            action_type = str((entry.get("action") or {}).get("action_type") or "unknown")
            outcome_label = str(entry.get("outcome_label") or "unknown")
            path_id = str((entry.get("state") or {}).get("path_id") or "unknown")
            action_counts[action_type] = action_counts.get(action_type, 0) + 1
            outcome_counts[outcome_label] = outcome_counts.get(outcome_label, 0) + 1
            path_counts[path_id] = path_counts.get(path_id, 0) + 1
            if outcome_label_is_success(outcome_label):
                action_successes[action_type] = action_successes.get(action_type, 0) + 1
        action_success_rates = {
            action: round(action_successes.get(action, 0) / count, 4)
            for action, count in action_counts.items()
            if count > 0
        }
        return {
            "schema_version": 1,
            "total_experiences": len(experiences),
            "action_counts": action_counts,
            "outcome_counts": outcome_counts,
            "path_counts": path_counts,
            "action_success_rates": action_success_rates,
            "updated_at": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        }

    def _build_retrieval_index(self, experiences: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "items": [self._index_entry(entry) for entry in experiences],
            "updated_at": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        }

    def _index_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        task_profile = entry.get("task_profile") if isinstance(entry.get("task_profile"), dict) else {}
        architecture = entry.get("architecture") if isinstance(entry.get("architecture"), dict) else {}
        state = entry.get("state") if isinstance(entry.get("state"), dict) else {}
        action = entry.get("action") if isinstance(entry.get("action"), dict) else {}
        evaluator_output = entry.get("evaluator_output") if isinstance(entry.get("evaluator_output"), dict) else {}
        architecture_signature = state.get("architecture_signature") or "_".join(
            str(value).strip().lower()
            for value in architecture.values()
            if value not in (None, "", [], {})
        )
        tokens = sorted({
            _token(value)
            for value in [
                *task_profile.values(),
                *architecture.values(),
                action.get("action_type"),
                entry.get("outcome_label"),
                evaluator_output.get("decision"),
                architecture_signature,
            ]
            if _token(value)
        })
        vector = _token_vector(tokens)
        return {
            "experience_id": entry.get("experience_id"),
            "path_id": state.get("path_id"),
            "architecture_signature": architecture_signature,
            "action_type": action.get("action_type"),
            "outcome_label": entry.get("outcome_label"),
            "path_value": evaluator_output.get("path_value"),
            "tokens": tokens,
            "vector": vector,
        }

    def _append_jsonl(self, path: Path, entry: Dict[str, Any]) -> None:
        locked_append_jsonl(path, entry)

    def _write_json(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_jsonl(self, path: Path) -> List[Dict[str, Any]]:
        if not path.exists():
            return []
        entries: List[Dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict):
                entries.append(entry)
        return entries

    def _load_jsonl_all(self, *paths: Optional[Path]) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        seen_paths = set()
        for path in paths:
            if path is None:
                continue
            resolved = str(Path(path).resolve())
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            entries.extend(self._load_jsonl(Path(path)))
        return entries

    def _load_retrieval_index(self) -> Dict[str, Any]:
        if not self.retrieval_index_path.exists():
            self.rebuild_indexes()
        try:
            loaded = json.loads(self.retrieval_index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"schema_version": 1, "items": []}
        return loaded if isinstance(loaded, dict) else {"schema_version": 1, "items": []}

    def _legacy_sibling(self, path: Path) -> Optional[Path]:
        path = Path(path)
        if path.parent.name != "memory":
            return None
        return path.parent.parent / path.name


    def _dedupe_by_key(self, entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        output: List[Dict[str, Any]] = []
        seen = set()
        for entry in entries:
            key = proxy_full_pair_key(entry)
            if key in seen:
                continue
            seen.add(key)
            output.append(entry)
        return output


VOLATILE_EXPERIENCE_FIELDS = {
    "experience_id",
    "created_at",
    "canonical_experience_hash",
    "similarity",
    "vector_similarity",
    "hydrologic_vector_similarity",
    "hydrologic_vector_distance",
    "memory_retrieval",
}


def canonical_experience_hash(experience: Dict[str, Any]) -> str:
    """Return a stable content identity shared by task-local and global copies."""

    stable = {
        key: value
        for key, value in dict(experience or {}).items()
        if key not in VOLATILE_EXPERIENCE_FIELDS
    }
    payload = json.dumps(
        stable,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def experience_identity_key(experience: Dict[str, Any]) -> str:
    """Return the canonical key used for storage and cross-store de-duplication."""

    return canonical_experience_hash(experience)


def dedupe_experiences(experiences: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Preserve first-seen order while removing duplicate IDs or content copies."""

    output: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_content: set[str] = set()
    for raw in experiences:
        if not isinstance(raw, dict):
            continue
        experience_id = str(raw.get("experience_id") or "").strip()
        content_hash = canonical_experience_hash(raw)
        if (experience_id and experience_id in seen_ids) or content_hash in seen_content:
            continue
        if experience_id:
            seen_ids.add(experience_id)
        seen_content.add(content_hash)
        output.append(raw)
    return output


def load_deduplicated_experiences(
    memories: Iterable["ExperienceMemory"],
) -> List[Dict[str, Any]]:
    """Load several stores without double-counting their semantic copies."""

    combined: List[Dict[str, Any]] = []
    for memory in memories:
        combined.extend(memory.load_experiences())
    return dedupe_experiences(combined)
def _token(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_") if value not in (None, "", [], {}) else ""


def _calibration_scope_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    scoped = {}
    for key in CALIBRATION_SCOPE_KEYS:
        value = payload.get(key)
        if value in (None, "", [], {}):
            continue
        if isinstance(value, dict):
            scoped[key] = {
                str(item_key): _normalize_scope_value(item_value)
                for item_key, item_value in sorted(value.items())
                if item_value not in (None, "", [], {})
            }
        else:
            scoped[key] = _normalize_scope_value(value)
    return scoped


def _calibration_scope_key(payload: Dict[str, Any]) -> str:
    scope = _calibration_scope_payload(payload)
    if not scope:
        return ""
    return json.dumps(scope, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _matches_calibration_scope(item: Dict[str, Any], calibration_scope: Dict[str, Any]) -> bool:
    expected = _calibration_scope_payload(calibration_scope)
    if not expected:
        return True
    current = _calibration_scope_payload(item)
    return all(current.get(key) == value for key, value in expected.items())


def _normalize_scope_value(value: Any) -> str:
    return str(value).strip().lower()


def _tokens_from_payload(payload: Dict[str, Any]) -> List[str]:
    tokens = []
    for value in payload.values():
        if isinstance(value, dict):
            tokens.extend(_tokens_from_payload(value))
        elif isinstance(value, list):
            tokens.extend(_token(item) for item in value if _token(item))
        else:
            token = _token(value)
            if token:
                tokens.append(token)
    return sorted(set(tokens))


def _token_vector(tokens: List[str], dimensions: int = 16) -> List[float]:
    vector = [0.0 for _ in range(dimensions)]
    for token in tokens:
        index = sum(ord(char) for char in token) % dimensions
        vector[index] += 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 0:
        return vector
    return [round(value / norm, 6) for value in vector]


def _cosine_similarity(left: List[float], right: List[float]) -> float:
    if not left or not right:
        return 0.0
    limit = min(len(left), len(right))
    numerator = sum(float(left[index]) * float(right[index]) for index in range(limit))
    left_norm = math.sqrt(sum(float(value) * float(value) for value in left[:limit]))
    right_norm = math.sqrt(sum(float(value) * float(value) for value in right[:limit]))
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def proxy_full_pair_key(payload: Dict[str, Any]) -> tuple:
    """Keep distinct short trials; legacy rows retain their original identity."""
    return (
        payload.get("path_id"), payload.get("architecture_signature"),
        payload.get("proxy_stage"), _calibration_scope_key(payload),
        payload.get("proxy_run_dir"),
    )
