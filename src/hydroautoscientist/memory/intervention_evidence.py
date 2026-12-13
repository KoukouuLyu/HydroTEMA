"""Frozen, counterfactual mechanism evidence for Planner retrieval.

This is intentionally separate from the broad experience-replay store.  A
row here is not simply a past training run: it is a matched parent/treatment
comparison whose input, training, generation, diagnostic, and physical-input
unit contracts have passed the controlled-evidence audit.  The source basin
identifier is retained only for provenance and per-source caps; similarity is
always computed from the full 14-D hydrologic vector.
"""

from __future__ import annotations

import copy
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

from hydroautoscientist.experimentation.feature_aliases import (
    PHYSICAL_INPUT_SEMANTICS_VERSION,
)
from hydroautoscientist.domain.architecture_semantics import canonical_component_token
from hydroautoscientist.memory.experience_memory import DEFICIT_TO_METRIC
from hydroautoscientist.memory.hydrologic_vector import (
    HYDROLOGIC_VECTOR_COLUMNS,
    HYDROLOGIC_VECTOR_SCHEMA,
    coerce_hydrologic_vector,
    sha256_file,
)
from hydroautoscientist.search.contracts import ActionEffectSummary, ActionEvidence


INTERVENTION_EVIDENCE_SNAPSHOT_KIND = "controlled_intervention_evidence_v1"
INTERVENTION_EVIDENCE_SCHEMA_VERSION = 1
INTERVENTION_EVIDENCE_STATUS = {
    "verified_source_cell",
    "excluded_source_cell",
    "candidate_source_cell",
}
INTERVENTION_EFFECT_ROLES = {
    "root_to_complete_intervention",
    "root_to_complete_coupling",
    "incremental_coupling_effect",
}
PLACEHOLDER_SNAPSHOT_IDS = {"", "auto", "unpinned", "disabled"}
MAX_ANALOGICAL_PRIOR_BONUS = 0.15


class InterventionEvidenceSnapshot:
    """Load one immutable, provenance-gated intervention evidence snapshot."""

    def __init__(
        self,
        manifest_path: Path | str,
        *,
        expected_snapshot_id: str,
    ) -> None:
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.manifest = self._load_manifest(self.manifest_path)
        self.snapshot_id = str(self.manifest.get("snapshot_id") or "").strip()
        expected = str(expected_snapshot_id or "").strip()
        if expected.lower() in PLACEHOLDER_SNAPSHOT_IDS:
            raise ValueError(
                "intervention evidence requires a pinned intervention_snapshot_id"
            )
        if self.snapshot_id != expected:
            raise ValueError(
                "intervention evidence snapshot id mismatch: "
                f"expected {expected!r}, found {self.snapshot_id!r}"
            )
        if self.manifest.get("kind") != INTERVENTION_EVIDENCE_SNAPSHOT_KIND:
            raise ValueError("unsupported intervention evidence snapshot kind")
        if int(self.manifest.get("schema_version") or 0) != INTERVENTION_EVIDENCE_SCHEMA_VERSION:
            raise ValueError("unsupported intervention evidence snapshot schema")
        if tuple(self.manifest.get("vector_columns") or ()) != HYDROLOGIC_VECTOR_COLUMNS:
            raise ValueError("intervention evidence vector schema mismatch")
        if self.manifest.get("vector_schema") != HYDROLOGIC_VECTOR_SCHEMA:
            raise ValueError("intervention evidence requires the full 14D hydrologic vector")
        if self.manifest.get("distance_metric") != "standardized_rms_euclidean_14d":
            raise ValueError("intervention evidence distance metric mismatch")
        admission = self.manifest.get("admission_contract")
        if not isinstance(admission, Mapping):
            raise ValueError("intervention evidence admission contract is missing")
        if admission.get("physical_input_semantics_version") != PHYSICAL_INPUT_SEMANTICS_VERSION:
            raise ValueError("intervention evidence physical-input semantics mismatch")
        self.snapshot_path = self._resolve_snapshot_path()
        expected_sha = str(self.manifest.get("snapshot_sha256") or "").strip()
        actual_sha = sha256_file(self.snapshot_path)
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(
                "intervention evidence snapshot checksum mismatch: "
                f"expected {expected_sha or 'missing'}, found {actual_sha}"
            )
        self.means, self.stds = self._load_normalization()
        self.rows = self._load_rows()
        if int(self.manifest.get("row_count") or 0) != len(self.rows):
            raise ValueError("intervention evidence row-count mismatch")
        if not self.rows:
            raise ValueError("intervention evidence snapshot must contain at least one source cell")
        self.last_query_audit: Dict[str, Any] = {}

    def query(
        self,
        query_vector: Mapping[str, Any],
        *,
        deficit_signatures: Sequence[str] = (),
        metrics: Sequence[str] | None = None,
        top_k: int = 12,
        max_per_source_basin: int = 2,
        exclude_source_basin_ids: Iterable[str] = (),
    ) -> list[Dict[str, Any]]:
        """Return vector-nearest evidence cells relevant to current deficits.

        ``exclude_source_basin_ids`` exists only for leakage-free offline
        backtests.  It is not a similarity feature and is normally empty at
        runtime.
        """

        if int(top_k) <= 0:
            raise ValueError("intervention evidence top_k must be positive")
        if int(max_per_source_basin) <= 0:
            raise ValueError("intervention evidence max_per_source_basin must be positive")
        query = coerce_hydrologic_vector(query_vector)
        normalized_query = self._normalize(query)
        explicit_metrics = {
            str(metric).strip()
            for metric in metrics or ()
            if str(metric).strip()
        }
        relevant_metrics = explicit_metrics or metrics_for_deficits(deficit_signatures)
        excluded_sources = {str(value).strip() for value in exclude_source_basin_ids if str(value).strip()}
        scored: list[tuple[float, str, Dict[str, Any]]] = []
        for row in self.rows:
            if relevant_metrics and str(row.get("metric") or "") not in relevant_metrics:
                continue
            if not relevant_metrics and deficit_signatures:
                # A known but non-mechanistic deficit must not trigger a broad
                # lookup that looks stronger than the actual evidence.
                continue
            if str(row.get("source_basin_id") or "") in excluded_sources:
                continue
            candidate = self._normalize(row["vector"])
            squared = sum(
                (normalized_query[column] - candidate[column]) ** 2
                for column in HYDROLOGIC_VECTOR_COLUMNS
            ) / len(HYDROLOGIC_VECTOR_COLUMNS)
            scored.append((math.sqrt(squared), str(row["canonical_evidence_hash"]), row))

        selected: list[tuple[float, str, Dict[str, Any]]] = []
        source_counts: Dict[str, int] = {}
        for candidate in sorted(scored, key=lambda item: (item[0], item[1])):
            source_key = str(candidate[2].get("source_basin_id") or "unknown")
            if source_counts.get(source_key, 0) >= int(max_per_source_basin):
                continue
            source_counts[source_key] = source_counts.get(source_key, 0) + 1
            selected.append(candidate)
            if len(selected) >= int(top_k):
                break

        results: list[Dict[str, Any]] = []
        for rank, (distance, _, row) in enumerate(selected, start=1):
            record = copy.deepcopy(row)
            record["hydrologic_vector_distance"] = round(distance, 8)
            record["hydrologic_vector_similarity"] = round(1.0 / (1.0 + distance), 8)
            record["memory_retrieval"] = {
                "snapshot_id": self.snapshot_id,
                "rank": rank,
                "distance": round(distance, 8),
                "similarity": round(1.0 / (1.0 + distance), 8),
                "distance_metric": "standardized_rms_euclidean_14d",
                "hard_cluster_labels_used": False,
            }
            results.append(record)
        distances = [item[0] for item in selected]
        self.last_query_audit = {
            "retrieval_scope": "frozen_intervention_hydrologic_vector_knn",
            "snapshot_id": self.snapshot_id,
            "snapshot_manifest": str(self.manifest_path),
            "snapshot_candidate_count": len(self.rows),
            "selected_count": len(results),
            "top_k": int(top_k),
            "max_per_source_basin": int(max_per_source_basin),
            "selected_source_basin_count": len(source_counts),
            "excluded_source_basin_ids": sorted(excluded_sources),
            "deficit_signatures": list(deficit_signatures),
            "requested_metrics": sorted(explicit_metrics),
            "matched_metrics": sorted(relevant_metrics),
            "vector_schema": HYDROLOGIC_VECTOR_SCHEMA,
            "vector_dimension": len(HYDROLOGIC_VECTOR_COLUMNS),
            "distance_metric": "standardized_rms_euclidean_14d",
            "nearest_distance": round(min(distances), 8) if distances else None,
            "farthest_selected_distance": round(max(distances), 8) if distances else None,
            "hard_cluster_labels_used": False,
        }
        return results

    def _resolve_snapshot_path(self) -> Path:
        raw = str(self.manifest.get("snapshot_file") or "").strip()
        if not raw:
            raise ValueError("intervention evidence snapshot_file is missing")
        path = Path(raw)
        if not path.is_absolute():
            path = self.manifest_path.parent / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def _load_normalization(self) -> tuple[Dict[str, float], Dict[str, float]]:
        normalization = self.manifest.get("normalization")
        if not isinstance(normalization, Mapping):
            raise ValueError("intervention evidence normalization metadata is missing")
        means = coerce_hydrologic_vector(normalization.get("mean") or {})
        stds = coerce_hydrologic_vector(normalization.get("std") or {})
        if any(value <= 0 for value in stds.values()):
            raise ValueError("intervention evidence normalization std values must be positive")
        return means, stds

    def _load_rows(self) -> list[Dict[str, Any]]:
        rows: list[Dict[str, Any]] = []
        seen: set[str] = set()
        with self.snapshot_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"invalid intervention evidence JSON at line {line_number}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(f"invalid intervention evidence row at line {line_number}")
                if str(row.get("snapshot_id") or "") != self.snapshot_id:
                    raise ValueError(f"intervention evidence snapshot id mismatch at line {line_number}")
                canonical_hash = str(row.get("canonical_evidence_hash") or "").strip()
                if not canonical_hash or canonical_hash in seen:
                    raise ValueError(
                        "intervention evidence canonical identities must be present and unique; "
                        f"line={line_number}"
                    )
                seen.add(canonical_hash)
                if "phase" in row:
                    raise ValueError("phase is not a valid intervention-memory field")
                status = str(row.get("source_cell_status") or "").strip()
                if status not in INTERVENTION_EVIDENCE_STATUS:
                    raise ValueError(f"invalid intervention evidence status at line {line_number}")
                effect_role = str(row.get("effect_role") or "").strip()
                if effect_role not in INTERVENTION_EFFECT_ROLES:
                    raise ValueError(f"invalid intervention effect role at line {line_number}")
                if not str(row.get("arm") or "").strip() or not str(row.get("metric") or "").strip():
                    raise ValueError(f"intervention arm/metric missing at line {line_number}")
                if not _parent_architecture_key(row.get("parent_architecture")):
                    raise ValueError(f"intervention parent architecture missing at line {line_number}")
                if not _input_contract_key(row.get("intervention")):
                    raise ValueError(f"intervention input contract missing at line {line_number}")
                outcome = row.get("outcome")
                if not isinstance(outcome, Mapping):
                    raise ValueError(f"intervention outcome missing at line {line_number}")
                if int(outcome.get("seed_count") or 0) <= 0:
                    raise ValueError(f"intervention seed_count missing at line {line_number}")
                rows.append(
                    {
                        **row,
                        "canonical_evidence_hash": canonical_hash,
                        "vector": coerce_hydrologic_vector(row.get("vector") or {}),
                    }
                )
        return rows

    def _normalize(self, vector: Mapping[str, float]) -> Dict[str, float]:
        return {
            column: (float(vector[column]) - self.means[column]) / self.stds[column]
            for column in HYDROLOGIC_VECTOR_COLUMNS
        }

    @staticmethod
    def _load_manifest(path: Path) -> Dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid intervention evidence manifest: {path}") from exc
        if not isinstance(payload, dict):
            raise ValueError("intervention evidence manifest must be a JSON object")
        return payload


def metrics_for_deficits(deficit_signatures: Sequence[str]) -> set[str]:
    """Map current deficit signatures to physical outcomes in the snapshot."""

    normalized = {str(item or "").strip().lower() for item in deficit_signatures}
    metrics = {
        metric
        for deficit, metric in DEFICIT_TO_METRIC.items()
        if deficit in normalized and metric is not None
    }
    if not metrics and "physical_constraint_insufficient" in normalized:
        # The generic diagnosis says a physical constraint is inadequate but
        # does not identify which process.  It may inspect all physics metrics,
        # still through vector similarity and with no hard decision.
        return {
            "abs_low_flow_bias",
            "abs_peak_flow_bias",
            "abs_water_balance_error",
            "abs_peak_timing_bias",
            "abs_seasonal_bias",
        }
    return metrics


def summarize_vector_pairings(rows: Sequence[Mapping[str, Any]]) -> list[Dict[str, Any]]:
    """Aggregate retrieved source cells into bounded analogical evidence.

    A source-cell verification is evidence that the mechanism worked at its
    source under repeated seeds.  It is *not* a cross-basin causal proof, so
    this function emits ``analogical_*`` statuses and only a capped positive
    ranking prior.  Negative source evidence is surfaced to the Planner but
    deliberately receives no automatic penalty.
    """

    groups: dict[tuple[str, str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        arm = str(row.get("arm") or "").strip()
        metric = str(row.get("metric") or "").strip()
        effect_role = str(row.get("effect_role") or "").strip()
        parent_key = _parent_architecture_key(row.get("parent_architecture"))
        input_key = _input_contract_key(row.get("intervention"))
        if arm and metric and effect_role and parent_key and input_key:
            groups[(arm, metric, effect_role, parent_key, input_key)].append(row)

    summaries: list[Dict[str, Any]] = []
    for (arm, metric, effect_role, parent_key, input_key), group in groups.items():
        source_ids = {str(item.get("source_basin_id") or "") for item in group}
        positives = [
            item for item in group
            if str(item.get("source_cell_status") or "") == "verified_source_cell"
        ]
        negatives = [
            item for item in group
            if str(item.get("source_cell_status") or "") == "excluded_source_cell"
        ]
        positive_sources = {str(item.get("source_basin_id") or "") for item in positives}
        negative_sources = {str(item.get("source_basin_id") or "") for item in negatives}
        similarities = [float(item.get("hydrologic_vector_similarity") or 0.0) for item in positives]
        mean_positive_similarity = sum(similarities) / len(similarities) if similarities else 0.0
        source_coverage = min(1.0, len(positive_sources) / 3.0)
        bounded_prior = (
            MAX_ANALOGICAL_PRIOR_BONUS
            * mean_positive_similarity
            * source_coverage
        )
        if positives:
            status = "analogical_positive"
        elif negatives:
            status = "analogical_negative"
        else:
            status = "analogical_candidate"
        summaries.append(
            {
                "arm": arm,
                "metric": metric,
                "effect_role": effect_role,
                "parent_architecture_key": parent_key,
                "primary_dynamic_input_contract_key": input_key,
                "mapping_status": status,
                "evidence_scope": "hydrologic_vector_analogical",
                "source_basin_count": len(source_ids),
                "positive_source_basin_count": len(positive_sources),
                "negative_source_basin_count": len(negative_sources),
                "nearest_distance": min(
                    (float(item.get("hydrologic_vector_distance") or math.inf) for item in group),
                    default=None,
                ),
                "mean_positive_similarity": round(mean_positive_similarity, 6),
                "bounded_prior_score": round(
                    min(MAX_ANALOGICAL_PRIOR_BONUS, max(0.0, bounded_prior)), 6
                ),
                "source_cells": [
                    {
                        "source_basin_id": item.get("source_basin_id"),
                        "source_cell_status": item.get("source_cell_status"),
                        "joint_positive_ratio": (item.get("outcome") or {}).get("joint_positive_ratio"),
                        "seed_count": (item.get("outcome") or {}).get("seed_count"),
                        "hydrologic_vector_distance": item.get("hydrologic_vector_distance"),
                        "hydrologic_vector_similarity": item.get("hydrologic_vector_similarity"),
                    }
                    for item in group
                ],
            }
        )
    return sorted(
        summaries,
        key=lambda item: (
            -float(item.get("bounded_prior_score") or 0.0),
            str(item.get("arm") or ""),
            str(item.get("metric") or ""),
        ),
    )


def build_conditional_action_evidence(
    *,
    action_family: str,
    parent_scope: str,
    rows: Sequence[Mapping[str, Any]],
) -> ActionEvidence:
    """Convert source-cell retrieval into facts without claiming transfer.

    Hydrologic-vector neighbors are analogical evidence. Even verified source
    cells remain ``insufficient`` for target-basin deployment until a separate
    leakage-safe transfer audit explicitly upgrades the evidence.
    """

    records = [dict(item) for item in rows if isinstance(item, Mapping)]
    if not records:
        return ActionEvidence(
            action_family=action_family,
            evidence_state="unseen",
            parent_scope=parent_scope,
            evidence_scope="no_eligible_intervention_rows",
        )
    source_basins = {
        str(item.get("source_basin_id") or "").strip()
        for item in records
        if str(item.get("source_basin_id") or "").strip()
    }
    outcomes = [
        dict(item.get("outcome") or {})
        for item in records
        if isinstance(item.get("outcome"), Mapping)
    ]
    delta_nse = [
        float(item["mean_delta_nse"])
        for item in outcomes
        if item.get("mean_delta_nse") is not None
    ]
    seed_count = sum(max(0, int(item.get("seed_count") or 0)) for item in outcomes)
    counterexamples = [
        {
            "source_basin_id": item.get("source_basin_id"),
            "arm": item.get("arm"),
            "metric": item.get("metric"),
            "canonical_evidence_hash": item.get("canonical_evidence_hash"),
            "outcome": dict(item.get("outcome") or {}),
        }
        for item in records
        if str(item.get("source_cell_status") or "") == "excluded_source_cell"
    ]
    metrics = sorted(
        {
            str(item.get("metric") or "").strip()
            for item in records
            if str(item.get("metric") or "").strip()
        }
    )
    references = sorted(
        {
            str(item.get("canonical_evidence_hash") or "").strip()
            for item in records
            if str(item.get("canonical_evidence_hash") or "").strip()
        }
    )
    return ActionEvidence(
        action_family=action_family,
        evidence_state="insufficient",
        parent_scope=parent_scope,
        effect_summary=ActionEffectSummary(
            basin_count=len(source_basins),
            seed_count=seed_count,
            mean_delta_nse=(sum(delta_nse) / len(delta_nse) if delta_nse else None),
            negative_transfer_rate=(
                sum(value < 0.0 for value in delta_nse) / len(delta_nse)
                if delta_nse
                else None
            ),
            notes="analogical source-cell summary; not target-basin transfer proof",
        ),
        mechanism_endpoint={"matched_metrics": metrics},
        counterexamples=counterexamples,
        evidence_scope="analogical_hydrologic_vector_source_cells",
        evidence_references=references,
        transfer_validated=False,
        risk_controlled=False,
    )


def _parent_architecture_key(value: Any) -> str:
    """Return the parent family/backbone key needed for a valid analogy."""

    if not isinstance(value, Mapping):
        return ""
    family = canonical_component_token(value.get("architecture_family"))
    backbone = canonical_component_token(value.get("data_driven_backbone"))
    return f"{family}|{backbone}" if family and backbone else ""


def _input_contract_key(value: Any) -> str:
    """Return a semantic primary-forcing key for valid cross-task transfer."""

    if not isinstance(value, Mapping):
        return ""
    inputs = value.get("primary_dynamic_input_contract")
    if isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes)):
        normalized = [str(item).strip() for item in inputs if str(item).strip()]
        if normalized:
            return "|".join(normalized)
    return str(value.get("input_contract_signature") or "").strip()
