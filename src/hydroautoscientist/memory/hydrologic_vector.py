"""Frozen, label-blind retrieval over full hydrologic basin embeddings."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping

from hydroautoscientist.memory.applicability import (
    applicability_digest, matching_rule_ids, validate_applicability,
)
from hydroautoscientist.memory.source_selection import (
    row_source_basin, validate_selected_snapshot,
)


HYDROLOGIC_VECTOR_COLUMNS = (
    "CL01",
    "CL02",
    "CL03",
    "PH01",
    "PH02",
    "PH03",
    "PH04",
    "PH05",
    "HY01",
    "HY02",
    "HY03",
    "HY04",
    "HY05",
    "HY06",
)
HYDROLOGIC_VECTOR_SCHEMA = "basin_multiview_pca_v2_full14"
PLACEHOLDER_SNAPSHOT_IDS = {"", "auto", "unpinned", "disabled"}
OUTCOME_SEMANTICS_VERSION = "validated_full_nse_v1"
VALIDATED_FULL_POSITIVE_LABEL = "validated_full_positive"
VALIDATED_FULL_NONPOSITIVE_LABEL = "validated_full_nonpositive"
POSITIVE_FULL_NSE_FLOOR = 0.1


def expected_outcome_semantics() -> Dict[str, Any]:
    """Return the exact outcome-label contract required by memory retrieval."""

    return {
        "version": OUTCOME_SEMANTICS_VERSION,
        "full_run_positive_label": VALIDATED_FULL_POSITIVE_LABEL,
        "full_run_nonpositive_label": VALIDATED_FULL_NONPOSITIVE_LABEL,
        "positive_nse_floor": POSITIVE_FULL_NSE_FLOOR,
        "proxy_labels_preserved_as_non_success_recommendations": True,
        "source_label_field": "source_outcome_label",
    }


def validate_snapshot_outcome_semantics(manifest: Mapping[str, Any]) -> None:
    """Fail closed when a snapshot predates the validated outcome contract."""

    actual = manifest.get("outcome_semantics")
    expected = expected_outcome_semantics()
    if not isinstance(actual, Mapping):
        raise ValueError(
            "memory snapshot outcome semantics are missing; rebuild or migrate "
            f"the snapshot with {OUTCOME_SEMANTICS_VERSION}"
        )
    mismatches = {
        key: {"expected": value, "found": actual.get(key)}
        for key, value in expected.items()
        if actual.get(key) != value
    }
    if mismatches:
        raise ValueError(
            "memory snapshot outcome semantics mismatch: "
            + json.dumps(mismatches, sort_keys=True)
        )
    selection_policy = manifest.get("selection_policy")
    label_policy = (
        selection_policy.get("outcome_label_policy")
        if isinstance(selection_policy, Mapping)
        else None
    )
    policy_expected = {
        key: value
        for key, value in expected.items()
        if key not in {"version", "source_label_field"}
    }
    if not isinstance(label_policy, Mapping) or any(
        label_policy.get(key) != value
        for key, value in policy_expected.items()
    ):
        raise ValueError(
            "memory snapshot selection policy is not aligned with "
            f"{OUTCOME_SEMANTICS_VERSION}"
        )


class HydrologicMemorySnapshot:
    """Load and query one immutable, provenance-checked memory snapshot."""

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
                "frozen vector memory requires a pinned history_snapshot_id"
            )
        if self.snapshot_id != expected:
            raise ValueError(
                "memory snapshot id mismatch: "
                f"expected {expected!r}, found {self.snapshot_id!r}"
            )
        self.vector_columns = tuple(self.manifest.get("vector_columns") or ())
        if self.vector_columns != HYDROLOGIC_VECTOR_COLUMNS:
            raise ValueError(
                "memory snapshot vector schema mismatch: "
                f"expected {list(HYDROLOGIC_VECTOR_COLUMNS)}, "
                f"found {list(self.vector_columns)}"
            )
        if self.manifest.get("vector_schema") != HYDROLOGIC_VECTOR_SCHEMA:
            raise ValueError(
                "memory snapshot must use the full 14D hydrologic vector schema"
            )
        validate_snapshot_outcome_semantics(self.manifest)
        self.snapshot_path = self._resolve_snapshot_path()
        expected_sha = str(self.manifest.get("snapshot_sha256") or "").strip()
        actual_sha = sha256_file(self.snapshot_path)
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(
                "memory snapshot checksum mismatch: "
                f"expected {expected_sha or 'missing'}, found {actual_sha}"
            )
        self.means, self.stds = self._load_normalization()
        self.rows = self._load_rows()
        expected_count = int(self.manifest.get("row_count") or 0)
        if expected_count != len(self.rows):
            raise ValueError(
                "memory snapshot row-count mismatch: "
                f"expected {expected_count}, found {len(self.rows)}"
            )
        self.last_query_audit: Dict[str, Any] = {}
        if self.manifest.get("memory_source_selection"):
            validate_selected_snapshot(self, self.manifest["memory_source_selection"])

    def query(
        self,
        query_vector: Mapping[str, Any],
        *,
        top_k: int = 20,
        max_per_basin: int = 4,
        query_basin_id: str = "",
        applicability: Mapping[str, Any] | None = None,
        query_context: Mapping[str, Any] | None = None,
    ) -> list[Dict[str, Any]]:
        """Return nearest evidence using standardized 14D Euclidean distance."""

        source_selection = self.manifest.get("memory_source_selection")
        if source_selection and query_basin_id:
            from hydroautoscientist.memory.source_selection import canonical_basin_id

            if canonical_basin_id(query_basin_id) in source_selection["source_basin_ids"]:
                raise ValueError("Target basin overlaps historical sources")
        limit = int(top_k)
        if limit <= 0:
            raise ValueError("memory_top_k must be positive")
        basin_limit = int(max_per_basin)
        if basin_limit <= 0:
            raise ValueError("memory_max_per_basin must be positive")
        query = coerce_hydrologic_vector(query_vector)
        normalized_query = self._normalize(query)
        scored: list[tuple[float, str, Dict[str, Any]]] = []
        context = dict(query_context) if isinstance(query_context, Mapping) else {}
        rules = (validate_applicability(applicability, self.manifest, self.rows, context)
                 if applicability else None)
        matched_rules: Dict[str, list[str]] = {}
        ungated_distances = []
        for row in self.rows:
            candidate = self._normalize(row["vector"])
            squared = sum(
                (normalized_query[column] - candidate[column]) ** 2
                for column in self.vector_columns
            ) / len(self.vector_columns)
            distance = math.sqrt(squared)
            canonical_hash = str(row.get("canonical_experience_hash") or "")
            ungated_distances.append(distance)
            if rules is not None:
                matches = matching_rule_ids(rules, row, distance, query_basin_id, context)
                if not matches:
                    continue
                matched_rules[canonical_hash] = matches
            scored.append((distance, canonical_hash, row))
        selected: list[tuple[float, str, Dict[str, Any]]] = []
        basin_counts: Dict[str, int] = {}
        ordered = sorted(scored, key=lambda item: (item[0], item[1]))
        quotas = self.manifest.get("retrieval_rank_quotas")
        if quotas is not None:
            if quotas != [4, 4, 3, 3, 2, 2, 1, 1] or limit != 20 or basin_limit != 4:
                raise ValueError("Rank quota retrieval requires the approved 20-case, four-per-source policy")
            groups: Dict[str, list] = {}
            for item in ordered:
                groups.setdefault(row_source_basin(item[2]), []).append(item)
            # Distances tie by the existing canonical evidence ordering.
            for (basin, items), quota in zip(groups.items(), quotas):
                selected.extend(items[:quota])
                basin_counts[basin] = min(len(items), quota)
        selected_hashes = {item[1] for item in selected}
        for candidate in ordered:
            if len(selected) >= limit:
                break
            if candidate[1] in selected_hashes:
                continue
            row = candidate[2]
            basin_key = str(
                row.get("basin_ids") or row.get("source_task_id") or "unknown"
            )
            if basin_counts.get(basin_key, 0) >= basin_limit:
                continue
            basin_counts[basin_key] = basin_counts.get(basin_key, 0) + 1
            selected.append(candidate)
            if len(selected) >= limit:
                break
        selected.sort(key=lambda item: (item[0], item[1]))
        results: list[Dict[str, Any]] = []
        for rank, (distance, _, row) in enumerate(selected, start=1):
            similarity = 1.0 / (1.0 + distance)
            experience = copy.deepcopy(row["experience"])
            profile = (
                dict(experience.get("basin_regime_profile") or {})
                if isinstance(experience.get("basin_regime_profile"), dict)
                else {}
            )
            attributes = (
                dict(profile.get("attribute_summary") or {})
                if isinstance(profile.get("attribute_summary"), dict)
                else {}
            )
            for column, value in row["vector"].items():
                attributes[f"{column}_mean"] = value
            profile["attribute_summary"] = attributes
            profile["continuous_basin_representation"] = {
                "schema_version": 2,
                "vector_schema": HYDROLOGIC_VECTOR_SCHEMA,
                "embedding": dict(row["vector"]),
                "role": "hydrologic_knn",
                "hard_cluster_labels_used": False,
            }
            experience["basin_regime_profile"] = profile
            experience["canonical_experience_hash"] = row[
                "canonical_experience_hash"
            ]
            experience["hydrologic_vector_distance"] = round(distance, 8)
            experience["hydrologic_vector_similarity"] = round(similarity, 8)
            experience["memory_retrieval"] = {
                "snapshot_id": self.snapshot_id,
                "rank": rank,
                "distance": round(distance, 8),
                "similarity": round(similarity, 8),
                "distance_metric": "standardized_rms_euclidean_14d",
                "hard_cluster_labels_used": False,
            }
            if applicability:
                experience["memory_retrieval"]["applicability_rule_ids"] = matched_rules[
                    row["canonical_experience_hash"]
                ]
            if source_selection:
                experience["memory_retrieval"]["source_basin_id"] = row_source_basin(row)
            results.append(experience)
        distances = [item[0] for item in selected]
        self.last_query_audit = {
            "retrieval_scope": "frozen_hydrologic_vector_knn",
            "snapshot_id": self.snapshot_id,
            "snapshot_manifest": str(self.manifest_path),
            "snapshot_candidate_count": len(self.rows),
            "selected_count": len(results),
            "top_k": limit,
            "max_per_basin": basin_limit,
            "selected_basin_count": len(basin_counts),
            "selected_cases_per_source": dict(basin_counts),
            "retrieval_rank_quotas": quotas,
            "shortfall": max(0, limit - len(selected)),
            "query_basin_id": str(query_basin_id or ""),
            "vector_schema": HYDROLOGIC_VECTOR_SCHEMA,
            "vector_dimension": len(self.vector_columns),
            "distance_metric": "standardized_rms_euclidean_14d",
            "nearest_distance": round(min(distances), 8) if distances else None,
            "farthest_selected_distance": (
                round(max(distances), 8) if distances else None
            ),
            "hard_cluster_labels_used": False,
            "selection_policy": self.manifest.get("selection_policy") or {},
        }
        if source_selection:
            self.last_query_audit["source_selection"] = copy.deepcopy(source_selection)
            self.last_query_audit["selected_source_basin_ids"] = sorted({
                row_source_basin(item[2]) for item in selected
            })
        if applicability:
            self.last_query_audit["applicability"] = {
                "policy_id": applicability["policy_id"],
                "policy_sha256": applicability_digest(applicability),
                "eligible_count": len(scored),
                "excluded_count": len(self.rows) - len(scored),
                "selected_count": len(results),
                "status": "qualified_cases" if results else "no_qualified_experience",
                "fallback": None if results else "task_local_search",
                "nearest_ungated_distance": min(ungated_distances) if ungated_distances else None,
                "query_context": context,
            }
        return results

    def _resolve_snapshot_path(self) -> Path:
        raw = str(self.manifest.get("snapshot_file") or "").strip()
        if not raw:
            raise ValueError("memory snapshot manifest is missing snapshot_file")
        path = Path(raw)
        if not path.is_absolute():
            path = self.manifest_path.parent / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def _load_normalization(self) -> tuple[Dict[str, float], Dict[str, float]]:
        normalization = self.manifest.get("normalization")
        if not isinstance(normalization, dict):
            raise ValueError("memory snapshot normalization metadata is missing")
        means = coerce_hydrologic_vector(normalization.get("mean") or {})
        stds = coerce_hydrologic_vector(normalization.get("std") or {})
        if any(value <= 0 for value in stds.values()):
            raise ValueError("memory snapshot normalization std values must be positive")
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
                        f"invalid memory snapshot JSON at line {line_number}"
                    ) from exc
                if str(row.get("snapshot_id") or "") != self.snapshot_id:
                    raise ValueError(
                        f"snapshot id mismatch at line {line_number}"
                    )
                canonical_hash = str(
                    row.get("canonical_experience_hash") or ""
                ).strip()
                if not canonical_hash or canonical_hash in seen:
                    raise ValueError(
                        "snapshot canonical identities must be present and unique; "
                        f"line={line_number}"
                    )
                seen.add(canonical_hash)
                vector = coerce_hydrologic_vector(row.get("vector") or {})
                experience = row.get("experience")
                if not isinstance(experience, dict):
                    raise ValueError(
                        f"snapshot experience is missing at line {line_number}"
                    )
                rows.append(
                    {
                        **row,
                        "canonical_experience_hash": canonical_hash,
                        "vector": vector,
                        "experience": experience,
                    }
                )
        return rows

    def _normalize(self, vector: Mapping[str, float]) -> Dict[str, float]:
        return {
            column: (float(vector[column]) - self.means[column]) / self.stds[column]
            for column in self.vector_columns
        }

    @staticmethod
    def _load_manifest(path: Path) -> Dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid memory snapshot manifest: {path}") from exc
        if not isinstance(payload, dict):
            raise ValueError("memory snapshot manifest must be a JSON object")
        return payload


def coerce_hydrologic_vector(values: Mapping[str, Any]) -> Dict[str, float]:
    """Validate the complete vector and reject projections or partial inputs."""

    if not isinstance(values, Mapping):
        raise ValueError("hydrologic vector must be a mapping")
    missing = [column for column in HYDROLOGIC_VECTOR_COLUMNS if column not in values]
    if missing:
        raise ValueError(f"hydrologic vector is missing fields: {missing}")
    vector: Dict[str, float] = {}
    for column in HYDROLOGIC_VECTOR_COLUMNS:
        try:
            value = float(values[column])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"hydrologic vector field {column} is not numeric") from exc
        if not math.isfinite(value):
            raise ValueError(f"hydrologic vector field {column} is not finite")
        vector[column] = value
    return vector


def vector_from_basin_profile(profile: Mapping[str, Any]) -> Dict[str, float]:
    """Extract the full vector from a task's continuous basin representation."""

    representation = profile.get("continuous_basin_representation")
    if not isinstance(representation, Mapping):
        raise ValueError("basin profile has no continuous_basin_representation")
    return coerce_hydrologic_vector(representation.get("embedding") or {})


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
