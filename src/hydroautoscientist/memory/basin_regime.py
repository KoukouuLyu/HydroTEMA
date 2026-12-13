"""Basin-conditioned regime profiling for scientific memory."""

import csv
import hashlib
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from hydroautoscientist.data.basin_files import resolve_task_basin_file
from hydroautoscientist.data.regime_data_requirements import (
    diagnostic_features,
    regime_data_requirements,
)
from hydroautoscientist.domain.task import Task


CANONICAL_ATTRIBUTE_FIELDS = {
    "aridity": ("aridity_ERA5_LAND", "aridity_FAO_PM", "ari_ix_sav"),
    "pet_mean": ("pet_mean_ERA5_LAND", "pet_mean_FAO_PM", "pet_mm_syr"),
    "p_mean": ("p_mean", "pre_mm_syr"),
    "frac_snow": ("frac_snow", "snw_pc_syr"),
    "runoff_ratio": ("runoff_ratio", "q_mean"),
    "slope_mean": ("slope_mean", "slp_dg_sav"),
    "area": ("area_gages2", "area", "area_fraction_used_for_aggregation"),
    "high_prec_freq": ("high_prec_freq", "high_prec_freq_era5", "high_prec_freq_daymet"),
}

FLASHY_HIGH_PREC_FREQ_LEGACY_THRESHOLD = 0.35
FLASHY_HIGH_PREC_FREQ_CARAVAN_THRESHOLD = 0.058
FLASHY_EVENT_MAX_ARIDITY = 1.2
FLASHY_EVENT_MAX_FRAC_SNOW = 0.05
FLASHY_EVENT_MAX_AREA_KM2 = 500.0
FLASHY_PROXY_MAX_ARIDITY = 3.0
FLASHY_PROXY_MAX_FRAC_SNOW = 0.10
FLASHY_PROXY_MAX_AREA_KM2 = 200.0


class BasinRegimeProfiler:
    """Compute basin-set regime profiles from real basin attributes."""

    def profile_task(self, task: Task) -> Dict[str, Any]:
        basin_file_path = self._resolve_basin_file(task)
        basin_ids = self._read_basin_ids(task)
        rows = self._load_attribute_rows(task)
        matched_ids = [basin_id for basin_id in basin_ids if _normalize_id(basin_id) in rows]
        records = [self._canonicalize_row(rows.get(_normalize_id(basin_id)) or {}) for basin_id in basin_ids]
        profile = self._profile_records(records, basin_count=len(basin_ids))
        profile["basin_signature"] = self._basin_signature(basin_ids)
        profile["basin_ids"] = sorted({str(basin_id) for basin_id in basin_ids})
        diagnostic_gap = self._diagnostic_gap(
            task=task,
            basin_file_path=basin_file_path,
            basin_ids=basin_ids,
            matched_ids=matched_ids,
            attribute_rows=rows,
        )
        if diagnostic_gap is not None:
            profile["evidence_gaps"] = [diagnostic_gap]
        return profile

    def _profile_records(self, records: List[Dict[str, Any]], *, basin_count: int) -> Dict[str, Any]:
        summary: Dict[str, Any] = {}
        coverage: Dict[str, float] = {}
        source_fields: Dict[str, str] = {}
        for attribute in CANONICAL_ATTRIBUTE_FIELDS:
            values = [
                float(record["values"][attribute])
                for record in records
                if record.get("values", {}).get(attribute) is not None
            ]
            coverage[attribute] = round(len(values) / max(1, basin_count), 4)
            if values:
                summary[f"{attribute}_mean"] = round(sum(values) / len(values), 6)
                summary[f"{attribute}_std"] = round(_std(values), 6)
                summary[f"{attribute}_min"] = round(min(values), 6)
                summary[f"{attribute}_max"] = round(max(values), 6)
                source_fields[attribute] = next(
                    (
                        record["source_fields"][attribute]
                        for record in records
                        if record.get("source_fields", {}).get(attribute)
                    ),
                    "",
                )

        labels = [label for record in records for label in [self._classify_record(record.get("values", {}))] if label]
        if not labels:
            return _attach_profile_recommendations({
                "regime_label": "unknown",
                "secondary_regimes": [],
                "regime_confidence": 0.2,
                "regime_purity": 0.0,
                "profile_source": "computed_from_attributes",
                "basin_count": basin_count,
                "attribute_summary": summary,
                "attribute_coverage": coverage,
                "attribute_source_fields": source_fields,
                "regime_classifier_version": "basin_regime_v1",
                "evidence_gaps": [
                    {
                        "type": "missing_basin_attributes",
                        "severity": "high",
                        "information_gain_hint": "medium",
                        "reason": "No comparable canonical basin attributes were found for this basin set.",
                    }
                ],
            })

        counts = Counter(labels)
        dominant, dominant_count = counts.most_common(1)[0]
        purity = dominant_count / max(1, len(labels))
        if len(counts) > 1 and purity < 0.6:
            regime = "mixed"
        else:
            regime = dominant
        usable_coverage = max(coverage.get("aridity", 0.0), coverage.get("frac_snow", 0.0), coverage.get("high_prec_freq", 0.0))
        confidence = min(0.95, max(0.25, 0.25 + 0.45 * purity + 0.25 * usable_coverage))
        secondary = [label for label, _ in counts.most_common() if label != regime]
        flashy_support = sum(
            1
            for record in records
            if self._is_flashy_record(record.get("values", {}))
        ) / max(1, len(records))
        if regime != "flashy" and flashy_support >= 0.5 and "flashy" not in secondary:
            secondary.append("flashy")
        if regime in {"snow", "flashy"}:
            moisture = self._moisture_label(summary.get("aridity_mean"))
            if moisture and moisture not in secondary and moisture != regime:
                secondary.append(moisture)

        return _attach_profile_recommendations({
            "regime_label": regime,
            "secondary_regimes": secondary,
            "regime_confidence": round(confidence, 4),
            "regime_purity": round(purity, 4),
            "profile_source": "computed_from_attributes",
            "basin_count": basin_count,
            "attribute_summary": summary,
            "attribute_coverage": coverage,
            "attribute_source_fields": source_fields,
            "regime_classifier_version": "basin_regime_v1",
            "evidence_gaps": [],
        })

    def _classify_record(self, values: Dict[str, Optional[float]]) -> Optional[str]:
        frac_snow = values.get("frac_snow")
        if frac_snow is not None and frac_snow >= 0.2:
            return "snow"
        moisture = self._moisture_label(values.get("aridity"))
        if moisture == "arid":
            return moisture
        if self._is_flashy_record(values):
            return "flashy"
        return moisture

    def _is_flashy_record(self, values: Dict[str, Optional[float]]) -> bool:
        high_prec = values.get("high_prec_freq")
        if high_prec is not None and high_prec >= FLASHY_HIGH_PREC_FREQ_LEGACY_THRESHOLD:
            return True
        aridity = values.get("aridity")
        frac_snow = values.get("frac_snow")
        area = values.get("area")
        if (
            aridity is not None
            and frac_snow is not None
            and area is not None
            and aridity < FLASHY_PROXY_MAX_ARIDITY
            and frac_snow <= FLASHY_PROXY_MAX_FRAC_SNOW
            and area < FLASHY_PROXY_MAX_AREA_KM2
        ):
            return True
        if high_prec is None:
            return False
        if high_prec < FLASHY_HIGH_PREC_FREQ_CARAVAN_THRESHOLD:
            return False
        if aridity is not None and aridity >= FLASHY_EVENT_MAX_ARIDITY:
            return False
        if frac_snow is not None and frac_snow > FLASHY_EVENT_MAX_FRAC_SNOW:
            return False
        if area is not None and area > FLASHY_EVENT_MAX_AREA_KM2:
            return False
        return True

    def _moisture_label(self, aridity: Optional[float]) -> Optional[str]:
        if aridity is None:
            return None
        if aridity >= 2.0:
            return "arid"
        if aridity >= 1.0:
            return "semi_humid"
        return "humid"

    def _canonicalize_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        values: Dict[str, Optional[float]] = {}
        sources: Dict[str, str] = {}
        for canonical, fields in CANONICAL_ATTRIBUTE_FIELDS.items():
            value, source = _first_numeric(row, fields)
            values[canonical] = value
            if source:
                sources[canonical] = source
        return {"values": values, "source_fields": sources}

    def _load_attribute_rows(self, task: Task) -> Dict[str, Dict[str, Any]]:
        rows: Dict[str, Dict[str, Any]] = {}
        for path in self._attribute_file_candidates(task):
            try:
                with path.open(newline="", encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        key = _row_basin_id(row)
                        if key:
                            normalized = _normalize_id(key)
                            merged = dict(rows.get(normalized) or {})
                            merged.update({field: value for field, value in row.items() if value not in (None, "")})
                            rows[normalized] = merged
            except OSError:
                continue
        return rows

    def _attribute_file_candidates(self, task: Task) -> Iterable[Path]:
        data_dir = task.config.data_config.data_dir
        if data_dir is None:
            return []
        root = Path(data_dir)
        if not root.exists():
            return []
        return sorted(root.glob("attributes/**/*.csv")) + sorted(root.glob("**/attributes*.csv"))

    def _read_basin_ids(self, task: Task) -> List[str]:
        path = self._resolve_basin_file(task)
        if path is None or not path.exists():
            return []
        return [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

    def _resolve_basin_file(self, task: Task) -> Optional[Path]:
        basin_file = task.config.data_config.basin_file
        if basin_file is None:
            return None
        return resolve_task_basin_file(task, basin_file)

    def _diagnostic_gap(
        self,
        *,
        task: Task,
        basin_file_path: Optional[Path],
        basin_ids: List[str],
        matched_ids: List[str],
        attribute_rows: Dict[str, Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        basin_file = task.config.data_config.basin_file
        if basin_file is not None and (basin_file_path is None or not basin_file_path.exists()):
            return {
                "type": "missing_basin_file",
                "severity": "high",
                "information_gain_hint": "high",
                "reason": f"Configured basin_file could not be resolved: {basin_file}",
            }
        if basin_file is not None and not basin_ids:
            return {
                "type": "empty_basin_file",
                "severity": "high",
                "information_gain_hint": "high",
                "reason": f"Configured basin_file contains no basin IDs: {basin_file_path}",
            }
        if basin_ids and attribute_rows and not matched_ids:
            return {
                "type": "unmatched_basin_ids",
                "severity": "high",
                "information_gain_hint": "high",
                "reason": "Basin IDs were read but none matched the available attribute tables.",
            }
        if basin_ids and not attribute_rows:
            return {
                "type": "missing_basin_attributes",
                "severity": "high",
                "information_gain_hint": "medium",
                "reason": "No comparable canonical basin attributes were found for this basin set.",
            }
        return None

    def _basin_signature(self, basin_ids: List[str]) -> str:
        if not basin_ids:
            return "unknown"
        content = ",".join(sorted(str(item).strip() for item in basin_ids if str(item).strip()))
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def _row_basin_id(row: Dict[str, Any]) -> str:
    for key in ("gauge_id", "basin_id", "basin", "id"):
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def _first_numeric(row: Dict[str, Any], fields: Tuple[str, ...]) -> Tuple[Optional[float], str]:
    for field in fields:
        value = row.get(field)
        if value in (None, ""):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isnan(number):
            continue
        return number, field
    return None, ""


def _normalize_id(value: Any) -> str:
    return str(value or "").strip().lower()


def _attach_profile_recommendations(profile: Dict[str, Any]) -> Dict[str, Any]:
    requirements = regime_data_requirements(profile)
    profile["regime_data_requirements"] = requirements
    profile["recommended_dynamic_inputs"] = requirements["dynamic_inputs"]
    profile["recommended_static_attributes"] = requirements["static_attributes"]
    profile["diagnostic_features"] = diagnostic_features(profile)
    return profile


def _std(values: List[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
