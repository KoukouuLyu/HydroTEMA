"""Structured scientific memory services for basin-conditioned evidence."""

import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from hydroautoscientist.artifacts import ArtifactPaths
from hydroautoscientist.domain.architecture_semantics import (
    canonical_component_token,
    physics_formula_token,
)
from hydroautoscientist.domain.task import Task
from hydroautoscientist.data.regime_data_requirements import regime_data_requirements
from hydroautoscientist.memory.experience_memory import (
    POSITIVE_FULL_NSE_FLOOR,
    outcome_label_is_success,
)
from hydroautoscientist.memory.regime_recommendations import build_regime_recommendations
from hydroautoscientist.memory.similarity import compute_hybrid_memory_similarity
from hydroautoscientist.search.memory_policy import normalize_historical_memory_mode


FULL_STAGES = {"full_run", "full_evaluated", "fine_tuned"}
PROXY_STAGES = {"proxy_5", "proxy_run", "extended_proxy_15", "extended_proxy"}


class StructuredMemoryIndexer:
    """Extract normalized, auditable index records from raw value-guided experiences."""

    def index_experiences(self, experiences: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [self.index_experience(item) for item in experiences if isinstance(item, dict)]

    def index_experience(self, experience: Dict[str, Any]) -> Dict[str, Any]:
        architecture_source = experience.get("architecture") or experience.get("architecture_signature") or {}
        architecture = normalize_architecture_signature(architecture_source)
        profile = experience.get("basin_regime_profile") if isinstance(experience.get("basin_regime_profile"), dict) else {}
        task_profile = experience.get("task_profile") if isinstance(experience.get("task_profile"), dict) else {}
        dataset = _norm(task_profile.get("dataset") or experience.get("dataset") or "unknown")
        regime = _norm(profile.get("regime_label") or "unknown")
        evidence_stage = _evidence_stage(experience)
        metrics = _metrics_from_experience(experience, evidence_stage=evidence_stage)
        source_refs = experience.get("source_refs") if isinstance(experience.get("source_refs"), dict) else {}
        artifacts = experience.get("artifacts") if isinstance(experience.get("artifacts"), dict) else {}
        run_dir = experience.get("run_dir") or source_refs.get("run_dir") or artifacts.get("run_dir")
        execution_mode = str(experience.get("execution_mode") or "unknown")
        independent_sample = bool(experience.get("independent_sample", False))
        record = {
            "experience_id": experience.get("experience_id"),
            "task_id": experience.get("task_id"),
            "dataset": dataset,
            "basin_signature": experience.get("basin_signature") or (experience.get("task_memory_context") or {}).get("basin_signature"),
            "run_profile": task_profile.get("run_profile") or experience.get("run_profile"),
            "basin_regime_profile": profile,
            "architecture_signature": architecture,
            "prototype_key": prototype_key(dataset, regime, architecture),
            "evidence_stage": evidence_stage,
            "metrics": metrics,
            "curve_features": experience.get("curve_features") or {},
            "physics_diagnostics": experience.get("physics_diagnostics") or {},
            "outcome_label": experience.get("outcome_label") or "unknown",
            "evidence_id": experience.get("evidence_id"),
            "source_evidence_id": experience.get("source_evidence_id"),
            "execution_mode": execution_mode,
            "independent_sample": independent_sample,
            "effective_config_hash": experience.get("effective_config_hash"),
            "run_dir": run_dir,
            "quality_flags": [],
            "raw_experience": experience,
        }
        if not metrics:
            record["quality_flags"].append("missing_metrics")
        if _metric(record, "NSE") is None:
            record["quality_flags"].append("missing_valid_nse")
        if not run_dir:
            record["quality_flags"].append("missing_run_provenance")
        if not independent_sample:
            record["quality_flags"].append("non_independent_evidence")
        if execution_mode in {"reused_evidence", "historical_duplicate"}:
            record["quality_flags"].append("reused_evidence")
        if _is_engineering_failure(experience):
            record["quality_flags"].append("engineering_failure")
        if not profile:
            record["quality_flags"].append("missing_basin_regime_profile")
        if (
            str(experience.get("outcome_label") or "").strip().lower() in {"successful_continuation", "successful_redesign"}
            and "executed_action" not in experience
        ):
            record["quality_flags"].append("legacy_decision_derived_label")
        return record


class PrototypeMemoryBuilder:
    """Aggregate structured records into prototype memory summaries."""

    def build(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for record in records:
            key = record.get("prototype_key")
            if key:
                groups[str(key)].append(record)
        prototypes = [self._build_one(key, items) for key, items in groups.items()]
        return sorted(prototypes, key=lambda item: (-float(item.get("recommendation_score") or 0.0), item["prototype_id"]))

    def _build_one(self, key: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        scientific_records = [item for item in records if _record_supports_scientific_summary(item)]
        full_records = [item for item in scientific_records if item.get("evidence_stage") == "full_run"]
        proxy_records = [
            item for item in scientific_records
            if item.get("evidence_stage") in {"proxy_run", "extended_proxy"}
        ]
        full_nse = [_metric(item, "NSE") for item in full_records if _metric(item, "NSE") is not None]
        successes = sum(
            1 for item in scientific_records
            if outcome_label_is_success(item.get("outcome_label"))
        )
        failure_modes = Counter(
            str(item.get("failure_reason") or (item.get("raw_experience") or {}).get("failure_reason") or "").strip()
            for item in records
        )
        failure_modes.pop("", None)
        support_count = len(scientific_records)
        success_rate = successes / max(1, support_count)
        stage_quality = min(1.0, 0.45 + 0.25 * len(full_records) + 0.05 * len(proxy_records))
        support_quality = min(1.0, math.log1p(support_count) / math.log(10))
        recommendation_score = (
            round(0.5 * success_rate + 0.3 * stage_quality + 0.2 * support_quality, 6)
            if support_count
            else 0.0
        )
        uncertainty = round(max(0.05, 1.0 - min(0.8, 0.12 * support_count + 0.18 * len(full_records))), 6)
        mean_nse = _mean(full_nse)
        best_nse = max(full_nse) if full_nse else None
        positive_full_nse = [value for value in full_nse if value >= POSITIVE_FULL_NSE_FLOOR]
        return {
            "prototype_id": key,
            "support_count": support_count,
            "raw_record_count": len(records),
            "excluded_quality_count": len(records) - support_count,
            "proxy_count": len(proxy_records),
            "full_run_count": len(full_records),
            "positive_prior_eligible": bool(positive_full_nse),
            "positive_full_run_count": len(positive_full_nse),
            "mean_nse": round(mean_nse, 6) if mean_nse is not None else None,
            "best_nse": round(best_nse, 6) if best_nse is not None else None,
            "success_rate": round(success_rate, 6),
            "proxy_full_bias": _proxy_full_bias(records),
            "common_failure_modes": [mode for mode, _ in failure_modes.most_common(3)],
            "physics_diagnostic_summary": {},
            "recommendation_strength": _strength(recommendation_score, support_count),
            "recommendation_score": recommendation_score,
            "uncertainty": uncertainty,
            "supporting_experience_ids": [
                item.get("experience_id") for item in scientific_records if item.get("experience_id")
            ],
            "excluded_experience_ids": [
                item.get("experience_id") for item in records
                if item not in scientific_records and item.get("experience_id")
            ],
        }


class MemoryEvidenceBuilder:
    """Build prompt- and report-ready Memory evidence packets."""

    def build_packet(
        self,
        *,
        task: Task,
        basin_regime_profile: Dict[str, Any],
        architecture: Dict[str, Any],
        experiences: List[Dict[str, Any]],
        current_evidence: Optional[Dict[str, Any]] = None,
        iteration: Optional[int] = None,
        write_artifact: bool = False,
        artifact_context: Optional[str] = None,
        strict: bool = False,
        historical_memory_mode: str = "enforced",
    ) -> Dict[str, Any]:
        current_evidence = current_evidence or {}
        if strict:
            self._validate_strict_basin_profile(basin_regime_profile or {})
        current_stage = _norm(
            current_evidence.get("evidence_stage")
            or current_evidence.get("run_level")
            or "query"
        )
        memory_mode = normalize_historical_memory_mode(
            historical_memory_mode,
            default="enforced",
        )
        records = StructuredMemoryIndexer().index_experiences(experiences)
        visible_profile = basin_regime_profile or {}
        if memory_mode == "label_blind":
            visible_profile = _label_blind_profile(visible_profile)
            records = [_label_blind_record(record) for record in records]

        current_record = {
            "dataset": _norm(task.config.data_config.dataset or "unknown"),
            "basin_regime_profile": visible_profile,
            "architecture_signature": normalize_architecture_signature(architecture or {}),
            "evidence_stage": current_stage,
            "curve_features": current_evidence.get("curve_features") or {},
        }
        scientific_records = [
            record for record in records if _record_supports_scientific_summary(record)
        ]
        if memory_mode == "label_blind":
            # Priors are built only from the nearest continuous basin/curve
            # evidence, not from a hard regime bucket.
            ranked_records = self._rank_records(current_record, scientific_records)
            prototype_records = [record for _, record, _ in ranked_records[:20]]
            prototypes = PrototypeMemoryBuilder().build(prototype_records)
            retrieval_scope = "continuous_basin_similarity_top20"
        else:
            prototypes = PrototypeMemoryBuilder().build(records)
            retrieval_scope = "dataset_regime_architecture"
        retrieval_matches = self._top_matches(current_record, scientific_records)
        evidence_gaps = self._evidence_gaps(
            basin_regime_profile=visible_profile,
            prototypes=prototypes,
            architecture=normalize_architecture_signature(architecture or {}),
            dataset=_norm(task.config.data_config.dataset or "unknown"),
        )

        if memory_mode == "label_blind":
            profile_label = "label_blind"
            computed_regime = "withheld"
            secondary_regimes: List[str] = []
            regime_profile_mismatch = False
            memory_regime = "withheld"
            regime_recommendations = {
                "schema_version": 1,
                "status": "disabled_in_label_blind_mode",
                "recommended_hypotheses": [],
                "avoid_or_downweight": [],
            }
            filtered_prototypes = prototypes
            incompatible_prototypes: List[Dict[str, Any]] = []
            memory_regime_requirements: Dict[str, Any] = {}
        else:
            profile_label = _task_profile_label(task)
            computed_regime = _norm((basin_regime_profile or {}).get("regime_label") or "unknown")
            secondary_regimes = list((basin_regime_profile or {}).get("secondary_regimes") or [])
            regime_profile_mismatch = _regime_profile_mismatch(
                profile_label,
                computed_regime,
                secondary_regimes,
            )
            memory_regime = _memory_regime_for_profile(
                profile_label,
                computed_regime,
                secondary_regimes,
            )
            regime_recommendations = build_regime_recommendations(
                regime_label=memory_regime,
                experiences=experiences,
            )
            filtered_prototypes, incompatible_prototypes = self._filter_regime_conflicting_prototypes(
                prototypes=prototypes,
                regime_recommendations=regime_recommendations,
                current_regime=memory_regime,
            )
            configured_requirements = (
                (basin_regime_profile or {}).get("regime_data_requirements")
                if isinstance((basin_regime_profile or {}).get("regime_data_requirements"), dict)
                else {}
            )
            memory_regime_requirements = (
                dict(configured_requirements)
                if memory_regime == computed_regime and configured_requirements
                else regime_data_requirements(
                    {**(basin_regime_profile or {}), "regime_label": memory_regime}
                )
            )
        positive_prototypes: List[Dict[str, Any]] = []
        for prototype in filtered_prototypes:
            if prototype.get("positive_prior_eligible"):
                positive_prototypes.append(prototype)
                continue
            weak = dict(prototype)
            weak["overlap_reason"] = "insufficient_positive_scientific_evidence"
            incompatible_prototypes.append(weak)
        quality_matches = self._quality_record_matches(records)
        packet = {
            "schema_version": 1,
            "historical_memory_mode": memory_mode,
            "retrieval_scope": retrieval_scope,
            "profile_label": profile_label,
            "computed_regime": computed_regime,
            "memory_regime": memory_regime,
            "secondary_regimes": secondary_regimes,
            "regime_profile_mismatch": regime_profile_mismatch,
            "regime_data_requirements": memory_regime_requirements,
            "regime_recommendations": regime_recommendations,
            "task_memory_context": {
                "dataset": task.config.data_config.dataset,
                "basin_count": (basin_regime_profile or {}).get("basin_count"),
                "basin_signature": (basin_regime_profile or {}).get("basin_signature"),
                "run_profile": profile_label,
                "computed_regime": computed_regime,
                "memory_regime": memory_regime,
                "secondary_regimes": secondary_regimes,
                "regime_profile_mismatch": regime_profile_mismatch,
            },
            "basin_regime_profile": visible_profile,
            "current_node_evidence": {
                "evidence_stage": current_stage,
                "metrics": current_evidence.get("metrics") or current_evidence.get("metric_snapshot") or {},
                "curve_features": current_evidence.get("curve_features") or {},
                "future_performance": current_evidence.get("future_performance") or {},
                "promotion": current_evidence.get("promotion") or {},
            },
            "top_prototypes": self._top_prototypes(
                positive_prototypes,
                label_blind=memory_mode == "label_blind",
            ),
            "retrieval_evidence": {
                "retrieval_scope": retrieval_scope,
                "similar_experience_count": len(retrieval_matches),
                "similar_regime_success_patterns": retrieval_matches,
                "incompatible_or_weak_matches": (incompatible_prototypes + quality_matches)[:10],
            },
            "calibration_evidence": {
                "proxy_full_pair_count": sum(1 for item in prototypes if item.get("proxy_full_bias") is not None),
                "calibration_scope": (
                    "dataset+continuous_basin_similarity+architecture_signature"
                    if memory_mode == "label_blind"
                    else "dataset+basin_regime+architecture_signature"
                ),
                "calibration_warning": None,
            },
            "meta_prior": {
                "available": bool(positive_prototypes),
                "method": "prototype_prior_v1",
                "neural_model": False,
                "architecture_prior": self._architecture_prior(
                    positive_prototypes,
                    label_blind=memory_mode == "label_blind",
                ),
                "evidence_quality": _evidence_quality(positive_prototypes, visible_profile),
                "model_version": (
                    "prototype_prior_label_blind_v1"
                    if memory_mode == "label_blind"
                    else "prototype_prior_v1"
                ),
                "training_data_cutoff": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
            },
            "evidence_gaps": evidence_gaps,
        }
        if write_artifact and task.workspace_path is not None and iteration is not None:
            context = _artifact_context(artifact_context)
            filename = f"memory_evidence_packet_{context}" if context else "memory_evidence_packet"
            artifact_path = ArtifactPaths.for_task(Path(task.workspace_path)).debug_latest_path(filename)
            packet["artifact_path"] = str(Path("debug") / "latest" / artifact_path.name).replace("\\", "/")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
        return packet

    def _validate_strict_basin_profile(self, basin_regime_profile: Dict[str, Any]) -> None:
        gaps = [
            gap
            for gap in basin_regime_profile.get("evidence_gaps") or []
            if isinstance(gap, dict)
        ]
        blocking = [
            str(gap.get("type") or "unknown_memory_gap")
            for gap in gaps
            if str(gap.get("type") or "") in {
                "missing_basin_file",
                "empty_basin_file",
                "missing_basin_attributes",
                "unmatched_basin_ids",
            }
        ]
        if blocking:
            raise ValueError(f"invalid basin-conditioned memory evidence: {blocking[0]}")
        if int(basin_regime_profile.get("basin_count") or 0) <= 0:
            raise ValueError("invalid basin-conditioned memory evidence: empty_basin_file")
        if not basin_regime_profile.get("attribute_summary"):
            raise ValueError("invalid basin-conditioned memory evidence: missing_basin_attributes")

    def _rank_records(
        self,
        current_record: Dict[str, Any],
        records: List[Dict[str, Any]],
    ) -> List[tuple[float, Dict[str, Any], Dict[str, Any]]]:
        scored = []
        for record in records:
            similarity = compute_hybrid_memory_similarity(current_record, record)
            scored.append((float(similarity.get("score") or 0.0), record, similarity))
        return sorted(
            scored,
            key=lambda item: (
                -item[0],
                str(item[1].get("experience_id") or ""),
            ),
        )

    def _top_matches(self, current_record: Dict[str, Any], records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        matches = []
        for score, record, similarity in self._rank_records(current_record, records)[:5]:
            matches.append(
                {
                    "experience_id": record.get("experience_id"),
                    "similarity": round(score, 6),
                    "normalization_denominator": similarity.get("normalization_denominator"),
                    "similarity_components": similarity.get("components") or {},
                    "evidence_stage": record.get("evidence_stage"),
                    "metrics": record.get("metrics") or {},
                    "outcome_label": record.get("outcome_label"),
                }
            )
        return matches

    def _quality_record_matches(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        matches = []
        for record in records:
            if _record_supports_scientific_summary(record):
                continue
            matches.append(
                {
                    "record_type": "quality_evidence",
                    "experience_id": record.get("experience_id"),
                    "prototype_id": record.get("prototype_key"),
                    "evidence_stage": record.get("evidence_stage"),
                    "metrics": record.get("metrics") or {},
                    "quality_flags": list(record.get("quality_flags") or []),
                    "overlap_reason": "non_scientific_or_non_independent_evidence",
                }
            )
        return matches[:5]

    def _top_prototypes(
        self,
        prototypes: List[Dict[str, Any]],
        *,
        label_blind: bool = False,
    ) -> List[Dict[str, Any]]:
        return [
            {
                "prototype_id": (
                    _label_blind_prototype_id(str(prototype.get("prototype_id") or ""))
                    if label_blind
                    else prototype.get("prototype_id")
                ),
                "support_count": prototype.get("support_count", 0),
                "proxy_count": prototype.get("proxy_count", 0),
                "full_run_count": prototype.get("full_run_count", 0),
                "excluded_quality_count": prototype.get("excluded_quality_count", 0),
                "best_nse": prototype.get("best_nse"),
                "mean_nse": prototype.get("mean_nse"),
                "recommendation_score": prototype.get("recommendation_score"),
                "uncertainty": prototype.get("uncertainty"),
                "supporting_experience_ids": prototype.get("supporting_experience_ids") or [],
                "regime_negative_overlap": prototype.get("regime_negative_overlap", False),
            }
            for prototype in prototypes[:5]
        ]

    def _architecture_prior(
        self,
        prototypes: List[Dict[str, Any]],
        *,
        label_blind: bool = False,
    ) -> List[Dict[str, Any]]:
        priors = []
        for prototype in prototypes[:5]:
            architecture = architecture_from_prototype_id(
                str(prototype.get("prototype_id") or "")
            )
            if label_blind:
                architecture.pop("dataset", None)
                architecture.pop("regime_label", None)
            priors.append(
                {
                    "architecture": architecture,
                    "prior_score": prototype.get("recommendation_score"),
                    "predicted_full_nse": prototype.get("best_nse") if prototype.get("best_nse") is not None else prototype.get("mean_nse"),
                    "uncertainty": prototype.get("uncertainty"),
                    "support_count": prototype.get("support_count", 0),
                    "supporting_prototypes": [prototype.get("prototype_id")],
                    "nearest_regime_examples": prototype.get("supporting_experience_ids") or [],
                    "regime_negative_overlap": prototype.get("regime_negative_overlap", False),
                }
            )
        return priors

    def _filter_regime_conflicting_prototypes(
        self,
        *,
        prototypes: List[Dict[str, Any]],
        regime_recommendations: Dict[str, Any],
        current_regime: str,
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        avoid = [
            item
            for item in regime_recommendations.get("avoid_or_downweight") or []
            if isinstance(item, dict)
        ]
        blocked_signatures = {
            str(item.get("architecture_signature") or "").strip()
            for item in avoid
            if str(item.get("architecture_signature") or "").strip()
            and _avoid_item_blocks_positive_prior(item)
        }
        blocked_modules = {
            canonical_component_token(item.get("module") or "")
            for item in avoid
            if str(item.get("module") or "").strip()
            and _avoid_item_blocks_positive_prior(item)
        }
        filtered: List[Dict[str, Any]] = []
        incompatible: List[Dict[str, Any]] = []
        for prototype in prototypes:
            prototype_id = str(prototype.get("prototype_id") or "")
            architecture = architecture_from_prototype_id(prototype_id)
            signature = "|".join(
                architecture.get(key, "none")
                for key in ("architecture_family", "data_driven_backbone", "conceptual_module", "coupling_strategy")
            )
            conceptual = canonical_component_token(architecture.get("conceptual_module") or "")
            copy = dict(prototype)
            if signature in blocked_signatures:
                copy["regime_negative_overlap"] = True
                copy["overlap_reason"] = "current_regime_downweight_exact_signature"
                incompatible.append(copy)
                continue
            if conceptual in blocked_modules and architecture.get("regime_label") != current_regime:
                copy["regime_negative_overlap"] = True
                copy["overlap_reason"] = "current_regime_downweight_same_module"
                copy["recommendation_score"] = round(float(copy.get("recommendation_score") or 0.0) * 0.4, 6)
                incompatible.append(copy)
                continue
            filtered.append(copy)
        filtered = sorted(
            filtered,
            key=lambda item: (-float(item.get("recommendation_score") or 0.0), item.get("prototype_id") or ""),
        )
        return filtered, incompatible[:5]

    def _evidence_gaps(
        self,
        *,
        basin_regime_profile: Dict[str, Any],
        prototypes: List[Dict[str, Any]],
        architecture: Dict[str, Any],
        dataset: str,
    ) -> List[Dict[str, Any]]:
        gaps = list(basin_regime_profile.get("evidence_gaps") or [])
        regime = _norm(basin_regime_profile.get("regime_label") or "unknown")
        key = prototype_key(dataset, regime, architecture)
        matching = [prototype for prototype in prototypes if prototype.get("prototype_id") == key]
        if not matching:
            gaps.append(
                {
                    "type": "missing_prototype_records",
                    "scope": key,
                    "severity": "medium",
                    "information_gain_hint": "high",
                    "reason": "No historical records exist for this regime-architecture prototype.",
                }
            )
        elif int(matching[0].get("full_run_count") or 0) == 0:
            gaps.append(
                {
                    "type": "insufficient_full_run_records",
                    "scope": key,
                    "severity": "medium",
                    "information_gain_hint": "high",
                    "reason": "No full-run records exist for this regime-architecture prototype, but proxy evidence exists.",
                }
            )
        return gaps


def _label_blind_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Retain continuous descriptors while withholding categorical labels."""

    withheld = {
        "regime_label",
        "secondary_regimes",
        "regime_confidence",
        "regime_data_requirements",
        "manual_regime",
        "context_cluster",
        "response_cluster",
        "basin_cluster",
    }
    return {
        key: value
        for key, value in dict(profile or {}).items()
        if key not in withheld
    }


def _label_blind_record(record: Dict[str, Any]) -> Dict[str, Any]:
    scrubbed = dict(record or {})
    profile = _label_blind_profile(
        scrubbed.get("basin_regime_profile")
        if isinstance(scrubbed.get("basin_regime_profile"), dict)
        else {}
    )
    architecture = scrubbed.get("architecture_signature") or {}
    scrubbed["basin_regime_profile"] = profile
    scrubbed["prototype_key"] = prototype_key(
        str(scrubbed.get("dataset") or "unknown"),
        "label_blind",
        architecture if isinstance(architecture, dict) else {},
    )
    return scrubbed


def normalize_architecture_signature(source: Dict[str, Any]) -> Dict[str, str]:
    body = source.get("architecture") if isinstance(source, dict) and isinstance(source.get("architecture"), dict) else source
    body = body if isinstance(body, dict) else {}
    coupling = body.get("coupling") if isinstance(body.get("coupling"), dict) else {}
    data_driven = body.get("data_driven_model") if isinstance(body.get("data_driven_model"), dict) else {}
    conceptual = body.get("conceptual_model") if isinstance(body.get("conceptual_model"), dict) else {}
    physics = body.get("physics_module") if isinstance(body.get("physics_module"), dict) else {}
    physics_value = body.get("physics_module_type")
    if not physics_value and physics and physics.get("enabled") is not False:
        physics_value = physics.get("module_type") or physics.get("model_type")
    if not physics_value and not isinstance(body.get("physics_module"), dict):
        physics_value = body.get("physics_module")
    coupling_object = body.get("coupling_object") or coupling.get("object")
    coupling_constraint_type = (
        body.get("coupling_constraint_type")
        or body.get("constraint_type")
        or coupling.get("constraint_type")
    )
    physics_formula = body.get("physics_formula") or physics_formula_token(
        physics_value or physics,
        coupling_object,
        coupling_constraint_type,
    )
    coupling_constraint = _component_norm(coupling_constraint_type or "none")
    return {
        "architecture_family": _component_norm(body.get("architecture_family") or body.get("architecture_type") or body.get("type") or "none"),
        "data_driven_backbone": _component_norm(body.get("data_driven_backbone") or data_driven.get("model_type") or "none"),
        "conceptual_module": _component_norm(body.get("conceptual_module") or conceptual.get("model_type") or "none"),
        "coupling_strategy": _component_norm(body.get("coupling_strategy") or coupling.get("strategy") or "none"),
        "coupling_level": _component_norm(body.get("coupling_level") or coupling.get("level") or "none"),
        "coupling_object": _component_norm(coupling_object or "none"),
        "physics_module_type": _component_norm(physics_value or "none"),
        "physics_formula": _component_norm(physics_formula or "none"),
        "coupling_constraint_type": coupling_constraint,
        "constraint_type": coupling_constraint,
    }


def _avoid_item_blocks_positive_prior(item: Dict[str, Any]) -> bool:
    if item.get("mean_full_nse") is not None:
        try:
            return float(item.get("mean_full_nse")) < 0.0
        except (TypeError, ValueError):
            return False
    if item.get("mean_proxy_nse") is not None:
        try:
            return float(item.get("mean_proxy_nse")) < 0.2
        except (TypeError, ValueError):
            return False
    return False


def prototype_key(dataset: str, regime: str, architecture: Dict[str, Any]) -> str:
    signature = normalize_architecture_signature(architecture)
    parts = [
        _norm(dataset or "unknown"),
        _norm(regime or "unknown"),
        signature["architecture_family"],
        signature["data_driven_backbone"],
        signature["conceptual_module"],
        signature["physics_formula"],
        signature["coupling_strategy"],
        signature["coupling_level"],
        signature["coupling_object"],
        signature["physics_module_type"],
        signature["coupling_constraint_type"],
    ]
    return "|".join(parts)


def architecture_from_prototype_id(prototype_id: str) -> Dict[str, str]:
    parts = (prototype_id or "").split("|")
    if len(parts) <= 8:
        while len(parts) < 8:
            parts.append("none")
        physics_formula = physics_formula_token(parts[6], None, parts[7]) or "none"
        return {
            "dataset": parts[0],
            "regime_label": parts[1],
            "architecture_family": parts[2],
            "data_driven_backbone": parts[3],
            "conceptual_module": parts[4],
            "coupling_strategy": parts[5],
            "coupling_level": "none",
            "coupling_object": "none",
            "physics_module_type": parts[6],
            "physics_formula": physics_formula,
            "coupling_constraint_type": parts[7],
            "constraint_type": parts[7],
        }
    while len(parts) < 11:
        parts.append("none")
    return {
        "dataset": parts[0],
        "regime_label": parts[1],
        "architecture_family": parts[2],
        "data_driven_backbone": parts[3],
        "conceptual_module": parts[4],
        "physics_formula": parts[5],
        "coupling_strategy": parts[6],
        "coupling_level": parts[7],
        "coupling_object": parts[8],
        "physics_module_type": parts[9],
        "coupling_constraint_type": parts[10],
        "constraint_type": parts[10],
    }


def _label_blind_prototype_id(prototype_id: str) -> str:
    architecture = architecture_from_prototype_id(prototype_id)
    return "|".join(
        [
            "label_blind",
            architecture.get("architecture_family", "none"),
            architecture.get("data_driven_backbone", "none"),
            architecture.get("conceptual_module", "none"),
            architecture.get("physics_formula", "none"),
            architecture.get("coupling_strategy", "none"),
            architecture.get("coupling_level", "none"),
            architecture.get("coupling_object", "none"),
            architecture.get("physics_module_type", "none"),
            architecture.get("coupling_constraint_type", "none"),
        ]
    )


def _evidence_stage(experience: Dict[str, Any]) -> str:
    stage = _norm(experience.get("budget_stage") or experience.get("evidence_stage") or experience.get("run_level"))
    if stage in FULL_STAGES:
        return "full_run"
    if stage == "extended_proxy_15":
        return "extended_proxy"
    if stage in PROXY_STAGES:
        return "proxy_run"
    if "static" in stage:
        return "static_check"
    return stage or "unknown"


def _metrics_from_experience(experience: Dict[str, Any], *, evidence_stage: str) -> Dict[str, Any]:
    if evidence_stage == "full_run":
        metrics = (
            experience.get("final_outcome")
            or (experience.get("evaluation") or {}).get("metrics")
            or experience.get("metrics")
            or {}
        )
    else:
        metrics = experience.get("early_evidence") or experience.get("metric_snapshot") or experience.get("metrics") or {}
    return metrics if isinstance(metrics, dict) else {}


def _metric(record: Dict[str, Any], name: str) -> Optional[float]:
    value = (record.get("metrics") or {}).get(name)
    if value is None:
        value = (record.get("metrics") or {}).get(name.upper())
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _record_supports_scientific_summary(record: Dict[str, Any]) -> bool:
    flags = set(record.get("quality_flags") or [])
    return not flags.intersection(
        {
            "missing_valid_nse",
            "missing_run_provenance",
            "non_independent_evidence",
            "reused_evidence",
            "engineering_failure",
            "legacy_decision_derived_label",
        }
    )


def _is_engineering_failure(experience: Dict[str, Any]) -> bool:
    failure = experience.get("failure") if isinstance(experience.get("failure"), dict) else {}
    category = str(failure.get("category") or experience.get("failure_category") or "").strip().lower()
    label = str(experience.get("outcome_label") or "").strip().lower()
    return category in {"engineering", "infrastructure", "configuration"} or label in {
        "engineering_failed",
        "training_failed",
        "execution_failed",
    }


def _proxy_full_bias(records: List[Dict[str, Any]]) -> Optional[float]:
    errors = []
    for record in records:
        raw = record.get("raw_experience") or {}
        future = raw.get("future_performance") if isinstance(raw.get("future_performance"), dict) else {}
        actual = _metric(record, "NSE")
        predicted = future.get("predicted_full_nse")
        if actual is None or predicted is None or record.get("evidence_stage") != "full_run":
            continue
        try:
            errors.append(float(actual) - float(predicted))
        except (TypeError, ValueError):
            continue
    mean = _mean(errors)
    return round(mean, 6) if mean is not None else None


def _mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _strength(score: float, support_count: int) -> str:
    if support_count < 2:
        return "weak"
    if score >= 0.7:
        return "strong"
    if score >= 0.45:
        return "medium"
    return "weak"


def _evidence_quality(prototypes: List[Dict[str, Any]], basin_profile: Dict[str, Any]) -> str:
    coverage = basin_profile.get("attribute_coverage") if isinstance(basin_profile.get("attribute_coverage"), dict) else {}
    mean_coverage = _mean([float(value) for value in coverage.values()]) if coverage else 0.0
    support = sum(int(item.get("support_count") or 0) for item in prototypes)
    full = sum(int(item.get("full_run_count") or 0) for item in prototypes)
    if support >= 5 and full >= 2 and (mean_coverage or 0.0) >= 0.7:
        return "high"
    if support >= 1 and (mean_coverage or 0.0) >= 0.3:
        return "medium"
    return "low"


def _norm(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    return text or "none"


def _component_norm(value: Any) -> str:
    return canonical_component_token(value) or "none"


def _task_profile_label(task: Task) -> Optional[str]:
    constraints = task.config.constraints or {}
    profile = constraints.get("run_profile")
    if profile in (None, ""):
        return None
    return _norm(profile)


def _regime_profile_mismatch(
    profile_label: Optional[str],
    computed_regime: str,
    secondary_regimes: Optional[List[str]] = None,
) -> bool:
    expected = _regime_from_profile_label(profile_label)
    if expected is None:
        return False
    computed = _norm(computed_regime or "unknown")
    secondary = {_norm(regime) for regime in list(secondary_regimes or [])}
    if expected == "flashy" and expected in secondary:
        return False
    return computed not in {"none", "unknown"} and expected != computed


def _memory_regime_for_profile(
    profile_label: Optional[str],
    computed_regime: str,
    secondary_regimes: Optional[List[str]] = None,
) -> str:
    computed = _norm(computed_regime or "unknown")
    expected = _regime_from_profile_label(profile_label)
    if expected is None:
        return computed
    available = {computed, *(_norm(regime) for regime in list(secondary_regimes or []))}
    if expected in available:
        return expected
    return computed


def _regime_from_profile_label(profile_label: Optional[str]) -> Optional[str]:
    if not profile_label:
        return None
    text = _norm(profile_label)
    for regime in ("semi_humid", "flashy", "humid", "arid", "snow", "mixed"):
        if text == regime or text.endswith(f"_{regime}") or f"_{regime}_" in text:
            return regime
    return None


def _artifact_context(value: Optional[str]) -> str:
    text = str(value or "").strip().lower()
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in text).strip("_")
