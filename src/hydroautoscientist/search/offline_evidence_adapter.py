"""Adapt Parent-only HAS and temporal-SHAP evidence for R1 ranking.

The adapter is deliberately narrow: it consumes explicit
``diagnosis_validation`` evidence and already-produced SHAP artifacts, then
returns the score maps required by :mod:`offline_abcd_ranking`.  It never
reads Child results, trains a model, calls Planner, or applies a module.
SHAP remains a diagnostic input/time-window signal rather than a causal or
automatic module-selection answer.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence

from hydroautoscientist.search.intervention_bridge import (
    INTERVENTION_TARGET_TO_FUNCTIONAL_FAMILIES,
)
from hydroautoscientist.search.offline_abcd_ranking import (
    NO_OP_ID,
    CandidateSpec,
    RankingContext,
    canonical_sha256,
)


SHAP_PERMUTATION_LEVEL = "variable_time_semantics"
SHAP_METHOD = "grouped_permutation_shap_v1"
HAS_SCORE_RULE_VERSION = "parent_quantified_evidence_complement_noop_v1"
SHAP_SCORE_RULE_VERSION = "grouped_hydrologic_absolute_share_v1"
SAFE_TEST_ACCESS = {False, "forbidden", "forbidden_by_runner"}
VALIDATION_PERIODS = {"validation", "validation_only", "diagnosis_validation"}
SHAP_SCENARIOS = ("peak", "recession", "normal", "low_flow")
HORIZONS = ("recent_1_3d", "medium_4_30d", "long_31_180d")

PRECIP_TOKENS = ("precip", "rain", "prcp")
ENERGY_TOKENS = (
    "evap",
    "pet",
    "solar",
    "srad",
    "temperature",
    "tmax",
    "tmin",
    "dewpoint",
    "vapor",
    "vp(",
)
SNOW_TOKENS = ("snow", "swe")


@dataclass(frozen=True)
class ShapArtifact:
    """One completed Parent SHAP artifact plus externally computed provenance."""

    report: Mapping[str, Any]
    source_sha256: str
    permutation_level: str = ""
    permutation_sha256: str = ""


def _reject_post_outcome(value: Any, path: tuple[str, ...] = ()) -> None:
    """Reject posterior fields before using any evidence for a ranking."""

    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            name = "".join(ch for ch in str(raw_key).lower() if ch.isalnum())
            if name == "testaccess":
                if item not in SAFE_TEST_ACCESS:
                    raise ValueError("evidence has unsafe test access")
            elif name == "outcomeblind":
                if item is not True:
                    raise ValueError("evidence must be outcome_blind=true")
            elif name == "childoutcomesincluded":
                if item is not False:
                    raise ValueError("evidence includes Child outcomes")
            elif (
                "outcome" in name
                or "childoutcome" in name
                or "deltanse" in name
                or ("endpoint" in name and ("outcome" in name or "delta" in name))
            ):
                raise ValueError(f"post-outcome evidence field at {'.'.join((*path, str(raw_key)))}")
            if name in {"period", "datasplit", "split", "partition"} and isinstance(item, str):
                if item.lower() in {"test", "sealed_test"}:
                    raise ValueError("evidence accesses sealed_test")
            _reject_post_outcome(item, (*path, str(raw_key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_post_outcome(item, (*path, str(index)))
    elif isinstance(value, str) and value.lower() == "sealed_test":
        raise ValueError("evidence contains sealed_test")


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    # DefectContext is a deliberate, explicit supported model type; no generic
    # object reflection is used for arbitrary evidence objects.
    try:
        from hydroautoscientist.search.contracts import DefectContext
    except ImportError:  # pragma: no cover - package import is required in use
        DefectContext = ()  # type: ignore[assignment]
    if DefectContext and isinstance(value, DefectContext):
        return value.model_dump(mode="python")
    raise TypeError(f"{label} must be a Mapping or DefectContext")


def _finite(value: Any, label: str, default: float | None = None) -> float:
    if value is None and default is not None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite") from exc
    if number != number or number in {float("inf"), float("-inf")}:
        raise ValueError(f"{label} must be finite")
    return number


def _sha256(value: Any, label: str) -> str:
    result = str(value)
    if re.fullmatch(r"[0-9a-f]{64}", result) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return result


def _candidate_rows(
    candidates: Sequence[CandidateSpec | Mapping[str, Any]], parent_hash: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for value in candidates:
        _reject_post_outcome(value)
        raw = value.__dict__ if isinstance(value, CandidateSpec) else value
        if not isinstance(raw, Mapping):
            raise TypeError("candidate must be CandidateSpec or Mapping")
        candidate_id = str(raw.get("candidate_graph_id", ""))
        graph_hash = str(raw.get("candidate_graph_hash", ""))
        canonical_graph_hash = str(raw.get("canonical_graph_hash", ""))
        if graph_hash and canonical_graph_hash and graph_hash != canonical_graph_hash:
            raise ValueError(f"candidate {candidate_id} has conflicting graph hashes")
        graph_hash = graph_hash or canonical_graph_hash
        candidate_parent = str(raw.get("parent_graph_hash", parent_hash))
        kind = raw.get("candidate_kind")
        is_noop = bool(raw.get("is_noop", kind == "no_op" or candidate_id == NO_OP_ID))
        family = str(raw.get("action_family", ""))
        if not candidate_id or candidate_parent != parent_hash:
            raise ValueError("candidate ID and Parent hash are required")
        if candidate_id == NO_OP_ID or is_noop:
            if kind not in {None, "no_op"}:
                raise ValueError("retain_parent must have candidate_kind=no_op")
            if (candidate_id, graph_hash, family, is_noop) != (NO_OP_ID, parent_hash, NO_OP_ID, True):
                raise ValueError("retain_parent must use the Parent hash and family")
            is_noop = True
        elif kind not in {None, "child"} or not graph_hash or not family or graph_hash == parent_hash:
            raise ValueError(f"real candidate {candidate_id} requires graph hash and action family")
        rows.append({"candidate_graph_id": candidate_id, "candidate_graph_hash": graph_hash,
                     "parent_graph_hash": candidate_parent, "action_family": family,
                     "is_noop": is_noop})
    ids = [row["candidate_graph_id"] for row in rows]
    if not rows or len(ids) != len(set(ids)) or sum(row["is_noop"] for row in rows) != 1:
        raise ValueError("candidate pool requires unique IDs and exactly one retain_parent")
    hashes = [row["candidate_graph_hash"] for row in rows if not row["is_noop"]]
    if len(hashes) != len(set(hashes)):
        raise ValueError("real Child graph hashes must be unique")
    return sorted(rows, key=lambda row: row["candidate_graph_id"])


def _parent_evidence(value: Mapping[str, Any]) -> Mapping[str, Any]:
    _reject_post_outcome(value)
    if value.get("period") != "diagnosis_validation":
        raise ValueError("Parent evidence must be diagnosis_validation")
    if value.get("test_access") is not False:
        raise ValueError("Parent evidence requires test_access=false")
    if value.get("child_outcomes_included") is not False:
        raise ValueError("Parent evidence requires child_outcomes_included=false")
    if value.get("outcome_blind") is not True:
        raise ValueError("Parent evidence requires outcome_blind=true")
    if not str(value.get("parent_graph_hash") or ""):
        raise ValueError("Parent evidence requires parent_graph_hash")
    if not isinstance(value.get("source_sha256"), Mapping) or not value["source_sha256"]:
        raise ValueError("Parent evidence requires source_sha256 provenance")
    for key, digest in value["source_sha256"].items():
        _sha256(digest, f"source_sha256[{key}]")
    return value


def _family(target: Any, candidate_families: set[str]) -> str | None:
    token = str(target or "").strip()
    if token in candidate_families:
        return token
    families = INTERVENTION_TARGET_TO_FUNCTIONAL_FAMILIES.get(token, ())
    return families[0] if len(families) == 1 else None


def build_has_candidate_scores(
    parent_evidence: Mapping[str, Any],
    candidates: Sequence[CandidateSpec | Mapping[str, Any]],
) -> dict[str, float]:
    """Score quantified Parent evidence, not an unweighted target shortlist.

    Numeric scores come from hypothesis confidence or failure-attribution
    confidence times target priority.  The explicit no-op score is the
    complement of the strongest action score, so weak evidence favors
    retaining the Parent.
    """

    evidence = _parent_evidence(parent_evidence)
    parent = evidence.get("defect_context")
    if parent is None:
        raise ValueError("Parent evidence requires defect_context")
    defect = _mapping(parent, "defect_context")
    rows = _candidate_rows(candidates, str(evidence["parent_graph_hash"]))
    families = {row["action_family"] for row in rows if not row["is_noop"]}
    family_scores: dict[str, float] = {}

    for hypothesis in defect.get("mechanism_hypotheses", ()) or ():
        if not isinstance(hypothesis, Mapping):
            raise ValueError("mechanism_hypotheses must contain mappings")
        confidence = _finite(hypothesis.get("confidence"), "hypothesis confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("hypothesis confidence must be in [0, 1]")
        for target in hypothesis.get("functional_targets", ()) or ():
            family = _family(target, families)
            if family:
                family_scores[family] = max(family_scores.get(family, 0.0), confidence)

    attribution = evidence.get("failure_attribution") or {}
    if attribution and not isinstance(attribution, Mapping):
        raise ValueError("failure_attribution must be a Mapping")
    global_confidence = _finite(attribution.get("confidence"), "attribution confidence", 0.0)
    if not 0.0 <= global_confidence <= 1.0:
        raise ValueError("attribution confidence must be in [0, 1]")
    for item in attribution.get("intervention_targets", ()) or ():
        if not isinstance(item, Mapping):
            raise ValueError("intervention_targets must contain mappings")
        family = _family(item.get("target"), families)
        if not family:
            continue
        priority = _finite(item.get("priority"), "intervention priority", 0.0)
        if not 0.0 <= priority <= 1.0:
            raise ValueError("intervention priority must be in [0, 1]")
        family_scores[family] = max(family_scores.get(family, 0.0), global_confidence * priority)

    matched = {family: min(1.0, max(0.0, score)) for family, score in family_scores.items()
               if family in families and score > 0.0}
    result = {
        row["candidate_graph_id"]: matched.get(row["action_family"], 0.0)
        for row in rows
        if not row["is_noop"]
    }
    result[NO_OP_ID] = 1.0 - max(result.values(), default=0.0)
    return result


def _artifact(value: ShapArtifact | Mapping[str, Any], *, shuffled: bool) -> ShapArtifact:
    _reject_post_outcome(value)
    if isinstance(value, ShapArtifact):
        artifact = value
    elif isinstance(value, Mapping):
        report = value.get("report")
        provenance = value.get("provenance") or {}
        if not isinstance(report, Mapping) or not isinstance(provenance, Mapping):
            raise ValueError("SHAP artifact requires report and provenance mappings")
        artifact = ShapArtifact(
            report=report,
            source_sha256=str(value.get("source_sha256", "")),
            permutation_level=str(value.get("permutation_level", provenance.get("permutation_level", ""))),
            permutation_sha256=str(value.get("permutation_sha256", provenance.get("permutation_sha256", ""))),
        )
    else:
        raise TypeError("SHAP artifact must be ShapArtifact or Mapping")
    source_sha256 = _sha256(
        artifact.source_sha256,
        "SHAP artifact source_sha256",
    )
    report = artifact.report
    _reject_post_outcome(report)
    if report.get("status") != "completed" or report.get("period") not in VALIDATION_PERIODS:
        raise ValueError("SHAP artifact is not a completed validation report")
    if report.get("test_access") not in SAFE_TEST_ACCESS:
        raise ValueError("SHAP artifact has unsafe test access")
    if report.get("inference_only") is not True or report.get("training_started") is not False:
        raise ValueError("SHAP artifact must be inference-only and not trained")
    aggregate = report.get("aggregate")
    if not isinstance(aggregate, Mapping) or aggregate.get("method") != SHAP_METHOD:
        raise ValueError("SHAP aggregate method is not grouped_permutation_shap_v1")
    scenarios = aggregate.get("scenarios")
    if not isinstance(scenarios, Mapping) or set(scenarios) != set(SHAP_SCENARIOS):
        raise ValueError("SHAP artifact must contain all four scenarios")
    if shuffled and artifact.permutation_level != SHAP_PERMUTATION_LEVEL:
        raise ValueError("shuffled SHAP requires variable_time_semantics")
    permutation_sha256 = (
        _sha256(artifact.permutation_sha256, "permutation_sha256")
        if shuffled
        else artifact.permutation_sha256
    )
    return ShapArtifact(
        report=artifact.report,
        source_sha256=source_sha256,
        permutation_level=artifact.permutation_level,
        permutation_sha256=permutation_sha256,
    )


def _variable_category(variable: Any) -> str:
    normalized = str(variable or "").strip().lower()
    if any(token in normalized for token in SNOW_TOKENS):
        return "snow"
    if any(token in normalized for token in PRECIP_TOKENS):
        return "precipitation"
    if any(token in normalized for token in ENERGY_TOKENS):
        return "energy"
    return "other"


def _signal(
    scenarios: Mapping[str, Any],
    scenario: str,
    category: str,
    horizons: set[str],
) -> float:
    row = scenarios.get(scenario)
    if not isinstance(row, Mapping) or not isinstance(row.get("groups"), Sequence):
        raise ValueError(f"SHAP scenario {scenario} is incomplete")
    total = 0.0
    for group in row["groups"]:
        if not isinstance(group, Mapping):
            raise ValueError("SHAP groups must contain mappings")
        if (
            _variable_category(group.get("variable")) == category
            and str(group.get("horizon")) in horizons
        ):
            value = _finite(
                group.get("mean_abs_attribution"),
                "mean_abs_attribution",
            )
            if value < 0.0:
                raise ValueError("mean_abs_attribution must be non-negative")
            total += value
    return total


def _total_abs_attribution(scenarios: Mapping[str, Any]) -> float:
    total = 0.0
    for scenario in SHAP_SCENARIOS:
        row = scenarios.get(scenario)
        if not isinstance(row, Mapping) or not isinstance(row.get("groups"), Sequence):
            raise ValueError(f"SHAP scenario {scenario} is incomplete")
        for group in row["groups"]:
            if not isinstance(group, Mapping):
                raise ValueError("SHAP groups must contain mappings")
            value = _finite(
                group.get("mean_abs_attribution"),
                "mean_abs_attribution",
            )
            if value < 0.0:
                raise ValueError("mean_abs_attribution must be non-negative")
            total += value
    return total


def _family_shap_scores(artifact: ShapArtifact) -> dict[str, float]:
    scenarios = artifact.report["aggregate"]["scenarios"]
    peak_precip_recent = _signal(
        scenarios, "peak", "precipitation", {"recent_1_3d"}
    )
    peak_energy_recent = _signal(scenarios, "peak", "energy", {"recent_1_3d"})
    peak_snow = _signal(scenarios, "peak", "snow", set(HORIZONS))
    recession_energy = _signal(
        scenarios, "recession", "energy", {"medium_4_30d", "long_31_180d"}
    )
    low_energy_long = _signal(scenarios, "low_flow", "energy", {"long_31_180d"})
    normal_energy_medium = _signal(
        scenarios, "normal", "energy", {"medium_4_30d"}
    )
    normal_precip_medium = _signal(
        scenarios, "normal", "precipitation", {"medium_4_30d"}
    )
    normal_precip_recent = _signal(
        scenarios, "normal", "precipitation", {"recent_1_3d"}
    )
    raw = {
        "adjust_routing_lag": peak_precip_recent + 0.5 * peak_energy_recent,
        "strengthen_slow_flow_representation": recession_energy + 0.5 * low_energy_long,
        "represent_snow_accumulation_melt": peak_snow + 0.5 * peak_energy_recent,
        "strengthen_intermittency_representation": peak_precip_recent + normal_precip_recent + 0.5 * normal_precip_medium,
        "modify_runoff_partition_storage": normal_energy_medium + low_energy_long + normal_precip_medium,
    }
    total_abs = _total_abs_attribution(scenarios)
    return {
        family: score / total_abs if total_abs > 0.0 else 0.0
        for family, score in raw.items()
    }


def _shap_scores(
    artifact: ShapArtifact | Mapping[str, Any],
    candidates: Sequence[CandidateSpec | Mapping[str, Any]],
    *,
    shuffled: bool,
    parent_hash: str,
) -> dict[str, float]:
    """Project the frozen hydrologic rule as total absolute-attribution shares."""

    report = _artifact(artifact, shuffled=shuffled)
    rows = _candidate_rows(candidates, parent_hash)
    families = _family_shap_scores(report)
    result = {
        row["candidate_graph_id"]: max(
            0.0,
            families.get(row["action_family"], 0.0),
        )
        for row in rows
        if not row["is_noop"]
    }
    result[NO_OP_ID] = 0.0
    return result


def build_real_shap_candidate_scores(
    artifact: ShapArtifact | Mapping[str, Any],
    candidates: Sequence[CandidateSpec | Mapping[str, Any]],
    *,
    parent_graph_hash: str,
) -> dict[str, float]:
    return _shap_scores(artifact, candidates, shuffled=False, parent_hash=parent_graph_hash)


def build_shuffled_shap_candidate_scores(
    artifact: ShapArtifact | Mapping[str, Any],
    candidates: Sequence[CandidateSpec | Mapping[str, Any]],
    *,
    parent_graph_hash: str,
) -> dict[str, float]:
    """Consume upstream variable/time-semantic shuffling; never shuffle scores here."""

    return _shap_scores(artifact, candidates, shuffled=True, parent_hash=parent_graph_hash)


def build_ranking_context(
    *,
    context_id: str,
    basin_id: str,
    seed: int | str,
    parent_graph_hash: str,
    parent_evidence: Mapping[str, Any],
    candidates: Sequence[CandidateSpec | Mapping[str, Any]],
    real_shap: ShapArtifact | Mapping[str, Any],
    shuffled_shap: ShapArtifact | Mapping[str, Any],
) -> RankingContext:
    """Convert one explicit Parent diagnosis and two SHAP artifacts to R1 input."""

    evidence = dict(_parent_evidence(parent_evidence))
    if str(evidence.get("parent_graph_hash")) != str(parent_graph_hash):
        raise ValueError("Parent evidence graph hash does not match context")
    rows = _candidate_rows(candidates, parent_graph_hash)
    has_scores = build_has_candidate_scores(evidence, rows)
    real_scores = build_real_shap_candidate_scores(real_shap, rows, parent_graph_hash=parent_graph_hash)
    shuffled_scores = build_shuffled_shap_candidate_scores(shuffled_shap, rows, parent_graph_hash=parent_graph_hash)
    real_artifact, shuffled_artifact = _artifact(real_shap, shuffled=False), _artifact(shuffled_shap, shuffled=True)
    source_sha256 = {str(key): str(value) for key, value in evidence["source_sha256"].items()}
    source_sha256.update({
        "real_shap": real_artifact.source_sha256,
        "shuffled_shap": shuffled_artifact.source_sha256,
        "shuffled_shap_permutation": shuffled_artifact.permutation_sha256,
    })
    # Hash the complete adapter inputs separately so the context remains
    # auditable even when a caller provides only in-memory evidence.
    # DefectContext is a supported Pydantic model, but canonical_sha256 accepts
    # only plain values.  Normalize that one explicit nested model before
    # hashing; arbitrary objects are still rejected by _mapping.
    canonical_evidence = dict(evidence)
    if "defect_context" in canonical_evidence:
        canonical_evidence["defect_context"] = _mapping(
            canonical_evidence["defect_context"], "defect_context"
        )
    source_sha256.setdefault("parent_evidence_canonical", canonical_sha256(canonical_evidence))
    return RankingContext(
        context_id=str(context_id), basin_id=str(basin_id), seed=seed,
        parent_graph_hash=str(parent_graph_hash), has_candidate_scores=has_scores,
        real_shap_candidate_scores=real_scores,
        shuffled_shap_candidate_scores=shuffled_scores,
        shap_permutation_sha256=shuffled_artifact.permutation_sha256,
        shap_permutation_level=shuffled_artifact.permutation_level,
        source_sha256=source_sha256,
        period="diagnosis_validation",
        test_access=False,
        child_outcomes_included=False,
    )


__all__ = [
    "HAS_SCORE_RULE_VERSION",
    "SHAP_PERMUTATION_LEVEL",
    "SHAP_SCORE_RULE_VERSION",
    "ShapArtifact",
    "build_has_candidate_scores",
    "build_real_shap_candidate_scores",
    "build_ranking_context",
    "build_shuffled_shap_candidate_scores",
]
