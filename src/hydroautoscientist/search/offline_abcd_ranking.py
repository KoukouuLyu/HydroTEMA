"""Minimal outcome-blind A/B/C/D ranking for the R1 offline experiment.

SHAP is an input/time-window diagnostic, not causal proof or an automatic
module selector.  The module has no online Planner or Apply integration:
ranking consumes Parent evidence, while ``join_and_evaluate`` consumes a
separately frozen validation-only Child wrapper.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

ARMS = ("A", "B", "C", "D")
NO_OP_ID = "retain_parent"
STATUS_RANKINGS_FROZEN = "rankings_frozen_before_outcomes"
SCHEMA_VERSION = "has_offline_abcd_ranking.v2"
ANALYSIS_SCHEMA_VERSION = "has_offline_abcd_analysis.v2"


class RankingLeakageError(ValueError):
    """A ranking input contained post-outcome or sealed-test information."""


class ManifestIntegrityError(ValueError):
    """A frozen ranking manifest was incomplete or altered."""


@dataclass(frozen=True)
class CandidateSpec:
    """A real graph candidate, or the manifest-only ``retain_parent`` row."""

    candidate_graph_id: str
    candidate_graph_hash: str
    parent_graph_hash: str
    action_family: str
    is_noop: bool = False


@dataclass(frozen=True)
class RankingContext:
    """Strict Parent evidence supplied by an upstream adapter."""

    context_id: str
    basin_id: str
    seed: int | str
    parent_graph_hash: str
    has_candidate_scores: Mapping[str, float]
    real_shap_candidate_scores: Mapping[str, float] = field(default_factory=dict)
    shuffled_shap_candidate_scores: Mapping[str, float] = field(default_factory=dict)
    shap_permutation_sha256: str = ""
    shap_permutation_level: str = ""
    source_sha256: Mapping[str, str] = field(default_factory=dict)
    period: str = "diagnosis_validation"
    test_access: bool = False
    child_outcomes_included: bool = False


@dataclass(frozen=True)
class RankingProtocol:
    """Frozen beta, tie/meaningful-difference epsilons, and D prior."""

    beta: float = 1.0
    score_tie_epsilon: float = 1e-12
    outcome_epsilon: float = 0.0
    fixed_prior_scores: Mapping[str, float] = field(default_factory=dict)
    protocol_id: str = "has_offline_abcd_r1"
    source_sha256: Mapping[str, str] = field(default_factory=dict)
    test_access: bool = False


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise TypeError(f"Unsupported ranking value: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    return json.dumps(_plain(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _reject_rank_payload(value: Any, *, path: tuple[str, ...] = (), protocol: bool = False) -> None:
    """Reject posterior fields recursively before ranking starts."""

    if dataclasses.is_dataclass(value):
        value = dataclasses.asdict(value)
    if isinstance(value, Mapping):
        for raw_name, item in value.items():
            name = _key(raw_name)
            where = ".".join((*path, str(raw_name)))
            if name == "testaccess" and item is not False:
                raise RankingLeakageError("Ranking input requires test_access=false")
            if name == "childoutcomesincluded" and item is not False:
                raise RankingLeakageError("Ranking input requires child_outcomes_included=false")
            if name == "outcomeblind" and item is not True:
                raise RankingLeakageError("Ranking input requires outcome_blind=true")
            if name == "childoutcomesincluded" and item is False:
                pass
            elif protocol and name == "outcomeepsilon":
                pass
            elif ("outcome" in name or "childoutcome" in name or "deltanse" in name
                  or ("endpoint" in name and ("outcome" in name or "delta" in name))
                  or name in {"top1regret", "hitat3", "hitat3best"}):
                raise RankingLeakageError(f"Post-outcome field at {where}")
            if name in {"period", "datasplit", "split", "partition", "testaccess"}:
                if isinstance(item, str) and item.lower() in {"test", "sealed_test"}:
                    raise RankingLeakageError("Ranking input accesses sealed test data")
            _reject_rank_payload(item, path=(*path, str(raw_name)), protocol=protocol)
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_rank_payload(item, path=(*path, str(index)), protocol=protocol)
    if isinstance(value, str) and value.lower() == "sealed_test":
        raise RankingLeakageError("Ranking input contains sealed_test")


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, Mapping):
        return value
    raise TypeError(f"{label} must be a supported dataclass or Mapping")


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _sha256(value: Any, label: str) -> str:
    result = str(value)
    if re.fullmatch(r"[0-9a-f]{64}", result) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return result


def _as_protocol(value: RankingProtocol | Mapping[str, Any]) -> RankingProtocol:
    _reject_rank_payload(value, protocol=True)
    raw = _mapping(value, "protocol")
    result = RankingProtocol(
        beta=_finite(raw.get("beta", 1.0), "beta"),
        score_tie_epsilon=_finite(raw.get("score_tie_epsilon", 1e-12), "score_tie_epsilon"),
        outcome_epsilon=_finite(raw.get("outcome_epsilon", 0.0), "outcome_epsilon"),
        fixed_prior_scores=raw.get("fixed_prior_scores", {}),
        protocol_id=str(raw.get("protocol_id", "has_offline_abcd_r1")),
        source_sha256=raw.get("source_sha256", {}),
        test_access=raw.get("test_access", False),
    )
    if result.test_access is not False:
        raise RankingLeakageError("Ranking protocol requires test_access=false")
    if min(result.beta, result.score_tie_epsilon, result.outcome_epsilon) < 0:
        raise ValueError("beta and epsilons must be non-negative")
    for name in ("period", "data_split", "split", "partition"):
        if name in raw and raw[name] not in {
            "validation", "validation_only", "validation-only",
            "diagnosis_validation", "child_evaluation_validation",
        }:
            raise RankingLeakageError("Ranking protocol must be validation-only")
    return result


def _as_context(value: RankingContext | Mapping[str, Any]) -> RankingContext:
    _reject_rank_payload(value)
    raw = _mapping(value, "ranking context")
    required = (
        "context_id",
        "basin_id",
        "seed",
        "parent_graph_hash",
        "period",
        "test_access",
        "child_outcomes_included",
    )
    missing = [name for name in required if name not in raw]
    if missing:
        raise ValueError(f"Ranking context missing fields: {missing}")
    result = RankingContext(
        context_id=str(raw["context_id"]), basin_id=str(raw["basin_id"]),
        seed=raw["seed"], parent_graph_hash=str(raw["parent_graph_hash"]),
        has_candidate_scores=raw.get("has_candidate_scores", {}),
        real_shap_candidate_scores=raw.get("real_shap_candidate_scores", {}),
        shuffled_shap_candidate_scores=raw.get("shuffled_shap_candidate_scores", {}),
        shap_permutation_sha256=str(raw.get("shap_permutation_sha256", "")),
        shap_permutation_level=str(raw.get("shap_permutation_level", "")),
        source_sha256=raw.get("source_sha256", {}),
        period=str(raw["period"]), test_access=raw["test_access"],
        child_outcomes_included=raw["child_outcomes_included"],
    )
    if result.period != "diagnosis_validation":
        raise RankingLeakageError("Ranking context must use diagnosis_validation")
    if result.test_access is not False:
        raise RankingLeakageError("Ranking context requires test_access=false")
    if result.child_outcomes_included is not False:
        raise RankingLeakageError(
            "Ranking context requires child_outcomes_included=false"
        )
    return result


def _as_candidate(value: CandidateSpec | Mapping[str, Any], parent_hash: str) -> CandidateSpec:
    _reject_rank_payload(value)
    raw = _mapping(value, "candidate")
    candidate_id = str(raw.get("candidate_graph_id", ""))
    graph_hash = str(raw.get("candidate_graph_hash", ""))
    canonical_graph_hash = str(raw.get("canonical_graph_hash", ""))
    if graph_hash and canonical_graph_hash and graph_hash != canonical_graph_hash:
        raise ValueError(f"Candidate {candidate_id} has conflicting graph hashes")
    graph_hash = graph_hash or canonical_graph_hash
    candidate_parent = str(raw.get("parent_graph_hash", parent_hash))
    family = str(raw.get("action_family", ""))
    kind = raw.get("candidate_kind")
    if kind is not None and kind not in {"child", "no_op"}:
        raise ValueError(f"Unknown candidate_kind {kind!r}")
    is_noop = bool(raw.get("is_noop", kind == "no_op" or candidate_id == NO_OP_ID))
    if not candidate_id or candidate_parent != parent_hash:
        raise ValueError("Candidate ID and Parent graph hash are required")
    if candidate_id == NO_OP_ID or is_noop:
        if (candidate_id, graph_hash, family, is_noop) != (NO_OP_ID, parent_hash, NO_OP_ID, True):
            raise ValueError("retain_parent must use the Parent hash and family")
    elif not graph_hash or not family or graph_hash == parent_hash:
        raise ValueError(f"Real candidate {candidate_id} requires a unique hash and family")
    return CandidateSpec(candidate_id, graph_hash, candidate_parent, family, is_noop)


def _pool(values: Sequence[CandidateSpec | Mapping[str, Any]], parent_hash: str) -> list[CandidateSpec]:
    result = [_as_candidate(item, parent_hash) for item in values]
    ids = [item.candidate_graph_id for item in result]
    if not result or len(ids) != len(set(ids)):
        raise ValueError("Candidate IDs must be non-empty and unique")
    no_ops = [item for item in result if item.is_noop]
    if len(no_ops) != 1 or no_ops[0].candidate_graph_id != NO_OP_ID:
        raise ValueError("Candidate pool requires exactly one retain_parent")
    hashes = [item.candidate_graph_hash for item in result if not item.is_noop]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Real Child graph hashes must be unique")
    return sorted(result, key=lambda item: item.candidate_graph_id)


def _candidate_dict(item: CandidateSpec) -> dict[str, Any]:
    return {"candidate_graph_id": item.candidate_graph_id,
            "candidate_graph_hash": item.candidate_graph_hash,
            "canonical_graph_hash": item.candidate_graph_hash,
            "parent_graph_hash": item.parent_graph_hash,
            "action_family": item.action_family, "is_noop": item.is_noop,
            "candidate_kind": "no_op" if item.is_noop else "child",
            "candidate_type": "manifest_noop" if item.is_noop else "candidate_graph"}


def _scores(raw: Mapping[str, float], ids: set[str], label: str, *, require_noop: bool) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a Mapping")
    values = {str(key): value for key, value in raw.items()}
    expected = ids if require_noop else ids - {NO_OP_ID}
    valid = set(values) == expected or (not require_noop and set(values) == expected | {NO_OP_ID})
    if not valid:
        raise ValueError(f"{label} must cover {sorted(expected)}")
    result = {key: _finite(values[key], f"{label}[{key}]") for key in expected}
    if not require_noop:
        if _finite(values.get(NO_OP_ID, 0.0), f"{label}[{NO_OP_ID}]") != 0.0:
            raise ValueError("SHAP no-op component must be exactly 0")
        result[NO_OP_ID] = 0.0
    return result


def _rank(context: RankingContext, pool: list[CandidateSpec], protocol: RankingProtocol, arm: str) -> dict[str, Any]:
    ids = {item.candidate_graph_id for item in pool}
    has = _scores(context.has_candidate_scores, ids, "A existing HAS scores", require_noop=True)
    sources: dict[str, Any] = {"shap_source": None, "permutation_level": None}
    if arm == "A":
        scores, components = has, {key: {"has": value} for key, value in has.items()}
    elif arm in {"B", "C"}:
        raw = context.real_shap_candidate_scores if arm == "B" else context.shuffled_shap_candidate_scores
        shap = _scores(raw, ids, "real SHAP" if arm == "B" else "shuffled SHAP", require_noop=False)
        if arm == "C":
            if context.shap_permutation_level != "variable_time_semantics":
                raise ValueError("C requires variable_time_semantics")
            permutation_sha256 = _sha256(
                context.shap_permutation_sha256,
                "shap_permutation_sha256",
            )
            sources.update({"shap_source": "shuffled", "permutation_level": context.shap_permutation_level,
                            "permutation_sha256": permutation_sha256})
        else:
            sources["shap_source"] = "real"
        scores, components = {}, {}
        for key in ids:
            shap_value = 0.0 if key == NO_OP_ID else shap[key]
            scores[key] = has[key] + protocol.beta * shap_value
            components[key] = {"has": has[key], "shap": shap_value, "beta": protocol.beta}
    elif arm == "D":
        scores = _scores(protocol.fixed_prior_scores, ids, "D fixed prior scores", require_noop=True)
        components = {key: {"fixed_prior": value} for key, value in scores.items()}
    else:
        raise ValueError(f"Unknown ranking arm {arm!r}")
    for key, score in scores.items():
        _finite(score, f"{arm} score[{key}]")
    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    ranking: list[dict[str, Any]] = []
    group, anchor = 0, None
    for rank, (key, score) in enumerate(ordered, 1):
        if anchor is None or abs(score - anchor) > protocol.score_tie_epsilon:
            group, anchor = group + 1, score
        ranking.append({"candidate_graph_id": key, "rank": rank, "score": score,
                        "score_components": components[key], "tie_group": group})
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "context_id": context.context_id,
        "basin_id": context.basin_id, "seed": context.seed,
        "parent_graph_hash": context.parent_graph_hash, "arm": arm,
        "candidate_ids": [item.candidate_graph_id for item in pool], "ranking": ranking,
        "evidence_sources": sources, "source_sha256": dict(context.source_sha256),
        "outcome_blind": True, "child_outcomes_included": False,
    }
    result["canonical_sha256"] = canonical_sha256(result)
    return result


def rank_context(context: RankingContext | Mapping[str, Any], candidates: Sequence[CandidateSpec | Mapping[str, Any]],
                 protocol: RankingProtocol | Mapping[str, Any], arm: Literal["A", "B", "C", "D"] | str = "A") -> dict[str, Any]:
    """Rank one Parent context; this signature deliberately has no outcome."""

    ctx, policy = _as_context(context), _as_protocol(protocol)
    if arm not in ARMS:
        raise ValueError(f"Unknown ranking arm {arm!r}")
    return _rank(ctx, _pool(candidates, ctx.parent_graph_hash), policy, arm)


def freeze_rankings(contexts: Iterable[RankingContext | Mapping[str, Any]], candidates: Sequence[CandidateSpec | Mapping[str, Any]],
                   protocol: RankingProtocol | Mapping[str, Any]) -> dict[str, Any]:
    """Freeze every arm before any Child outcome is read."""

    ctxs, policy = [_as_context(item) for item in contexts], _as_protocol(protocol)
    if not ctxs or len({item.context_id for item in ctxs}) != len(ctxs):
        raise ValueError("Ranking contexts must be non-empty and uniquely identified")
    parents = {item.parent_graph_hash for item in ctxs}
    if len(parents) != 1:
        raise ValueError("One frozen manifest must use one Parent graph hash")
    pool = _pool(candidates, next(iter(parents)))
    records = [_rank(ctx, pool, policy, arm) for ctx in sorted(ctxs, key=lambda item: item.context_id) for arm in ARMS]
    candidate_manifest = [_candidate_dict(item) for item in pool]
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "protocol_id": policy.protocol_id,
        "status": STATUS_RANKINGS_FROZEN, "outcome_blind": True,
        "child_outcomes_included": False, "test_access": False, "arms": list(ARMS),
        "candidate_pool": candidate_manifest,
        "contexts": [{"context_id": item.context_id, "basin_id": item.basin_id,
                      "seed": item.seed, "parent_graph_hash": item.parent_graph_hash,
                      "source_sha256": dict(item.source_sha256)}
                     for item in sorted(ctxs, key=lambda item: item.context_id)],
        "records": records, "score_tie_epsilon": policy.score_tie_epsilon,
        "outcome_epsilon": policy.outcome_epsilon, "beta": policy.beta,
        "candidate_manifest_sha256": canonical_sha256(candidate_manifest),
        "records_sha256": canonical_sha256(records), "protocol_sha256": canonical_sha256(policy),
        "source_sha256": dict(policy.source_sha256),
    }
    manifest_hash = canonical_sha256(payload)
    payload.update({"canonical_sha256": manifest_hash, "manifest_sha256": manifest_hash})
    return payload


def _without_hash(value: Mapping[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key not in {"canonical_sha256", "manifest_sha256"}}


def _verify_manifest(manifest: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    if (manifest.get("status") != STATUS_RANKINGS_FROZEN or manifest.get("outcome_blind") is not True
            or manifest.get("child_outcomes_included") is not False or manifest.get("test_access") is not False):
        raise ManifestIntegrityError("Manifest is not a frozen, outcome-blind ranking")
    pool, contexts, records = manifest.get("candidate_pool"), manifest.get("contexts"), manifest.get("records")
    if not isinstance(pool, list) or not isinstance(contexts, list) or not isinstance(records, list):
        raise ManifestIntegrityError("Manifest is missing candidate_pool, contexts, or records")
    if manifest.get("candidate_manifest_sha256") != canonical_sha256(pool) or manifest.get("records_sha256") != canonical_sha256(records):
        raise ManifestIntegrityError("Manifest component hash mismatch")
    expected = canonical_sha256(_without_hash(manifest))
    if manifest.get("canonical_sha256") != expected or manifest.get("manifest_sha256") != expected:
        raise ManifestIntegrityError("Manifest canonical hash mismatch")
    epsilon, tie = _finite(manifest.get("outcome_epsilon"), "outcome_epsilon"), _finite(manifest.get("score_tie_epsilon"), "score_tie_epsilon")
    if epsilon < 0 or tie < 0:
        raise ManifestIntegrityError("Manifest epsilons must be non-negative")
    context_ids = [str(item.get("context_id", "")) for item in contexts]
    parents = {str(item.get("parent_graph_hash", "")) for item in contexts}
    if not context_ids or len(context_ids) != len(set(context_ids)) or len(parents) != 1 or "" in parents:
        raise ManifestIntegrityError("Manifest contexts are invalid")
    parsed_pool = _pool(pool, next(iter(parents)))
    ids = {item.candidate_graph_id for item in parsed_pool}
    if len(records) != len(context_ids) * len(ARMS):
        raise ManifestIntegrityError("Manifest does not have four records per context")
    seen: set[tuple[str, str]] = set()
    for record in records:
        pair = (str(record.get("context_id", "")), str(record.get("arm", "")))
        if pair[0] not in context_ids or pair[1] not in ARMS or pair in seen:
            raise ManifestIntegrityError("Manifest has an unknown or duplicate record")
        seen.add(pair)
        if record.get("canonical_sha256") != canonical_sha256(_without_hash(record)):
            raise ManifestIntegrityError(f"Ranking record hash mismatch for {pair}")
        ranking = record.get("ranking")
        ranked = [str(item.get("candidate_graph_id", "")) for item in ranking] if isinstance(ranking, list) else []
        if len(ranked) != len(ids) or set(ranked) != ids:
            raise ManifestIntegrityError(f"Incomplete candidate coverage for {pair}")
        for rank, item in enumerate(ranking, 1):
            if item.get("rank") != rank:
                raise ManifestIntegrityError(f"Non-contiguous rank for {pair}")
            _finite(item.get("score"), f"ranking score {pair}")
    if seen != {(context_id, arm) for context_id in context_ids for arm in ARMS}:
        raise ManifestIntegrityError("Manifest records are incomplete")
    return [_candidate_dict(item) for item in parsed_pool], contexts, epsilon


def _child_wrapper(value: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not {"status", "test_access", "period", "outcomes"}.issubset(value):
        raise ValueError("Child results must be an explicit wrapper Mapping")
    if value["status"] != "completed":
        raise ValueError("Child wrapper status must be completed")
    if value["test_access"] is not False:
        raise RankingLeakageError("Child results require test_access=false")
    if value["period"] not in {"validation_only", "child_evaluation_validation"}:
        raise RankingLeakageError("Child results must be validation-only")
    if not isinstance(value["outcomes"], Mapping):
        raise ValueError("Child wrapper outcomes must be a Mapping")
    return value["outcomes"]


def _child_delta(value: Any, label: str, candidate: dict[str, Any]) -> float:
    if isinstance(value, Mapping):
        if "delta_nse" not in value:
            raise ValueError(f"{label} is missing delta_nse")
        if "candidate_graph_hash" in value and str(value["candidate_graph_hash"]) != str(candidate["candidate_graph_hash"]):
            raise ValueError(f"{label} has the wrong graph hash")
        if "action_family" in value and str(value["action_family"]) != str(candidate["action_family"]):
            raise ValueError(f"{label} has the wrong action family")
        value = value["delta_nse"]
    return _finite(value, label)


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def join_and_evaluate(manifest: Mapping[str, Any], child_results: Mapping[str, Any]) -> dict[str, Any]:
    """Join explicit validation-only Child results after manifest verification."""

    pool, contexts, epsilon = _verify_manifest(manifest)
    outcomes = _child_wrapper(child_results)
    context_ids = {str(item["context_id"]) for item in contexts}
    if {str(key) for key in outcomes} != context_ids:
        raise ValueError("Child context coverage does not match the manifest")
    by_id = {str(item["candidate_graph_id"]): item for item in pool}
    real_ids = set(by_id) - {NO_OP_ID}
    context_by_id = {str(item["context_id"]): item for item in contexts}
    parsed: dict[str, dict[str, float]] = {}
    for context_id, raw_values in outcomes.items():
        if not isinstance(raw_values, Mapping):
            raise ValueError(f"Child outcomes for {context_id} must be a Mapping")
        values = {str(key): value for key, value in raw_values.items()}
        if set(values) not in (real_ids, set(by_id)):
            raise ValueError(f"Child candidate coverage does not match {context_id}")
        parsed[str(context_id)] = {key: _child_delta(values[key], f"Child {context_id}/{key}", by_id[key]) for key in real_ids}
        if NO_OP_ID in values and abs(_child_delta(values[NO_OP_ID], f"Child {context_id}/{NO_OP_ID}", by_id[NO_OP_ID])) > epsilon:
            raise ValueError("retain_parent Child outcome must be zero")
        parsed[str(context_id)][NO_OP_ID] = 0.0

    rows: list[dict[str, Any]] = []
    arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    for record in manifest["records"]:
        context_id, arm = str(record["context_id"]), str(record["arm"])
        result, best = parsed[context_id], max(parsed[context_id].values())
        best_ids = sorted(key for key, value in result.items() if value >= best - epsilon)
        top1_id, top1 = str(record["ranking"][0]["candidate_graph_id"]), None
        top1 = result[top1_id]
        top3 = {str(item["candidate_graph_id"]) for item in record["ranking"][:3]}
        row = {"context_id": context_id, "basin_id": str(context_by_id[context_id]["basin_id"]),
               "seed": context_by_id[context_id]["seed"], "arm": arm,
               "top1_candidate_id": top1_id, "top1_delta_nse": top1, "best_delta_nse": best,
               "best_candidate_ids": best_ids, "top1_regret": best - top1,
               "top1_positive": top1 > epsilon, "top1_negative_transfer": top1 < -epsilon,
               "hit_at_3": bool(top3.intersection(best_ids)),
               "no_op_reference": best <= epsilon,
               "no_op_correct": best <= epsilon and top1_id == NO_OP_ID,
               "outcomes": dict(sorted(result.items()))}
        rows.append(row); arm_rows[arm].append(row)

    arms: dict[str, Any] = {}
    for arm in ARMS:
        basin_rows: dict[str, list[dict[str, Any]]] = {}
        for row in arm_rows[arm]:
            basin_rows.setdefault(row["basin_id"], []).append(row)
        aggregates: dict[str, Any] = {}
        for basin, values in sorted(basin_rows.items()):
            aggregates[basin] = {"basin_id": basin, "context_count": len(values),
                "seed_repeats": [row["seed"] for row in values],
                "mean_top1_regret": _mean(row["top1_regret"] for row in values),
                "top1_positive_rate": _mean(float(row["top1_positive"]) for row in values),
                "top1_negative_transfer_rate": _mean(float(row["top1_negative_transfer"]) for row in values),
                "hit_at_3_rate": _mean(float(row["hit_at_3"]) for row in values),
                "no_op_reference_rate": _mean(float(row["no_op_reference"]) for row in values),
                "no_op_correct_rate": _mean(float(row["no_op_correct"]) for row in values)}
        values = list(aggregates.values())
        arms[arm] = {"context_count": len(arm_rows[arm]), "basin_count": len(values),
            "basin_aggregates": aggregates, "overall": {
                "mean_top1_regret": _mean(item["mean_top1_regret"] for item in values),
                "top1_positive_rate": _mean(item["top1_positive_rate"] for item in values),
                "top1_negative_transfer_rate": _mean(item["top1_negative_transfer_rate"] for item in values),
                "hit_at_3_rate": _mean(item["hit_at_3_rate"] for item in values),
                "no_op_reference_rate": _mean(item["no_op_reference_rate"] for item in values),
                "no_op_correct_rate": _mean(item["no_op_correct_rate"] for item in values)}}
    result: dict[str, Any] = {"schema_version": ANALYSIS_SCHEMA_VERSION, "status": "completed",
        "manifest_sha256": manifest["canonical_sha256"], "test_access": False,
        "period": "validation_only", "child_outcomes_included": True,
        "outcome_epsilon": epsilon, "no_op": {"candidate_graph_id": NO_OP_ID,
        "candidate_graph_hash": by_id[NO_OP_ID]["candidate_graph_hash"],
        "candidate_type": "manifest_noop", "delta_nse": 0.0}, "records": rows, "arms": arms}
    result["canonical_sha256"] = canonical_sha256(result)
    return result


__all__ = ["ANALYSIS_SCHEMA_VERSION", "ARMS", "CandidateSpec", "ManifestIntegrityError",
           "NO_OP_ID", "RankingContext", "RankingLeakageError", "RankingProtocol",
           "SCHEMA_VERSION", "STATUS_RANKINGS_FROZEN", "canonical_json", "canonical_sha256",
           "freeze_rankings", "join_and_evaluate", "rank_context"]
