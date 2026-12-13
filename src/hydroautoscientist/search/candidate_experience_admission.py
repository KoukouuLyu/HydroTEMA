"""Standing admission auditor for the candidate experience ledger.

Runtime ledger writes stay fail-closed at ``unknown``/``observational``; this
module is the out-of-task audit that alone can upgrade precise paired
Parent→Child evidence to the ``admitted`` or ``negative`` formal action
evidence states.  It is read-only analysis: it never writes memory, never
touches the search tree and never reads sealed test results.

Admission groups records by the exact mutation identity (action family +
parent graph + child graph) and evaluates the eight gates the ledger itself
declares in ``admission.required_external_gates``.  Direction is decided on
per-basin mean NSE deltas; the permutation test is a paired sign-flip over
basin means using the house convention (``random.Random(seed)``, add-one
empirical p).  With B basins the smallest achievable p is ~2/2^B, so under
the default alpha=0.05 fewer than six basins can never admit — that is a
deliberate fail-closed property, not an efficiency bug.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from hydroautoscientist.experimentation.direct_mechanism_endpoints import (
    endpoint_values as extract_endpoint_values,
)

ADMISSION_AUDITOR_VERSION = "candidate-experience-admission-v2"
ADMISSION_SCHEMA_VERSION = 1

GATE_PAIRED_COMPARABILITY = "paired_comparability"
GATE_MECHANISM_PARTICIPATION = "mechanism_participation"
GATE_DIRECT_ENDPOINTS = "direct_endpoint_correctness"
GATE_MULTI_SEED = "multi_seed"
GATE_MULTI_BASIN = "multi_basin"
GATE_LOBO = "leave_one_basin_out"
GATE_PERMUTATION = "permutation"
GATE_NEGATIVE_TRANSFER = "negative_transfer"

GATE_ORDER = (
    GATE_PAIRED_COMPARABILITY,
    GATE_MECHANISM_PARTICIPATION,
    GATE_DIRECT_ENDPOINTS,
    GATE_MULTI_SEED,
    GATE_MULTI_BASIN,
    GATE_LOBO,
    GATE_PERMUTATION,
    GATE_NEGATIVE_TRANSFER,
)

STATE_PASSED = "passed"
STATE_FAILED = "failed"
STATE_NOT_APPLICABLE = "not_applicable"

ADMITTED = "admitted"
NEGATIVE = "negative"
UNKNOWN = "unknown"
OBSERVATIONAL = "observational"


@dataclass(frozen=True)
class AdmissionThresholds:
    min_seeds: int = 2
    min_basins: int = 3
    permutations: int = 5_000
    permutation_seed: int = 84_299
    alpha: float = 0.05
    max_negative_transfer_rate: float = 0.5


@dataclass(frozen=True)
class GateOutcome:
    gate: str
    state: str
    reason_codes: tuple[str, ...] = ()

    def payload(self) -> Dict[str, Any]:
        return {
            "gate": self.gate,
            "state": self.state,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class MutationGroupAdmission:
    action_family: str
    parent_graph: str
    child_graph: str
    admission_state: str
    record_count: int
    comparable_count: int
    basins: tuple[str, ...] = ()
    seeds: tuple[str, ...] = ()
    basin_mean_deltas: Mapping[str, float] = field(default_factory=dict)
    grand_mean_delta: Optional[float] = None
    loo_fold_means: Mapping[str, float] = field(default_factory=dict)
    permutation_p: Optional[float] = None
    negative_transfer_rate: Optional[float] = None
    gates: tuple[GateOutcome, ...] = ()
    reason_codes: tuple[str, ...] = ()
    eligible_for_formal_evidence: bool = False
    formal_memory_written: bool = False

    def payload(self) -> Dict[str, Any]:
        return {
            "action_family": self.action_family,
            "parent_graph": self.parent_graph,
            "child_graph": self.child_graph,
            "admission_state": self.admission_state,
            "record_count": self.record_count,
            "comparable_count": self.comparable_count,
            "basins": list(self.basins),
            "seeds": sorted(self.seeds),
            "basin_mean_deltas": dict(self.basin_mean_deltas),
            "grand_mean_delta": self.grand_mean_delta,
            "loo_fold_means": dict(self.loo_fold_means),
            "permutation_p": self.permutation_p,
            "negative_transfer_rate": self.negative_transfer_rate,
            "gates": [gate.payload() for gate in self.gates],
            "reason_codes": list(self.reason_codes),
            "eligible_for_formal_evidence": self.eligible_for_formal_evidence,
            "formal_memory_written": self.formal_memory_written,
        }


def load_candidate_experience_records(
    ledger_paths: Iterable[Path | str],
) -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    """Read JSONL ledgers; return (valid_records, skipped_payloads)."""

    valid: list[Dict[str, Any]] = []
    skipped: list[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in ledger_paths:
        path = Path(path)
        if not path.is_file():
            skipped.append({"path": str(path), "reason_code": "ledger_file_missing"})
            continue
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                skipped.append(
                    {
                        "path": str(path),
                        "line_number": line_number,
                        "reason_code": "invalid_json",
                    }
                )
                continue
            if not _is_candidate_record(record):
                skipped.append(
                    {
                        "path": str(path),
                        "line_number": line_number,
                        "reason_code": "not_candidate_experience_record",
                    }
                )
                continue
            record_id = str(
                record.get("candidate_experience_id") or ""
            )
            if record_id in seen_ids:
                continue
            seen_ids.add(record_id)
            valid.append(record)
    return valid, skipped


def audit_candidate_experiences(
    records: Sequence[Mapping[str, Any]],
    *,
    thresholds: AdmissionThresholds = AdmissionThresholds(),
) -> Dict[str, Any]:
    """Audit every mutation group and return the deterministic report payload."""

    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    unidentifiable: list[Dict[str, Any]] = []
    for record in records:
        key = _group_key(record)
        if key is None:
            unidentifiable.append(
                {
                    "candidate_experience_id": str(
                        record.get("candidate_experience_id") or ""
                    ),
                    "reason_code": "mutation_identity_incomplete",
                }
            )
            continue
        groups.setdefault(key, []).append(record)

    group_payloads = [
        _audit_group(key, members, thresholds).payload()
        for key, members in sorted(groups.items())
    ]
    state_counts: dict[str, int] = {state: 0 for state in (ADMITTED, NEGATIVE, UNKNOWN, OBSERVATIONAL)}
    for payload in group_payloads:
        state_counts[payload["admission_state"]] += 1
    return {
        "schema_version": ADMISSION_SCHEMA_VERSION,
        "auditor_version": ADMISSION_AUDITOR_VERSION,
        "record_count": len(records),
        "group_count": len(group_payloads),
        "unidentifiable_records": unidentifiable,
        "admission_state_counts": state_counts,
        "thresholds": {
            "min_seeds": thresholds.min_seeds,
            "min_basins": thresholds.min_basins,
            "permutations": thresholds.permutations,
            "permutation_seed": thresholds.permutation_seed,
            "alpha": thresholds.alpha,
            "max_negative_transfer_rate": thresholds.max_negative_transfer_rate,
        },
        "groups": group_payloads,
    }


def _is_candidate_record(record: Any) -> bool:
    return (
        isinstance(record, Mapping)
        and record.get("record_type") == "candidate_experience"
        and isinstance(record.get("admission"), Mapping)
        and isinstance(record.get("graph_transition"), Mapping)
        and isinstance(record.get("action"), Mapping)
    )


def _group_key(record: Mapping[str, Any]) -> Optional[tuple[str, str, str]]:
    transition = record.get("graph_transition") or {}
    action_family = str((record.get("action") or {}).get("action_family") or "").strip()
    parent = str(
        transition.get("parent_canonical_graph_hash")
        or transition.get("parent_legacy_graph_signature")
        or ""
    ).strip()
    child = str(
        transition.get("child_canonical_graph_hash")
        or transition.get("child_legacy_graph_signature")
        or ""
    ).strip()
    if not action_family or not parent or not child:
        return None
    return action_family, parent, child


def _audit_group(
    key: tuple[str, str, str],
    members: Sequence[Mapping[str, Any]],
    thresholds: AdmissionThresholds,
) -> MutationGroupAdmission:
    action_family, parent_graph, child_graph = key
    comparable = [
        record
        for record in members
        if str((record.get("admission") or {}).get("precheck_status") or "")
        == "pair_candidate"
    ]
    basins = sorted({*_collect_basins(comparable)})
    seeds = sorted(
        {
            str((record.get("protocol") or {}).get("seed"))
            for record in comparable
            if (record.get("protocol") or {}).get("seed") is not None
        }
    )
    deltas = _paired_deltas(comparable)
    basin_means = _basin_mean_deltas(deltas)
    grand_mean = (
        statistics.fmean(basin_means.values()) if basin_means else None
    )
    loo_means = _loo_fold_means(basin_means)
    negative_rate = _negative_transfer_rate(deltas)
    direction = _direction(grand_mean, loo_means)

    gates: list[GateOutcome] = [
        _comparability_gate(members, comparable),
        _participation_gate(comparable),
        _endpoint_gate(comparable),
        _multi_seed_gate(seeds, thresholds),
        _multi_basin_gate(basins, thresholds),
        _lobo_gate(basin_means, loo_means, thresholds),
        _permutation_gate(basin_means, grand_mean, thresholds),
        _negative_transfer_gate(negative_rate, direction, thresholds),
    ]

    comparability_ok = gates[0].state == STATE_PASSED
    all_gates_passed = all(gate.state in {STATE_PASSED, STATE_NOT_APPLICABLE} for gate in gates)
    if not comparability_ok:
        state = OBSERVATIONAL
        extra_reasons = ["group_contains_non_comparable_records"]
    elif all_gates_passed and direction == "positive":
        state = ADMITTED
        extra_reasons = []
    elif all_gates_passed and direction == "negative":
        state = NEGATIVE
        extra_reasons = []
    else:
        state = UNKNOWN
        extra_reasons = []
    reason_codes = list(
        dict.fromkeys(
            reason
            for gate in gates
            for reason in gate.reason_codes
            if gate.state == STATE_FAILED
        )
    )
    eligible = state in {ADMITTED, NEGATIVE}
    return MutationGroupAdmission(
        action_family=action_family,
        parent_graph=parent_graph,
        child_graph=child_graph,
        admission_state=state,
        record_count=len(members),
        comparable_count=len(comparable),
        basins=tuple(basins),
        seeds=tuple(seeds),
        basin_mean_deltas=dict(basin_means),
        grand_mean_delta=grand_mean,
        loo_fold_means=dict(loo_means),
        permutation_p=_sign_flip_p(
            basin_means,
            permutations=thresholds.permutations,
            seed=thresholds.permutation_seed,
        ),
        negative_transfer_rate=negative_rate,
        gates=tuple(gates),
        reason_codes=tuple(reason_codes + extra_reasons),
        eligible_for_formal_evidence=eligible,
    )


def _collect_basins(records: Sequence[Mapping[str, Any]]) -> set[str]:
    basins: set[str] = set()
    for record in records:
        values = (record.get("context") or {}).get("basin_ids") or []
        for item in values:
            basin = str(item).strip()
            if basin:
                basins.add(basin)
    return basins


def _paired_deltas(
    records: Sequence[Mapping[str, Any]],
) -> list[tuple[str, Optional[str], float]]:
    deltas: list[tuple[str, Optional[str], float]] = []
    for record in records:
        raw = (
            (record.get("child_result") or {}).get(
                "metric_deltas_child_minus_parent"
            )
            or {}
        ).get("NSE")
        try:
            delta = float(raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(delta):
            continue
        basin_values = (record.get("context") or {}).get("basin_ids") or []
        basin = str(basin_values[0]).strip() if basin_values else None
        deltas.append((str((record.get("protocol") or {}).get("seed")), basin, delta))
    return deltas


def _basin_mean_deltas(
    deltas: Sequence[tuple[str, Optional[str], float]],
) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for _, basin, delta in deltas:
        if basin is None:
            continue
        grouped.setdefault(basin, []).append(delta)
    return {basin: statistics.fmean(values) for basin, values in sorted(grouped.items())}


def _loo_fold_means(basin_means: Mapping[str, float]) -> dict[str, float]:
    folds: dict[str, float] = {}
    for held_out in sorted(basin_means):
        remaining = [value for basin, value in basin_means.items() if basin != held_out]
        if remaining:
            folds[held_out] = statistics.fmean(remaining)
    return folds


def _negative_transfer_rate(
    deltas: Sequence[tuple[str, Optional[str], float]],
) -> Optional[float]:
    if not deltas:
        return None
    negatives = sum(1 for _, _, delta in deltas if delta < 0.0)
    return negatives / len(deltas)


def _direction(
    grand_mean: Optional[float],
    loo_means: Mapping[str, float],
) -> str:
    if grand_mean is None or grand_mean == 0.0:
        return "mixed"
    fold_values = list(loo_means.values())
    if fold_values and any((value > 0.0) != (grand_mean > 0.0) for value in fold_values):
        return "mixed"
    return "positive" if grand_mean > 0.0 else "negative"


def _sign_flip_p(
    basin_means: Mapping[str, float],
    *,
    permutations: int,
    seed: int,
) -> Optional[float]:
    values = [basin_means[basin] for basin in sorted(basin_means)]
    if len(values) < 2:
        return None
    observed = statistics.fmean(values)
    rng = random.Random(seed)
    extremes = 0
    for _ in range(permutations):
        sample = [value if rng.random() < 0.5 else -value for value in values]
        if abs(statistics.fmean(sample)) >= abs(observed) - 1e-15:
            extremes += 1
    return (1 + extremes) / (1 + permutations)


def _comparability_gate(
    members: Sequence[Mapping[str, Any]],
    comparable: Sequence[Mapping[str, Any]],
) -> GateOutcome:
    if not members:
        return GateOutcome(GATE_PAIRED_COMPARABILITY, STATE_FAILED, ("empty_group",))
    if len(comparable) == len(members):
        return GateOutcome(GATE_PAIRED_COMPARABILITY, STATE_PASSED)
    return GateOutcome(
        GATE_PAIRED_COMPARABILITY,
        STATE_FAILED,
        ("group_contains_non_comparable_records",),
    )


def _participation_gate(records: Sequence[Mapping[str, Any]]) -> GateOutcome:
    if not records:
        return GateOutcome(GATE_MECHANISM_PARTICIPATION, STATE_FAILED, ("no_comparable_records",))
    failures: list[str] = []
    for record in records:
        participation = (record.get("child_result") or {}).get(
            "mechanism_participation"
        ) or {}
        if _participation_demonstrated(participation):
            continue
        failures.append(
            str(
                (record.get("candidate_experience_id") or "record")
            )
        )
    if failures:
        return GateOutcome(
            GATE_MECHANISM_PARTICIPATION,
            STATE_FAILED,
            ("mechanism_participation_not_demonstrated",),
        )
    return GateOutcome(GATE_MECHANISM_PARTICIPATION, STATE_PASSED)


_PARTICIPATION_BACKED_STATUSES = frozenset(
    {"demonstrated", "passed", "available", "forward_only"}
)


def _participation_has_provenance(participation: Mapping[str, Any]) -> bool:
    """A participation claim must point at auditable evidence, not assert itself.

    ``source`` references a frozen analysis artifact or replay output; a finite
    ``values`` mapping carries the measured evidence inline.  Bare numeric
    fields (for example a fixed ``gradient_norm`` placeholder) are not
    accepted without one of them.
    """

    if str(participation.get("source") or "").strip():
        return True
    values = participation.get("values")
    if not isinstance(values, Mapping) or not values:
        return False
    for value in values.values():
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(number):
            return False
    return True


def _participation_demonstrated(participation: Mapping[str, Any]) -> bool:
    status = str(participation.get("status") or "").strip().lower()
    if status not in _PARTICIPATION_BACKED_STATUSES:
        return False
    # Live harness tracker payloads carry verifiable forward counters that
    # cannot be reconstructed as a bare assertion.
    try:
        finite_forward = int(participation.get("finite_forward_calls"))
        value_abs_mean = float(participation.get("value_abs_mean"))
    except (TypeError, ValueError):
        return _participation_has_provenance(participation)
    if (
        finite_forward > 0
        and math.isfinite(value_abs_mean)
        and value_abs_mean > 0.0
    ):
        return True
    return _participation_has_provenance(participation)


def _endpoint_gate(records: Sequence[Mapping[str, Any]]) -> GateOutcome:
    if not records:
        return GateOutcome(GATE_DIRECT_ENDPOINTS, STATE_FAILED, ("no_comparable_records",))
    seen_endpoints = False
    backed_statuses = {"available", "passed", "demonstrated"}
    failed_statuses = {"failed", "error"}
    unavailable_statuses = {"unavailable", "missing", "not_available"}
    for record in records:
        endpoints = (record.get("child_result") or {}).get(
            "direct_mechanism_endpoints"
        ) or {}
        if not endpoints:
            continue
        seen_endpoints = True
        if not isinstance(endpoints, Mapping):
            return GateOutcome(
                GATE_DIRECT_ENDPOINTS,
                STATE_FAILED,
                ("direct_endpoint_structure_invalid",),
            )
        status = str(endpoints.get("status") or "").strip().lower()
        if status in failed_statuses:
            return GateOutcome(
                GATE_DIRECT_ENDPOINTS, STATE_FAILED, ("direct_endpoint_status_failed",)
            )
        if status in unavailable_statuses:
            return GateOutcome(
                GATE_DIRECT_ENDPOINTS,
                STATE_FAILED,
                ("direct_endpoint_unavailable",),
            )
        if status == "partial":
            return GateOutcome(
                GATE_DIRECT_ENDPOINTS, STATE_FAILED, ("direct_endpoint_partial",)
            )
        if status not in backed_statuses:
            return GateOutcome(
                GATE_DIRECT_ENDPOINTS,
                STATE_FAILED,
                ("direct_endpoint_status_missing",),
            )

        # The collector's canonical contract nests endpoint rows under
        # ``endpoints``.  Use its shared adapter for extraction, then validate
        # every declared row so malformed/non-finite rows cannot be silently
        # skipped by the adapter.
        if "endpoints" in endpoints:
            canonical = endpoints.get("endpoints")
            if not isinstance(canonical, Mapping):
                return GateOutcome(
                    GATE_DIRECT_ENDPOINTS,
                    STATE_FAILED,
                    ("direct_endpoint_structure_invalid",),
                )
            values = extract_endpoint_values(endpoints)
            if not canonical or not values:
                return GateOutcome(
                    GATE_DIRECT_ENDPOINTS,
                    STATE_FAILED,
                    ("direct_endpoint_values_missing",),
                )
            for key, row in canonical.items():
                if not isinstance(row, Mapping) or str(row.get("status") or "").strip().lower() != "available":
                    return GateOutcome(
                        GATE_DIRECT_ENDPOINTS,
                        STATE_FAILED,
                        ("direct_endpoint_partial",),
                    )
                value = row.get("value")
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    return GateOutcome(
                        GATE_DIRECT_ENDPOINTS,
                        STATE_FAILED,
                        ("direct_endpoint_value_not_finite", str(key)),
                    )
                if not math.isfinite(number):
                    return GateOutcome(
                        GATE_DIRECT_ENDPOINTS,
                        STATE_FAILED,
                        ("direct_endpoint_value_not_finite", str(key)),
                    )
            if len(values) != len(canonical):
                return GateOutcome(
                    GATE_DIRECT_ENDPOINTS,
                    STATE_FAILED,
                    ("direct_endpoint_partial",),
                )
            continue

        # Keep accepting the pre-canonical ``values`` mapping emitted by
        # historical ledgers.
        values = endpoints.get("values")
        if not isinstance(values, Mapping) or not values:
            return GateOutcome(
                GATE_DIRECT_ENDPOINTS,
                STATE_FAILED,
                ("direct_endpoint_values_missing",),
            )
        for key, value in values.items():
            try:
                number = float(value)
            except (TypeError, ValueError):
                return GateOutcome(
                    GATE_DIRECT_ENDPOINTS,
                    STATE_FAILED,
                    ("direct_endpoint_value_not_finite", str(key)),
                )
            if not math.isfinite(number):
                return GateOutcome(
                    GATE_DIRECT_ENDPOINTS,
                    STATE_FAILED,
                    ("direct_endpoint_value_not_finite", str(key)),
                )
    if not seen_endpoints:
        return GateOutcome(
            GATE_DIRECT_ENDPOINTS,
            STATE_NOT_APPLICABLE,
            ("no_direct_endpoints_declared",),
        )
    return GateOutcome(GATE_DIRECT_ENDPOINTS, STATE_PASSED)


def _multi_seed_gate(seeds: Sequence[str], thresholds: AdmissionThresholds) -> GateOutcome:
    if len(seeds) >= thresholds.min_seeds:
        return GateOutcome(GATE_MULTI_SEED, STATE_PASSED)
    return GateOutcome(GATE_MULTI_SEED, STATE_FAILED, ("insufficient_distinct_seeds",))


def _multi_basin_gate(basins: Sequence[str], thresholds: AdmissionThresholds) -> GateOutcome:
    if len(basins) >= thresholds.min_basins:
        return GateOutcome(GATE_MULTI_BASIN, STATE_PASSED)
    if not basins:
        return GateOutcome(GATE_MULTI_BASIN, STATE_FAILED, ("basin_identity_missing",))
    return GateOutcome(GATE_MULTI_BASIN, STATE_FAILED, ("insufficient_distinct_basins",))


def _lobo_gate(
    basin_means: Mapping[str, float],
    loo_means: Mapping[str, float],
    thresholds: AdmissionThresholds,
) -> GateOutcome:
    if len(basin_means) < max(3, thresholds.min_basins):
        return GateOutcome(GATE_LOBO, STATE_FAILED, ("insufficient_basins_for_lobo",))
    if not loo_means:
        return GateOutcome(GATE_LOBO, STATE_FAILED, ("lobo_folds_missing",))
    direction = _direction(statistics.fmean(basin_means.values()), loo_means)
    if direction == "mixed":
        return GateOutcome(GATE_LOBO, STATE_FAILED, ("lobo_direction_unstable",))
    return GateOutcome(GATE_LOBO, STATE_PASSED)


def _permutation_gate(
    basin_means: Mapping[str, float],
    grand_mean: Optional[float],
    thresholds: AdmissionThresholds,
) -> GateOutcome:
    p_value = _sign_flip_p(
        basin_means,
        permutations=thresholds.permutations,
        seed=thresholds.permutation_seed,
    )
    if p_value is None:
        return GateOutcome(GATE_PERMUTATION, STATE_FAILED, ("permutation_requires_two_basins",))
    if grand_mean is not None and p_value <= thresholds.alpha:
        return GateOutcome(GATE_PERMUTATION, STATE_PASSED)
    return GateOutcome(GATE_PERMUTATION, STATE_FAILED, ("permutation_not_significant",))


def _negative_transfer_gate(
    negative_rate: Optional[float],
    direction: str,
    thresholds: AdmissionThresholds,
) -> GateOutcome:
    if negative_rate is None:
        return GateOutcome(GATE_NEGATIVE_TRANSFER, STATE_FAILED, ("no_paired_deltas",))
    adverse_rate = negative_rate if direction != "negative" else 1.0 - negative_rate
    if adverse_rate <= thresholds.max_negative_transfer_rate:
        return GateOutcome(GATE_NEGATIVE_TRANSFER, STATE_PASSED)
    return GateOutcome(GATE_NEGATIVE_TRANSFER, STATE_FAILED, ("adverse_transfer_rate_exceeded",))
