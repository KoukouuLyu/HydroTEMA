"""Generate an upstream negative control for grouped temporal-SHAP reports.

This module is intentionally a small, offline boundary.  It accepts only a
completed Parent (the unchanged base model) validation report and shuffles
the semantic labels of its grouped SHAP rows.  Attribution values, scenario
names, and every other report field are copied byte-for-byte at the JSON
meaning level.  No candidate, Child, score, training, or online state is
needed by the generator.

The returned object contains both the copied report and redundant top-level
provenance fields.  The top-level fields keep the object consumable by the
existing offline evidence adapter, while ``provenance`` is the canonical
auditable record for new callers.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from typing import Any


PERMUTATION_LEVEL = "variable_time_semantics"
SHAP_METHOD = "grouped_permutation_shap_v1"
SHAP_SCENARIOS = ("peak", "recession", "normal", "low_flow")

# These values mean that the sealed test partition was not read.  The
# explicit ``forbidden_fail_closed`` spelling is accepted because some
# manifests distinguish an intentional fail-closed block from the runner's
# ordinary forbidden marker.
SAFE_TEST_ACCESS = frozenset(
    {False, "forbidden", "forbidden_by_runner", "forbidden_fail_closed"}
)


def _is_safe_test_access(value: Any) -> bool:
    return value is False or (
        isinstance(value, str) and value in SAFE_TEST_ACCESS
    )


def canonical_sha256(value: Any) -> str:
    """Return the SHA-256 of a deterministic JSON representation.

    Parent reports are JSON artifacts.  Rejecting non-JSON values here is
    deliberate: a provenance hash that depends on Python object repr would
    not be auditable or reproducible in another process.
    """

    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Parent SHAP report must be JSON-serializable") from exc
    return hashlib.sha256(encoded).hexdigest()


def _normal_key(raw_key: Any) -> str:
    return "".join(ch for ch in str(raw_key).lower() if ch.isalnum())


def _reject_unsafe_content(value: Any, path: tuple[str, ...] = ()) -> None:
    """Fail closed on sealed-test or post-Child fields.

    The generator does not consume candidate/Child information.  Rejecting
    those fields, instead of silently carrying them into a negative-control
    artifact, makes accidental mixing of post-outcome data visible.
    """

    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = _normal_key(raw_key)
            location = ".".join((*path, str(raw_key)))

            if key in {"sealedtest", "sealedtestaccess"}:
                raise ValueError(f"sealed test field is forbidden at {location}")
            if key == "testaccess" and not _is_safe_test_access(item):
                raise ValueError("Parent SHAP report has unsafe test access")
            if key == "childoutcomesincluded" and item is False:
                _reject_unsafe_content(item, (*path, str(raw_key)))
                continue

            # These names cover explicit score/result containers without
            # banning harmless fields such as ``model_output``.
            if (
                key in {
                    "candidate",
                    "candidates",
                    "candidatescore",
                    "candidatescores",
                    "child",
                    "childresult",
                    "childresults",
                    "childoutcome",
                    "childoutcomes",
                    "outcome",
                    "outcomes",
                    "rankingscore",
                    "rankingscores",
                    "deltanse",
                }
                or "childresult" in key
                or "childoutcome" in key
                or "candidatescore" in key
            ):
                raise ValueError(f"candidate/Child result field is forbidden at {location}")

            if key in {"period", "datasplit", "split", "partition", "metricsplit"}:
                if isinstance(item, str) and item.lower() in {"test", "sealed_test"}:
                    raise ValueError("Parent SHAP report accesses sealed_test")

            _reject_unsafe_content(item, (*path, str(raw_key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_unsafe_content(item, (*path, str(index)))
    elif isinstance(value, str) and value.lower() == "sealed_test":
        raise ValueError("Parent SHAP report contains sealed_test")


def _require_semantic_label(group: Mapping[str, Any], scenario: str, index: int) -> tuple[str, str]:
    variable = group.get("variable")
    horizon = group.get("horizon")
    if not isinstance(variable, str) or not variable.strip():
        raise ValueError(f"scenario {scenario!r} group {index} has no variable semantic")
    if not isinstance(horizon, str) or not horizon.strip():
        raise ValueError(f"scenario {scenario!r} group {index} has no horizon semantic")
    return variable, horizon


def _scenario_groups(
    scenarios: Mapping[str, Any],
) -> tuple[dict[str, list[tuple[str, str]]], set[tuple[str, str]]]:
    """Validate grouped rows and return per-scenario and global semantics."""

    if not scenarios:
        raise ValueError("Parent SHAP report must contain scenarios")

    per_scenario: dict[str, list[tuple[str, str]]] = {}
    for scenario, row in scenarios.items():
        if not isinstance(scenario, str) or not scenario:
            raise ValueError("scenario names must be non-empty strings")
        if not isinstance(row, Mapping):
            raise ValueError(f"scenario {scenario!r} must be a mapping")
        groups = row.get("groups")
        if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence):
            raise ValueError(f"scenario {scenario!r} must contain a groups sequence")

        labels: list[tuple[str, str]] = []
        for index, raw_group in enumerate(groups):
            if not isinstance(raw_group, Mapping):
                raise ValueError(f"scenario {scenario!r} groups must contain mappings")
            label = _require_semantic_label(raw_group, scenario, index)
            if label in labels:
                raise ValueError(
                    f"scenario {scenario!r} repeats semantic {label!r}"
                )
            labels.append(label)
        per_scenario[scenario] = labels

    semantic_sets = {frozenset(labels) for labels in per_scenario.values()}
    if len(semantic_sets) != 1:
        raise ValueError("all scenarios must contain the same semantic labels")
    semantics = set(next(iter(semantic_sets)))
    if len(semantics) < 2:
        raise ValueError("at least two unique (variable, horizon) semantics are required")
    return per_scenario, semantics


def _build_mapping(semantics: set[tuple[str, str]], seed: int) -> list[dict[str, dict[str, str]]]:
    ordered = sorted(semantics)
    targets = list(ordered)
    random.Random(seed).shuffle(targets)

    # A negative control must actually change labels.  A seeded shuffle can
    # legally return the identity permutation (especially for two labels), so
    # use a deterministic transposition in that one case.
    if targets == ordered:
        targets[0], targets[1] = targets[1], targets[0]

    return [
        {
            "source": {"variable": source[0], "horizon": source[1]},
            "target": {"variable": target[0], "horizon": target[1]},
        }
        for source, target in zip(ordered, targets)
    ]


def _validate_parent_report(report: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if not isinstance(report, Mapping):
        raise TypeError("Parent SHAP report must be a mapping")
    _reject_unsafe_content(report)

    if report.get("status") != "completed":
        raise ValueError("Parent SHAP report must have status=completed")
    if report.get("period") != "validation":
        raise ValueError("Parent SHAP report must have period=validation")
    if not _is_safe_test_access(report.get("test_access")):
        raise ValueError("Parent SHAP report requires forbidden test access")
    if report.get("inference_only") is not True:
        raise ValueError("Parent SHAP report must be inference_only")
    if report.get("training_started") is not False:
        raise ValueError("Parent SHAP report must have training_started=false")

    aggregate = report.get("aggregate")
    if not isinstance(aggregate, Mapping) or aggregate.get("method") != SHAP_METHOD:
        raise ValueError("Parent SHAP report must use grouped_permutation_shap_v1")
    scenarios = aggregate.get("scenarios")
    if not isinstance(scenarios, Mapping):
        raise ValueError("Parent SHAP report aggregate must contain scenarios")
    if set(scenarios) != set(SHAP_SCENARIOS):
        raise ValueError("Parent SHAP report must contain all four frozen scenarios")
    return aggregate, scenarios


def generate_negative_control_report(
    report: Mapping[str, Any],
    *,
    seed: int,
) -> dict[str, Any]:
    """Return a seeded variable/time-semantic negative-control artifact.

    Only ``variable`` and ``horizon`` in each ``aggregate.scenarios[*].groups``
    row are changed.  The same source-to-target mapping is applied to every
    scenario.  The input mapping is never mutated.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("negative-control seed must be an explicit integer")

    aggregate, scenarios = _validate_parent_report(report)
    _, semantics = _scenario_groups(scenarios)
    mapping = _build_mapping(semantics, seed)
    mapping_by_source = {
        (
            row["source"]["variable"],
            row["source"]["horizon"],
        ): row["target"]
        for row in mapping
    }

    source_sha256 = canonical_sha256(report)
    permutation_core = {
        "permutation_level": PERMUTATION_LEVEL,
        "seed": seed,
        "mapping": mapping,
    }
    permutation_sha256 = canonical_sha256(permutation_core)

    report_copy = copy.deepcopy(report)
    try:
        aggregate_copy = report_copy["aggregate"]
        scenario_copy = aggregate_copy["scenarios"]
        for scenario, row in scenario_copy.items():
            groups = row["groups"]
            for group in groups:
                source = (group["variable"], group["horizon"])
                target = mapping_by_source[source]
                group["variable"] = target["variable"]
                group["horizon"] = target["horizon"]
    except (KeyError, TypeError, AttributeError) as exc:
        # A read-only/custom Mapping cannot be safely rewritten while
        # preserving the report.  Failing closed is preferable to silently
        # rebuilding only part of the artifact.
        raise ValueError("Parent SHAP report must contain mutable JSON mappings") from exc

    provenance = {
        "source_sha256": source_sha256,
        "permutation_level": PERMUTATION_LEVEL,
        "seed": seed,
        "mapping": copy.deepcopy(mapping),
        "permutation_sha256": permutation_sha256,
    }

    # Keep the fields at the top level as well as in provenance for the
    # existing offline adapter's artifact boundary.
    return {
        "report": report_copy,
        "source_sha256": source_sha256,
        "permutation_level": PERMUTATION_LEVEL,
        "seed": seed,
        "mapping": copy.deepcopy(mapping),
        "permutation_sha256": permutation_sha256,
        "provenance": provenance,
    }


__all__ = [
    "PERMUTATION_LEVEL",
    "SHAP_METHOD",
    "SAFE_TEST_ACCESS",
    "SHAP_SCENARIOS",
    "canonical_sha256",
    "generate_negative_control_report",
]
