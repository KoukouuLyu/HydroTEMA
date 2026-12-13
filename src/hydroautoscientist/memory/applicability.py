"""Opt-in, case-specific applicability for frozen historical evidence.

Rules authorize evidence for a stated target/context. They do not estimate a
transfer radius or turn a positive source NSE into a causal improvement claim.
An empty rule set deliberately means abstain, not nearest-neighbour fallback.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping


def applicability_digest(policy: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(policy, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def validate_applicability(
    policy: Mapping[str, Any],
    manifest: Mapping[str, Any],
    rows: list[dict[str, Any]],
    query_context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if policy.get("schema_version") != 1 or not policy.get("policy_id"):
        raise ValueError("memory applicability requires schema_version=1 and policy_id")
    for key in ("snapshot_id", "snapshot_sha256"):
        if not policy.get(key) or policy[key] != manifest.get(key):
            raise ValueError(f"memory applicability {key} mismatch")
    projection = (manifest.get("source") or {}).get("projection_sha256")
    if not projection or policy.get("projection_sha256") != projection:
        raise ValueError("memory applicability projection mismatch")
    if query_context.get("projection_sha256") != projection:
        raise ValueError("memory applicability target projection mismatch")
    rules = policy.get("rules")
    if not isinstance(rules, list):
        raise ValueError("memory applicability rules must be an explicit list")
    available = {row["canonical_experience_hash"] for row in rows}
    ids = set()
    for rule in rules:
        if not isinstance(rule, Mapping) or not rule.get("rule_id"):
            raise ValueError("memory applicability rule requires rule_id")
        if rule["rule_id"] in ids:
            raise ValueError("memory applicability duplicate rule_id")
        ids.add(rule["rule_id"])
        for key in ("canonical_experience_hashes", "target_basin_ids"):
            values = rule.get(key)
            if not isinstance(values, list) or not values or not all(
                isinstance(v, str) and v and v != "*" for v in values
            ):
                raise ValueError(f"memory applicability rule requires explicit {key}")
        if not set(rule["canonical_experience_hashes"]).issubset(available):
            raise ValueError("memory applicability rule contains unknown experience hashes")
        context = rule.get("target_context")
        if not isinstance(context, Mapping) or not all(context.get(k) for k in
                ("forcing", "record_start", "record_end")):
            raise ValueError("memory applicability rule requires forcing and record dates")
        if not rule.get("evidence_reference"):
            raise ValueError("memory applicability rule requires evidence_reference")
        radius = rule.get("max_distance")
        if radius is not None and (not math.isfinite(float(radius)) or float(radius) < 0):
            raise ValueError("memory applicability max_distance must be finite and nonnegative")
    return rules


def matching_rule_ids(
    rules: list[dict[str, Any]],
    row: Mapping[str, Any],
    distance: float,
    basin_id: str,
    query_context: Mapping[str, Any],
) -> list[str]:
    return [rule["rule_id"] for rule in rules
            if row["canonical_experience_hash"] in rule["canonical_experience_hashes"]
            and basin_id in rule["target_basin_ids"]
            and all(query_context.get(k) == v for k, v in rule["target_context"].items())
            and (rule.get("max_distance") is None or distance <= float(rule["max_distance"]))]


def effective_historical_memory_mode(
    constraints: Mapping[str, Any], configured: str,
) -> str:
    """Keep unreviewed/empty gated history out of every downstream agent path."""
    protocol = constraints.get("experiment_protocol") or {}
    policy = protocol.get("memory_applicability") or constraints.get("memory_applicability")
    if not policy or configured == "disabled":
        return configured
    audit = constraints.get("memory_snapshot_retrieval") or {}
    gate = audit.get("applicability") or {}
    representation = constraints.get("basin_representation") or {}
    if (gate.get("policy_sha256") != applicability_digest(policy)
            or audit.get("snapshot_id") != policy.get("snapshot_id")
            or audit.get("query_basin_id") != representation.get("basin_id")
            or gate.get("query_context") != representation.get("source")
            or not gate.get("selected_count", 0)):
        return "disabled"
    return configured
