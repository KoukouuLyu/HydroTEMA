"""Experimental graph proposals using conditional experience about legal edits.

The neutral and frozen controls share the exact candidate-relation graph. This
module does not generate graphs, train models, or replace the native HAS route.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import random
from typing import Any, Mapping, Sequence

from hydroautoscientist.search.memory_policy import candidate_prototype_prior


def direction_score(support: Mapping[str, Any]) -> float:
    """Shrink weighted observed win/loss directions toward an uninformed half.

    This is a proposal weight, not a calibrated success probability or target
    NSE forecast. The caller supplies deduplicated, stage-compatible evidence
    from summarize_graph_edit_support; one transition must not vote per epoch.
    """
    positive, total = 0.0, 0.0
    records = support.get("records") or []
    if len({row["case_id"] for row in records}) != len(records):
        raise ValueError("Duplicate case votes in an edit support packet")
    for row in records:
        weight, delta = float(row["weight"]), float(row["delta_nse"])
        if not math.isfinite(weight) or not 0 <= weight <= 1 or not math.isfinite(delta):
            raise ValueError("Expected finite edit outcomes and context weights in [0, 1]")
        total += weight
        positive += weight * (1.0 if delta > 0 else 0.5 if delta == 0 else 0.0)
    return (1.0 + positive) / (2.0 + total)


def sample_graph_relation(
    *, candidates: Sequence[dict[str, Any]], root_ids: Sequence[str],
    pairs: Sequence[Mapping[str, Any]], mode: str, seed: int, selection_key: str,
    memory_packet: Mapping[str, Any] | None = None, prior_fraction: float = 0.5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prefer a historical starting family, then an unmodified or edited graph.

    First use the original prototype prior plus uniform exploration on roots.
    Within each root's legal neighborhood, the root has weight 0.5 and every
    child has the regularized direction score. Sum paths that reach the same
    graph. Neutral ignores edit outcomes; frozen uses source-only support;
    updated also uses local support. All three keep every candidate selectable.
    """
    if mode not in {"neutral", "frozen", "updated"}:
        raise ValueError("Unknown relation proposal mode")
    if not math.isfinite(prior_fraction) or not 0 <= prior_fraction < 1:
        raise ValueError("Keep a positive uniform exploration fraction")
    ordered = sorted(candidates, key=lambda row: row["candidate_id"])
    by_id = {row["candidate_id"]: row for row in ordered}
    roots = sorted(root_ids)
    if not ordered or len(by_id) != len(ordered) or not roots or len(set(roots)) != len(roots):
        raise ValueError("Unique candidates and roots are required")
    if not set(roots) <= by_id.keys():
        raise ValueError("Roots must belong to the common candidate frontier")
    edges: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for pair in pairs:
        parent, child = pair["parent_candidate"], pair["child_candidate"]
        if parent not in roots or child not in by_id or child == parent:
            raise ValueError("Each relation must connect a root to a distinct available child")
        if child in edges[parent]:
            raise ValueError("Duplicate graph pair must not receive extra proposal mass")
        edges[parent][child] = pair
    prior = {root: candidate_prototype_prior(by_id[root], dict(memory_packet or {})) for root in roots}
    prior_total = sum(item["score"] for item in prior.values())
    fraction = prior_fraction if prior_total > 0 else 0.0
    marginal, paths = defaultdict(float), []
    for root in roots:
        root_probability = (1 - fraction) / len(roots) + (fraction * prior[root]["score"] / prior_total if prior_total else 0)
        scores = {root: 0.5}
        for child, pair in edges[root].items():
            scores[child] = 0.5 if mode == "neutral" else direction_score(pair["support"][mode])
        normalizer = sum(scores.values())
        for child, score in sorted(scores.items()):
            joint = root_probability * score / normalizer
            marginal[child] += joint
            paths.append({"parent_candidate": root, "child_candidate": child,
                          "edit_direction_score": score, "root_probability": root_probability,
                          "within_root_probability": score / normalizer, "joint_probability": joint})
    if set(marginal) != by_id.keys() or not all(value > 0 for value in marginal.values()):
        raise ValueError("Every graph must retain an available proposal path")
    if not math.isclose(sum(marginal.values()), 1.0, abs_tol=1e-10):
        raise ValueError("Proposal probabilities do not sum to one")
    ids = [row["candidate_id"] for row in ordered]
    probabilities = [marginal[key] for key in ids]
    seed_digest = hashlib.sha256(json.dumps([int(seed), selection_key], ensure_ascii=False).encode()).hexdigest()
    selected = random.Random(int(seed_digest, 16)).choices(ids, weights=probabilities, k=1)[0]
    return by_id[selected], {
        "version": "graph_relation_proposal_v1", "mode": mode, "candidate_id": selected,
        "seed": seed, "selection_key": selection_key, "seed_sha256": seed_digest,
        "candidate_count": len(ids), "root_count": len(roots), "pair_count": len(pairs),
        "requested_prior_fraction": prior_fraction, "effective_prior_fraction": fraction,
        "root_priors": prior, "paths": paths,
        "distribution": [{"candidate_id": key, "probability": marginal[key]} for key in ids],
        "scope": "Experimental graph proposal only. Legal-edit analogy and weighted outcome directions are uncertain; no calibrated probability, target gain, unique physical cause, or validated research benefit is claimed.",
    }
