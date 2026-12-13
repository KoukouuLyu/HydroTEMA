"""Ordinary graph-proposal controls; all downstream HAS services stay in place."""
from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any, Mapping, Sequence

from hydroautoscientist.search.memory_policy import candidate_prototype_prior


def sample_graph_candidate(
    candidates: Sequence[dict[str, Any]], *, policy: str, seed: int,
    selection_key: str, memory_packet: Mapping[str, Any] | None = None,
    prior_fraction: float = 0.5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample from the actual frontier, optionally mixing in existing priors.

    The prior mode assigns half its probability to uniform exploration by
    default. It reuses the existing prototype scores, not a new predictor or
    an AutoTransfer reproduction. Absent support means uniform sampling.
    """
    if policy not in {"uniform", "prototype_sampling"}:
        raise ValueError(f"Unsupported sampling policy: {policy}")
    if not math.isfinite(prior_fraction) or not 0 <= prior_fraction < 1:
        raise ValueError("Keep 0 <= prior_fraction < 1 so every graph remains selectable")
    ordered = sorted(candidates, key=lambda row: row["candidate_id"])
    ids = [row["candidate_id"] for row in ordered]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("The graph frontier must be nonempty with unique candidate ids")
    priors = [candidate_prototype_prior(row, dict(memory_packet or {}))
              if policy == "prototype_sampling" else {"score": 0.0, "evidence": []}
              for row in ordered]
    total = sum(prior["score"] for prior in priors)
    fraction = prior_fraction if total > 0 else 0.0
    probabilities = [(1 - fraction) / len(ordered) + (fraction * prior["score"] / total if total else 0.0)
                     for prior in priors]
    # Candidate ordering and task-directory names do not change the draw.
    seed_material = json.dumps([int(seed), selection_key], ensure_ascii=False)
    seed_hash = hashlib.sha256(seed_material.encode()).hexdigest()
    selected_index = random.Random(int(seed_hash, 16)).choices(range(len(ordered)), weights=probabilities, k=1)[0]
    record = {"policy": policy, "seed": seed, "selection_key": selection_key,
              "seed_sha256": seed_hash, "candidate_count": len(ids),
              "requested_prior_fraction": prior_fraction, "effective_prior_fraction": fraction,
              "supported_candidates": sum(prior["score"] > 0 for prior in priors),
              "candidate_id": ids[selected_index], "selection_probability": probabilities[selected_index],
              "distribution": [{"candidate_id": cid, "probability": probability, "prototype_prior": prior}
                               for cid, probability, prior in zip(ids, probabilities, priors)],
              "scope": "Graph proposal only. Existing prototype mechanism matching; no physical-cause, novel-method, or whole-search-baseline claim."}
    return ordered[selected_index], record
