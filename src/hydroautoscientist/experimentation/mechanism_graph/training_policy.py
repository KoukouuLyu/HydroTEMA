"""Checkpoint policy for graph-preserving continuation versus architecture change."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


def apply_graph_checkpoint_policy(
    config: Mapping[str, Any],
    *,
    parent_graph_hash: str | None,
    child_graph_hash: str,
) -> dict[str, Any]:
    """Return a copied config with cross-architecture continuation disabled.

    Parent is a scientific comparator, not an initialization source. A missing
    parent hash is treated as a new architecture. Only an exact canonical graph
    hash match may retain a caller-provided checkpoint.
    """

    child = str(child_graph_hash or "").strip()
    if not child:
        raise ValueError("child_graph_hash must be non-empty")
    parent = str(parent_graph_hash or "").strip()
    result = deepcopy(dict(config))
    result["canonical_graph_hash"] = child
    if parent != child:
        result["checkpoint_path"] = None
        result["is_continue_training"] = False
        result["base_run_dir"] = None
        result["training_mode"] = "fresh_architecture_training"
        result["checkpoint_policy_reason"] = "canonical_graph_hash_changed"
    else:
        result["training_mode"] = "same_architecture_continuation"
        result["checkpoint_policy_reason"] = "canonical_graph_hash_unchanged"
    return result
