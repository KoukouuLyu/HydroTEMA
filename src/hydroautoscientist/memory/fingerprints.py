"""Stable experiment fingerprint helpers."""

import hashlib
import json
from typing import Any, Dict, Optional

from hydroautoscientist.domain.mechanism_graph import architecture_graph_hash


DATASET_SPLIT_FIELDS = ("dataset", "basin_file", "train_start_date", "train_end_date", "validation_start_date", "validation_end_date", "test_start_date", "test_end_date")
ARCHITECTURE_FIELDS = ("architecture_family", "data_driven_backbone", "conceptual_module", "physics_module", "physics_formula", "coupling_strategy", "coupling_level", "coupling_object", "coupling_constraint_type", "generation_mode", "module_ids")
TRAINING_CONFIG_FIELDS = ("learning_rate", "epochs", "batch_size", "hidden_size", "seq_length", "output_dropout", "optimizer", "loss", "seed")


def make_experiment_fingerprint(payload: Dict[str, Any]) -> str:
    """Return a short stable fingerprint for an experiment payload."""
    canonical = json.dumps(payload or {}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def build_experiment_fingerprint_payload(
    *,
    task_id: str,
    dataset_split: Optional[Dict[str, Any]] = None,
    architecture: Optional[Dict[str, Any]] = None,
    action: Optional[Dict[str, Any]] = None,
    training_config: Optional[Dict[str, Any]] = None,
    random_seed: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build the canonical identity payload recommended for duplicate filtering."""
    payload = {
        "task_id": str(task_id or ""),
        "dataset_split": _project_fields(dataset_split or {}, DATASET_SPLIT_FIELDS),
        "architecture_signature": _project_fields(architecture or {}, ARCHITECTURE_FIELDS),
        "action": _project_fields(action or {}, ("action_type", "content", "target_component")),
        "training_config": _project_fields(training_config or {}, TRAINING_CONFIG_FIELDS),
    }
    graph_hash = architecture_graph_hash(architecture)
    if graph_hash:
        payload["architecture_signature"]["canonical_graph_hash"] = graph_hash
    seed = random_seed
    if seed is None:
        seed = (training_config or {}).get("seed")
    if seed is not None:
        payload["random_seed"] = seed
    return payload


def _project_fields(source: Dict[str, Any], fields: tuple[str, ...]) -> Dict[str, Any]:
    projected: Dict[str, Any] = {}
    for field in fields:
        value = source.get(field)
        if value in (None, "", [], {}):
            continue
        if isinstance(value, list):
            projected[field] = [str(item) for item in value]
        else:
            projected[field] = value
    return projected
