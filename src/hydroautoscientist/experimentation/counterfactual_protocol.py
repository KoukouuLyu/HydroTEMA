"""Frozen protocol helpers for shared-parent counterfactual branches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


FROZEN_V2_CONFIG = {
    "epochs": 30,
    "seq_length": 180,
    "batch_size": 128,
    "hidden_size": 64,
    "predict_last_n": 1,
    "initial_forget_bias": 3,
    "output_dropout": 0.2,
    "validate_every": 1,
    "save_weights_every": 1,
}

V3_ARMS = {
    "control_parent": "parent_cudalstm",
    "hbv_embedding": "hbv_embedding",
    "gr4j_embedding": "gr4j_embedding",
    "baseflow_constraint": "baseflow_constraint",
}


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Return a stable SHA256 for a JSON-compatible mapping."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_source_template(
    template_config: Mapping[str, Any],
    *,
    seed: int,
) -> None:
    """Require the source template to be one frozen v2 epoch-30 config."""
    if not str(template_config.get("model") or "").strip():
        raise ValueError("Template config is missing its model")
    if int(template_config.get("seed") or -1) != int(seed):
        raise ValueError(
            f"Template seed mismatch: expected={seed}, observed={template_config.get('seed')!r}"
        )
    mismatches = {
        key: {"expected": expected, "observed": template_config.get(key)}
        for key, expected in FROZEN_V2_CONFIG.items()
        if template_config.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"Template is not a frozen v2 epoch-30 config: {mismatches}")


def build_counterfactual_training_config(
    *,
    template_config: Mapping[str, Any],
    initialized_checkpoint_path: Path,
    run_dir: Path,
    experiment_name: str,
    seed: int,
    gpu: int,
    incremental_epochs: int = 10,
    learning_rate: float = 1e-4,
) -> dict[str, Any]:
    """Build a fresh-optimizer NH config initialized from one mapped checkpoint.

    NeuralHydrology loads ``checkpoint_path`` before constructing a new optimizer in
    an ordinary fresh run. The protocol therefore does not restore parent Adam state.
    """
    validate_source_template(template_config, seed=seed)
    if incremental_epochs <= 0:
        raise ValueError("Incremental epochs must be positive")
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive")
    if not str(experiment_name).strip():
        raise ValueError("Experiment name must be non-empty")

    config = {str(key): value for key, value in template_config.items()}
    config.update(
        {
            "experiment_name": str(experiment_name),
            "run_dir": str(Path(run_dir).resolve()),
            "checkpoint_path": str(Path(initialized_checkpoint_path).resolve()),
            "seed": int(seed),
            "epochs": int(incremental_epochs),
            "learning_rate": {0: float(learning_rate)},
            "device": "cpu" if int(gpu) < 0 else f"cuda:{int(gpu)}",
            "validate_every": 1,
            "validate_n_random_basins": 1,
            "save_weights_every": 1,
            "save_validation_results": False,
            "save_train_data": False,
        }
    )
    return config


def select_v2_records(
    manifest: Mapping[str, Any],
    *,
    basin_id: str,
    seed: int,
    arm: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select the unique parent and branch template records from the v2 manifest."""
    if arm not in V3_ARMS:
        raise ValueError(f"Unsupported v3 arm {arm!r}; expected one of {sorted(V3_ARMS)}")
    rows = [
        dict(row)
        for row in manifest.get("tasks") or []
        if str(row.get("basin_id")) == str(basin_id)
        and int(row.get("experiment_seed") or -1) == int(seed)
    ]

    def unique(source_arm: str) -> dict[str, Any]:
        matches = [row for row in rows if row.get("arm") == source_arm]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one {basin_id}|seed={seed}|arm={source_arm} record, got {len(matches)}"
            )
        return matches[0]

    return unique("parent_cudalstm"), unique(V3_ARMS[arm])
