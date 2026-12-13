"""Opt-in full-training budgets resolved from the actual NH data loader.

This uses the existing trainer, optimizer and global-best early stopper. Each
fresh or continued full-training segment gets its own bounded update opportunity;
it does not equalize architecture hyperparameters or replace wall-time limits.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any

ENV_CONTRACT = "HAS_TRAINING_UPDATE_CONTRACT"
STATE_FILE = "optimizer_update_budget.json"
CONFIG_KEYS = ("epochs", "early_stopping", "minimum_epochs_before_early_stopping",
               "patience_early_stopping", "patience_dynamic_learning_rate",
               "factor_dynamic_learning_rate", "validate_every", "save_weights_every")


def load_update_contract() -> dict | None:
    path = os.environ.get(ENV_CONTRACT)
    if not path:
        return None
    value = json.loads(Path(path).read_text())
    if value.get("mode") == "absolute_epochs_v1":
        if not 0 < value["min_epochs"] <= value["max_epochs"] or value["patience_epochs"] < 1:
            raise ValueError("Invalid absolute epoch limits")
    elif value.get("mode") == "full_segment_updates_v1":
        if not 0 < value["min_updates"] <= value["max_updates"] or value["patience_updates"] < 1:
            raise ValueError("Invalid optimizer update limits")
    else:
        raise ValueError("Unsupported optimizer update contract")
    return {**value, "contract_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def resolve_update_epochs(contract: dict, batches: int, start_epoch: int) -> dict:
    if batches < 1:
        raise ValueError("Cannot allocate updates to an empty loader")
    if contract.get("mode") == "absolute_epochs_v1":
        maximum = int(contract["max_epochs"]) - start_epoch
        minimum = max(1, int(contract["min_epochs"]) - start_epoch)
        if maximum < minimum:
            raise ValueError("No training opportunity remains below the absolute epoch limit")
        return {"epochs": start_epoch + maximum, "floor_epoch": start_epoch + minimum,
                "patience_epochs": int(contract["patience_epochs"]),
                "maximum_segment_epochs": maximum, "minimum_segment_epochs": minimum}
    maximum = int(contract["max_updates"]) // batches
    minimum = math.ceil(int(contract["min_updates"]) / batches)
    if maximum < max(1, minimum):
        raise ValueError("Whole-epoch training cannot satisfy this update contract")
    return {"epochs": start_epoch + maximum, "floor_epoch": start_epoch + minimum,
            "patience_epochs": math.ceil(int(contract["patience_updates"]) / batches),
            "maximum_segment_epochs": maximum, "minimum_segment_epochs": minimum}


def sync_resolved_update_config(config_path: Path, run_dir: Path) -> None:
    """Return executed budget settings to the original Experimenter config."""
    if not (run_dir / STATE_FILE).exists():
        return
    from ruamel.yaml import YAML
    yaml = YAML()
    requested = yaml.load(config_path.read_text())
    actual = yaml.load((run_dir / "config.yml").read_text())
    requested.update({key: actual[key] for key in CONFIG_KEYS if key in actual})
    # NH stores a segment length; the Experimenter requests an absolute target.
    state = json.loads((run_dir / STATE_FILE).read_text())
    requested["epochs"] = state["epochs"]
    with config_path.open("w") as stream:
        yaml.dump(requested, stream)


def retain_update_checkpoints(run_dir: Path, selected_path: str | None) -> dict | None:
    """Keep the selected and latest checkpoints of this opt-in study only."""
    state_path = run_dir / STATE_FILE
    if not state_path.exists() or not selected_path:
        return None
    state = json.loads(state_path.read_text())
    contract = state["contract"]
    if not contract.get("retain_selected_and_latest_only") or state.get("status") != "completed":
        return None
    if not run_dir.resolve().is_relative_to(Path(contract["study_root"]).resolve()):
        raise ValueError("Checkpoint retention cannot modify a run outside this study")
    retention_path = run_dir / "checkpoint_retention.json"
    if retention_path.exists():
        return json.loads(retention_path.read_text())
    models = {int(match.group(1)): path for path in run_dir.glob("model_epoch*.pt")
              if (match := re.fullmatch(r"model_epoch(\d+)\.pt", path.name))}
    selected = int(re.fullmatch(r"model_epoch(\d+)\.pt", Path(selected_path).name).group(1))
    keep = {selected, max(models)}
    removed, size = 0, 0
    for path in list(run_dir.glob("model_epoch*.pt")) + list(run_dir.glob("optimizer_state_epoch*.pt")):
        match = re.fullmatch(r"(?:model|optimizer_state)_epoch(\d+)\.pt", path.name)
        if match and int(match.group(1)) not in keep:
            size += path.stat().st_size
            path.unlink()
            removed += 1
    record = {"kept_epochs": sorted(keep), "removed_intermediate_files": removed,
              "removed_bytes": size, "scope": "Only newly completed study checkpoints; full curves and configurations retained."}
    retention_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def install_update_budget_hook() -> None:
    contract = load_update_contract()
    if contract is None:
        return
    import neuralhydrology.training.basetrainer as module
    marker = "_has_update_budget_installed"
    if getattr(module, marker, False):
        return
    original = module.BaseTrainer.initialize_training

    def initialize(self: Any) -> None:
        original(self)
        if self._max_updates_per_epoch is not None:
            raise ValueError("The update contract requires an uncapped native epoch")
        batches, start = len(self.loader), int(self._epoch)
        resolved = resolve_update_epochs(contract, batches, start)
        # Native NH loops from start + 1 through start + cfg.epochs, including
        # continuation. Keep its segment length separate from the absolute end.
        settings = {"epochs": resolved["maximum_segment_epochs"], "early_stopping": True,
                    "minimum_epochs_before_early_stopping": 1,
                    "patience_early_stopping": resolved["patience_epochs"],
                    "patience_dynamic_learning_rate": resolved["patience_epochs"],
                    "factor_dynamic_learning_rate": 0.5, "validate_every": 1, "save_weights_every": 1}
        self.cfg.update_config(settings)
        self._early_stopping = True
        self._minimum_epochs_before_early_stopping = 1
        self._patience_early_stopping = resolved["patience_epochs"]
        os.environ.update(HAS_EARLY_STOPPING_MODE="global_best",
                          HAS_EARLY_STOPPING_FLOOR=str(resolved["floor_epoch"]),
                          HAS_EARLY_STOPPING_PATIENCE=str(resolved["patience_epochs"]),
                          HAS_EARLY_STOPPING_METRIC="loss")
        run_dir = Path(self.cfg.run_dir)
        self.cfg.dump_config(run_dir, filename="resolved_update_budget_config.yml")
        (run_dir / "config.yml").replace(run_dir / "requested_epoch_config.yml")
        (run_dir / "resolved_update_budget_config.yml").replace(run_dir / "config.yml")
        state = {"contract": contract, **resolved, "start_epoch": start,
                 "batches_per_epoch": batches, "effective_samples": len(self.loader.dataset),
                 "batch_size": self.cfg.batch_size, "sequence_length": self.cfg.seq_length,
                 "optimizer_updates_completed": 0, "completed_epochs": 0,
                 "status": "initialized", "scope": "This training segment only; previous segments remain separately charged."}

        def save() -> None:
            target = run_dir / STATE_FILE
            temporary = target.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(state, indent=2) + "\n")
            temporary.replace(target)

        step = self.optimizer.step
        def counted_step(*args, **kwargs):
            result = step(*args, **kwargs)
            state["optimizer_updates_completed"] += 1
            return result
        self.optimizer.step = counted_step
        train_epoch = self._train_epoch
        def counted_epoch(*args, **kwargs):
            state["status"] = "training"
            try:
                result = train_epoch(*args, **kwargs)
                state["completed_epochs"] += 1
                return result
            finally:
                save()
        self._train_epoch = counted_epoch
        train = self.train_and_validate
        def counted_train(*args, **kwargs):
            try:
                result = train(*args, **kwargs)
                state["status"] = "completed"
                minimum_updates = (resolved["minimum_segment_epochs"] * batches
                                   if contract.get("mode") == "absolute_epochs_v1" else contract["min_updates"])
                state["minimum_update_opportunity_reached"] = state["optimizer_updates_completed"] >= minimum_updates
                return result
            except BaseException:
                state["status"] = "failed"
                raise
            finally:
                save()
        self.train_and_validate = counted_train
        save()

    module.BaseTrainer.initialize_training = initialize
    setattr(module, marker, True)
