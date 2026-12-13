"""Global-best early stopping for NeuralHydrology training.

NH's built-in ``EarlyStopper`` only starts counting after
``minimum_epochs_before_early_stopping`` because ``check_early_stopping`` is
called only when ``epoch > minimum_epochs``.  The stopper's internal best is
therefore ``inf`` at that point and it never remembers a global best that
occurred before the floor (e.g. the best validation epoch of a continuation
chain can be far below the 40-epoch floor).

This module provides a drop-in replacement that:

- tracks the global best validation loss from the first epoch of each
  continuation segment (and across segments via a state file);
- only stops after ``patience`` epochs without improvement *and* after an
  absolute floor (``early_stopping_floor_epochs``);
- does not couple with ReduceLROnPlateau (the caller must set
  ``dynamic_learning_rate: false`` when this mode is used).

It is installed by monkey-patching ``neuralhydrology.training.basetrainer``
when ``cfg.early_stopping_mode == "global_best"``, so no NH source change is
required.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


STATE_FILENAME = "global_early_stopping_state.json"
ENV_MODE = "HAS_EARLY_STOPPING_MODE"
ENV_FLOOR = "HAS_EARLY_STOPPING_FLOOR"
ENV_PATIENCE = "HAS_EARLY_STOPPING_PATIENCE"
ENV_METRIC = "HAS_EARLY_STOPPING_METRIC"


class GlobalBestEarlyStopper:
    """Stop when the global best validation loss has no improvement for ``patience`` epochs."""

    def __init__(
        self,
        patience: int,
        min_delta: float,
        cfg: Any = None,
    ) -> None:
        self._patience = max(1, int(patience))
        self._min_delta = float(min_delta)
        self._counter = 0
        self._metric = str(os.environ.get(ENV_METRIC, "") or "loss").strip().lower()
        self._best = float("-inf") if self._metric == "nse" else float("inf")
        self._best_epoch = 0
        self._floor = self._resolve_floor(cfg)
        self._epoch = self._starting_epoch(cfg)
        self._state_path = self._state_path_from_cfg(cfg)
        self._restore_state()

    @staticmethod
    def _resolve_floor(cfg: Any) -> int:
        env_floor = os.environ.get(ENV_FLOOR)
        if env_floor:
            try:
                return max(0, int(env_floor))
            except (TypeError, ValueError):
                pass
        try:
            return max(0, int(getattr(cfg, "early_stopping_floor_epochs", 0) or 0))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _starting_epoch(cfg: Any) -> int:
        continue_from = getattr(cfg, "continue_from_epoch", None)
        if continue_from is not None:
            try:
                return int(continue_from)
            except (TypeError, ValueError):
                pass
        if getattr(cfg, "is_continue_training", False):
            base_run_dir = getattr(cfg, "base_run_dir", None)
            if base_run_dir is not None:
                candidates = sorted(
                    Path(base_run_dir).glob("model_epoch*.pt"),
                    key=lambda p: _epoch_from_name(p.name),
                )
                if candidates:
                    return _epoch_from_name(candidates[-1].name)
        return 0

    @staticmethod
    def _state_path_from_cfg(cfg: Any) -> Path | None:
        run_dir = getattr(cfg, "run_dir", None)
        if run_dir is None:
            return None
        return Path(run_dir) / STATE_FILENAME

    def _restore_state(self) -> None:
        if self._state_path is None or not self._state_path.is_file():
            return
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        try:
            if self._metric == "nse":
                self._best = float(payload.get("best") or float("-inf"))
            else:
                self._best = float(payload.get("best") or float("inf"))
            self._best_epoch = max(0, int(payload.get("best_epoch") or 0))
            self._counter = max(0, int(payload.get("counter") or 0))
            restored_epoch = max(0, int(payload.get("epoch") or 0))
            self._epoch = max(self._epoch, restored_epoch)
        except (TypeError, ValueError):
            return

    def _save_state(self) -> None:
        if self._state_path is None:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            self._state_path.write_text(
                json.dumps(
                    {
                        "best": self._best,
                        "best_epoch": self._best_epoch,
                        "counter": self._counter,
                        "epoch": self._epoch,
                        "patience": self._patience,
                        "floor": self._floor,
                    },
                    ensure_ascii=False,
                    indent=1,
                ),
                encoding="utf-8",
            )
        except OSError:
            return

    def check_early_stopping(self, validation_loss: float) -> bool:
        """Record the validation loss and return whether training should stop."""
        self._epoch += 1
        if self._metric == "nse":
            value = _ACTIVE_VALID_METRICS.get("NSE")
            if value is None:
                # Fall back to loss-based monitoring if the NSE metric is
                # unavailable (conservative: do not stop).
                return False
            try:
                nse = float(value)
            except (TypeError, ValueError):
                return False
            if nse != nse or nse in {float("inf"), float("-inf")}:
                return False
            if nse > self._best + self._min_delta:
                self._best = nse
                self._best_epoch = self._epoch
                self._counter = 0
            else:
                self._counter += 1
        else:
            try:
                loss = float(validation_loss)
            except (TypeError, ValueError):
                return False
            if loss != loss or loss in {float("inf"), float("-inf")}:
                return False
            if loss < self._best - self._min_delta:
                self._best = loss
                self._best_epoch = self._epoch
                self._counter = 0
            else:
                self._counter += 1
        self._save_state()
        if self._epoch < self._floor:
            return False
        return self._counter >= self._patience

    @property
    def best(self) -> float:
        return self._best

    @property
    def best_epoch(self) -> int:
        return self._best_epoch

    @property
    def counter(self) -> int:
        return self._counter

    @property
    def epoch(self) -> int:
        return self._epoch


def _epoch_from_name(name: str) -> int:
    import re

    match = re.search(r"model_epoch(\d+)", name)
    if not match:
        return 0
    return int(match.group(1))


def install_global_early_stopping_hook() -> None:
    """Replace NH's EarlyStopper binding when the config requests global-best mode.

    NH imports ``EarlyStopper`` at module level
    (``from neuralhydrology.training.earlystopper import EarlyStopper``), so we
    patch ``BaseTrainer.train_and_validate`` and swap ``basetrainer.EarlyStopper``
    for a cfg-aware factory right before the original method runs.  The factory
    reads the active trainer config from a module-level holder.
    """
    import neuralhydrology.training.basetrainer as basetrainer

    marker = "_has_global_early_stopping_installed"
    if getattr(basetrainer, marker, False):
        return

    original_train_and_validate = basetrainer.BaseTrainer.train_and_validate
    original_early_stopper = basetrainer.EarlyStopper

    active_cfg: list[Any] = []
    active_summarise_holder: list[Any] = []

    def wrap_summarise(original):
        def wrapped():
            result = original()
            if isinstance(result, dict) and "NSE" in result:
                _ACTIVE_VALID_METRICS.update(
                    {key: value for key, value in result.items()}
                )
            return result

        return wrapped

    class _ConfiguredEarlyStopper(GlobalBestEarlyStopper):
        def __init__(self, patience: int, min_delta: float) -> None:
            super().__init__(
                patience=patience,
                min_delta=min_delta,
                cfg=active_cfg[0] if active_cfg else None,
            )

    def patched_train_and_validate(self):
        mode = str(os.environ.get(ENV_MODE, "") or "").strip().lower()
        if mode == "global_best":
            active_cfg.clear()
            active_cfg.append(self.cfg)
            basetrainer.EarlyStopper = _ConfiguredEarlyStopper
            if getattr(self, "experiment_logger", None) is not None:
                marker = "_has_es_valid_metrics_wrap"
                if not getattr(self.experiment_logger, marker, False):
                    self.experiment_logger.summarise = wrap_summarise(
                        self.experiment_logger.summarise
                    )
                    setattr(self.experiment_logger, marker, True)
            # NH's ``dynamic_learning_rate`` property mirrors ``early_stopping``,
            # so the scheduler would otherwise run alongside our stopper. The
            # ReduceLROnPlateau coupling is disabled explicitly; the config still
            # carries its patience/factor so BaseTrainer.__init__ does not crash.
            try:
                self._dynamic_learning_rate = False
            except AttributeError:
                pass
        else:
            basetrainer.EarlyStopper = original_early_stopper
        try:
            return original_train_and_validate(self)
        finally:
            basetrainer.EarlyStopper = original_early_stopper

    basetrainer.BaseTrainer.train_and_validate = patched_train_and_validate
    setattr(basetrainer, marker, True)


_ACTIVE_VALID_METRICS: dict[str, Any] = {}
