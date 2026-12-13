"""HydroAutoScientist regularization hooks for NeuralHydrology."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, List, Mapping, Optional

import torch

try:
    from neuralhydrology.training import regularization as nh_regularization
except ModuleNotFoundError:
    nh_regularization = None

_BaseRegularization = (
    nh_regularization.BaseRegularization
    if nh_regularization is not None
    else torch.nn.Module
)
_CLASS_USES_NH_BASE = nh_regularization is not None


ADAPTIVE_STATE_FILENAME = "physics_penalty_adaptive_state.json"

ADAPTIVE_DEFAULTS = {
    "initial_weight": 0.1,
    "min_weight": 0.001,
    "min_weight": 0.001,
    "max_multiplier": 10.0,
    "max_weight": None,
    "target_reduction": 0.5,
    "sustain_weight": 0.1,
    "target_ratio": 0.1,
    "anneal_after_activation": True,
    "ema_decay": 0.99,
    "growth_rate": 0.02,
    "warmup_steps": 20,
    "state_save_interval": 500,
}


class PhysicsPenaltyRegularization(_BaseRegularization):
    """Add model-returned physics_penalty tensors to the NH training objective.

    ``weight`` may be a plain float (fixed mode, unchanged behaviour) or a
    mapping of adaptive parameters (adaptive mode). In adaptive mode the
    module maintains an EMA of the penalty and scales the weight until the
    penalty has fallen by ``target_reduction`` relative to its warmup baseline
    (the activation threshold). After activation the weight is either held at
    its current value or annealed to ``sustain_weight``, preventing the
    over-constraint regime observed in the v3 strength sweep.

    NH reads ``self.weight`` on every loss step after calling ``forward``, so
    updating it here takes effect one step later without any NH modification.
    """

    def __init__(
        self,
        cfg: Any,
        weight: float | Mapping[str, Any] = 1.0,
        *,
        output_key: str = "physics_penalty",
    ):
        self.output_key = str(output_key).strip()
        if not self.output_key:
            raise ValueError("Physics regularization output_key must be non-empty")
        self._adaptive = isinstance(weight, Mapping)
        if self._adaptive:
            params = {**ADAPTIVE_DEFAULTS, **{str(k): v for k, v in dict(weight).items()}}
            self._params = params
            initial_weight = float(params["initial_weight"])
        else:
            self._params = None
            initial_weight = float(weight)
        if _CLASS_USES_NH_BASE:
            super().__init__(cfg=cfg, name=self.output_key, weight=initial_weight)
        else:
            super().__init__()
            self.cfg = cfg
            self.name = self.output_key
            self.weight = initial_weight
        self._steps = 0
        self._penalty_ema: float | None = None
        self._baseline_penalty: float | None = None
        self._main_loss_ema: float | None = None
        self._activated = False
        self._capped_without_activation = False
        if self._adaptive:
            self._state_save_interval = int(
                self._params.get("state_save_interval", 500)
            )
            self._target_ratio = float(self._params.get("target_ratio", 0.1))
            if getattr(cfg, "is_continue_training", False):
                self._restore_adaptive_state(getattr(cfg, "base_run_dir", None))

    @property
    def adaptive(self) -> bool:
        return self._adaptive

    @property
    def activated(self) -> bool:
        return self._activated

    @property
    def capped_without_activation(self) -> bool:
        return self._capped_without_activation

    def _max_weight(self) -> float:
        explicit = self._params.get("max_weight")
        if explicit is not None:
            return float(explicit)
        return float(self._params["initial_weight"]) * float(
            self._params["max_multiplier"]
        )

    def _state_path(self) -> Optional[Path]:
        run_dir = getattr(self.cfg, "run_dir", None)
        if run_dir is None:
            return None
        return Path(run_dir) / self._adaptive_state_filename()

    def _adaptive_state_filename(self) -> str:
        if self.output_key == "physics_penalty":
            return ADAPTIVE_STATE_FILENAME
        safe_key = re.sub(r"[^a-zA-Z0-9_.-]+", "_", self.output_key)
        return f"{safe_key}_adaptive_state.json"

    def _state_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "weight": float(self.weight),
            "steps": int(self._steps),
            "penalty_ema": self._penalty_ema,
            "baseline_penalty": self._baseline_penalty,
            "main_loss_ema": self._main_loss_ema,
            "activated": bool(self._activated),
            "capped_without_activation": bool(self._capped_without_activation),
        }

    def _save_adaptive_state(self) -> None:
        """Persist controller state into the current run directory.

        NH creates a fresh subprocess for every continuation segment, so the
        in-memory controller would otherwise restart from ``initial_weight``
        on each segment. Writing periodically keeps at most
        ``state_save_interval`` steps of state loss even if a segment is
        interrupted. Failures are non-fatal: the controller still works, it
        only loses cross-segment continuity.
        """
        path = self._state_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(self._state_payload(), ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
        except OSError:
            return

    def _restore_adaptive_state(self, base_run_dir: Any) -> None:
        """Restore controller state saved by the previous continuation segment."""
        if base_run_dir is None:
            return
        path = Path(base_run_dir) / self._adaptive_state_filename()
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        try:
            restored_weight = float(payload.get("weight", self.weight))
        except (TypeError, ValueError):
            restored_weight = self.weight
        min_weight = float(self._params.get("min_weight", 0.001))
        max_weight = self._max_weight()
        self.weight = min(max_weight, max(min_weight, restored_weight))
        try:
            self._steps = max(0, int(payload.get("steps", 0)))
        except (TypeError, ValueError):
            pass
        ema = payload.get("penalty_ema")
        self._penalty_ema = float(ema) if ema is not None else None
        baseline = payload.get("baseline_penalty")
        self._baseline_penalty = float(baseline) if baseline is not None else None
        main_ema = payload.get("main_loss_ema")
        self._main_loss_ema = float(main_ema) if main_ema is not None else None
        self._activated = bool(payload.get("activated", False))
        self._capped_without_activation = bool(
            payload.get("capped_without_activation", False)
        )

    def update_scale(self, main_loss: Any) -> None:
        """Feed the main-loss magnitude into the controller.

        Called by the training loop once per step with the unregularized main
        loss. The controller keeps an EMA of the main loss so the physics
        penalty weight can be calibrated to a target share of the main loss
        (``target_ratio``), which makes the constraint magnitude comparable
        across mechanisms whose ``physics_penalty`` differs by orders of
        magnitude (e.g. baseflow ~0.01 vs water-balance ~1.0).
        """
        if not self._adaptive:
            return
        try:
            value = float(main_loss.detach().float().mean().item())
        except (TypeError, ValueError, AttributeError):
            return
        if not (value == value) or value in {float("inf"), float("-inf")}:
            return
        decay = float(self._params.get("ema_decay", 0.99))
        if self._main_loss_ema is None:
            self._main_loss_ema = value
        else:
            self._main_loss_ema = decay * self._main_loss_ema + (1.0 - decay) * value

    def _update_ema(self, value: float) -> None:
        decay = float(self._params["ema_decay"])
        if self._penalty_ema is None:
            self._penalty_ema = value
        else:
            self._penalty_ema = decay * self._penalty_ema + (1.0 - decay) * value
        warmup = int(self._params["warmup_steps"])
        if self._steps == warmup:
            self._baseline_penalty = self._penalty_ema

    def _ratio_calibrated_weight(self) -> Optional[float]:
        """Return the weight that makes penalty a ``target_ratio`` share of main loss."""
        if self._main_loss_ema is None or self._penalty_ema is None:
            return None
        if self._penalty_ema <= 0.0 or self._main_loss_ema <= 0.0:
            return None
        return self._target_ratio * self._main_loss_ema / self._penalty_ema

    def _update_weight(self) -> None:
        penalty_ema = self._penalty_ema
        baseline = self._baseline_penalty
        if (
            penalty_ema is None
            or baseline is None
            or baseline <= 0.0
            or self._steps <= int(self._params["warmup_steps"])
        ):
            return
        reduction = max(0.0, 1.0 - penalty_ema / baseline)
        target = float(self._params["target_reduction"])
        min_weight = float(self._params["min_weight"])
        max_weight = self._max_weight()
        calibrated = self._ratio_calibrated_weight()
        if reduction >= target:
            self._activated = True
            if bool(self._params["anneal_after_activation"]):
                target_weight = float(self._params["sustain_weight"])
            else:
                target_weight = self.weight
        elif calibrated is not None:
            target_weight = calibrated
        else:
            growth_rate = float(self._params["growth_rate"])
            target_weight = self.weight * (1.0 + growth_rate)
        self.weight = min(max_weight, max(min_weight, target_weight))
        if not self._activated and self.weight >= max_weight:
            self._capped_without_activation = True

    def forward(
        self,
        prediction: dict,
        ground_truth: dict,
        other_model_data: dict,
    ) -> torch.Tensor:
        if self.output_key not in other_model_data:
            raise KeyError(
                f"physics regularization requires model output {self.output_key!r}"
            )
        penalty = other_model_data[self.output_key]
        if not torch.is_tensor(penalty):
            raise TypeError(f"{self.output_key} must be a torch.Tensor")
        value = float(penalty.detach().float().mean().item())
        finite_value = (value == value) and value not in {float("inf"), float("-inf")}
        if self._adaptive and finite_value:
            self._steps += 1
            self._update_ema(value)
            self._update_weight()
            if (
                self._state_save_interval > 0
                and self._steps % self._state_save_interval == 0
            ):
                self._save_adaptive_state()
        # Keep the original differentiable tensor for the loss;
        # the EMA uses a detached scalar so the controller is unbiased.
        return penalty.float().mean()


def _parse_regularization_item(reg_item: Any) -> tuple[str, Any]:
    if isinstance(reg_item, str):
        return reg_item, 1.0
    if isinstance(reg_item, Mapping):
        payload = dict(reg_item)
        try:
            reg_name = payload.pop("name")
        except KeyError as exc:
            raise ValueError("Regularization mappings require a 'name' field") from exc
        return str(reg_name), payload
    if not isinstance(reg_item, (list, tuple)) or len(reg_item) != 2:
        raise ValueError(
            "Regularization entries must be a name, [name, weight], or mapping"
        )
    reg_name, reg_weight = reg_item
    if isinstance(reg_weight, Mapping):
        return str(reg_name), dict(reg_weight)
    return str(reg_name), float(reg_weight)


def _hydro_get_regularization_obj(cfg: Any) -> List[Any]:
    if nh_regularization is None:
        raise ModuleNotFoundError("neuralhydrology")

    parsed = [_parse_regularization_item(item) for item in cfg.regularization]
    has_total = any(name == "physics_penalty" for name, _ in parsed)
    term_entries = [value for name, value in parsed if name == "physics_term"]
    if has_total and term_entries:
        raise ValueError(
            "Configure either aggregate physics_penalty or per-output physics_term "
            "entries, not both; otherwise the same constraint is counted twice."
        )
    term_keys: list[str] = []
    for value in term_entries:
        if not isinstance(value, Mapping) or not str(value.get("output_key") or "").strip():
            raise ValueError("physics_term requires a mapping with output_key and weight")
        term_keys.append(str(value["output_key"]).strip())
    if len(term_keys) != len(set(term_keys)):
        raise ValueError("Each physics_term output_key may be registered only once")

    regularization_modules: List[Any] = []
    for reg_name, reg_weight in parsed:
        if reg_name == "physics_penalty":
            regularization_modules.append(
                PhysicsPenaltyRegularization(cfg=cfg, weight=reg_weight)
            )
        elif reg_name == "physics_term":
            params = dict(reg_weight)
            output_key = str(params.pop("output_key")).strip()
            weight = params.pop("weight", 1.0)
            if params:
                raise ValueError(
                    f"Unsupported physics_term fields for {output_key!r}: "
                    f"{sorted(params)}"
                )
            regularization_modules.append(
                PhysicsPenaltyRegularization(
                    cfg=cfg,
                    weight=weight,
                    output_key=output_key,
                )
            )
        elif reg_name == "tie_frequencies":
            regularization_modules.append(
                nh_regularization.TiedFrequencyMSERegularization(cfg=cfg, weight=reg_weight)
            )
        elif reg_name == "forecast_overlap":
            regularization_modules.append(
                nh_regularization.ForecastOverlapMSERegularization(cfg=cfg, weight=reg_weight)
            )
        else:
            raise NotImplementedError(
                f"{reg_name} not implemented or not linked in `get_regularization_obj()`."
            )
    return regularization_modules


def _install_main_loss_feed() -> None:
    """Feed the unregularized main loss into adaptive controllers each step.

    NH's ``BaseLoss.forward`` returns ``(total_loss, all_losses)`` where
    ``all_losses["loss"]`` is the unregularized main loss and
    ``all_losses["total_loss"]`` includes regularization. We wrap it so every
    adaptive physics regularization receives the main-loss magnitude, which the
    controller uses to calibrate the penalty weight to a target share
    (``target_ratio``). The feed is one step late, matching the existing
    weight-update lag (NH reads ``reg.weight`` after ``forward``).
    """
    import neuralhydrology.training.loss as nh_loss

    marker = "_physics_main_loss_feed_installed"
    if getattr(nh_loss.BaseLoss, marker, False):
        return

    original_forward = nh_loss.BaseLoss.forward

    def wrapped_forward(self, prediction, data):
        result = original_forward(self, prediction, data)
        try:
            _, all_losses = result
        except (TypeError, ValueError):
            return result
        main = None
        if isinstance(all_losses, dict):
            main = all_losses.get("loss")
        if main is not None:
            for reg in list(getattr(self, "_regularization_terms", None) or []):
                update_scale = getattr(reg, "update_scale", None)
                if callable(update_scale):
                    update_scale(main)
        return result

    nh_loss.BaseLoss.forward = wrapped_forward
    setattr(nh_loss.BaseLoss, marker, True)


def install_physics_regularization_hook() -> None:
    """Register physics_penalty regularization in NH modules imported by runners."""
    import neuralhydrology.training as nh_training
    from neuralhydrology.training import regularization as loaded_regularization

    global nh_regularization
    nh_regularization = loaded_regularization

    nh_training.get_regularization_obj = _hydro_get_regularization_obj
    _install_main_loss_feed()

    basetrainer = sys.modules.get("neuralhydrology.training.basetrainer")
    if basetrainer is not None:
        basetrainer.get_regularization_obj = _hydro_get_regularization_obj

    tester = sys.modules.get("neuralhydrology.evaluation.tester")
    if tester is not None:
        tester.get_regularization_obj = _hydro_get_regularization_obj
