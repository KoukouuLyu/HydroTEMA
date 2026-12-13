"""Lightweight run-time evidence for mechanism participation.

The tracker observes an existing tensor and its upstream gradient.  It never
changes the tensor, loss, optimiser, or model state dictionary.  Generated
mechanism models use it to persist evidence outside checkpoints so the
lightweight remote-workspace mirror retains the scientific audit trail.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import torch


STATE_FILENAME = "mechanism_participation_state.json"
DEFAULT_SAVE_INTERVAL = 10
NON_MECHANISTIC_MODEL_NAMES = frozenset(
    {
        "cudalstm",
        "ealstm",
        "gru",
        "informer",
        "lstm",
        "mclstm",
        "parent_cudalstm",
        "transformer",
    }
)


def _finite(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


class MechanismParticipationTracker:
    """Record forward magnitude and loss-gradient magnitude for one mechanism."""

    def __init__(self, cfg: Any, *, mechanism: str, signal: str):
        self.mechanism = str(mechanism)
        self.signal = str(signal)
        self._forward_calls = 0
        self._finite_forward_calls = 0
        self._value_abs_sum = 0.0
        self._value_elements = 0
        self._gradient_calls = 0
        self._finite_gradient_calls = 0
        self._gradient_abs_sum = 0.0
        self._gradient_elements = 0
        self._parameter_snapshot_calls = 0
        self._parameter_count = 0
        self._parameter_abs_delta_sum = 0.0
        self._parameter_max_abs_delta = 0.0
        self._initial_parameters: dict[str, torch.Tensor] = {}
        try:
            interval = int(
                os.environ.get(
                    "HAS_MECHANISM_PARTICIPATION_SAVE_INTERVAL",
                    getattr(
                        cfg,
                        "mechanism_participation_save_interval",
                        DEFAULT_SAVE_INTERVAL,
                    ),
                )
            )
        except (TypeError, ValueError):
            interval = DEFAULT_SAVE_INTERVAL
        self._save_interval = max(1, interval)
        run_dir = getattr(cfg, "run_dir", None)
        self._state_path = Path(run_dir) / STATE_FILENAME if run_dir else None
        self._restore_existing_state()

    def _restore_existing_state(self) -> None:
        """Preserve training evidence when a later evaluator reloads the model."""

        path = self._state_path
        if path is None:
            return
        payload = _load_state(path)
        if payload is None:
            return
        if payload.get("mechanism") != self.mechanism or payload.get("signal") != self.signal:
            return
        integer_fields = (
            "forward_calls",
            "finite_forward_calls",
            "value_elements",
            "gradient_calls",
            "finite_gradient_calls",
            "gradient_elements",
            "parameter_snapshot_calls",
            "parameter_count",
        )
        float_fields = (
            "value_abs_sum",
            "gradient_abs_sum",
            "parameter_abs_delta_sum",
            "parameter_max_abs_delta",
        )
        for field in integer_fields:
            try:
                setattr(self, f"_{field}", max(0, int(payload.get(field, 0))))
            except (TypeError, ValueError):
                continue
        for field in float_fields:
            value = _finite(payload.get(field))
            if value is not None and value >= 0.0:
                setattr(self, f"_{field}", value)

    def record(self, tensor: torch.Tensor) -> torch.Tensor:
        """Observe ``tensor`` and return it unchanged."""

        if not torch.is_tensor(tensor):
            raise TypeError("mechanism participation signal must be a torch.Tensor")
        self._forward_calls += 1
        detached = tensor.detach().float()
        finite = torch.isfinite(detached)
        finite_count = int(finite.sum().item())
        if finite_count:
            self._finite_forward_calls += 1
            self._value_abs_sum += float(detached[finite].abs().sum().item())
            self._value_elements += finite_count
        if tensor.requires_grad:
            tensor.register_hook(self._record_gradient)
        if self._forward_calls % self._save_interval == 0:
            self._save()
        return tensor

    def _record_gradient(self, gradient: torch.Tensor) -> torch.Tensor:
        self._gradient_calls += 1
        detached = gradient.detach().float()
        finite = torch.isfinite(detached)
        finite_count = int(finite.sum().item())
        if finite_count:
            self._finite_gradient_calls += 1
            self._gradient_abs_sum += float(detached[finite].abs().sum().item())
            self._gradient_elements += finite_count
        if self._gradient_calls % self._save_interval == 0:
            self._save()
        return gradient

    def record_parameters(
        self,
        named_parameters: Iterable[tuple[str, torch.Tensor]],
    ) -> None:
        """Track whether relevant trainable parameters change during a run.

        The first observed values are retained in memory only. Aggregate
        deltas are persisted so the lightweight remote mirror can verify an
        optimiser update without copying the checkpoint itself.
        """

        current = {
            str(name): parameter.detach().float().cpu().clone()
            for name, parameter in named_parameters
            if parameter.requires_grad
        }
        if not current:
            return
        self._parameter_snapshot_calls += 1
        self._parameter_count = max(self._parameter_count, len(current))
        if not self._initial_parameters:
            self._initial_parameters = current
            return
        delta_sum = 0.0
        max_delta = 0.0
        for name, value in current.items():
            initial = self._initial_parameters.get(name)
            if initial is None or initial.shape != value.shape:
                continue
            delta = (value - initial).abs()
            if delta.numel():
                delta_sum += float(delta.sum().item())
                max_delta = max(max_delta, float(delta.max().item()))
        self._parameter_abs_delta_sum = max(
            self._parameter_abs_delta_sum,
            delta_sum,
        )
        self._parameter_max_abs_delta = max(
            self._parameter_max_abs_delta,
            max_delta,
        )

    def _payload(self) -> dict[str, Any]:
        value_abs_mean = (
            self._value_abs_sum / self._value_elements
            if self._value_elements
            else None
        )
        gradient_abs_mean = (
            self._gradient_abs_sum / self._gradient_elements
            if self._gradient_elements
            else None
        )
        forward_observed = (
            self._finite_forward_calls > 0
            and value_abs_mean is not None
            and value_abs_mean > 0.0
        )
        gradient_observed = (
            self._finite_gradient_calls > 0
            and gradient_abs_mean is not None
            and gradient_abs_mean > 0.0
        )
        parameters_updated = self._parameter_max_abs_delta > 0.0
        status = (
            "demonstrated"
            if forward_observed and gradient_observed
            else "forward_only"
            if forward_observed
            else "not_demonstrated"
        )
        return {
            "schema_version": 1,
            "status": status,
            "mechanism": self.mechanism,
            "signal": self.signal,
            "forward_calls": self._forward_calls,
            "finite_forward_calls": self._finite_forward_calls,
            "value_abs_sum": self._value_abs_sum,
            "value_elements": self._value_elements,
            "value_abs_mean": value_abs_mean,
            "gradient_calls": self._gradient_calls,
            "finite_gradient_calls": self._finite_gradient_calls,
            "gradient_abs_sum": self._gradient_abs_sum,
            "gradient_elements": self._gradient_elements,
            "gradient_abs_mean": gradient_abs_mean,
            "parameter_snapshot_calls": self._parameter_snapshot_calls,
            "parameter_count": self._parameter_count,
            "parameter_abs_delta_sum": self._parameter_abs_delta_sum,
            "parameter_max_abs_delta": self._parameter_max_abs_delta,
            "parameters_updated": parameters_updated,
            "forward_observed": forward_observed,
            "nonzero_loss_gradient_observed": gradient_observed,
            "save_interval": self._save_interval,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def _save(self) -> None:
        path = self._state_path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(self._payload(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary.replace(path)
        except OSError:
            # Evidence persistence must not change the training outcome.  A
            # missing file is fail-closed later by the collector.
            return


def _load_state(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return dict(payload) if isinstance(payload, Mapping) else None


def collect_mechanism_participation(
    results: Mapping[str, Any], *, arm: str
) -> dict[str, Any]:
    """Collect the mirrored, run-specific tracker state after training."""

    if str(arm).strip().lower() in NON_MECHANISTIC_MODEL_NAMES:
        return {
            "schema_version": 1,
            "status": "not_applicable",
            "arm": str(arm),
            "evidence_path": None,
        }
    raw_run_dir = results.get("run_dir")
    if not raw_run_dir:
        return {
            "schema_version": 1,
            "status": "missing",
            "arm": str(arm),
            "evidence_path": None,
            "note": "training result did not report run_dir",
        }
    run_dir = Path(str(raw_run_dir))
    candidates = [run_dir / STATE_FILENAME, run_dir.parent / STATE_FILENAME]
    for path in candidates:
        state = _load_state(path)
        if state is None:
            continue
        return {
            **state,
            "arm": str(arm),
            "evidence_path": str(path),
        }
    return {
        "schema_version": 1,
        "status": "missing",
        "arm": str(arm),
        "evidence_path": None,
        "note": f"{STATE_FILENAME} not found after training",
    }
