"""Bridge NeuralHydrology's train-only target scaler into physical formulas.

NeuralHydrology (NH) standardizes targets before they reach a model.  Physical
constraint renderers, however, combine runoff predictions with raw forcing
copies in physical units.  This module exposes the authoritative scaler that
NH computed from the training split without changing the model's main output
or supervised loss.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence


PHYSICAL_TARGET_SEMANTICS_VERSION = "nh_train_scaler_inverse_v1"


@dataclass(frozen=True)
class PhysicalTargetScaler:
    """Ordered target centers/scales computed from the NH training split."""

    target_variables: tuple[str, ...]
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    source: str


_CURRENT_SCALER: ContextVar[PhysicalTargetScaler | None] = ContextVar(
    "hydroautoscientist_physical_target_scaler",
    default=None,
)


def _target_names(values: Any) -> tuple[str, ...]:
    if isinstance(values, str):
        values = [values]
    names = tuple(str(value).strip() for value in (values or []) if str(value).strip())
    if not names:
        raise ValueError("physical target scaling requires at least one target variable")
    return names


def _scalar_from_container(container: Any, target: str) -> float:
    """Read one scalar from an xarray/pandas object or its YAML-shaped form."""

    value: Any
    if isinstance(container, Mapping) and "data_vars" in container:
        variables = container.get("data_vars") or {}
        if target not in variables:
            raise KeyError(target)
        value = variables[target]
        if isinstance(value, Mapping) and "data" in value:
            value = value["data"]
    else:
        try:
            value = container[target]
        except (KeyError, TypeError, IndexError) as exc:
            raise KeyError(target) from exc

    if hasattr(value, "values"):
        value = value.values
    if hasattr(value, "item"):
        try:
            value = value.item()
        except ValueError:
            pass
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite scaler value for target {target!r}")
    return parsed


def physical_target_scaler_from_nh(
    scaler: Mapping[str, Any],
    target_variables: Sequence[str] | str,
    *,
    source: str,
) -> PhysicalTargetScaler:
    """Extract and validate target center/scale values from an NH scaler."""

    targets = _target_names(target_variables)
    try:
        center_container = scaler["xarray_feature_center"]
        scale_container = scaler["xarray_feature_scale"]
    except KeyError as exc:
        raise KeyError(
            "NH scaler is missing xarray_feature_center/xarray_feature_scale"
        ) from exc

    centers = tuple(_scalar_from_container(center_container, target) for target in targets)
    scales = tuple(_scalar_from_container(scale_container, target) for target in targets)
    invalid = [target for target, scale in zip(targets, scales) if scale <= 0.0]
    if invalid:
        raise ValueError(
            "physical target scaling requires positive target scales: "
            + ", ".join(invalid)
        )
    return PhysicalTargetScaler(
        target_variables=targets,
        centers=centers,
        scales=scales,
        source=str(source),
    )


def install_physical_target_scaler(
    scaler: Mapping[str, Any],
    target_variables: Sequence[str] | str,
    *,
    source: str,
) -> PhysicalTargetScaler:
    """Install one validated scaler in the current training/evaluation context."""

    state = physical_target_scaler_from_nh(
        scaler,
        target_variables,
        source=source,
    )
    _CURRENT_SCALER.set(state)
    return state


def clear_physical_target_scaler() -> None:
    """Clear process-local state, primarily for runner boundaries and tests."""

    _CURRENT_SCALER.set(None)


def require_physical_target_scaler(cfg: Any) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return scaler values in config target order, failing closed if unavailable."""

    targets = _target_names(getattr(cfg, "target_variables", None))
    state = _CURRENT_SCALER.get()
    if state is None:
        raise RuntimeError(
            "Physical target scaler is unavailable. Run the model through the "
            "HydroAutoScientist NH runner so training-split target statistics "
            "are installed before model construction."
        )
    by_target = {
        target: (center, scale)
        for target, center, scale in zip(
            state.target_variables,
            state.centers,
            state.scales,
        )
    }
    missing = [target for target in targets if target not in by_target]
    if missing:
        raise KeyError(
            "Physical target scaler does not cover configured targets: "
            + ", ".join(missing)
        )
    return (
        tuple(by_target[target][0] for target in targets),
        tuple(by_target[target][1] for target in targets),
    )


@contextmanager
def physical_target_scaler_scope(
    target_variables: Sequence[str] | str,
    centers: Sequence[float],
    scales: Sequence[float],
    *,
    source: str,
) -> Iterator[PhysicalTargetScaler]:
    """Temporarily install explicit values for preflight checks and unit tests."""

    targets = _target_names(target_variables)
    center_values = tuple(float(value) for value in centers)
    scale_values = tuple(float(value) for value in scales)
    if len(targets) != len(center_values) or len(targets) != len(scale_values):
        raise ValueError("target, center, and scale lengths must match")
    if any(not math.isfinite(value) for value in center_values + scale_values):
        raise ValueError("physical target scaler values must be finite")
    if any(value <= 0.0 for value in scale_values):
        raise ValueError("physical target scales must be positive")
    state = PhysicalTargetScaler(targets, center_values, scale_values, str(source))
    token = _CURRENT_SCALER.set(state)
    try:
        yield state
    finally:
        _CURRENT_SCALER.reset(token)


def install_nh_training_target_scaler_hook() -> None:
    """Capture ``BaseDataset.scaler`` after NH builds the training dataset."""

    from neuralhydrology.training.basetrainer import BaseTrainer

    marker = "_has_physical_target_scaler_hook_installed"
    if getattr(BaseTrainer, marker, False):
        return

    original_get_dataset = BaseTrainer._get_dataset

    def wrapped_get_dataset(self):
        dataset = original_get_dataset(self)
        install_physical_target_scaler(
            dataset.scaler,
            self.cfg.target_variables,
            source="nh_training_dataset",
        )
        return dataset

    BaseTrainer._get_dataset = wrapped_get_dataset
    setattr(BaseTrainer, marker, True)


def prime_physical_target_scaler_from_run(run_dir: Path) -> PhysicalTargetScaler:
    """Load the saved training scaler before NH constructs an evaluation model."""

    from neuralhydrology.datautils.utils import load_scaler
    from neuralhydrology.utils.config import Config

    run_dir = Path(run_dir)
    config_path = run_dir / "config.yml"
    if not config_path.is_file():
        raise FileNotFoundError(f"NH evaluation config not found: {config_path}")
    cfg = Config(config_path)
    return install_physical_target_scaler(
        load_scaler(run_dir),
        cfg.target_variables,
        source=str(run_dir / "train_data" / "train_data_scaler.yml"),
    )
