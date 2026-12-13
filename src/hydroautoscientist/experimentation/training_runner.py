"""
Training Runner - Executes neuralhydrology training and evaluation.

This module handles the execution of model training using neuralhydrology's
API, including training, validation, and testing.
"""

import asyncio
import hashlib
import json
import pickle
import re
import subprocess
import sys
import threading
from collections import deque
from glob import glob
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.evaluation.metric_registry import get_default_metric_registry
from hydroautoscientist.experimentation.direct_mechanism_endpoints import (
    collect_direct_mechanism_endpoints,
    endpoint_values,
)
from hydroautoscientist.experimentation.mechanism_participation import (
    collect_mechanism_participation,
)
from hydroautoscientist.experimentation.model_registrar import ModelRegistrar
from hydroautoscientist.experimentation.nh_update_budget import (
    STATE_FILE as UPDATE_BUDGET_STATE_FILE,
    load_update_contract,
    resolve_update_epochs,
    retain_update_checkpoints,
    sync_resolved_update_config,
)
from hydroautoscientist.domain.experiment import Experiment


def compute_peak_timing_bias(
    observed: Iterable[Any],
    predicted: Iterable[Any],
    *,
    peak_quantile: float = 0.95,
    min_peak_separation: int = 24,
    match_window: int = 14,
    zero_threshold: float = 1e-6,
) -> Dict[str, Any]:
    """Compute multi-event peak timing bias between observed and predicted series.

    Unlike the old single-peak `event_peak_timing_proxy`, this function detects
    *all* independent high-flow events in the observed series and computes the
    systematic lag between observed and predicted peak arrivals.

    A positive ``mean_timing_bias`` means predicted peaks arrive *later* than
    observed (delayed forecast — dangerous for flood warning).  A negative value
    means predicted peaks arrive *earlier*.

    Parameters
    ----------
    observed : array-like
        Observed streamflow series.
    predicted : array-like
        Simulated streamflow series.
    peak_quantile : float
        Flow threshold quantile for defining peak events (default 0.95, i.e. top 5 %).
    min_peak_separation : int
        Minimum number of time-steps between independent peak events (default 24,
        appropriate for daily data — prevents counting consecutive high-flow days
        within the same flood as independent events).
    match_window : int
        Search window (± steps) around each observed peak for the predicted peak.
    zero_threshold : float
        Values ≤ this threshold are treated as zero flow.

    Returns
    -------
    dict with keys:
        status — "available" or "unavailable"
        mean_timing_bias — mean lag (positive = delayed, negative = advanced)
        std_timing_bias — standard deviation of lags
        n_peak_events — number of independent peak events detected
        obs_peak_indices — time-step indices of observed peaks
        pred_peak_indices — time-step indices of corresponding predicted peaks
        sample_count — length of the series
    """
    obs = _numeric_series(observed)
    pred = _numeric_series(predicted)
    count = min(len(obs), len(pred))
    if count == 0:
        return {"status": "unavailable", "unavailable_reason": "empty_series"}
    obs = obs[:count]
    pred = pred[:count]
    mean_obs = sum(obs) / count if count > 0 else 0.0
    if mean_obs <= zero_threshold:
        return {"status": "unavailable", "unavailable_reason": "zero_or_near_zero_observed_series"}
    peak_threshold = max(zero_threshold, _percentile(obs, peak_quantile))
    if peak_threshold <= zero_threshold:
        return {"status": "unavailable", "unavailable_reason": "peak_threshold_at_zero"}

    # ---- detect independent peak events in observed series ----
    peak_events: List[Dict[str, Any]] = []
    i = 0
    while i < count:
        if obs[i] >= peak_threshold:
            # find local maximum within the current flood rise/recession
            window_end = min(count, i + min_peak_separation)
            local_peak_idx = max(range(i, window_end), key=lambda j: obs[j])
            peak_events.append({
                "step": local_peak_idx,
                "obs_value": obs[local_peak_idx],
            })
            i = local_peak_idx + min_peak_separation
        else:
            i += 1

    if len(peak_events) < 2:
        return {
            "status": "unavailable",
            "unavailable_reason": "insufficient_peak_events",
            "n_peak_events": len(peak_events),
        }

    # ---- for each observed peak, find the corresponding predicted peak
    #      within a ±match_window around the observed peak step ----
    lags: List[float] = []
    obs_indices: List[int] = []
    pred_indices: List[int] = []
    for event in peak_events:
        obs_step = event["step"]
        search_start = max(0, obs_step - match_window)
        search_end = min(count, obs_step + match_window + 1)
        if search_end <= search_start:
            continue
        pred_local_peak = max(range(search_start, search_end), key=lambda j: pred[j])
        lag = pred_local_peak - obs_step
        lags.append(float(lag))
        obs_indices.append(obs_step)
        pred_indices.append(pred_local_peak)

    if len(lags) < 2:
        return {
            "status": "unavailable",
            "unavailable_reason": "insufficient_matched_peak_events",
            "n_peak_events": len(lags),
        }

    mean_lag = sum(lags) / len(lags)
    variance = sum((value - mean_lag) ** 2 for value in lags) / len(lags)
    std_lag = variance ** 0.5

    return {
        "schema_version": 1,
        "status": "available",
        "reliable": True,
        "mean_timing_bias": round(mean_lag, 6),
        "std_timing_bias": round(std_lag, 6),
        "n_peak_events": len(lags),
        "obs_peak_indices": obs_indices,
        "pred_peak_indices": pred_indices,
        "sample_count": count,
    }


def compute_seasonal_bias(
    observed: Iterable[Any],
    predicted: Iterable[Any],
    dates: Iterable[Any],
    *,
    zero_threshold: float = 1e-6,
) -> Dict[str, Any]:
    """Compute monthly climatology bias between observed and predicted series.

    For each calendar month, compares the observed and predicted monthly
    means.  ``signed_bias`` is the mean signed deviation
    ``(month_pred_mean - month_obs_mean) / max(month_obs_mean, eps)``
    (positive = overprediction), while ``abs_bias`` is the mean absolute
    deviation over months (seasonal phase/magnitude error).  Both are useful:
    signed bias reveals systematic over/under-prediction of a season, while
    abs bias reveals mis-timed seasonal magnitude regardless of direction.

    Returns ``status=unavailable`` when fewer than two calendar months are
    present or when the observed series has no positive mean.
    """
    obs = _numeric_series(observed)
    pred = _numeric_series(predicted)
    count = min(len(obs), len(pred))
    if count == 0:
        return {"status": "unavailable", "unavailable_reason": "empty_series"}
    obs = obs[:count]
    pred = pred[:count]

    months: List[Optional[int]] = []
    for value in list(dates)[:count]:
        month = getattr(value, "month", None)
        if month is None:
            try:
                month = int(str(value)[5:7])
            except (TypeError, ValueError):
                month = None
        months.append(month)

    month_map: Dict[int, List[float]] = {}
    for month, value in zip(months, obs):
        if month is None:
            continue
        month_map.setdefault(month, []).append(value)
    if len(month_map) < 2:
        return {
            "status": "unavailable",
            "unavailable_reason": "insufficient_calendar_months",
            "n_months": len(month_map),
        }

    signed_deviations: List[float] = []
    abs_deviations: List[float] = []
    month_means: List[float] = []
    for month, obs_values in sorted(month_map.items()):
        pred_values = [
            value
            for value, obs_month in zip(pred, months)
            if obs_month == month
        ]
        if not pred_values:
            continue
        obs_mean = sum(obs_values) / len(obs_values)
        pred_mean = sum(pred_values) / len(pred_values)
        denom = max(obs_mean, zero_threshold)
        signed_deviations.append((pred_mean - obs_mean) / denom)
        abs_deviations.append(abs(pred_mean - obs_mean) / denom)
        month_means.append(obs_mean)

    if not signed_deviations:
        return {"status": "unavailable", "unavailable_reason": "no_matched_months"}

    return {
        "schema_version": 1,
        "status": "available",
        "reliable": True,
        "signed_bias": round(sum(signed_deviations) / len(signed_deviations), 6),
        "abs_bias": round(sum(abs_deviations) / len(abs_deviations), 6),
        "n_months": len(signed_deviations),
        "sample_count": count,
    }


def compute_flow_diagnostics(
    observed: Iterable[Any],
    predicted: Iterable[Any],
    *,
    zero_threshold: float = 1e-6,
    low_flow_quantile: float = 0.20,
    peak_flow_quantile: float = 0.95,
) -> Dict[str, Any]:
    """Compute basin-agnostic flow diagnostics from observed and simulated series."""
    obs = _numeric_series(observed)
    pred = _numeric_series(predicted)
    count = min(len(obs), len(pred))
    if count == 0:
        return {"status": "unavailable", "unavailable_reason": "empty_observed_or_predicted_series"}

    obs = obs[:count]
    pred = pred[:count]
    zero_obs = [value <= zero_threshold for value in obs]
    zero_pred = [value <= zero_threshold for value in pred]
    low_threshold = max(zero_threshold, _percentile(obs, low_flow_quantile))
    low_mask = [value <= low_threshold for value in obs]
    if not any(low_mask):
        low_mask = zero_obs

    sum_abs_obs = sum(abs(value) for value in obs)
    mean_obs_flow = sum_abs_obs / count
    water_balance_error = (sum(pred) - sum(obs)) / max(sum_abs_obs, zero_threshold)

    low_obs = [value for value, is_low in zip(obs, low_mask) if is_low]
    low_pred = [value for value, is_low in zip(pred, low_mask) if is_low]
    if low_obs and low_pred:
        denom = max(mean_obs_flow, zero_threshold)
        low_flow_bias = (sum(low_pred) / len(low_pred) - sum(low_obs) / len(low_obs)) / denom
    else:
        low_flow_bias = None

    peak_threshold = max(zero_threshold, _percentile(obs, peak_flow_quantile))
    peak_mask = [value >= peak_threshold for value in obs]
    if not any(peak_mask):
        obs_peak_index = max(range(count), key=lambda index: obs[index])
        peak_mask = [index == obs_peak_index for index in range(count)]
    peak_obs = [value for value, is_peak in zip(obs, peak_mask) if is_peak]
    peak_pred = [value for value, is_peak in zip(pred, peak_mask) if is_peak]
    if peak_obs and peak_pred:
        denom = max(mean_obs_flow, zero_threshold)
        peak_flow_bias = (sum(peak_pred) / len(peak_pred) - sum(peak_obs) / len(peak_obs)) / denom
    else:
        peak_flow_bias = None

    obs_peak_index = max(range(count), key=lambda index: obs[index])
    pred_peak_index = max(range(count), key=lambda index: pred[index])
    peak_lag = (pred_peak_index - obs_peak_index) / max(1, count - 1)

    # ---- multi-event peak timing bias ----
    timing = compute_peak_timing_bias(obs, pred, peak_quantile=peak_flow_quantile, zero_threshold=zero_threshold)

    registered_metrics = get_default_metric_registry().evaluate(obs, pred)
    return {
        "schema_version": 1,
        "status": "available",
        "reliable": True,
        "water_balance_error": round(water_balance_error, 6),
        "zero_flow_frequency_obs": round(sum(zero_obs) / count, 6),
        "zero_flow_frequency_pred": round(sum(zero_pred) / count, 6),
        "low_flow_bias": round(low_flow_bias, 6) if low_flow_bias is not None else None,
        "peak_flow_bias": round(peak_flow_bias, 6) if peak_flow_bias is not None else None,
        "event_peak_timing_proxy": round(peak_lag, 6),
        "peak_timing_bias": timing,
        "low_flow_threshold": round(low_threshold, 6),
        "peak_flow_threshold": round(peak_threshold, 6),
        "sample_count": count,
        "metric_report": registered_metrics.model_dump(mode="json"),
    }


def compute_dryland_flow_diagnostics(
    observed: Iterable[Any],
    predicted: Iterable[Any],
    *,
    zero_threshold: float = 1e-6,
) -> Dict[str, Any]:
    """Backward-compatible wrapper for older dryland diagnostic callers."""
    return compute_flow_diagnostics(observed, predicted, zero_threshold=zero_threshold)


def _numeric_series(values: Iterable[Any]) -> List[float]:
    series: List[float] = []
    if values is None:
        return series
    for value in values:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if parsed == parsed and parsed not in {float("inf"), float("-inf")}:
            series.append(parsed)
    return series


def _percentile(values: List[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = max(0.0, min(1.0, fraction)) * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _resolve_actual_run_dir_static(run_dir: Path, experiment_name: str) -> Path:
    """Resolve the actual NH run directory created under the configured results root."""
    if (run_dir / "config.yml").exists():
        return run_dir

    candidates = [
        path for path in run_dir.iterdir()
        if path.is_dir() and path.name.startswith(f"{experiment_name}_")
    ]
    if not candidates:
        candidates = [path for path in run_dir.iterdir() if path.is_dir()]
    if not candidates:
        raise RuntimeError(f"Could not find actual run directory inside {run_dir}")

    return sorted(candidates)[-1]


class TrainingRunner:
    """
    Executes neuralhydrology training and evaluation.

    Uses neuralhydrology's API (start_run, eval_run) to train models
    and collect results.
    """

    def __init__(self):
        """Initialize training runner."""
        self._settings = get_settings()

    _RESUME_MUTABLE_CONFIG_KEYS = {
        "epochs",
        "learning_rate",
        "basin_file",
        "train_basin_file",
        "validation_basin_file",
        "test_basin_file",
        "run_dir",
        "experiment_name",
        "budget_stage",
        "budget_label",
        "target_full_epochs",
        "min_epochs",
        "max_epochs",
        "early_stopping",
        "patience_early_stopping",
        "minimum_epochs_before_early_stopping",
        "patience_dynamic_learning_rate",
        "factor_dynamic_learning_rate",
        "budget_source",
        "budget_rationale",
        "adaptive_scale_band",
        "estimated_train_windows",
        "save_weights_every",
        "validate_every",
        "per_basin_test_periods_file",
        "per_basin_validation_periods_file",
        "per_basin_train_periods_file",
        "package_version",
        "number_of_basins",
        "checkpoint_path",
        "img_log_dir",
        "train_dir",
        "base_run_dir",
        "is_continue_training",
    }

    def immutable_config_hash(self, config_path: Path) -> str:
        """Hash config fields that must stay unchanged across checkpoint continuation."""
        config = self._load_yaml_mapping(Path(config_path))
        immutable = {
            str(key): self._plain_value(value)
            for key, value in config.items()
            if str(key) not in self._RESUME_MUTABLE_CONFIG_KEYS
        }
        encoded = json.dumps(immutable, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def check_resume_compatibility(self, *, config_path: Path, source_run_dir: Path) -> Dict[str, Any]:
        """Return strict checkpoint compatibility metadata for a promotion run."""
        source_config_path = Path(source_run_dir) / "config.yml"
        if not source_config_path.exists():
            return {
                "compatible": False,
                "reason": "source_config_missing",
                "current_immutable_config_hash": self.immutable_config_hash(Path(config_path)),
                "source_immutable_config_hash": None,
            }
        current_hash = self.immutable_config_hash(Path(config_path))
        source_hash = self.immutable_config_hash(source_config_path)
        return {
            "compatible": current_hash == source_hash,
            "reason": "compatible" if current_hash == source_hash else "immutable_config_mismatch",
            "current_immutable_config_hash": current_hash,
            "source_immutable_config_hash": source_hash,
        }

    @staticmethod
    def build_run_evidence_id(
        *,
        run_dir: Path,
        immutable_config_hash: str,
        epoch: int,
        metric_split: Optional[str] = None,
    ) -> str:
        payload = f"{Path(run_dir).resolve()}|{immutable_config_hash}|epoch={int(epoch)}"
        if metric_split:
            payload += f"|metric_split={metric_split}"
        return "evidence_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]

    @staticmethod
    def _normalize_evaluation_period(period: str) -> str:
        normalized = str(period or "test").strip().lower()
        if normalized not in {"train", "validation", "test"}:
            raise ValueError(f"Unsupported NeuralHydrology evaluation period: {period!r}")
        return normalized

    @staticmethod
    def _load_yaml_mapping(path: Path) -> Dict[str, Any]:
        from ruamel.yaml import YAML

        with Path(path).open(encoding="utf-8") as handle:
            loaded = YAML().load(handle) or {}
        return dict(loaded) if isinstance(loaded, dict) else {}

    @classmethod
    def _plain_value(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): cls._plain_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._plain_value(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        return value

    def _get_nh_python_executable(self) -> str:
        """Return Python executable for NH subprocesses."""
        configured = self._settings.nh_python_executable
        if configured:
            return str(configured)
        return sys.executable

    async def run_training(
        self,
        config_path: Path,
        experiment: Experiment,
        gpu: int = 0,
        progress_callback: Optional[Callable[[str], None]] = None,
        evaluation_period: str = "test",
        evaluation_epoch: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Execute model training.

        Parameters
        ----------
        config_path : Path
            Path to neuralhydrology config.yml.
        experiment : Experiment
            Experiment being run.
        gpu : int
            GPU ID to use (-1 for CPU).

        Returns
        -------
        Dict[str, Any]
            Training results including metrics.

        Raises
        ------
        RuntimeError
            If training fails.
        """
        evaluation_period = self._normalize_evaluation_period(evaluation_period)
        immutable_config_hash = self.immutable_config_hash(Path(config_path))
        try:
            ModelRegistrar.load_existing_custom_models()
            from neuralhydrology.nh_run import start_run  # noqa: F401
            ModelRegistrar.load_existing_custom_models()
        except ImportError as e:
            raise RuntimeError(
                f"neuralhydrology not installed: {e}\n"
                "Install it with: pip install neuralhydrology"
            )

        run_dir = experiment.results_path
        run_dir.mkdir(parents=True, exist_ok=True)
        self._update_config_run_dir(config_path, run_dir)

        try:
            actual_run_dir = await self._run_training_subprocess(
                config_path=config_path,
                run_dir=run_dir,
                experiment_name=experiment.name,
                gpu=gpu,
                progress_callback=progress_callback,
                evaluation_period=evaluation_period,
            )
            sync_resolved_update_config(Path(config_path), actual_run_dir)
            await self._ensure_preferred_checkpoint_evaluated(
                actual_run_dir,
                gpu=gpu,
                progress_callback=progress_callback,
                period=evaluation_period,
                preferred_epoch_override=evaluation_epoch,
            )
            results = self._load_results(
                actual_run_dir,
                preferred_epoch_override=evaluation_epoch,
                period=evaluation_period,
            )
            reported_epoch = (
                results.get("selected_checkpoint_epoch")
                or (results.get("training_curve_summary") or {}).get("final_epoch")
            )
            if reported_epoch is None:
                try:
                    reported_epoch = self._latest_checkpoint_epoch(actual_run_dir)
                except RuntimeError:
                    reported_epoch = 0
            final_epoch = int(reported_epoch)
            results.update(
                {
                    "execution_mode": "fresh_training",
                    "independent_sample": True,
                    "effective_config_hash": immutable_config_hash,
                    "evidence_id": self.build_run_evidence_id(
                        run_dir=actual_run_dir,
                        immutable_config_hash=immutable_config_hash,
                        epoch=final_epoch,
                        metric_split=evaluation_period,
                    ),
                }
            )
            return results
        except Exception as e:
            raise RuntimeError(f"Training failed: {e}")

    async def continue_training(
        self,
        *,
        config_path: Path,
        source_run_dir: Path,
        gpu: int = 0,
        progress_callback: Optional[Callable[[str], None]] = None,
        evaluation_period: str = "test",
    ) -> Dict[str, Any]:
        """Continue an NH run with a narrow supported override config."""
        from ruamel.yaml import YAML

        evaluation_period = self._normalize_evaluation_period(evaluation_period)

        compatibility = self.check_resume_compatibility(
            config_path=Path(config_path),
            source_run_dir=Path(source_run_dir),
        )
        if not compatibility["compatible"]:
            raise RuntimeError(f"Checkpoint resume rejected: {compatibility['reason']}")

        yaml = YAML()
        with Path(config_path).open(encoding="utf-8") as f:
            config = yaml.load(f) or {}
        source_epoch = self._latest_checkpoint_epoch(Path(source_run_dir))
        source_evidence_id = self.build_run_evidence_id(
            run_dir=Path(source_run_dir),
            immutable_config_hash=compatibility["source_immutable_config_hash"],
            epoch=source_epoch,
            metric_split=evaluation_period,
        )
        allowed = {
            key: config[key]
            for key in (
                "epochs",
                "learning_rate",
                "train_basin_file",
                "validation_basin_file",
                "test_basin_file",
                "early_stopping",
                "patience_early_stopping",
                "minimum_epochs_before_early_stopping",
                "patience_dynamic_learning_rate",
                "factor_dynamic_learning_rate",
                "save_weights_every",
                "validate_every",
            )
            if key in config
        }
        contract = load_update_contract()
        if contract is not None:
            source_updates = json.loads((Path(source_run_dir) / UPDATE_BUDGET_STATE_FILE).read_text())
            allowed["epochs"] = resolve_update_epochs(
                contract, int(source_updates["batches_per_epoch"]), source_epoch
            )["epochs"]
            # Explicit identity also avoids NH's legacy three-digit filename
            # slicing when a short-record continuation exceeds epoch 999.
            allowed["continue_from_epoch"] = source_epoch
        target_epoch = int(allowed.get("epochs") or source_epoch)
        additional_epochs = target_epoch - source_epoch
        if additional_epochs <= 0:
            await self._ensure_preferred_checkpoint_evaluated(
                Path(source_run_dir),
                gpu=gpu,
                progress_callback=progress_callback,
                period=evaluation_period,
            )
            results = (
                self._load_results(Path(source_run_dir))
                if evaluation_period == "test"
                else self._load_results(
                    Path(source_run_dir), period=evaluation_period
                )
            )
            results.update(
                {
                    "execution_mode": "reused_evidence",
                    "independent_sample": False,
                    "effective_config_hash": compatibility["current_immutable_config_hash"],
                    "source_effective_config_hash": compatibility["source_immutable_config_hash"],
                    "evidence_id": source_evidence_id,
                    "source_evidence_id": source_evidence_id,
                }
            )
            return results
        # NeuralHydrology interprets epochs as additional epochs for continued runs.
        allowed["epochs"] = additional_epochs
        override_path = Path(config_path).parent / "continue_config.yml"
        with override_path.open("w", encoding="utf-8") as f:
            yaml.dump(allowed, f)
        await self._run_continue_training_subprocess(
            override_config_path=override_path,
            source_run_dir=Path(source_run_dir),
            gpu=gpu,
            progress_callback=progress_callback,
        )
        continuation_run_dir = Path(source_run_dir) / f"continue_training_from_epoch{source_epoch:03d}"
        if not continuation_run_dir.exists():
            raise RuntimeError(f"NeuralHydrology continuation directory was not created: {continuation_run_dir}")
        sync_resolved_update_config(Path(config_path), continuation_run_dir)
        await self._run_evaluation_subprocess(
            run_dir=continuation_run_dir,
            period=evaluation_period,
            gpu=gpu,
            progress_callback=progress_callback,
        )
        await self._ensure_preferred_checkpoint_evaluated(
            continuation_run_dir,
            gpu=gpu,
            progress_callback=progress_callback,
            period=evaluation_period,
        )
        results = (
            self._load_results(continuation_run_dir)
            if evaluation_period == "test"
            else self._load_results(
                continuation_run_dir, period=evaluation_period
            )
        )
        final_epoch = int(
            results.get("selected_checkpoint_epoch")
            or (results.get("training_curve_summary") or {}).get("final_epoch")
            or target_epoch
        )
        results.update(
            {
                "execution_mode": "checkpoint_continuation",
                "independent_sample": True,
                "effective_config_hash": compatibility["current_immutable_config_hash"],
                "source_effective_config_hash": compatibility["source_immutable_config_hash"],
                "evidence_id": self.build_run_evidence_id(
                    run_dir=continuation_run_dir,
                    immutable_config_hash=compatibility["current_immutable_config_hash"],
                    epoch=final_epoch,
                    metric_split=evaluation_period,
                ),
                "source_evidence_id": source_evidence_id,
            }
        )
        return results

    def _latest_checkpoint_epoch(self, run_dir: Path) -> int:
        """Return the latest saved NH checkpoint epoch for a resumable run."""
        epochs = [
            epoch
            for model_path in Path(run_dir).glob("model_epoch*.pt")
            if (epoch := self._extract_checkpoint_epoch(model_path)) is not None
        ]
        if not epochs:
            raise RuntimeError(f"No resumable NeuralHydrology checkpoint found in: {run_dir}")
        return max(epochs)

    def _update_config_run_dir(self, config_path: Path, run_dir: Path) -> None:
        """Update config file with correct run_dir."""
        from ruamel.yaml import YAML

        yaml = YAML()
        with open(config_path, encoding="utf-8") as f:
            config = yaml.load(f)

        config["run_dir"] = str(run_dir)

        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f)

    def _load_results(
        self,
        run_dir: Path,
        preferred_epoch_override: Optional[int] = None,
        period: str = "test",
    ) -> Dict[str, Any]:
        """
        Load training and test results.

        Parameters
        ----------
        run_dir : Path
            Path to run directory.

        Returns
        -------
        Dict[str, Any]
            Results including metrics and paths.
        """
        period = self._normalize_evaluation_period(period)
        results = {
            "run_dir": str(run_dir),
            "metric_split": period,
            "metrics": {},
            "model_path": None,
            "detailed_metrics": {},
        }
        update_path = run_dir / UPDATE_BUDGET_STATE_FILE
        if update_path.exists():
            results["training_update_budget"] = json.loads(update_path.read_text())

        training_curve_summary = self._collect_training_curve_summary(run_dir)
        if preferred_epoch_override is not None and (run_dir / f"model_epoch{preferred_epoch_override:03d}.pt").exists():
            preferred_epoch = preferred_epoch_override
            preferred_source = "explicit_epoch"
        else:
            preferred_epoch = self._select_preferred_checkpoint_epoch(run_dir, training_curve_summary)
            preferred_source = "best_validation"

        # Read only the requested split; validation-only development must not touch test output.
        results_pattern = str(run_dir / period / "model_epoch*" / f"{period}_results.p")
        result_files = glob(results_pattern)
        selected_result_epoch = None

        if result_files:
            result_path = self._select_period_results_path(
                run_dir=run_dir,
                result_files=result_files,
                preferred_epoch=preferred_epoch,
                period=period,
            )
            selected_result_epoch = self._extract_checkpoint_epoch(result_path.parent)

            with open(result_path, "rb") as f:
                data = pickle.load(f)

            # Extract metrics
            all_metrics = {}
            for basin, basin_data in data.items():
                for freq, freq_data in basin_data.items():
                    for metric_name, value in freq_data.items():
                        if metric_name != "xr" and isinstance(value, (int, float)):
                            all_metrics[f"{basin}_{freq}_{metric_name}"] = value

            results["detailed_metrics"] = all_metrics

            # Compute average metrics
            results["metrics"] = self._compute_average_metrics(all_metrics)
            flow_diagnostics = self._collect_flow_diagnostics(data)
            if flow_diagnostics:
                results["flow_diagnostics"] = flow_diagnostics
                results["dryland_diagnostics"] = flow_diagnostics
                results["physics_diagnostics"] = {
                    "schema_version": 1,
                    "status": flow_diagnostics.get("status", "partial"),
                    "reliable": flow_diagnostics.get("reliable", True),
                    "water_balance_error": flow_diagnostics.get("water_balance_error"),
                    "peak_flow_bias": flow_diagnostics.get("peak_flow_bias"),
                    "low_flow_bias": flow_diagnostics.get("low_flow_bias"),
                    "flow_diagnostics": flow_diagnostics,
                    "dryland_diagnostics": flow_diagnostics,
                }
            results[f"{period}_results_path"] = str(result_path)
            metrics_path = Path(result_path).with_name(f"{period}_metrics.csv")
            if metrics_path.exists():
                results["metrics_path"] = str(metrics_path)
                results[f"{period}_metrics_path"] = str(metrics_path)

        # Find model weights
        model_files = list(run_dir.glob("model_epoch*.pt"))
        if model_files:
            model_path = self._select_model_path(model_files, preferred_epoch=selected_result_epoch or preferred_epoch)
            results["model_path"] = str(model_path)
            selected_epoch = self._extract_checkpoint_epoch(model_path)
            if selected_epoch is not None:
                results["selected_checkpoint_epoch"] = selected_epoch
                results["selected_checkpoint_source"] = (
                    preferred_source if selected_epoch == preferred_epoch else "latest_available"
                )

        if training_curve_summary:
            results["training_curve_summary"] = training_curve_summary

        log_text = self.get_training_log(run_dir) or ""
        direct_endpoints = collect_direct_mechanism_endpoints(
            log_text,
            selected_checkpoint_epoch=results.get("selected_checkpoint_epoch"),
            metric_split=period,
        )
        results["direct_mechanism_endpoints"] = direct_endpoints
        direct_values = endpoint_values(direct_endpoints)
        if direct_values:
            diagnostics = dict(results.get("physics_diagnostics") or {})
            diagnostics.setdefault("schema_version", 1)
            diagnostics["direct_mechanism_endpoints"] = direct_endpoints
            diagnostics.update(direct_values)
            diagnostics["status"] = "available"
            diagnostics["reliable"] = True
            results["physics_diagnostics"] = diagnostics

        results["mechanism_participation"] = collect_mechanism_participation(
            results,
            arm=self._configured_model_name(run_dir),
        )
        retention = retain_update_checkpoints(run_dir, results.get("model_path"))
        if retention is not None:
            results["checkpoint_retention"] = retention

        return results

    @staticmethod
    def _configured_model_name(run_dir: Path) -> str:
        """Read the configured model name for mechanism-evidence labelling."""

        config_path = Path(run_dir) / "config.yml"
        if not config_path.is_file():
            return "unknown_model"
        try:
            from ruamel.yaml import YAML

            with config_path.open(encoding="utf-8") as stream:
                config = YAML(typ="safe").load(stream) or {}
        except Exception:
            return "unknown_model"
        return str(config.get("model") or "unknown_model")

    def _collect_training_curve_summary(self, run_dir: Path) -> Optional[Dict[str, Any]]:
        """Collect full training-curve diagnostics without changing checkpoint selection."""
        log_summary = None
        log_text = self.get_training_log(run_dir)
        if log_text:
            log_summary = self._summarize_training_curve(log_text)

        tb_summary = self._summarize_training_curve_from_tensorboard(run_dir)
        if log_summary and log_summary.get("status") == "available":
            if tb_summary and tb_summary.get("scalar_tags"):
                log_summary["scalar_tags"] = tb_summary.get("scalar_tags")
            return log_summary
        if tb_summary:
            return tb_summary
        if log_summary:
            return log_summary

        return None

    def _select_preferred_checkpoint_epoch(
        self,
        run_dir: Path,
        training_curve_summary: Optional[Dict[str, Any]],
    ) -> Optional[int]:
        """Return the saved checkpoint epoch that best matches validation quality."""
        if not training_curve_summary:
            return None

        best_epoch = training_curve_summary.get("best_nse_epoch")
        try:
            best_epoch_int = int(best_epoch)
        except (TypeError, ValueError):
            return None

        checkpoint_path = run_dir / f"model_epoch{best_epoch_int:03d}.pt"
        if checkpoint_path.exists():
            return best_epoch_int
        return None

    def _select_period_results_path(
        self,
        run_dir: Path,
        result_files: List[str],
        preferred_epoch: Optional[int],
        period: str,
    ) -> Path:
        """Select requested-period results for the preferred checkpoint."""
        if preferred_epoch is not None:
            preferred_path = run_dir / period / f"model_epoch{preferred_epoch:03d}" / f"{period}_results.p"
            if preferred_path.exists():
                return preferred_path
        return Path(sorted(result_files)[-1])

    def _select_model_path(self, model_files: List[Path], preferred_epoch: Optional[int]) -> Path:
        """Select model weights consistent with the chosen evaluation result."""
        if preferred_epoch is not None:
            for model_path in model_files:
                if self._extract_checkpoint_epoch(model_path) == preferred_epoch:
                    return model_path
        return sorted(model_files)[-1]

    @staticmethod
    def _extract_checkpoint_epoch(path: Path) -> Optional[int]:
        match = re.search(r"model_epoch(?P<epoch>\d+)", path.stem)
        if not match:
            return None
        return int(match.group("epoch"))

    def _resolve_actual_run_dir(self, run_dir: Path, experiment_name: str) -> Path:
        """Resolve the actual NH run directory created under the configured results root."""
        return _resolve_actual_run_dir_static(run_dir, experiment_name)

    async def _run_training_subprocess(
        self,
        config_path: Path,
        run_dir: Path,
        experiment_name: str,
        gpu: int,
        progress_callback: Optional[Callable[[str], None]] = None,
        evaluation_period: str = "test",
    ) -> Path:
        """Run NH training/evaluation in a child process so Ctrl+C can terminate it."""
        error_log = run_dir / "nh_subprocess_error.log"
        await self._run_process(
            [
                self._get_nh_python_executable(),
                "-m",
                "hydroautoscientist.experimentation.nh_subprocess_runner",
                "train",
                "--config-path",
                str(config_path),
                "--run-dir",
                str(run_dir),
                "--experiment-name",
                experiment_name,
                "--period",
                evaluation_period,
                "--gpu",
                str(gpu),
                "--error-log",
                str(error_log),
            ],
            error_log=error_log,
            progress_callback=progress_callback,
            config_path=config_path,
        )
        return self._resolve_actual_run_dir(run_dir, experiment_name)

    async def _run_continue_training_subprocess(
        self,
        *,
        override_config_path: Path,
        source_run_dir: Path,
        gpu: int,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Continue an existing NH run in a child process."""
        error_log = Path(source_run_dir) / "nh_subprocess_error.log"
        await self._run_process(
            [
                self._get_nh_python_executable(),
                "-m",
                "hydroautoscientist.experimentation.nh_subprocess_runner",
                "continue",
                "--config-path",
                str(override_config_path),
                "--run-dir",
                str(source_run_dir),
                "--gpu",
                str(gpu),
                "--error-log",
                str(error_log),
            ],
            error_log=error_log,
            progress_callback=progress_callback,
            config_path=override_config_path,
        )

    async def _run_evaluation_subprocess(
        self,
        run_dir: Path,
        period: str,
        gpu: int,
        epoch: Optional[int] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Path:
        """Run NH evaluation in a child process so Ctrl+C can terminate it."""
        error_log = run_dir / "nh_subprocess_error.log"
        command = [
            self._get_nh_python_executable(),
            "-m",
            "hydroautoscientist.experimentation.nh_subprocess_runner",
            "evaluate",
            "--run-dir",
            str(run_dir),
            "--period",
            period,
            "--gpu",
            str(gpu),
            "--error-log",
            str(error_log),
        ]
        if epoch is not None:
            command.extend(["--epoch", str(epoch)])
        await self._run_process(
            command,
            error_log=error_log,
            progress_callback=progress_callback,
        )
        return run_dir

    async def _ensure_preferred_checkpoint_evaluated(
        self,
        run_dir: Path,
        gpu: int,
        progress_callback: Optional[Callable[[str], None]] = None,
        period: str = "test",
        preferred_epoch_override: Optional[int] = None,
    ) -> None:
        """Evaluate the requested checkpoint on only the requested data split."""
        period = self._normalize_evaluation_period(period)
        summary = self._collect_training_curve_summary(run_dir)
        preferred_epoch = preferred_epoch_override
        if preferred_epoch is None:
            preferred_epoch = self._select_preferred_checkpoint_epoch(run_dir, summary)
        if preferred_epoch is None:
            return

        preferred_results = (
            run_dir
            / period
            / f"model_epoch{preferred_epoch:03d}"
            / f"{period}_results.p"
        )
        if preferred_results.exists():
            return

        await self._run_evaluation_subprocess(
            run_dir=run_dir,
            period=period,
            gpu=gpu,
            epoch=preferred_epoch,
            progress_callback=progress_callback,
        )

    async def _run_process(
        self,
        command: List[str],
        error_log: Optional[Path] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        """Run a long NH task in a subprocess and terminate it on cancellation."""
        recent_output: deque[str] = deque(maxlen=30)
        env = self._early_stopping_env(config_path) if config_path is not None else None
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=0,
            env=env,
        )
        stop_event = threading.Event()
        reader_thread = threading.Thread(
            target=self._pump_subprocess_output,
            args=(process, progress_callback, recent_output, stop_event),
            daemon=True,
        )
        reader_thread.start()
        try:
            while True:
                return_code = process.poll()
                if return_code is not None:
                    break
                await asyncio.sleep(0.2)
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    await asyncio.to_thread(process.wait, getattr(self,'subprocess_stop_timeout',5))
                except Exception:
                    process.kill()
                    await asyncio.to_thread(process.wait, 5)
            raise
        finally:
            stop_event.set()
            reader_thread.join(timeout=1)
            if progress_callback is not None:
                progress_callback("__NH_STATUS__::")
        if return_code != 0:
            executable = self._get_nh_python_executable()
            error_excerpt = self._read_error_excerpt(error_log)
            tail_excerpt = "\n".join(recent_output).strip()
            detail = f"NH subprocess exited with code {return_code}. python={executable}"
            if error_log is not None:
                detail += f" | error_log={error_log}"
            if error_excerpt:
                detail += f"\n{error_excerpt}"
            elif tail_excerpt:
                detail += f"\n{tail_excerpt}"
            raise RuntimeError(detail)

    def _pump_subprocess_output(
        self,
        process: subprocess.Popen,
        progress_callback: Optional[Callable[[str], None]],
        recent_output: deque[str],
        stop_event: threading.Event,
    ) -> None:
        """Continuously read child output and emit a compact one-line NH status."""
        if process.stdout is None:
            return

        buffer = ""
        last_status: Optional[str] = None

        while not stop_event.is_set():
            chunk = process.stdout.read(1)
            if not chunk:
                break
            buffer += chunk
            if chunk not in {"\r", "\n"}:
                continue

            normalized = self._normalize_nh_output(buffer)
            buffer = ""
            if not normalized:
                continue
            recent_output.append(normalized)
            if progress_callback is not None and normalized != last_status:
                progress_callback(f"__NH_STATUS__::{normalized}")
                last_status = normalized

        trailing = self._normalize_nh_output(buffer)
        if trailing:
            recent_output.append(trailing)
            if progress_callback is not None and trailing != last_status:
                progress_callback(f"__NH_STATUS__::{trailing}")

    def _early_stopping_env(self, config_path: Path) -> Optional[dict]:
        """Read the early-stopping sidecar and export it as subprocess env vars."""
        settings_path = Path(config_path).parent / "early_stopping_settings.json"
        if not settings_path.is_file():
            return None
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(settings, dict):
            return None
        import os

        env = dict(os.environ)
        env.update(dict(settings.get("env") or {}))
        mode = settings.get("mode")
        if mode:
            env["HAS_EARLY_STOPPING_MODE"] = str(mode)
        floor = settings.get("floor_epochs")
        if floor is not None:
            env["HAS_EARLY_STOPPING_FLOOR"] = str(floor)
        patience = settings.get("patience")
        if patience is not None:
            env["HAS_EARLY_STOPPING_PATIENCE"] = str(patience)
        metric = settings.get("metric")
        if metric:
            env["HAS_EARLY_STOPPING_METRIC"] = str(metric)
        return env

    def _normalize_nh_output(self, text: str) -> Optional[str]:
        """Normalize raw NH/tqdm output into a single stable status line."""
        cleaned = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", text or "")
        cleaned = cleaned.replace("\r", " ").replace("\n", " ").replace("\t", " ")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return None
        if cleaned.startswith("# "):
            cleaned = cleaned[2:].strip()
        return cleaned[:220]

    def _read_error_excerpt(self, error_log: Optional[Path], max_lines: int = 12) -> Optional[str]:
        """Read the tail of the NH subprocess error log for workflow diagnostics."""
        if error_log is None or not error_log.exists():
            return None
        try:
            lines = error_log.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception:
            return None
        if not lines:
            return None
        excerpt = "\n".join(lines[-max_lines:])
        return excerpt.strip() or None

    def _compute_average_metrics(self, metrics: Dict[str, float]) -> Dict[str, float]:
        """
        Compute average metrics across basins.

        Parameters
        ----------
        metrics : Dict[str, float]
            Per-basin metrics.

        Returns
        -------
        Dict[str, float]
            Average metrics.
        """
        # Group by metric name
        metric_groups = {}

        for key, value in metrics.items():
            # Extract metric name (last part before any suffix)
            parts = key.split("_")
            # Handle metric names like NSE, KGE, Alpha-NSE, etc.
            if len(parts) >= 3:
                # Format: basin_freq_metric
                metric_name = parts[-1]
            else:
                metric_name = key

            if metric_name not in metric_groups:
                metric_groups[metric_name] = []
            metric_groups[metric_name].append(value)

        # Compute averages
        avg_metrics = {}
        for metric_name, values in metric_groups.items():
            if values:
                avg_metrics[metric_name] = sum(values) / len(values)

        return avg_metrics

    def _collect_flow_diagnostics(self, results_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Aggregate basin-agnostic flow diagnostics from NH result payloads."""
        per_basin: List[Dict[str, Any]] = []
        for basin_data in (results_payload or {}).values():
            if not isinstance(basin_data, dict):
                continue
            for freq_data in basin_data.values():
                if not isinstance(freq_data, dict):
                    continue
                observed, predicted = self._extract_observed_predicted_series(freq_data.get("xr"))
                if observed is None or predicted is None:
                    continue
                diagnostics = compute_flow_diagnostics(observed, predicted)
                if diagnostics.get("status") == "available":
                    per_basin.append(diagnostics)

        if not per_basin:
            return {}

        # ---- aggregate scalar diagnostics ----
        numeric_keys = (
            "water_balance_error",
            "zero_flow_frequency_obs",
            "zero_flow_frequency_pred",
            "low_flow_bias",
            "peak_flow_bias",
            "event_peak_timing_proxy",
            "low_flow_threshold",
            "peak_flow_threshold",
        )
        aggregate: Dict[str, Any] = {
            "schema_version": 1,
            "status": "available",
            "reliable": True,
            "basin_count": len(per_basin),
            "scope": "single_basin" if len(per_basin) == 1 else "multi_basin",
            "task_generalizable": len(per_basin) > 1,
        }
        for key in numeric_keys:
            values = [float(item[key]) for item in per_basin if item.get(key) is not None]
            aggregate[key] = round(sum(values) / len(values), 6) if values else None
        aggregate["sample_count"] = sum(int(item.get("sample_count") or 0) for item in per_basin)
        metric_reports = [
            item["metric_report"]
            for item in per_basin
            if isinstance(item.get("metric_report"), dict)
        ]
        if metric_reports:
            registered = get_default_metric_registry().aggregate(metric_reports)
            aggregate["metric_report"] = registered.model_dump(mode="json")
            aggregate["metric_availability_report"] = {
                metric_id: {
                    "reliability": observation.reliability,
                    "unavailable_reason": observation.unavailable_reason,
                    "sample_count": observation.sample_count,
                    "support_count": observation.support_count,
                    "cross_basin_comparable": observation.cross_basin_comparable,
                }
                for metric_id, observation in registered.observations.items()
            }

        # ---- aggregate multi-event peak timing bias across basins ----
        timing_means = []
        timing_stds = []
        timing_n_events = 0
        for item in per_basin:
            timing = item.get("peak_timing_bias")
            if isinstance(timing, dict) and timing.get("status") == "available":
                if timing.get("mean_timing_bias") is not None:
                    timing_means.append(float(timing["mean_timing_bias"]))
                if timing.get("std_timing_bias") is not None:
                    timing_stds.append(float(timing["std_timing_bias"]))
                timing_n_events += int(timing.get("n_peak_events") or 0)
        if timing_means:
            aggregate["peak_timing_bias"] = {
                "schema_version": 1,
                "status": "available",
                "reliable": True,
                "mean_timing_bias": round(sum(timing_means) / len(timing_means), 6),
                "std_timing_bias": (
                    round(sum(timing_stds) / len(timing_stds), 6) if timing_stds else None
                ),
                "n_peak_events": timing_n_events,
                "basin_count": len(timing_means),
            }
        else:
            aggregate["peak_timing_bias"] = {"status": "unavailable", "unavailable_reason": "no_valid_basin_timing_data"}
        return aggregate

    def _collect_dryland_diagnostics(self, results_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Backward-compatible wrapper for older dryland diagnostic callers."""
        return self._collect_flow_diagnostics(results_payload)

    def _extract_observed_predicted_series(self, xr_payload: Any) -> Tuple[Optional[List[float]], Optional[List[float]]]:
        if xr_payload is None:
            return None, None

        variables: Dict[str, Any] = {}
        if isinstance(xr_payload, dict):
            variables = dict(xr_payload)
        elif hasattr(xr_payload, "data_vars"):
            variables = {str(name): xr_payload[name] for name in xr_payload.data_vars}
        elif hasattr(xr_payload, "variables"):
            variables = {str(name): xr_payload[name] for name in xr_payload.variables}
        if not variables:
            return None, None

        observed_key = self._select_flow_variable(variables, observed=True)
        predicted_key = self._select_flow_variable(variables, observed=False)
        if observed_key is None or predicted_key is None:
            return None, None
        return self._series_values(variables[observed_key]), self._series_values(variables[predicted_key])

    def _select_flow_variable(self, variables: Dict[str, Any], *, observed: bool) -> Optional[str]:
        candidates = []
        for name in variables:
            normalized = name.lower()
            is_flow = any(token in normalized for token in ("qobs", "streamflow", "discharge", "flow"))
            if not is_flow:
                continue
            if observed:
                score = 2 if any(token in normalized for token in ("_obs", "obs", "observed")) else 0
            else:
                score = 2 if any(token in normalized for token in ("_sim", "sim", "pred", "prediction", "y_hat")) else 0
            if score:
                candidates.append((score, name))
        if not candidates:
            return None
        return sorted(candidates, reverse=True)[0][1]

    def _series_values(self, value: Any) -> List[float]:
        if hasattr(value, "values"):
            value = value.values
        if hasattr(value, "ravel"):
            value = value.ravel()
        return _numeric_series(value)

    async def run_fine_tuning(
        self,
        config_path: Path,
        experiment: Experiment,
        parameter_updates: Dict[str, Any],
        gpu: int = 0,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Run fine-tuning with updated parameters.

        Parameters
        ----------
        config_path : Path
            Path to original config.
        experiment : Experiment
            Experiment being fine-tuned.
        parameter_updates : Dict[str, Any]
            Parameters to update.
        gpu : int
            GPU ID to use.

        Returns
        -------
        Dict[str, Any]
            Fine-tuning results.
        """
        from ruamel.yaml import YAML

        yaml = YAML()

        # Load original config
        with open(config_path, encoding="utf-8") as f:
            config = yaml.load(f)

        # Apply updates
        for key, value in parameter_updates.items():
            config[key] = value

        # Increment experiment name
        original_name = config.get("experiment_name", "experiment")
        config["experiment_name"] = f"{original_name}_finetune"

        # Save new config
        finetune_config_path = config_path.parent / "config_finetune.yml"
        with open(finetune_config_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f)

        # Run training
        return await self.run_training(finetune_config_path, experiment, gpu, progress_callback=progress_callback)

    async def evaluate_existing_run(
        self,
        run_dir: Path,
        period: str = "test",
        gpu: int = 0,
        epoch: Optional[int] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate an existing NH run directory.

        Parameters
        ----------
        run_dir : Path
            Actual NH run directory containing config.yml and checkpoints.
        period : str
            Evaluation period (train/validation/test).
        gpu : int
            GPU ID to use (-1 for CPU).
        epoch : Optional[int]
            Specific checkpoint epoch to evaluate. If omitted, NH evaluates its default checkpoint.

        Returns
        -------
        Dict[str, Any]
            Loaded evaluation results.
        """
        try:
            ModelRegistrar.load_existing_custom_models()
            from neuralhydrology.nh_run import eval_run
            ModelRegistrar.load_existing_custom_models()
        except ImportError as e:
            raise RuntimeError(
                f"neuralhydrology not installed: {e}\n"
                "Install it with: pip install neuralhydrology"
            )

        if not (run_dir / "config.yml").exists():
            raise RuntimeError(f"Run directory does not contain config.yml: {run_dir}")

        try:
            completed_run_dir = await self._run_evaluation_subprocess(
                run_dir=run_dir,
                period=period,
                gpu=gpu,
                epoch=epoch,
            )
            return self._load_results(
                completed_run_dir,
                preferred_epoch_override=epoch,
                period=period,
            )
        except Exception as e:
            raise RuntimeError(f"Evaluation failed: {e}")

    def get_training_log(self, run_dir: Path) -> Optional[str]:
        """
        Get training log content.

        Parameters
        ----------
        run_dir : Path
            Path to run directory.

        Returns
        -------
        Optional[str]
            Training log content, or None if not found.
        """
        log_path = run_dir / "output.log"
        if log_path.exists():
            return log_path.read_text(encoding="utf-8")
        return None

    def get_tensorboard_path(self, run_dir: Path) -> Optional[Path]:
        """
        Get path to TensorBoard logs.

        Parameters
        ----------
        run_dir : Path
            Path to run directory.

        Returns
        -------
        Optional[Path]
            Path to TensorBoard directory, or None if not found.
        """
        tb_path = run_dir / "runs"
        if tb_path.exists():
            return tb_path
        return None

    def _summarize_training_curve(self, log_text: str) -> Dict[str, Any]:
        """Extract a compact training-curve summary from NH output.log."""
        train_points: List[Dict[str, float]] = []
        val_points: List[Dict[str, float]] = []

        train_pattern = re.compile(
            r"Epoch\s+(?P<epoch>\d+)\s+average loss:\s+avg_loss:\s+(?P<train_loss>-?\d+(?:\.\d+)?)",
            re.IGNORECASE,
        )
        val_pattern = re.compile(
            r"Epoch\s+(?P<epoch>\d+)\s+average validation loss:\s+(?P<val_loss>-?\d+(?:\.\d+)?)\s+--\s+Median validation metrics:.*?NSE:\s+(?P<nse>-?\d+(?:\.\d+)?)",
            re.IGNORECASE,
        )

        for line in log_text.splitlines():
            train_match = train_pattern.search(line)
            if train_match:
                train_points.append(
                    {
                        "epoch": float(train_match.group("epoch")),
                        "train_loss": float(train_match.group("train_loss")),
                    }
                )
                continue

            val_match = val_pattern.search(line)
            if val_match:
                val_points.append(
                    {
                        "epoch": float(val_match.group("epoch")),
                        "val_loss": float(val_match.group("val_loss")),
                        "nse": float(val_match.group("nse")),
                    }
                )

        if not train_points and not val_points:
            return {
                "status": "unavailable",
                "summary": "No epoch-wise training curve could be parsed from output.log.",
            }

        final_epoch = int(max(
            [point["epoch"] for point in train_points] + [point["epoch"] for point in val_points]
        ))
        final_train_loss = train_points[-1]["train_loss"] if train_points else None
        final_val_loss = val_points[-1]["val_loss"] if val_points else None
        final_val_nse = val_points[-1]["nse"] if val_points else None

        best_val_point = min(val_points, key=lambda item: item["val_loss"]) if val_points else None
        best_nse_point = max(val_points, key=lambda item: item["nse"]) if val_points else None
        best_val_epoch = int(best_val_point["epoch"]) if best_val_point else None
        best_val_loss = best_val_point["val_loss"] if best_val_point else None
        best_val_nse = best_nse_point["nse"] if best_nse_point else None
        best_nse_epoch = int(best_nse_point["epoch"]) if best_nse_point else None

        diagnosis = "stable"
        evidence: List[str] = []
        if best_nse_epoch is not None and final_val_nse is not None and best_val_nse is not None:
            if best_nse_epoch <= max(1, final_epoch - 5) and final_val_nse < best_val_nse - 0.02:
                diagnosis = "overfitting"
                evidence.append("best validation NSE occurred well before the final epoch")
            elif best_nse_epoch >= max(1, final_epoch - 2):
                diagnosis = "undertrained"
                evidence.append("best validation NSE is still near the final epoch")

        if diagnosis == "stable" and len(val_points) >= 4:
            recent = val_points[-4:]
            nse_gain = recent[-1]["nse"] - recent[0]["nse"]
            loss_gain = recent[0]["val_loss"] - recent[-1]["val_loss"]
            if abs(nse_gain) < 0.01 and abs(loss_gain) < 0.01:
                diagnosis = "plateau"
                evidence.append("validation improvement has flattened over recent epochs")

        if diagnosis == "stable" and len(train_points) >= 4:
            recent_train = train_points[-4:]
            train_loss_drop = recent_train[0]["train_loss"] - recent_train[-1]["train_loss"]
            if train_loss_drop > 0.02 and final_val_nse is not None and best_val_nse is not None and final_val_nse < best_val_nse - 0.02:
                diagnosis = "overfitting"
                evidence.append("training loss keeps decreasing while validation quality degrades")

        if diagnosis == "stable" and not evidence:
            evidence.append("training and validation trends look broadly aligned")

        summary = (
            f"diagnosis={diagnosis}, final_epoch={final_epoch}, "
            f"best_nse_epoch={best_nse_epoch}, best_val_nse={best_val_nse:.4f} "
            f"final_val_nse={final_val_nse:.4f}" if final_val_nse is not None and best_val_nse is not None else
            f"diagnosis={diagnosis}, final_epoch={final_epoch}"
        )
        curve_evidence = self._build_curve_evidence(
            train_series=[(int(point["epoch"]), point["train_loss"]) for point in train_points],
            val_loss_series=[(int(point["epoch"]), point["val_loss"]) for point in val_points],
            val_nse_series=[(int(point["epoch"]), point["nse"]) for point in val_points],
        )

        return {
            "status": "available",
            "source": "output_log",
            "final_epoch": final_epoch,
            "best_val_epoch": best_val_epoch,
            "best_nse_epoch": best_nse_epoch,
            "final_train_loss": round(float(final_train_loss), 5) if final_train_loss is not None else None,
            "final_val_loss": round(float(final_val_loss), 5) if final_val_loss is not None else None,
            "best_val_loss": round(float(best_val_loss), 5) if best_val_loss is not None else None,
            "final_val_nse": round(float(final_val_nse), 5) if final_val_nse is not None else None,
            "best_val_nse": round(float(best_val_nse), 5) if best_val_nse is not None else None,
            "diagnosis": diagnosis,
            "evidence": evidence,
            "summary": summary,
            **curve_evidence,
        }

    def _summarize_training_curve_from_tensorboard(self, run_dir: Path) -> Optional[Dict[str, Any]]:
        """Extract TensorBoard scalar history using event order as epoch order."""
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        except Exception:
            return None

        event_files = sorted(run_dir.glob("events.out.tfevents.*"))
        if not event_files:
            return None

        scalar_series: Dict[str, List[tuple[int, float]]] = {}
        for event_file in event_files:
            try:
                accumulator = EventAccumulator(str(event_file))
                accumulator.Reload()
            except Exception:
                continue

            tags = accumulator.Tags().get("scalars", [])
            for tag in tags:
                try:
                    events = accumulator.Scalars(tag)
                except Exception:
                    continue
                if events:
                    scalar_series[tag] = [(int(event.step), float(event.value)) for event in events]

        if not scalar_series:
            return None

        raw_train_series = self._select_scalar_series(
            scalar_series,
            preferred_patterns=[
                "train/loss",
                "loss/train",
                "avg_loss",
                "train_loss",
            ],
        )
        raw_val_loss_series = self._select_scalar_series(
            scalar_series,
            preferred_patterns=[
                "validation/loss",
                "val/loss",
                "loss/validation",
                "loss/val",
                "avg_loss",
            ],
            required_keywords=["val"],
        )
        raw_val_nse_series = self._select_scalar_series(
            scalar_series,
            preferred_patterns=[
                "validation/nse",
                "val/nse",
                "metrics/nse",
                "nse",
            ],
        )
        train_series = self._to_epoch_indexed_series(raw_train_series)
        val_loss_series = self._to_epoch_indexed_series(raw_val_loss_series)
        val_nse_series = self._to_epoch_indexed_series(raw_val_nse_series)

        if not val_loss_series and not val_nse_series:
            return None

        epochs = sorted(
            set(step for step, _ in (train_series or []))
            | set(step for step, _ in (val_loss_series or []))
            | set(step for step, _ in (val_nse_series or []))
        )
        if not epochs:
            return None

        final_epoch = max(epochs)
        final_train_loss = train_series[-1][1] if train_series else None
        final_val_loss = val_loss_series[-1][1] if val_loss_series else None
        final_val_nse = val_nse_series[-1][1] if val_nse_series else None

        best_val_epoch = min(val_loss_series, key=lambda item: item[1])[0] if val_loss_series else None
        best_val_loss = min(val_loss_series, key=lambda item: item[1])[1] if val_loss_series else None
        best_nse_epoch = max(val_nse_series, key=lambda item: item[1])[0] if val_nse_series else None
        best_val_nse = max(val_nse_series, key=lambda item: item[1])[1] if val_nse_series else None

        diagnosis = self._diagnose_curve_behavior(
            final_epoch=final_epoch,
            train_series=train_series,
            val_loss_series=val_loss_series,
            val_nse_series=val_nse_series,
        )

        summary = (
            f"diagnosis={diagnosis['diagnosis']}, final_epoch={final_epoch}, "
            f"best_nse_epoch={best_nse_epoch}, best_val_nse={best_val_nse:.4f} "
            f"final_val_nse={final_val_nse:.4f}" if final_val_nse is not None and best_val_nse is not None else
            f"diagnosis={diagnosis['diagnosis']}, final_epoch={final_epoch}"
        )
        curve_evidence = self._build_curve_evidence(
            train_series=train_series or [],
            val_loss_series=val_loss_series or [],
            val_nse_series=val_nse_series or [],
        )

        return {
            "status": "available",
            "source": "tensorboard",
            "final_epoch": final_epoch,
            "best_val_epoch": best_val_epoch,
            "best_nse_epoch": best_nse_epoch,
            "final_train_loss": round(float(final_train_loss), 5) if final_train_loss is not None else None,
            "final_val_loss": round(float(final_val_loss), 5) if final_val_loss is not None else None,
            "best_val_loss": round(float(best_val_loss), 5) if best_val_loss is not None else None,
            "final_val_nse": round(float(final_val_nse), 5) if final_val_nse is not None else None,
            "best_val_nse": round(float(best_val_nse), 5) if best_val_nse is not None else None,
            "diagnosis": diagnosis["diagnosis"],
            "evidence": diagnosis["evidence"],
            "summary": summary,
            "scalar_tags": sorted(scalar_series.keys()),
            **curve_evidence,
        }

    @staticmethod
    def _to_epoch_indexed_series(series: Optional[List[tuple[int, float]]]) -> Optional[List[tuple[int, float]]]:
        """Treat TensorBoard scalar order as epoch order instead of raw event step."""
        if not series:
            return None
        return [(index + 1, value) for index, (_step, value) in enumerate(series)]

    @staticmethod
    def _build_curve_evidence(
        *,
        train_series: List[tuple[int, float]],
        val_loss_series: List[tuple[int, float]],
        val_nse_series: List[tuple[int, float]],
    ) -> Dict[str, Any]:
        """Build the shared epoch-wise proxy evidence shape for logs and TensorBoard."""
        epochs = sorted({
            int(epoch)
            for epoch, _value in [*train_series, *val_loss_series, *val_nse_series]
        })
        train_by_epoch = {int(epoch): float(value) for epoch, value in train_series}
        val_loss_by_epoch = {int(epoch): float(value) for epoch, value in val_loss_series}
        val_nse_by_epoch = {int(epoch): float(value) for epoch, value in val_nse_series}
        train_loss = [train_by_epoch.get(epoch) for epoch in epochs]
        val_loss = [val_loss_by_epoch.get(epoch) for epoch in epochs]
        val_nse = [val_nse_by_epoch.get(epoch) for epoch in epochs]
        shared_loss_epochs = sorted(set(train_by_epoch) & set(val_loss_by_epoch))
        return {
            "curve_series": {
                "epochs": epochs,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_nse": val_nse,
            },
            "train_loss_slope": TrainingRunner._estimate_curve_slope(train_loss),
            "val_loss_slope": TrainingRunner._estimate_curve_slope(val_loss),
            "nse_slope": TrainingRunner._estimate_curve_slope(val_nse),
            "generalization_gap": (
                round(val_loss_by_epoch[shared_loss_epochs[-1]] - train_by_epoch[shared_loss_epochs[-1]], 6)
                if shared_loss_epochs else None
            ),
            "oscillation_score": TrainingRunner._curve_oscillation_score(val_nse),
        }

    @staticmethod
    def _estimate_curve_slope(values: List[Optional[float]]) -> Optional[float]:
        available = [value for value in values if value is not None]
        if len(available) < 2:
            return None
        return round((available[-1] - available[0]) / (len(available) - 1), 6)

    @staticmethod
    def _curve_oscillation_score(values: List[Optional[float]]) -> Optional[float]:
        available = [value for value in values if value is not None]
        if len(available) < 3:
            return None
        turns = 0
        previous = available[1] - available[0]
        for index in range(2, len(available)):
            current = available[index] - available[index - 1]
            if current and previous and (current > 0) != (previous > 0):
                turns += 1
            previous = current
        return round(turns / max(1, len(available) - 2), 4)

    def _select_scalar_series(
        self,
        scalar_series: Dict[str, List[tuple[int, float]]],
        preferred_patterns: List[str],
        required_keywords: Optional[List[str]] = None,
    ) -> Optional[List[tuple[int, float]]]:
        """Select the most likely scalar series by fuzzy tag matching."""
        normalized = {tag.lower(): tag for tag in scalar_series.keys()}
        for pattern in preferred_patterns:
            pattern_lower = pattern.lower()
            for lowered, original in normalized.items():
                if pattern_lower in lowered:
                    if required_keywords and not all(keyword in lowered for keyword in required_keywords):
                        continue
                    return scalar_series[original]

        if required_keywords:
            for lowered, original in normalized.items():
                if all(keyword in lowered for keyword in required_keywords):
                    return scalar_series[original]
        return None

    def _diagnose_curve_behavior(
        self,
        final_epoch: int,
        train_series: Optional[List[tuple[int, float]]],
        val_loss_series: Optional[List[tuple[int, float]]],
        val_nse_series: Optional[List[tuple[int, float]]],
    ) -> Dict[str, Any]:
        """Diagnose training state primarily from validation trajectory."""
        diagnosis = "stable"
        evidence: List[str] = []

        if val_nse_series:
            best_nse_epoch, best_val_nse = max(val_nse_series, key=lambda item: item[1])
            final_val_nse = val_nse_series[-1][1]
            if best_nse_epoch >= max(1, final_epoch - 2):
                diagnosis = "undertrained"
                evidence.append("best validation NSE is still near the final epoch")
            elif best_nse_epoch <= max(1, final_epoch - 5) and final_val_nse < best_val_nse - 0.02:
                diagnosis = "overfitting"
                evidence.append("best validation NSE occurred well before the final epoch")

        if diagnosis == "stable" and val_nse_series and len(val_nse_series) >= 4:
            recent = val_nse_series[-4:]
            if abs(recent[-1][1] - recent[0][1]) < 0.01:
                diagnosis = "plateau"
                evidence.append("validation NSE improvement has flattened recently")

        if diagnosis == "stable" and val_loss_series and len(val_loss_series) >= 4:
            recent_val_loss = val_loss_series[-4:]
            if abs(recent_val_loss[0][1] - recent_val_loss[-1][1]) < 0.01:
                diagnosis = "plateau"
                evidence.append("validation loss improvement has flattened recently")

        if diagnosis == "stable" and train_series and val_nse_series and len(train_series) >= 4:
            recent_train = train_series[-4:]
            train_loss_drop = recent_train[0][1] - recent_train[-1][1]
            best_nse_epoch, best_val_nse = max(val_nse_series, key=lambda item: item[1])
            final_val_nse = val_nse_series[-1][1]
            if train_loss_drop > 0.02 and final_val_nse < best_val_nse - 0.02 and best_nse_epoch < final_epoch:
                diagnosis = "overfitting"
                evidence.append("training loss keeps decreasing while validation quality degrades")

        if not evidence:
            evidence.append("training and validation trends look broadly aligned")

        return {"diagnosis": diagnosis, "evidence": evidence}

    def check_gpu_availability(self) -> Dict[str, Any]:
        """
        Check GPU availability.

        Returns
        -------
        Dict[str, Any]
            GPU availability info.
        """
        try:
            import torch

            return {
                "cuda_available": torch.cuda.is_available(),
                "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "current_device": torch.cuda.current_device() if torch.cuda.is_available() else None,
                "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "mps_available": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
            }
        except ImportError:
            return {
                "cuda_available": False,
                "cuda_device_count": 0,
                "mps_available": False,
            }

    def get_recommended_device(self) -> str:
        """
        Get recommended device string for config.

        Returns
        -------
        str
            Device string (cuda:0, mps, or cpu).
        """
        gpu_info = self.check_gpu_availability()

        if gpu_info["cuda_available"]:
            return "cuda:0"
        elif gpu_info["mps_available"]:
            return "mps"
        else:
            return "cpu"
