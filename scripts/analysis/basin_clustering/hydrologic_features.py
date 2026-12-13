"""Reusable hydrologic feature extraction for basin representation analysis."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from ruamel.yaml import YAML


ZERO_FLOW_THRESHOLD = 0.01
EPSILON = 1e-6

STATIC_FIELDS = {
    "gauge_name": ("other", "gauge_name"),
    "country": ("other", "country"),
    "gauge_lat": ("other", "gauge_lat"),
    "gauge_lon": ("other", "gauge_lon"),
    "area_km2": ("other", "area"),
    "aridity": ("caravan", "aridity_ERA5_LAND"),
    "p_mean_mm_day": ("caravan", "p_mean"),
    "pet_mean_mm_day": ("caravan", "pet_mean_ERA5_LAND"),
    "frac_snow": ("caravan", "frac_snow"),
    "high_prec_freq": ("caravan", "high_prec_freq"),
    "low_prec_freq": ("caravan", "low_prec_freq"),
    "precip_seasonality": ("caravan", "seasonality_ERA5_LAND"),
    "elevation_mean_m": ("hydroatlas", "ele_mt_sav"),
    "elevation_max_m": ("hydroatlas", "ele_mt_smx"),
    "slope_mean_deg": ("hydroatlas", "slp_dg_sav"),
    "stream_slope": ("hydroatlas", "sgr_dk_sav"),
    "forest_fraction_pct": ("hydroatlas", "for_pc_sse"),
    "cropland_fraction_pct": ("hydroatlas", "crp_pc_sse"),
    "urban_fraction_pct": ("hydroatlas", "urb_pc_sse"),
    "sand_fraction_pct": ("hydroatlas", "snd_pc_sav"),
    "clay_fraction_pct": ("hydroatlas", "cly_pc_sav"),
    "soil_water_content_pct": ("hydroatlas", "swc_pc_syr"),
    "groundwater_depth_cm": ("hydroatlas", "gwt_cm_sav"),
    "hydroatlas_runoff_mm_year": ("hydroatlas", "run_mm_syr"),
}


def resolve_data_root(config_path: Path) -> Path:
    """Resolve a shared data root without depending on a named experiment profile."""
    config = YAML(typ="safe").load(config_path.read_text(encoding="utf-8")) or {}
    sections = [config.get("defaults") or {}, *((config.get("profiles") or {}).values())]
    candidates: list[Path] = []
    for section in sections:
        if not isinstance(section, dict):
            continue
        value = (section.get("data") or {}).get("data_dir")
        if value:
            candidate = Path(str(value)).expanduser()
            if candidate not in candidates:
                candidates.append(candidate)
    if not candidates:
        raise ValueError(f"Could not resolve data.data_dir from {config_path}")
    complete = [
        path
        for path in candidates
        if (path / "attributes" / "camels").exists()
        and (path / "timeseries" / "netcdf" / "camels").exists()
    ]
    if len(complete) == 1:
        return complete[0]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        "Multiple data.data_dir values are configured; pass --data-root explicitly: "
        + ", ".join(str(path) for path in candidates)
    )


def load_static_attributes(data_root: Path) -> dict[str, dict[str, Any]]:
    root = data_root / "attributes" / "camels"
    tables = {
        "caravan": pd.read_csv(root / "attributes_caravan_camels.csv").set_index("gauge_id"),
        "other": pd.read_csv(root / "attributes_other_camels.csv").set_index("gauge_id"),
        "hydroatlas": pd.read_csv(root / "attributes_hydroatlas_camels.csv").set_index("gauge_id"),
    }
    for table in tables.values():
        table.index = table.index.astype(str)
    basin_ids = sorted(set().union(*(set(table.index) for table in tables.values())))
    rows: dict[str, dict[str, Any]] = {}
    for basin_id in basin_ids:
        row: dict[str, Any] = {}
        for output, (table_name, source) in STATIC_FIELDS.items():
            table = tables[table_name]
            row[output] = (
                table.at[basin_id, source]
                if basin_id in table.index and source in table.columns
                else np.nan
            )
        rows[basin_id] = row
    return rows


def load_timeseries(data_root: Path, basin_id: str, start: str, end: str) -> pd.DataFrame:
    path = data_root / "timeseries" / "netcdf" / "camels" / f"{basin_id}.nc"
    variables = {
        "streamflow": "streamflow",
        "precip_mm": "total_precipitation_sum",
        "pet_mm": "potential_evaporation_sum_ERA5_LAND",
    }
    with xr.open_dataset(path) as dataset:
        missing = [source for source in variables.values() if source not in dataset]
        if missing:
            raise ValueError(f"{path} is missing {missing}")
        frame = (
            dataset[list(variables.values())]
            .sel(date=slice(start, end))
            .load()
            .to_dataframe()
            .reset_index()
        )
    frame = frame.rename(columns={source: output for output, source in variables.items()})
    frame["date"] = pd.to_datetime(frame["date"])
    expected = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    return expected.merge(frame, on="date", how="left").sort_values("date").reset_index(drop=True)


def compute_hydrologic_signatures(frame: pd.DataFrame) -> dict[str, Any]:
    q = pd.to_numeric(frame["streamflow"], errors="coerce")
    p = pd.to_numeric(frame["precip_mm"], errors="coerce")
    valid = q.dropna()
    if valid.empty:
        raise ValueError("Analysis period contains no valid streamflow")
    quantiles = valid.quantile([0.05, 0.10, 0.50, 0.90, 0.95, 0.99])
    monthly = (
        frame.assign(month=frame.date.dt.month)
        .groupby("month")
        .agg(q_mean=("streamflow", "mean"), p_mean=("precip_mm", "mean"))
    )
    mean_q = float(valid.mean())
    mutually_valid = q.notna() & p.notna()
    best_lag, best_corr = best_precip_flow_lag(p, q)
    flow_month = safe_idxmax(monthly.q_mean)
    precip_month = safe_idxmax(monthly.p_mean)
    return {
        "analysis_start_date": frame.date.min().date().isoformat(),
        "analysis_end_date": frame.date.max().date().isoformat(),
        "expected_days": len(frame),
        "valid_streamflow_days": int(q.notna().sum()),
        "streamflow_missing_rate": float(q.isna().mean()),
        "longest_streamflow_gap_days": longest_true_run(q.isna().to_numpy()),
        "negative_streamflow_count": int((q < 0).sum()),
        "q_mean_mm_day": mean_q,
        "q_std_mm_day": float(valid.std(ddof=0)),
        "q_cv": safe_divide(float(valid.std(ddof=0)), mean_q),
        "q05_mm_day": float(quantiles.loc[0.05]),
        "q10_mm_day": float(quantiles.loc[0.10]),
        "q50_mm_day": float(quantiles.loc[0.50]),
        "q90_mm_day": float(quantiles.loc[0.90]),
        "q95_mm_day": float(quantiles.loc[0.95]),
        "q99_mm_day": float(quantiles.loc[0.99]),
        "zero_flow_frequency": float((valid <= ZERO_FLOW_THRESHOLD).mean()),
        "runoff_ratio": safe_divide(float(q[mutually_valid].sum()), float(p[mutually_valid].sum())),
        "fdc_high_slope": fdc_log_slope(float(quantiles.loc[0.95]), float(quantiles.loc[0.50])),
        "fdc_low_slope": fdc_log_slope(float(quantiles.loc[0.50]), float(quantiles.loc[0.05])),
        "streamflow_autocorr_lag1": float(valid.autocorr(lag=1)),
        "flow_peak_month": flow_month,
        "precip_peak_month": precip_month,
        "precip_to_flow_peak_month_lag": circular_month_lag(precip_month, flow_month),
        "flow_seasonality_strength": safe_divide(
            float(monthly.q_mean.max() - monthly.q_mean.min()), mean_q
        ),
        "flow_center_timing_doy": circular_flow_timing(frame.date, q),
        "spring_flow_fraction": safe_divide(
            float(q[frame.date.dt.month.isin([3, 4, 5, 6])].sum()), float(q.sum())
        ),
        "precip_flow_best_lag_days": best_lag,
        "precip_flow_max_correlation": best_corr,
        "valid_precip_days": int(p.notna().sum()),
        "precip_missing_rate": float(p.isna().mean()),
    }


def detect_events(
    frame: pd.DataFrame,
    *,
    event_quantile: float = 0.95,
    extreme_quantile: float = 0.99,
    min_separation_days: int = 5,
) -> pd.DataFrame:
    q = pd.to_numeric(frame.streamflow, errors="coerce").to_numpy(float)
    p = pd.to_numeric(frame.precip_mm, errors="coerce").to_numpy(float)
    finite = q[np.isfinite(q)]
    if finite.size < 3:
        return pd.DataFrame(columns=event_columns())
    q95, q99, q50 = np.quantile(finite, [event_quantile, extreme_quantile, 0.50])
    candidates = [
        index
        for index in range(1, len(q) - 1)
        if np.isfinite(q[index])
        and q[index] >= q95
        and q[index] >= q[index - 1]
        and q[index] >= q[index + 1]
    ]
    selected: list[int] = []
    for index in sorted(candidates, key=lambda item: q[item], reverse=True):
        if all(abs(index - other) >= min_separation_days for other in selected):
            selected.append(index)
    rows = [
        _event_record(frame, q, p, index, float(q95), float(q99), float(q50), number)
        for number, index in enumerate(sorted(selected), 1)
    ]
    return pd.DataFrame(rows, columns=event_columns())


def _event_record(
    frame: pd.DataFrame,
    q: np.ndarray,
    p: np.ndarray,
    peak: int,
    q95: float,
    q99: float,
    q50: float,
    number: int,
) -> dict[str, Any]:
    search_start = max(0, peak - 7)
    prior_q = np.where(np.isfinite(q[search_start : peak + 1]), q[search_start : peak + 1], np.inf)
    start = search_start + int(np.argmin(prior_q))
    max_end = min(len(q) - 1, peak + 14)
    end = max_end
    for index in range(peak + 1, max_end + 1):
        if np.isfinite(q[index]) and q[index] <= q50:
            end = index
            break
    peak_q = float(q[peak])
    event_q = q[start : end + 1]
    event_p = p[start : end + 1]
    baseline = float(q[start]) if np.isfinite(q[start]) else 0.0
    prior_start = max(0, peak - 14)
    prior_p = p[prior_start : peak + 1]
    pq_lag = (
        peak - (prior_start + int(np.nanargmax(prior_p)))
        if np.isfinite(prior_p).any()
        else np.nan
    )
    local_maxima = sum(
        1
        for index in range(max(start + 1, 1), min(end, len(q) - 2) + 1)
        if np.isfinite(q[index])
        and q[index] >= 0.8 * peak_q
        and q[index] >= q[index - 1]
        and q[index] >= q[index + 1]
    )
    dates = frame.date
    excess_volume = float(np.nansum(np.maximum(event_q - baseline, 0)))
    event_precip = float(np.nansum(event_p))
    return {
        "event_id": f"event_{number:03d}",
        "event_start_date": dates.iloc[start].date().isoformat(),
        "event_peak_date": dates.iloc[peak].date().isoformat(),
        "event_end_date": dates.iloc[end].date().isoformat(),
        "q95_threshold_mm_day": q95,
        "q99_threshold_mm_day": q99,
        "is_q99_event": bool(peak_q >= q99),
        "peak_flow_mm_day": peak_q,
        "rise_time_days": peak - start,
        "peak_width_days": int(np.sum(event_q >= 0.5 * peak_q)),
        "recession_rate": log_recession_rate(q[peak : end + 1]),
        "event_excess_volume_mm": excess_volume,
        "event_precip_mm": event_precip,
        "event_runoff_ratio": safe_divide(excess_volume, event_precip),
        "api3_mm": prior_precipitation(p, peak, 3),
        "api7_mm": prior_precipitation(p, peak, 7),
        "api30_mm": prior_precipitation(p, peak, 30),
        "precip_to_flow_peak_lag_days": pq_lag,
        "rainy_days_prior7": int(np.nansum(p[max(0, peak - 7) : peak] > 0.1)),
        "multi_peak": bool(local_maxima > 1),
    }


def event_columns() -> list[str]:
    return [
        "event_id",
        "event_start_date",
        "event_peak_date",
        "event_end_date",
        "q95_threshold_mm_day",
        "q99_threshold_mm_day",
        "is_q99_event",
        "peak_flow_mm_day",
        "rise_time_days",
        "peak_width_days",
        "recession_rate",
        "event_excess_volume_mm",
        "event_precip_mm",
        "event_runoff_ratio",
        "api3_mm",
        "api7_mm",
        "api30_mm",
        "precip_to_flow_peak_lag_days",
        "rainy_days_prior7",
        "multi_peak",
    ]


def summarize_events(events: pd.DataFrame, frame: pd.DataFrame) -> dict[str, Any]:
    q = pd.to_numeric(frame.streamflow, errors="coerce")
    if events.empty:
        medians = {
            name: np.nan
            for name in [
                "median_event_rise_time_days",
                "median_event_peak_width_days",
                "median_event_recession_rate",
                "median_event_api7_mm",
                "median_event_pq_lag_days",
                "median_event_runoff_ratio",
            ]
        }
        return {
            "event_count_q95": 0,
            "event_count_q99": 0,
            **medians,
            "max_daily_rise_over_q95": safe_divide(float(q.diff().max()), float(q.quantile(0.95))),
        }
    return {
        "event_count_q95": len(events),
        "event_count_q99": int(events.is_q99_event.sum()),
        "median_event_rise_time_days": float(events.rise_time_days.median()),
        "median_event_peak_width_days": float(events.peak_width_days.median()),
        "median_event_recession_rate": float(events.recession_rate.median()),
        "median_event_api7_mm": float(events.api7_mm.median()),
        "median_event_pq_lag_days": float(events.precip_to_flow_peak_lag_days.median()),
        "median_event_runoff_ratio": float(events.event_runoff_ratio.median()),
        "max_daily_rise_over_q95": safe_divide(float(q.diff().max()), float(q.quantile(0.95))),
    }


def best_precip_flow_lag(
    precipitation: pd.Series,
    streamflow: pd.Series,
    maximum: int = 14,
) -> tuple[float, float]:
    best_lag = np.nan
    best_corr = -np.inf
    for lag in range(maximum + 1):
        pairs = pd.concat(
            [precipitation.shift(lag).rename("p"), streamflow.rename("q")], axis=1
        ).dropna()
        correlation = pairs.p.corr(pairs.q) if len(pairs) >= 3 else np.nan
        if pd.notna(correlation) and correlation > best_corr:
            best_lag = lag
            best_corr = float(correlation)
    return float(best_lag), float(best_corr) if np.isfinite(best_corr) else np.nan


def fdc_log_slope(high: float, low: float) -> float:
    return float(math.log10(max(high, EPSILON) / max(low, EPSILON)) / 0.45)


def circular_month_lag(source: float, target: float) -> float:
    if not np.isfinite(source) or not np.isfinite(target):
        return np.nan
    return float(((int(target) - int(source) + 6) % 12) - 6)


def circular_flow_timing(dates: pd.Series, streamflow: pd.Series) -> float:
    valid = streamflow.notna() & (streamflow > 0)
    if not valid.any():
        return np.nan
    angle = 2 * np.pi * (dates[valid].dt.dayofyear.to_numpy(float) - 1) / 365.25
    weights = streamflow[valid].to_numpy(float)
    center = math.atan2(
        float(np.sum(weights * np.sin(angle))),
        float(np.sum(weights * np.cos(angle))),
    )
    positive_center = center if center >= 0 else center + 2 * np.pi
    return float(1 + positive_center * 365.25 / (2 * np.pi))


def log_recession_rate(values: np.ndarray) -> float:
    valid = np.isfinite(values) & (values > 0)
    if valid.sum() < 2:
        return np.nan
    return float(
        -np.polyfit(
            np.arange(len(values), dtype=float)[valid],
            np.log(values[valid]),
            1,
        )[0]
    )


def prior_precipitation(precipitation: np.ndarray, peak: int, days: int) -> float:
    return float(np.nansum(precipitation[max(0, peak - days) : peak]))


def longest_true_run(values: np.ndarray) -> int:
    longest = 0
    current = 0
    for value in values:
        current = current + 1 if bool(value) else 0
        longest = max(longest, current)
    return longest


def safe_idxmax(series: pd.Series) -> float:
    return float(series.idxmax()) if series.notna().any() else np.nan


def safe_divide(numerator: float, denominator: float) -> float:
    if np.isfinite(denominator) and abs(denominator) > EPSILON:
        return float(numerator / denominator)
    return np.nan
