#!/usr/bin/env python3
"""Learn data-driven basin representations and consensus clusters."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler, StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hydrologic_features import (  # noqa: E402
    compute_hydrologic_signatures,
    detect_events,
    load_static_attributes,
    load_timeseries,
    resolve_data_root,
    summarize_events,
)


CLIMATE_FEATURES = [
    "aridity", "p_mean_mm_day", "pet_mean_mm_day", "frac_snow",
    "high_prec_freq", "low_prec_freq", "precip_seasonality",
]

PHYSIOGRAPHY_FEATURES = [
    "area_km2", "elevation_mean_m", "elevation_max_m", "slope_mean_deg",
    "stream_slope", "forest_fraction_pct", "cropland_fraction_pct",
    "urban_fraction_pct", "sand_fraction_pct", "clay_fraction_pct",
    "soil_water_content_pct", "groundwater_depth_cm",
]

RESPONSE_FEATURES = [
    "q_cv", "zero_flow_frequency", "runoff_ratio", "fdc_high_slope",
    "fdc_low_slope", "streamflow_autocorr_lag1", "flow_seasonality_strength",
    "flow_timing_sin", "flow_timing_cos", "spring_flow_fraction",
    "precip_flow_best_lag_days", "precip_flow_max_correlation",
    "median_event_rise_time_days", "median_event_peak_width_days",
    "median_event_recession_rate", "median_event_api7_mm",
    "median_event_pq_lag_days", "median_event_runoff_ratio",
    "max_daily_rise_over_q95", "rb_flashiness", "rising_day_fraction",
    "low_flow_persistence", "event_count_q95_per_year",
    "event_runoff_ratio_iqr", "event_pq_lag_iqr",
    "event_api7_runoff_ratio_spearman", "wet_dry_event_runoff_ratio_ratio",
    "multi_peak_fraction",
]

LOG1P_FEATURES = {
    "area_km2", "elevation_mean_m", "elevation_max_m", "slope_mean_deg",
    "stream_slope", "groundwater_depth_cm", "q_cv", "runoff_ratio",
    "fdc_high_slope", "fdc_low_slope", "flow_seasonality_strength",
    "precip_flow_best_lag_days", "median_event_rise_time_days",
    "median_event_peak_width_days", "median_event_recession_rate",
    "median_event_api7_mm", "median_event_pq_lag_days",
    "median_event_runoff_ratio", "max_daily_rise_over_q95",
    "rb_flashiness", "low_flow_persistence", "event_count_q95_per_year",
    "event_runoff_ratio_iqr", "event_pq_lag_iqr",
    "wet_dry_event_runoff_ratio_ratio",
}

FEATURE_LABELS = {
    "aridity": "aridity",
    "p_mean_mm_day": "mean precipitation",
    "pet_mean_mm_day": "potential evaporation",
    "frac_snow": "snow fraction",
    "high_prec_freq": "heavy-rain frequency",
    "low_prec_freq": "dry-day frequency",
    "precip_seasonality": "precipitation seasonality",
    "area_km2": "basin area",
    "elevation_mean_m": "mean elevation",
    "elevation_max_m": "maximum elevation",
    "slope_mean_deg": "terrain slope",
    "stream_slope": "stream slope",
    "forest_fraction_pct": "forest cover",
    "cropland_fraction_pct": "cropland cover",
    "urban_fraction_pct": "urban cover",
    "sand_fraction_pct": "soil sand fraction",
    "clay_fraction_pct": "soil clay fraction",
    "soil_water_content_pct": "soil water content",
    "groundwater_depth_cm": "groundwater depth",
    "q_cv": "flow variability",
    "zero_flow_frequency": "zero-flow frequency",
    "runoff_ratio": "runoff ratio",
    "fdc_high_slope": "high-flow FDC slope",
    "fdc_low_slope": "low-flow FDC slope",
    "streamflow_autocorr_lag1": "flow persistence",
    "flow_seasonality_strength": "flow seasonality",
    "flow_timing_sin": "flow timing sine",
    "flow_timing_cos": "flow timing cosine",
    "spring_flow_fraction": "spring-flow fraction",
    "precip_flow_best_lag_days": "precipitation-flow lag",
    "precip_flow_max_correlation": "precipitation-flow correlation",
    "median_event_rise_time_days": "event rise time",
    "median_event_peak_width_days": "event peak width",
    "median_event_recession_rate": "event recession rate",
    "median_event_api7_mm": "antecedent precipitation",
    "median_event_pq_lag_days": "event precipitation-flow lag",
    "median_event_runoff_ratio": "event runoff ratio",
    "max_daily_rise_over_q95": "maximum normalized rise",
    "rb_flashiness": "Richards-Baker flashiness",
    "rising_day_fraction": "rising-day fraction",
    "low_flow_persistence": "low-flow persistence",
    "event_count_q95_per_year": "high-flow event frequency",
    "event_runoff_ratio_iqr": "event runoff-ratio spread",
    "event_pq_lag_iqr": "event lag spread",
    "event_api7_runoff_ratio_spearman": "wetness-runoff sensitivity",
    "wet_dry_event_runoff_ratio_ratio": "wet/dry runoff contrast",
    "multi_peak_fraction": "multi-peak event fraction",
}

CLUSTER_COLORS = [
    "#2878b5", "#e45756", "#54a24b", "#f2a541", "#7b6fd0",
    "#4c9f9b", "#b279a2", "#8c6d31", "#6b7280", "#d65f5f",
]

REGIME_COLORS = {
    "arid": "#d97706", "humid_semi": "#16a34a",
    "snow": "#2563eb", "flashy": "#dc2626",
}


@dataclass(frozen=True)
class BlockResult:
    name: str
    embedding: np.ndarray
    component_names: list[str]
    standardized_features: pd.DataFrame
    metadata: dict[str, Any]
    fitted_transform: dict[str, Any] | None = None


@dataclass(frozen=True)
class ConsensusResult:
    cluster_count: int
    labels: np.ndarray
    cluster_ids: list[str]
    consensus: np.ndarray
    memberships: pd.DataFrame
    diagnostics: pd.DataFrame
    selected_metrics: dict[str, Any]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--project-config", type=Path, default=Path("config/project_config.yaml"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("workspace/analysis/basin_clustering"))
    parser.add_argument(
        "--core-profile",
        type=Path,
        default=Path("workspace/analysis/basin_preexperiment_profile.csv"),
    )
    parser.add_argument("--start-date", default="1980-10-01")
    parser.add_argument("--end-date", default="1995-09-30")
    parser.add_argument("--event-quantile", type=float, default=0.95)
    parser.add_argument("--extreme-event-quantile", type=float, default=0.99)
    parser.add_argument("--event-separation-days", type=int, default=5)
    parser.add_argument("--min-clusters", type=int, default=2)
    parser.add_argument("--max-clusters", type=int, default=10)
    parser.add_argument("--bootstrap-runs", type=int, default=40)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--refresh-profile", action="store_true")
    parser.add_argument("--max-basins", type=int, default=None)
    parser.add_argument("--no-figures", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    validate_args(args)
    root = args.repo_root.resolve()
    config_path = resolve_under(root, args.project_config)
    output_dir = resolve_under(root, args.output_dir)
    core_profile_path = resolve_under(root, args.core_profile)
    data_root = (args.data_root or resolve_data_root(config_path)).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    profile, extraction = load_or_build_profiles(args, data_root, output_dir)
    eligible, excluded = select_eligible_basins(profile)
    if len(eligible) < 50:
        raise ValueError(f"Only {len(eligible)} basins passed quality checks")
    prepared = add_derived_features(eligible)

    blocks = [
        fit_feature_block(prepared, "climate", CLIMATE_FEATURES),
        fit_feature_block(prepared, "physiography", PHYSIOGRAPHY_FEATURES),
        fit_feature_block(prepared, "response", RESPONSE_FEATURES),
    ]
    embedding, block_dimensions = combine_blocks(blocks)
    context_embedding, context_dimensions = combine_blocks(blocks[:2])
    response_embedding, response_dimensions = combine_blocks(blocks[2:])

    print("Evaluating joint basin representation")
    consensus = fit_consensus_clustering(
        embedding,
        block_dimensions,
        min_clusters=args.min_clusters,
        max_clusters=args.max_clusters,
        bootstrap_runs=args.bootstrap_runs,
        random_state=args.random_state,
        cluster_prefix="BC",
    )
    print("Evaluating climate/physiography context view")
    context_consensus = fit_consensus_clustering(
        context_embedding,
        context_dimensions,
        min_clusters=args.min_clusters,
        max_clusters=args.max_clusters,
        bootstrap_runs=args.bootstrap_runs,
        random_state=args.random_state + 100000,
        cluster_prefix="C",
    )
    print("Evaluating observed-response view")
    response_consensus = fit_consensus_clustering(
        response_embedding,
        response_dimensions,
        min_clusters=args.min_clusters,
        max_clusters=args.max_clusters,
        bootstrap_runs=args.bootstrap_runs,
        random_state=args.random_state + 200000,
        cluster_prefix="R",
    )

    assignment, embedding_frame = build_assignments(prepared, embedding, blocks, consensus)
    assignment = add_view_assignments(
        assignment,
        {
            "context": (context_embedding, context_consensus),
            "response": (response_embedding, response_consensus),
        },
    )
    nearest = build_nearest_neighbors(assignment, embedding)
    standardized = combine_standardized_features(blocks)
    core = build_core20_comparison(core_profile_path, assignment, embedding_frame)
    feature_profiles, cluster_summary = summarize_clusters(
        assignment, standardized, core, consensus,
    )
    context_summary = summarize_view_clusters(
        assignment,
        standardized[[column for column in standardized if feature_block(column) != "response"]],
        cluster_field="context_cluster",
        membership_field="context_consensus_membership",
    )
    response_summary = summarize_view_clusters(
        assignment,
        standardized[[column for column in standardized if feature_block(column) == "response"]],
        cluster_field="response_cluster",
        membership_field="response_consensus_membership",
    )
    sensitivity = build_view_sensitivity(
        consensus,
        context_consensus,
        response_consensus,
    )

    write_csv(profile, output_dir / "all_basin_hydrologic_profiles.csv")
    write_csv(excluded, output_dir / "excluded_basins.csv")
    write_csv(embedding_frame, output_dir / "basin_embedding.csv")
    write_csv(assignment, output_dir / "basin_cluster_assignments.csv")
    write_csv(
        assignment[
            [
                "basin_id", "basin_cluster", "consensus_membership",
                "context_cluster", "context_consensus_membership",
                "response_cluster", "response_consensus_membership",
                "context_map_x", "context_map_y", "response_map_x", "response_map_y",
            ]
        ],
        output_dir / "basin_view_cluster_assignments.csv",
    )
    write_csv(nearest, output_dir / "basin_nearest_neighbors.csv")
    write_csv(cluster_summary, output_dir / "basin_cluster_summary.csv")
    write_csv(context_summary, output_dir / "context_cluster_summary.csv")
    write_csv(response_summary, output_dir / "response_cluster_summary.csv")
    write_csv(feature_profiles, output_dir / "cluster_feature_profiles.csv")
    write_csv(consensus.diagnostics, output_dir / "cluster_selection_diagnostics.csv")
    write_csv(
        context_consensus.diagnostics,
        output_dir / "context_cluster_selection_diagnostics.csv",
    )
    write_csv(
        response_consensus.diagnostics,
        output_dir / "response_cluster_selection_diagnostics.csv",
    )
    write_csv(core["assignments"], output_dir / "core20_cluster_assignments.csv")
    write_csv(core["crosstabs"]["joint"], output_dir / "manual_vs_learned_crosstab.csv")
    write_csv(core["crosstabs"]["context"], output_dir / "manual_vs_context_crosstab.csv")
    write_csv(core["crosstabs"]["response"], output_dir / "manual_vs_response_crosstab.csv")

    manifest = build_manifest(
        args=args,
        data_root=data_root,
        extraction=extraction,
        profile=profile,
        eligible=eligible,
        excluded=excluded,
        blocks=blocks,
        consensus=consensus,
        context_consensus=context_consensus,
        response_consensus=response_consensus,
        core=core,
        sensitivity=sensitivity,
    )
    write_json(manifest, output_dir / "analysis_manifest.json")
    write_report(
        cluster_summary,
        context_summary,
        response_summary,
        core,
        consensus,
        context_consensus,
        response_consensus,
        sensitivity,
        manifest,
        output_dir / "README.md",
    )

    if not args.no_figures:
        plot_embedding_overview(
            assignment, core["assignments"],
            output_dir / "basin_embedding_overview.png",
        )
        plot_multiview_overview(
            assignment,
            core["assignments"],
            output_dir / "basin_multiview_overview.png",
        )
        plot_feature_profiles(
            feature_profiles, output_dir / "cluster_feature_profiles.png",
        )
        plot_cluster_selection(
            consensus.diagnostics, consensus.cluster_count,
            output_dir / "cluster_selection_stability.png",
        )
        plot_cluster_selection(
            context_consensus.diagnostics, context_consensus.cluster_count,
            output_dir / "context_cluster_selection_stability.png",
        )
        plot_cluster_selection(
            response_consensus.diagnostics, response_consensus.cluster_count,
            output_dir / "response_cluster_selection_stability.png",
        )
        plot_manual_comparison(
            core["crosstabs"]["joint"],
            output_dir / "core20_manual_vs_learned.png",
        )
        plot_manual_comparison(
            core["crosstabs"]["context"],
            output_dir / "core20_manual_vs_context.png",
        )
        plot_manual_comparison(
            core["crosstabs"]["response"],
            output_dir / "core20_manual_vs_response.png",
        )
    print(
        f"Wrote basin analysis: {len(profile)} profiles, {len(eligible)} eligible, "
        f"{consensus.cluster_count} learned clusters"
    )
    print(f"Output directory: {output_dir}")
    return 0

def validate_args(args: argparse.Namespace) -> None:
    if pd.Timestamp(args.start_date) > pd.Timestamp(args.end_date):
        raise ValueError("start-date must not be after end-date")
    if not 0.5 < args.event_quantile < args.extreme_event_quantile < 1:
        raise ValueError("Require 0.5 < event-quantile < extreme-event-quantile < 1")
    if args.event_separation_days < 1:
        raise ValueError("event-separation-days must be positive")
    if args.min_clusters < 2 or args.max_clusters < args.min_clusters:
        raise ValueError("Invalid cluster-count range")
    if args.bootstrap_runs < 10:
        raise ValueError("bootstrap-runs must be at least 10")
    if args.max_basins is not None and args.max_basins < 50:
        raise ValueError("max-basins must be at least 50")


def resolve_under(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def load_or_build_profiles(
    args: argparse.Namespace,
    data_root: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    timeseries_root = data_root / "timeseries" / "netcdf" / "camels"
    if not timeseries_root.exists():
        raise FileNotFoundError(f"Missing Caravan CAMELS timeseries directory: {timeseries_root}")
    static_rows = load_static_attributes(data_root)
    basin_ids = sorted(
        path.stem
        for path in timeseries_root.glob("*.nc")
        if path.stem in static_rows
    )
    if args.max_basins is not None:
        basin_ids = basin_ids[: args.max_basins]

    final_path = output_dir / "all_basin_hydrologic_profiles.csv"
    partial_path = output_dir / "all_basin_hydrologic_profiles.partial.csv"
    error_path = output_dir / "profile_extraction_errors.csv"
    if final_path.exists() and not args.refresh_profile:
        cached = pd.read_csv(final_path)
        cached_ids = set(cached.get("basin_id", pd.Series(dtype=str)).astype(str))
        dates_match = (
            not cached.empty
            and str(cached["analysis_start_date"].iloc[0]) == args.start_date
            and str(cached["analysis_end_date"].iloc[0]) == args.end_date
        )
        if cached_ids == set(basin_ids) and dates_match:
            print(f"Reusing {len(cached)} cached basin profiles from {final_path}")
            return cached.sort_values("basin_id").reset_index(drop=True), {
                "reused_profile": True,
                "attempted_basins": len(basin_ids),
                "successful_basins": len(cached),
                "failed_basins": 0,
            }

    rows: list[dict[str, Any]] = []
    if partial_path.exists() and not args.refresh_profile:
        partial = pd.read_csv(partial_path)
        if (
            not partial.empty
            and str(partial["analysis_start_date"].iloc[0]) == args.start_date
            and str(partial["analysis_end_date"].iloc[0]) == args.end_date
        ):
            rows = partial.to_dict(orient="records")
            print(f"Resuming from {len(rows)} checkpointed basin profiles")
    completed = {str(row["basin_id"]) for row in rows}

    errors: list[dict[str, str]] = []
    if rows and error_path.exists() and error_path.stat().st_size > 5 and not args.refresh_profile:
        errors = pd.read_csv(error_path).fillna("").to_dict(orient="records")
    failed = {str(row["basin_id"]) for row in errors}
    pending = [basin_id for basin_id in basin_ids if basin_id not in completed and basin_id not in failed]
    total = len(basin_ids)
    print(
        f"Extracting observed signatures for {total} CAMELS basins "
        f"({len(pending)} pending)"
    )

    for offset, basin_id in enumerate(pending, 1):
        try:
            frame = load_timeseries(data_root, basin_id, args.start_date, args.end_date)
            events = detect_events(
                frame,
                event_quantile=args.event_quantile,
                extreme_quantile=args.extreme_event_quantile,
                min_separation_days=args.event_separation_days,
            )
            row = {
                "basin_id": basin_id,
                **static_rows[basin_id],
                **compute_hydrologic_signatures(frame),
                **summarize_events(events, frame),
                **extra_timeseries_signatures(frame),
                **extra_event_signatures(events),
            }
            years = max(len(frame) / 365.25, 1.0)
            row["event_count_q95_per_year"] = safe_ratio(row.get("event_count_q95"), years)
            rows.append(sanitize_record(row))
        except Exception as exc:
            errors.append(
                {
                    "basin_id": basin_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

        processed = len(completed) + offset
        if processed % 25 == 0 or processed == total:
            write_csv(
                pd.DataFrame(rows).sort_values("basin_id").reset_index(drop=True),
                partial_path,
            )
            write_csv(pd.DataFrame(errors), error_path)
            print(
                f"- processed {processed:03d}/{total}: "
                f"{len(rows)} successful, {len(errors)} failed"
            )

    profile = pd.DataFrame(rows).sort_values("basin_id").reset_index(drop=True)
    write_csv(profile, final_path)
    write_csv(pd.DataFrame(errors), error_path)
    partial_path.unlink(missing_ok=True)
    return profile, {
        "reused_profile": False,
        "attempted_basins": total,
        "successful_basins": len(profile),
        "failed_basins": len(errors),
    }


def extra_timeseries_signatures(frame: pd.DataFrame) -> dict[str, float]:
    q = pd.to_numeric(frame["streamflow"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = q.dropna()
    if valid.empty:
        return {
            "rb_flashiness": np.nan,
            "rising_day_fraction": np.nan,
            "low_flow_persistence": np.nan,
        }
    denominator = float(valid.sum())
    flashiness = safe_ratio(float(valid.diff().abs().sum()), denominator)
    rising = float((valid.diff() > 0).mean())
    q10, q50 = valid.quantile([0.10, 0.50])
    return {
        "rb_flashiness": flashiness,
        "rising_day_fraction": rising,
        "low_flow_persistence": safe_ratio(float(q10), float(q50)),
    }


def extra_event_signatures(events: pd.DataFrame) -> dict[str, float]:
    empty = {
        "event_runoff_ratio_iqr": np.nan,
        "event_pq_lag_iqr": np.nan,
        "event_api7_runoff_ratio_spearman": np.nan,
        "wet_dry_event_runoff_ratio_ratio": np.nan,
        "multi_peak_fraction": np.nan,
    }
    if events.empty:
        return empty

    runoff = numeric_series(events, "event_runoff_ratio")
    lag = numeric_series(events, "precip_to_flow_peak_lag_days")
    api7 = numeric_series(events, "api7_mm")
    paired = pd.DataFrame(
        {
            "api7": pd.to_numeric(events.get("api7_mm"), errors="coerce"),
            "runoff": pd.to_numeric(events.get("event_runoff_ratio"), errors="coerce"),
        }
    ).replace([np.inf, -np.inf], np.nan).dropna()

    wet_dry = np.nan
    spearman = np.nan
    if len(paired) >= 8 and paired["api7"].nunique() > 1 and paired["runoff"].nunique() > 1:
        spearman = float(paired["api7"].corr(paired["runoff"], method="spearman"))
        lower, upper = paired["api7"].quantile([0.25, 0.75])
        dry = paired.loc[paired["api7"] <= lower, "runoff"].median()
        wet = paired.loc[paired["api7"] >= upper, "runoff"].median()
        wet_dry = safe_ratio(float(wet), float(dry))

    return {
        "event_runoff_ratio_iqr": interquartile_range(runoff),
        "event_pq_lag_iqr": interquartile_range(lag),
        "event_api7_runoff_ratio_spearman": spearman,
        "wet_dry_event_runoff_ratio_ratio": wet_dry,
        "multi_peak_fraction": float(pd.Series(events["multi_peak"]).astype(bool).mean()),
    }


def numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def interquartile_range(values: pd.Series) -> float:
    if values.empty:
        return np.nan
    lower, upper = values.quantile([0.25, 0.75])
    return float(upper - lower)


def safe_ratio(numerator: Any, denominator: Any) -> float:
    try:
        left, right = float(numerator), float(denominator)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(left) or not np.isfinite(right) or abs(right) < 1e-12:
        return np.nan
    return left / right


def sanitize_record(row: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            value = np.nan
        sanitized[key] = value
    return sanitized


def select_eligible_basins(profile: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = profile.copy().replace([np.inf, -np.inf], np.nan)
    reasons: list[str] = []
    for _, row in frame.iterrows():
        item: list[str] = []
        expected = finite_number(row.get("expected_days")) or 0
        valid = finite_number(row.get("valid_streamflow_days")) or 0
        stream_missing = finite_number(row.get("streamflow_missing_rate"))
        precip_missing = finite_number(row.get("precip_missing_rate"))
        negative = finite_number(row.get("negative_streamflow_count")) or 0
        if expected < 1000 or valid < 0.80 * expected:
            item.append("insufficient_streamflow_coverage")
        if stream_missing is None or stream_missing > 0.20:
            item.append("streamflow_missing_rate")
        if precip_missing is None or precip_missing > 0.20:
            item.append("precipitation_missing_rate")
        if expected > 0 and negative / expected > 0.01:
            item.append("negative_streamflow")
        reasons.append("|".join(item))
    frame["exclusion_reason"] = reasons
    excluded = frame[frame["exclusion_reason"] != ""].copy()
    eligible = frame[frame["exclusion_reason"] == ""].drop(columns="exclusion_reason").copy()
    return eligible.reset_index(drop=True), excluded.reset_index(drop=True)


def finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def add_derived_features(profile: pd.DataFrame) -> pd.DataFrame:
    frame = profile.copy().replace([np.inf, -np.inf], np.nan)
    timing = pd.to_numeric(frame["flow_center_timing_doy"], errors="coerce")
    radians = 2 * np.pi * (timing - 1) / 365.25
    frame["flow_timing_sin"] = np.sin(radians)
    frame["flow_timing_cos"] = np.cos(radians)
    return frame

def fit_feature_block(
    profile: pd.DataFrame,
    name: str,
    requested_features: Sequence[str],
    *,
    fixed_components: int | None = None,
) -> BlockResult:
    available = [field for field in requested_features if field in profile.columns]
    raw = profile[available].apply(pd.to_numeric, errors="coerce")
    missing_rates = raw.isna().mean().to_dict()
    usable = [field for field in available if missing_rates[field] <= 0.25]
    dropped_missing = [field for field in available if field not in usable]
    if len(usable) < 2:
        raise ValueError(f"Feature block {name} has fewer than two usable fields")

    transformed = raw[usable].copy()
    applied_logs: list[str] = []
    quantile_bounds: dict[str, list[float]] = {}
    for field in usable:
        series = transformed[field]
        finite = series[np.isfinite(series)]
        if field in LOG1P_FEATURES and not finite.empty and float(finite.min()) >= 0:
            transformed[field] = np.log1p(series)
            applied_logs.append(field)
        lower, upper = transformed[field].quantile([0.01, 0.99])
        if pd.notna(lower) and pd.notna(upper) and lower < upper:
            quantile_bounds[field] = [float(lower), float(upper)]
            transformed[field] = transformed[field].clip(lower=lower, upper=upper)

    imputer = SimpleImputer(strategy="median")
    imputed = pd.DataFrame(
        imputer.fit_transform(transformed),
        columns=usable,
        index=profile.index,
    )
    nonconstant = [
        field
        for field in imputed.columns
        if float(imputed[field].std(ddof=0)) > 1e-10
    ]
    dropped_constant = [field for field in imputed.columns if field not in nonconstant]
    imputed = imputed[nonconstant]

    kept, dropped_correlated = prune_correlated_features(imputed, threshold=0.93)
    imputed = imputed[kept]
    scaler = RobustScaler()
    standardized_values = np.clip(scaler.fit_transform(imputed), -5.0, 5.0)
    standardized = pd.DataFrame(
        standardized_values,
        columns=kept,
        index=profile.index,
    )

    max_components = min(6, len(kept), len(profile) - 1)
    if max_components < 2:
        raise ValueError(f"Feature block {name} cannot support PCA")
    pca = PCA(n_components=max_components, random_state=42)
    full_scores = pca.fit_transform(standardized_values)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    chosen = int(np.searchsorted(cumulative, 0.85) + 1)
    chosen = max(2, min(chosen, max_components))
    if fixed_components is not None:
        if not 2 <= fixed_components <= max_components:
            raise ValueError(f"Feature block {name} cannot support {fixed_components} fixed components")
        chosen = fixed_components
    score_scaler = StandardScaler()
    scores = score_scaler.fit_transform(full_scores[:, :chosen])
    scores = scores / math.sqrt(chosen)
    prefix = {"climate": "CL", "physiography": "PH", "response": "HY"}[name]
    component_names = [f"{prefix}{index:02d}" for index in range(1, chosen + 1)]

    metadata = {
        "requested_features": list(requested_features),
        "used_features": kept,
        "dropped_for_missingness": dropped_missing,
        "dropped_as_constant": dropped_constant,
        "dropped_for_correlation": dropped_correlated,
        "log1p_transformed": applied_logs,
        "missing_rates": {key: round(float(value), 6) for key, value in missing_rates.items()},
        "pca_components": chosen,
        "pca_explained_variance": round(float(cumulative[chosen - 1]), 6),
        "component_names": component_names,
        "scaled_value_clip": [-5.0, 5.0],
    }
    return BlockResult(
        name=name,
        embedding=scores,
        component_names=component_names,
        standardized_features=standardized,
        metadata=metadata,
        fitted_transform={
            "features": kept,
            "log1p_features": [field for field in applied_logs if field in kept],
            "quantile_bounds": {field: bounds for field, bounds in quantile_bounds.items() if field in kept},
            "imputer_medians": [float(imputer.statistics_[usable.index(field)]) for field in kept],
            "robust_center": scaler.center_.tolist(),
            "robust_scale": scaler.scale_.tolist(),
            "pca_mean": pca.mean_.tolist(),
            "pca_components": pca.components_[:chosen].tolist(),
            "score_mean": score_scaler.mean_.tolist(),
            "score_scale": score_scaler.scale_.tolist(),
            "component_names": component_names,
        },
    )


def transform_feature_block(profile: pd.DataFrame, fitted: dict[str, Any]) -> np.ndarray:
    """Project new basins using only the saved donor-fitted transformations."""
    values = profile.reindex(columns=fitted["features"]).apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).copy()
    for field in fitted["log1p_features"]:
        if (values[field].dropna() < 0).any():
            raise ValueError(f"Negative new-basin value for nonnegative feature {field}")
        values[field] = np.log1p(values[field])
    for field, (lower, upper) in fitted["quantile_bounds"].items():
        values[field] = values[field].clip(lower, upper)
    array = values.to_numpy(dtype=float)
    array = np.where(np.isnan(array), np.asarray(fitted["imputer_medians"]), array)
    standardized = np.clip((array - fitted["robust_center"]) / fitted["robust_scale"], -5.0, 5.0)
    scores = (standardized - fitted["pca_mean"]) @ np.asarray(fitted["pca_components"]).T
    return (scores - fitted["score_mean"]) / fitted["score_scale"] / math.sqrt(scores.shape[1])


def prune_correlated_features(
    frame: pd.DataFrame,
    *,
    threshold: float,
) -> tuple[list[str], list[dict[str, Any]]]:
    correlation = frame.corr(method="spearman").abs()
    kept: list[str] = []
    dropped: list[dict[str, Any]] = []
    for field in frame.columns:
        conflict = next(
            (
                previous
                for previous in kept
                if pd.notna(correlation.at[field, previous])
                and correlation.at[field, previous] >= threshold
            ),
            None,
        )
        if conflict is None:
            kept.append(field)
        else:
            dropped.append(
                {
                    "feature": field,
                    "correlated_with": conflict,
                    "absolute_spearman": round(float(correlation.at[field, conflict]), 6),
                }
            )
    return kept, dropped


def combine_blocks(
    blocks: Sequence[BlockResult],
) -> tuple[np.ndarray, dict[str, list[int]]]:
    arrays: list[np.ndarray] = []
    dimensions: dict[str, list[int]] = {}
    cursor = 0
    for block in blocks:
        arrays.append(block.embedding)
        indexes = list(range(cursor, cursor + block.embedding.shape[1]))
        dimensions[block.name] = indexes
        cursor += block.embedding.shape[1]
    return np.column_stack(arrays), dimensions


def fit_consensus_clustering(
    embedding: np.ndarray,
    block_dimensions: dict[str, list[int]],
    *,
    min_clusters: int,
    max_clusters: int,
    bootstrap_runs: int,
    random_state: int,
    cluster_prefix: str = "BC",
) -> ConsensusResult:
    upper = min(max_clusters, len(embedding) - 1)
    rows: list[dict[str, Any]] = []
    for cluster_count in range(min_clusters, upper + 1):
        _, metrics = bootstrap_consensus(
            embedding,
            block_dimensions,
            cluster_count=cluster_count,
            bootstrap_runs=bootstrap_runs,
            random_state=random_state + cluster_count * 1000,
        )
        rows.append(metrics)
        print(
            f"- k={cluster_count}: silhouette={metrics['silhouette']:.3f}, "
            f"stability={metrics['bootstrap_median_ari']:.3f}, "
            f"PAC={metrics['pac']:.3f}, min_n={metrics['minimum_cluster_size']}"
        )
    diagnostics = pd.DataFrame(rows)
    supported = diagnostics[diagnostics["support_penalty"] == 0]
    candidates = supported if not supported.empty else diagnostics
    selected_row = candidates.sort_values(
        ["selection_score", "bootstrap_median_ari", "silhouette"],
        ascending=False,
    ).iloc[0]
    selected_k = int(selected_row["clusters"])

    consensus, metrics = bootstrap_consensus(
        embedding,
        block_dimensions,
        cluster_count=selected_k,
        bootstrap_runs=bootstrap_runs,
        random_state=random_state + selected_k * 1000,
    )
    raw_labels = KMeans(
        n_clusters=selected_k,
        n_init=100,
        random_state=random_state + selected_k * 1000,
    ).fit_predict(embedding)
    counts = pd.Series(raw_labels).value_counts().to_dict()
    centroids = {
        label: float(embedding[raw_labels == label, 0].mean())
        for label in counts
    }
    ordered_raw = sorted(
        counts,
        key=lambda label: (-counts[label], centroids[label], label),
    )
    label_map = {label: index for index, label in enumerate(ordered_raw)}
    labels = np.asarray([label_map[int(label)] for label in raw_labels], dtype=int)
    cluster_ids = [f"{cluster_prefix}{index:02d}" for index in range(1, selected_k + 1)]
    memberships = consensus_memberships(consensus, labels, cluster_ids)
    metrics = {
        **metrics,
        "final_silhouette": round(float(silhouette_score(embedding, labels)), 6),
        "final_cluster_sizes": {
            cluster_ids[index]: int(np.sum(labels == index))
            for index in range(selected_k)
        },
    }
    return ConsensusResult(
        cluster_count=selected_k,
        labels=labels,
        cluster_ids=cluster_ids,
        consensus=consensus,
        memberships=memberships,
        diagnostics=diagnostics,
        selected_metrics=metrics,
    )


def bootstrap_consensus(
    embedding: np.ndarray,
    block_dimensions: dict[str, list[int]],
    *,
    cluster_count: int,
    bootstrap_runs: int,
    random_state: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    sample_count, _ = embedding.shape
    reference = KMeans(
        n_clusters=cluster_count,
        n_init=50,
        random_state=random_state,
    ).fit_predict(embedding)
    consensus = np.zeros((sample_count, sample_count), dtype=np.float32)
    aris: list[float] = []
    for run in range(bootstrap_runs):
        rng = np.random.default_rng(random_state + run)
        sample_indexes = rng.integers(0, sample_count, size=sample_count)
        feature_indexes: list[int] = []
        for indexes in block_dimensions.values():
            selected_count = max(1, int(math.ceil(0.80 * len(indexes))))
            selected = rng.choice(indexes, size=selected_count, replace=False)
            feature_indexes.extend(int(value) for value in selected)
        feature_indexes = sorted(feature_indexes)
        model = KMeans(
            n_clusters=cluster_count,
            n_init=10,
            random_state=random_state + run,
        )
        model.fit(embedding[np.ix_(sample_indexes, feature_indexes)])
        predicted = model.predict(embedding[:, feature_indexes])
        aris.append(float(adjusted_rand_score(reference, predicted)))
        consensus += (predicted[:, None] == predicted[None, :]).astype(np.float32)
    consensus /= float(bootstrap_runs)

    upper_values = consensus[np.triu_indices(sample_count, 1)]
    pac = float(np.mean((upper_values > 0.10) & (upper_values < 0.90)))
    same = reference[:, None] == reference[None, :]
    upper_mask = np.triu(np.ones_like(same, dtype=bool), 1)
    within = float(consensus[same & upper_mask].mean())
    between = float(consensus[(~same) & upper_mask].mean())
    separation = within - between
    sizes = np.bincount(reference, minlength=cluster_count)
    minimum_support = max(10, int(math.ceil(0.02 * sample_count)))
    support_penalty = max(0.0, (minimum_support - int(sizes.min())) / minimum_support)
    silhouette = float(silhouette_score(embedding, reference))
    median_ari = float(np.median(aris))
    selection_score = (
        silhouette
        + 0.35 * median_ari
        + 0.20 * separation
        + 0.10 * (1.0 - pac)
        - 0.25 * support_penalty
    )
    metrics = {
        "clusters": cluster_count,
        "silhouette": round(silhouette, 6),
        "bootstrap_median_ari": round(median_ari, 6),
        "bootstrap_ari_q10": round(float(np.quantile(aris, 0.10)), 6),
        "pac": round(pac, 6),
        "consensus_within": round(within, 6),
        "consensus_between": round(between, 6),
        "consensus_separation": round(separation, 6),
        "minimum_cluster_size": int(sizes.min()),
        "maximum_cluster_size": int(sizes.max()),
        "minimum_supported_size": minimum_support,
        "support_penalty": round(support_penalty, 6),
        "selection_score": round(selection_score, 6),
    }
    return consensus, metrics


def consensus_memberships(
    consensus: np.ndarray,
    labels: np.ndarray,
    cluster_ids: Sequence[str],
) -> pd.DataFrame:
    values = np.zeros((len(labels), len(cluster_ids)), dtype=float)
    for index, _ in enumerate(cluster_ids):
        members = np.where(labels == index)[0]
        if len(members) == 0:
            continue
        values[:, index] = consensus[:, members].mean(axis=1)
    row_sums = values.sum(axis=1, keepdims=True)
    normalized = np.divide(
        values,
        row_sums,
        out=np.zeros_like(values),
        where=row_sums > 0,
    )
    return pd.DataFrame(
        normalized,
        columns=[f"membership_{cluster_id}" for cluster_id in cluster_ids],
    )

def build_assignments(
    profile: pd.DataFrame,
    embedding: np.ndarray,
    blocks: Sequence[BlockResult],
    consensus: ConsensusResult,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    component_names = [
        component
        for block in blocks
        for component in block.component_names
    ]
    embedding_frame = pd.DataFrame(embedding, columns=component_names)
    embedding_frame.insert(0, "basin_id", profile["basin_id"].astype(str).to_numpy())
    map_coordinates = PCA(n_components=2, random_state=42).fit_transform(embedding)
    embedding_frame["map_x"] = map_coordinates[:, 0]
    embedding_frame["map_y"] = map_coordinates[:, 1]

    cluster_values = np.asarray(
        [consensus.cluster_ids[index] for index in consensus.labels],
        dtype=object,
    )
    membership_values = consensus.memberships.to_numpy()
    assigned_strength = membership_values[
        np.arange(len(profile)),
        consensus.labels,
    ]
    sorted_membership = np.sort(membership_values, axis=1)
    second_strength = sorted_membership[:, -2] if membership_values.shape[1] > 1 else 0.0
    runner_up_indexes = np.argsort(membership_values, axis=1)[:, -2]
    runner_up = [consensus.cluster_ids[index] for index in runner_up_indexes]

    base_fields = [
        "basin_id", "gauge_name", "country", "gauge_lat", "gauge_lon",
        "area_km2", "aridity", "frac_snow", "q_cv", "zero_flow_frequency",
        "runoff_ratio", "flow_seasonality_strength", "spring_flow_fraction",
        "rb_flashiness", "median_event_rise_time_days",
        "median_event_recession_rate", "event_api7_runoff_ratio_spearman",
    ]
    assignment = profile[[field for field in base_fields if field in profile.columns]].copy()
    assignment["basin_cluster"] = cluster_values
    assignment["consensus_membership"] = assigned_strength
    assignment["runner_up_cluster"] = runner_up
    assignment["runner_up_membership"] = second_strength
    assignment["membership_margin"] = assigned_strength - second_strength
    assignment["map_x"] = map_coordinates[:, 0]
    assignment["map_y"] = map_coordinates[:, 1]
    assignment = pd.concat(
        [assignment.reset_index(drop=True), consensus.memberships.reset_index(drop=True)],
        axis=1,
    )
    return assignment, embedding_frame


def add_view_assignments(
    assignment: pd.DataFrame,
    views: dict[str, tuple[np.ndarray, ConsensusResult]],
) -> pd.DataFrame:
    frame = assignment.copy()
    for name, (embedding, result) in views.items():
        labels = np.asarray(
            [result.cluster_ids[index] for index in result.labels],
            dtype=object,
        )
        membership_values = result.memberships.to_numpy()
        assigned = membership_values[np.arange(len(frame)), result.labels]
        coordinates = PCA(n_components=2, random_state=42).fit_transform(embedding)
        frame[f"{name}_cluster"] = labels
        frame[f"{name}_consensus_membership"] = assigned
        frame[f"{name}_map_x"] = coordinates[:, 0]
        frame[f"{name}_map_y"] = coordinates[:, 1]
    return frame


def summarize_view_clusters(
    assignment: pd.DataFrame,
    standardized: pd.DataFrame,
    *,
    cluster_field: str,
    membership_field: str,
) -> pd.DataFrame:
    values = standardized.copy()
    values[cluster_field] = assignment[cluster_field].to_numpy()
    rows: list[dict[str, Any]] = []
    for cluster_id in sorted(assignment[cluster_field].unique()):
        mask = assignment[cluster_field] == cluster_id
        medians = values.loc[mask, standardized.columns].median()
        top_fields = list(medians.abs().sort_values(ascending=False).index[:5])
        descriptors = [
            f"{'high' if medians[field] >= 0 else 'low'} {FEATURE_LABELS.get(field, field)}"
            for field in top_fields
        ]
        rows.append(
            {
                cluster_field: cluster_id,
                "basin_count": int(mask.sum()),
                "population_fraction": float(mask.mean()),
                "median_consensus_membership": float(
                    assignment.loc[mask, membership_field].median()
                ),
                "auto_descriptor": " / ".join(descriptors),
                "top_discriminating_features": "|".join(top_fields),
            }
        )
    return pd.DataFrame(rows)


def build_view_sensitivity(
    joint: ConsensusResult,
    context: ConsensusResult,
    response: ConsensusResult,
) -> dict[str, Any]:
    return {
        "joint_vs_context_ari": round(
            float(adjusted_rand_score(joint.labels, context.labels)),
            6,
        ),
        "joint_vs_response_ari": round(
            float(adjusted_rand_score(joint.labels, response.labels)),
            6,
        ),
        "context_vs_response_ari": round(
            float(adjusted_rand_score(context.labels, response.labels)),
            6,
        ),
    }

def build_nearest_neighbors(
    assignment: pd.DataFrame,
    embedding: np.ndarray,
    *,
    neighbor_count: int = 5,
) -> pd.DataFrame:
    count = min(neighbor_count + 1, len(assignment))
    distances, indexes = NearestNeighbors(n_neighbors=count).fit(embedding).kneighbors(embedding)
    rows: list[dict[str, Any]] = []
    for position, basin_id in enumerate(assignment["basin_id"].astype(str)):
        rank = 0
        for distance, neighbor_position in zip(distances[position], indexes[position]):
            if int(neighbor_position) == position:
                continue
            rank += 1
            rows.append(
                {
                    "basin_id": basin_id,
                    "basin_cluster": assignment.iloc[position]["basin_cluster"],
                    "neighbor_rank": rank,
                    "neighbor_basin_id": assignment.iloc[int(neighbor_position)]["basin_id"],
                    "neighbor_cluster": assignment.iloc[int(neighbor_position)]["basin_cluster"],
                    "embedding_distance": float(distance),
                }
            )
            if rank >= neighbor_count:
                break
    return pd.DataFrame(rows)


def combine_standardized_features(blocks: Sequence[BlockResult]) -> pd.DataFrame:
    frames = [block.standardized_features for block in blocks]
    return pd.concat(frames, axis=1)


def build_core20_comparison(
    core_profile_path: Path,
    assignment: pd.DataFrame,
    embedding: pd.DataFrame,
) -> dict[str, Any]:
    cluster_fields = {
        "joint": "basin_cluster",
        "context": "context_cluster",
        "response": "response_cluster",
    }
    if not core_profile_path.exists():
        empty = pd.DataFrame(columns=["basin_id", "planned_regime", *cluster_fields.values()])
        return {
            "assignments": empty,
            "crosstab": pd.DataFrame(),
            "crosstabs": {name: pd.DataFrame() for name in cluster_fields},
            "count": 0,
            "ari": np.nan,
            "nmi": np.nan,
            "metrics": {
                name: {"ari": np.nan, "nmi": np.nan}
                for name in cluster_fields
            },
        }
    core = pd.read_csv(core_profile_path)
    required = {"basin_id", "planned_regime"}
    if not required.issubset(core.columns):
        raise ValueError(f"Core profile lacks columns: {sorted(required - set(core.columns))}")
    core = core[["basin_id", "planned_regime"]].drop_duplicates("basin_id")
    projected = core.merge(assignment, on="basin_id", how="inner")
    regimes = ["arid", "humid_semi", "snow", "flashy"]
    metrics: dict[str, dict[str, float]] = {}
    crosstabs: dict[str, pd.DataFrame] = {}
    for name, field in cluster_fields.items():
        if len(projected) >= 2:
            ari = float(adjusted_rand_score(projected["planned_regime"], projected[field]))
            nmi = float(normalized_mutual_info_score(projected["planned_regime"], projected[field]))
        else:
            ari, nmi = np.nan, np.nan
        metrics[name] = {"ari": ari, "nmi": nmi}
        crosstab = pd.crosstab(
            projected["planned_regime"],
            projected[field],
        ).reindex(regimes, fill_value=0)
        crosstab = crosstab.reindex(
            sorted(assignment[field].unique()),
            axis=1,
            fill_value=0,
        )
        crosstabs[name] = crosstab.reset_index()
    return {
        "assignments": projected.sort_values(["planned_regime", "basin_id"]).reset_index(drop=True),
        "crosstab": crosstabs["joint"],
        "crosstabs": crosstabs,
        "count": len(projected),
        "ari": metrics["joint"]["ari"],
        "nmi": metrics["joint"]["nmi"],
        "metrics": metrics,
    }

def summarize_clusters(
    assignment: pd.DataFrame,
    standardized: pd.DataFrame,
    core: dict[str, Any],
    consensus: ConsensusResult,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    values = standardized.copy()
    values["basin_cluster"] = assignment["basin_cluster"].to_numpy()
    profile_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    core_counts = (
        core["assignments"]["basin_cluster"].value_counts().to_dict()
        if not core["assignments"].empty
        else {}
    )
    selected_raw = [
        "aridity", "frac_snow", "q_cv", "zero_flow_frequency",
        "runoff_ratio", "rb_flashiness", "spring_flow_fraction",
    ]
    for cluster_id in consensus.cluster_ids:
        mask = assignment["basin_cluster"] == cluster_id
        medians = values.loc[mask, standardized.columns].median()
        ranked = medians.abs().sort_values(ascending=False)
        top_fields = list(ranked.index[:4])
        descriptors = [
            f"{'high' if medians[field] >= 0 else 'low'} {FEATURE_LABELS.get(field, field)}"
            for field in top_fields
        ]
        for field, value in medians.items():
            profile_rows.append(
                {
                    "basin_cluster": cluster_id,
                    "feature_block": feature_block(field),
                    "feature": field,
                    "feature_label": FEATURE_LABELS.get(field, field),
                    "median_robust_z": float(value),
                }
            )
        subset = assignment.loc[mask]
        row: dict[str, Any] = {
            "basin_cluster": cluster_id,
            "basin_count": int(mask.sum()),
            "population_fraction": float(mask.mean()),
            "median_consensus_membership": float(subset["consensus_membership"].median()),
            "median_membership_margin": float(subset["membership_margin"].median()),
            "core20_basin_count": int(core_counts.get(cluster_id, 0)),
            "auto_descriptor": " / ".join(descriptors),
            "top_discriminating_features": "|".join(top_fields),
        }
        for field in selected_raw:
            if field in subset.columns:
                row[f"{field}_median"] = float(pd.to_numeric(subset[field], errors="coerce").median())
        summary_rows.append(row)
    return (
        pd.DataFrame(profile_rows),
        pd.DataFrame(summary_rows).sort_values("basin_cluster").reset_index(drop=True),
    )


def feature_block(field: str) -> str:
    if field in CLIMATE_FEATURES:
        return "climate"
    if field in PHYSIOGRAPHY_FEATURES:
        return "physiography"
    return "response"


def build_block_sensitivity(
    embedding: np.ndarray,
    block_dimensions: dict[str, list[int]],
    final_labels: np.ndarray,
    random_state: int,
) -> dict[str, Any]:
    cluster_count = len(np.unique(final_labels))
    context_indexes = block_dimensions["climate"] + block_dimensions["physiography"]
    response_indexes = block_dimensions["response"]
    context_labels = KMeans(
        n_clusters=cluster_count,
        n_init=50,
        random_state=random_state,
    ).fit_predict(embedding[:, context_indexes])
    response_labels = KMeans(
        n_clusters=cluster_count,
        n_init=50,
        random_state=random_state,
    ).fit_predict(embedding[:, response_indexes])
    return {
        "combined_vs_context_ari": round(float(adjusted_rand_score(final_labels, context_labels)), 6),
        "combined_vs_response_ari": round(float(adjusted_rand_score(final_labels, response_labels)), 6),
        "context_vs_response_ari": round(float(adjusted_rand_score(context_labels, response_labels)), 6),
    }


def build_manifest(
    *,
    args: argparse.Namespace,
    data_root: Path,
    extraction: dict[str, Any],
    profile: pd.DataFrame,
    eligible: pd.DataFrame,
    excluded: pd.DataFrame,
    blocks: Sequence[BlockResult],
    consensus: ConsensusResult,
    context_consensus: ConsensusResult,
    response_consensus: ConsensusResult,
    core: dict[str, Any],
    sensitivity: dict[str, Any],
) -> dict[str, Any]:
    core_metrics = {
        name: {
            "adjusted_rand_index": (
                round(float(metrics["ari"]), 6)
                if np.isfinite(metrics["ari"])
                else None
            ),
            "normalized_mutual_information": (
                round(float(metrics["nmi"]), 6)
                if np.isfinite(metrics["nmi"])
                else None
            ),
        }
        for name, metrics in core["metrics"].items()
    }
    return {
        "schema_version": 2,
        "generated_at": pd.Timestamp.now().isoformat(),
        "analysis_type": "multiview_data_driven_basin_representation_and_consensus_clustering",
        "data_root": str(data_root),
        "analysis_start_date": args.start_date,
        "analysis_end_date": args.end_date,
        "profile_extraction": extraction,
        "profile_basins": len(profile),
        "eligible_basins": len(eligible),
        "excluded_basins": len(excluded),
        "manual_labels_used_as_features": False,
        "model_results_used_as_features": False,
        "feature_blocks": {
            block.name: block.metadata
            for block in blocks
        },
        "embedding_dimensions": int(sum(block.embedding.shape[1] for block in blocks)),
        "joint_view": {
            "cluster_count": consensus.cluster_count,
            "cluster_selection": consensus.selected_metrics,
        },
        "context_view": {
            "definition": "climate plus physiography",
            "cluster_count": context_consensus.cluster_count,
            "cluster_selection": context_consensus.selected_metrics,
        },
        "response_view": {
            "definition": "observed long-term and event-response signatures",
            "cluster_count": response_consensus.cluster_count,
            "cluster_selection": response_consensus.selected_metrics,
            "status": "exploratory_hard_groups_continuous_embedding_preferred",
        },
        "core20_comparison": {
            "matched_basins": core["count"],
            "by_view": core_metrics,
        },
        "view_agreement": sensitivity,
        "generated_files": [
            "all_basin_hydrologic_profiles.csv",
            "excluded_basins.csv",
            "profile_extraction_errors.csv",
            "basin_embedding.csv",
            "basin_cluster_assignments.csv",
            "basin_view_cluster_assignments.csv",
            "basin_nearest_neighbors.csv",
            "basin_cluster_summary.csv",
            "context_cluster_summary.csv",
            "response_cluster_summary.csv",
            "cluster_feature_profiles.csv",
            "cluster_selection_diagnostics.csv",
            "context_cluster_selection_diagnostics.csv",
            "response_cluster_selection_diagnostics.csv",
            "core20_cluster_assignments.csv",
            "manual_vs_learned_crosstab.csv",
            "manual_vs_context_crosstab.csv",
            "manual_vs_response_crosstab.csv",
            "basin_embedding_overview.png",
            "basin_multiview_overview.png",
            "cluster_feature_profiles.png",
            "cluster_selection_stability.png",
            "context_cluster_selection_stability.png",
            "response_cluster_selection_stability.png",
            "core20_manual_vs_learned.png",
            "core20_manual_vs_context.png",
            "core20_manual_vs_response.png",
            "README.md",
            "analysis_manifest.json",
        ],
        "limitations": [
            "Cluster IDs are descriptive summaries of continuous basin spaces, not natural ground-truth classes.",
            "Context clusters are substantially more stable than response clusters; response hard labels remain exploratory.",
            "Consensus stability resamples basins and representation dimensions but does not yet resample analysis years.",
            "Observed-response features use the configured historical analysis period and must remain outside validation and test windows.",
            "Post-hoc descriptors identify relative feature differences and are not causal process labels.",
        ],
    }


def write_report(
    cluster_summary: pd.DataFrame,
    context_summary: pd.DataFrame,
    response_summary: pd.DataFrame,
    core: dict[str, Any],
    consensus: ConsensusResult,
    context_consensus: ConsensusResult,
    response_consensus: ConsensusResult,
    sensitivity: dict[str, Any],
    manifest: dict[str, Any],
    path: Path,
) -> None:
    joint_columns = [
        "basin_cluster", "basin_count", "population_fraction",
        "median_consensus_membership", "core20_basin_count", "auto_descriptor",
    ]
    context_columns = [
        "context_cluster", "basin_count", "population_fraction",
        "median_consensus_membership", "auto_descriptor",
    ]
    response_columns = [
        "response_cluster", "basin_count", "population_fraction",
        "median_consensus_membership", "auto_descriptor",
    ]
    lines = [
        "# Data-driven CAMELS basin representation",
        "",
        "## Coverage",
        "",
        f"- Profiles: {manifest['profile_basins']}.",
        f"- Eligible basins: {manifest['eligible_basins']}.",
        f"- Historical window: {manifest['analysis_start_date']} to {manifest['analysis_end_date']}.",
        "- Planned labels, model scores, evaluator output, and search decisions were excluded.",
        "",
        "## Multiview result",
        "",
        f"- Context view: {context_consensus.cluster_count} clusters; bootstrap ARI "
        f"{context_consensus.selected_metrics['bootstrap_median_ari']:.3f}; "
        f"PAC {context_consensus.selected_metrics['pac']:.3f}.",
        f"- Response view: {response_consensus.cluster_count} candidate clusters; bootstrap ARI "
        f"{response_consensus.selected_metrics['bootstrap_median_ari']:.3f}; "
        f"PAC {response_consensus.selected_metrics['pac']:.3f}.",
        f"- Joint view: {consensus.cluster_count} clusters; it is retained as a summary, not the primary representation.",
        "",
        "Context clusters",
        "",
        dataframe_to_markdown(context_summary[context_columns], decimals=3),
        "",
        "Response clusters",
        "",
        dataframe_to_markdown(response_summary[response_columns], decimals=3),
        "",
        "Joint summary clusters",
        "",
        dataframe_to_markdown(cluster_summary[joint_columns], decimals=3),
        "",
        "Descriptors are generated after clustering from the largest median standardized feature deviations.",
        "",
        "## Current core-20 comparison",
        "",
        f"- Matched core basins: {core['count']}.",
        f"- Planned labels versus context clusters: ARI {format_number(core['metrics']['context']['ari'])}, "
        f"NMI {format_number(core['metrics']['context']['nmi'])}.",
        f"- Planned labels versus response clusters: ARI {format_number(core['metrics']['response']['ari'])}, "
        f"NMI {format_number(core['metrics']['response']['nmi'])}.",
        f"- Planned labels versus joint clusters: ARI {format_number(core['metrics']['joint']['ari'])}, "
        f"NMI {format_number(core['metrics']['joint']['nmi'])}.",
        "",
        "Planned labels versus context clusters",
        "",
        dataframe_to_markdown(core["crosstabs"]["context"], decimals=0)
        if not core["crosstabs"]["context"].empty
        else "No core profile was available.",
        "",
        "Planned labels versus response clusters",
        "",
        dataframe_to_markdown(core["crosstabs"]["response"], decimals=0)
        if not core["crosstabs"]["response"].empty
        else "No core profile was available.",
        "",
        "## View agreement",
        "",
        f"- Joint versus context ARI: {sensitivity['joint_vs_context_ari']:.3f}.",
        f"- Joint versus response ARI: {sensitivity['joint_vs_response_ari']:.3f}.",
        f"- Context versus response ARI: {sensitivity['context_vs_response_ari']:.3f}.",
        "",
        "## Interpretation guardrails",
        "",
        "- Treat block embeddings and nearest basins as the primary representation.",
        "- Context hard clusters are suitable for broad sampling strata because they are highly stable.",
        "- Response hard clusters are exploratory; use response distance and membership strength for transfer.",
        "- Planned regimes are comparison metadata only and do not enter preprocessing, PCA, or clustering.",
        "- The next validation step is split-period stability and downstream cause-action transfer testing.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")

def format_number(value: Any) -> str:
    number = finite_number(value)
    return f"{number:.3f}" if number is not None else "not available"

def plot_embedding_overview(
    assignment: pd.DataFrame,
    core: pd.DataFrame,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharex=True, sharey=True)
    clusters = sorted(assignment["basin_cluster"].unique())
    for index, cluster_id in enumerate(clusters):
        subset = assignment[assignment["basin_cluster"] == cluster_id]
        axes[0].scatter(
            subset["map_x"],
            subset["map_y"],
            s=25,
            alpha=0.72,
            color=CLUSTER_COLORS[index % len(CLUSTER_COLORS)],
            label=f"{cluster_id} (n={len(subset)})",
            edgecolors="none",
        )
    if not core.empty:
        axes[0].scatter(
            core["map_x"],
            core["map_y"],
            s=72,
            facecolors="none",
            edgecolors="#202020",
            linewidths=1.1,
            label="core-20",
        )
    axes[0].set_title("Learned groups across all eligible CAMELS basins")
    axes[0].legend(frameon=False, fontsize=8, ncol=2)

    axes[1].scatter(
        assignment["map_x"],
        assignment["map_y"],
        s=18,
        alpha=0.20,
        color="#8a8f98",
        edgecolors="none",
    )
    if not core.empty:
        for regime in ["arid", "humid_semi", "snow", "flashy"]:
            subset = core[core["planned_regime"] == regime]
            axes[1].scatter(
                subset["map_x"],
                subset["map_y"],
                s=62,
                alpha=0.92,
                color=REGIME_COLORS[regime],
                edgecolors="white",
                linewidths=0.8,
                label=regime,
            )
            for row_number, (_, row) in enumerate(subset.iterrows()):
                offset_y = 4 if row_number % 2 == 0 else -9
                axes[1].annotate(
                    str(row["basin_id"]).replace("camels_", ""),
                    (row["map_x"], row["map_y"]),
                    xytext=(4, offset_y),
                    textcoords="offset points",
                    fontsize=6.5,
                )
    axes[1].set_title("Current core-20 planned labels in learned space")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)

    for ax in axes:
        ax.set_xlabel("combined representation PC1")
        ax.grid(alpha=0.16, linewidth=0.6)
    axes[0].set_ylabel("combined representation PC2")
    save_figure(fig, path)


def plot_multiview_overview(
    assignment: pd.DataFrame,
    core: pd.DataFrame,
    path: Path,
) -> None:
    views = [
        ("context", "context_cluster", "Climate and physiography view"),
        ("response", "response_cluster", "Observed hydrologic response view"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))
    for ax, (name, cluster_field, title) in zip(axes, views):
        clusters = sorted(assignment[cluster_field].unique())
        for index, cluster_id in enumerate(clusters):
            subset = assignment[assignment[cluster_field] == cluster_id]
            ax.scatter(
                subset[f"{name}_map_x"],
                subset[f"{name}_map_y"],
                s=24,
                alpha=0.70,
                color=CLUSTER_COLORS[index % len(CLUSTER_COLORS)],
                edgecolors="none",
                label=f"{cluster_id} (n={len(subset)})",
            )
        if not core.empty:
            ax.scatter(
                core[f"{name}_map_x"],
                core[f"{name}_map_y"],
                s=68,
                facecolors="none",
                edgecolors="#202020",
                linewidths=1.0,
                label="core-20",
            )
        ax.set_title(title)
        ax.set_xlabel("view PC1")
        ax.set_ylabel("view PC2")
        ax.grid(alpha=0.16, linewidth=0.6)
        ax.legend(frameon=False, fontsize=7.5, ncol=2)
    save_figure(fig, path)

def plot_feature_profiles(feature_profiles: pd.DataFrame, path: Path) -> None:
    importance = (
        feature_profiles.groupby(["feature", "feature_label"])["median_robust_z"]
        .apply(lambda values: float(np.max(np.abs(values))))
        .sort_values(ascending=False)
    )
    selected = [feature for feature, _ in importance.index[:18]]
    subset = feature_profiles[feature_profiles["feature"].isin(selected)].copy()
    order = {field: index for index, field in enumerate(selected)}
    subset["_order"] = subset["feature"].map(order)
    labels = (
        subset[["feature", "feature_label", "_order"]]
        .drop_duplicates()
        .sort_values("_order")
    )
    pivot = subset.pivot(
        index="basin_cluster",
        columns="feature",
        values="median_robust_z",
    ).reindex(columns=selected)
    display_labels = [
        labels.loc[labels["feature"] == field, "feature_label"].iloc[0]
        for field in selected
    ]

    fig, ax = plt.subplots(figsize=(max(12, 0.72 * len(selected)), 1.5 + 0.75 * len(pivot)))
    limit = max(1.5, float(np.nanmax(np.abs(pivot.to_numpy()))))
    image = ax.imshow(
        pivot.to_numpy(),
        cmap="RdBu_r",
        aspect="auto",
        vmin=-limit,
        vmax=limit,
    )
    ax.set_xticks(range(len(selected)), display_labels, rotation=42, ha="right")
    ax.set_yticks(range(len(pivot)), pivot.index)
    ax.set_title("Post-hoc cluster feature profiles")
    for row in range(len(pivot)):
        for column in range(len(selected)):
            value = pivot.iloc[row, column]
            if pd.notna(value):
                ax.text(
                    column,
                    row,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(value) > 0.65 * limit else "#202020",
                )
    fig.colorbar(image, ax=ax, label="cluster median robust z-score", shrink=0.82)
    save_figure(fig, path)


def plot_cluster_selection(
    diagnostics: pd.DataFrame,
    selected_k: int,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    k = diagnostics["clusters"]
    axes[0].plot(k, diagnostics["silhouette"], marker="o", label="silhouette")
    axes[0].plot(k, diagnostics["bootstrap_median_ari"], marker="s", label="bootstrap ARI")
    axes[0].plot(k, 1.0 - diagnostics["pac"], marker="^", label="1 - PAC")
    axes[0].axvline(selected_k, color="#202020", linestyle="--", linewidth=1)
    axes[0].set(
        xlabel="candidate cluster count",
        ylabel="quality or stability",
        title="Clustering quality under resampling",
        xticks=list(k),
    )
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.18)

    axes[1].plot(k, diagnostics["selection_score"], marker="o", color="#7b6fd0")
    axes[1].axvline(selected_k, color="#202020", linestyle="--", linewidth=1)
    for _, row in diagnostics.iterrows():
        axes[1].annotate(
            f"min n={int(row['minimum_cluster_size'])}",
            (row["clusters"], row["selection_score"]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )
    axes[1].set(
        xlabel="candidate cluster count",
        ylabel="combined selection score",
        title=f"Selected k = {selected_k}",
        xticks=list(k),
    )
    axes[1].grid(alpha=0.18)
    save_figure(fig, path)


def plot_manual_comparison(crosstab: pd.DataFrame, path: Path) -> None:
    if crosstab.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.text(0.5, 0.5, "No core-20 comparison available", ha="center", va="center")
        ax.axis("off")
        save_figure(fig, path)
        return
    index_field = crosstab.columns[0]
    values = crosstab.set_index(index_field)
    fig, ax = plt.subplots(figsize=(2.8 + 1.0 * len(values.columns), 5.0))
    image = ax.imshow(values.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0)
    ax.set_xticks(range(len(values.columns)), values.columns)
    ax.set_yticks(range(len(values.index)), values.index)
    ax.set_xlabel("learned basin cluster")
    ax.set_ylabel("planned sampling label")
    ax.set_title("Core-20: planned labels versus learned groups")
    for row in range(len(values.index)):
        for column in range(len(values.columns)):
            value = int(values.iloc[row, column])
            ax.text(column, row, str(value), ha="center", va="center", fontsize=10)
    fig.colorbar(image, ax=ax, label="basin count", shrink=0.80)
    save_figure(fig, path)


def dataframe_to_markdown(frame: pd.DataFrame, decimals: int) -> str:
    formatted = frame.copy()
    for column in formatted.select_dtypes(include=[np.number]):
        formatted[column] = formatted[column].map(
            lambda value: f"{value:.{decimals}f}" if pd.notna(value) else "-"
        )
    headers = [str(column) for column in formatted.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in formatted.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.8g")


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.write_text(
        json.dumps(sanitize_json(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def sanitize_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, np.generic):
        return sanitize_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
