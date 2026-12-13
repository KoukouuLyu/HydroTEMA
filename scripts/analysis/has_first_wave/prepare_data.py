"""Prepare native CAMELS training/validation views; never train or expose test Q."""
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[3]
START, TRAIN_END, END = "1990-10-01", "1997-09-30", "1999-09-30"
INPUTS = ["prcp", "tmax", "tmin", "srad", "vp", "pet"]
SOURCE_FIELDS = {"prcp(mm/day)": "prcp", "tmax(C)": "tmax", "tmin(C)": "tmin",
                 "srad(W/m2)": "srad", "vp(Pa)": "vp"}


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def derive(frame: pd.DataFrame, latitude: float, elevation: float) -> pd.DataFrame:
    """Reuse the existing PT formula, with explicit native-input validation."""
    columns = ["prcp(mm/day)", "tmax(C)", "tmin(C)", "srad(W/m2)", "vp(Pa)", "dayl(s)"]
    values = frame[columns].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Missing/non-finite meteorology; no PET fallback permitted")
    if not -90 < latitude < 90 or not np.isfinite(elevation) or elevation < -500:
        raise ValueError("Invalid latitude/elevation")
    if ((frame['prcp(mm/day)'] < 0).any() or (frame['srad(W/m2)'] < 0).any()
            or (frame['vp(Pa)'] < 0).any() or (frame['dayl(s)'] <= 0).any()
            or (frame['dayl(s)'] > 86400).any()):
        raise ValueError("Invalid meteorological units/ranges; no silent substitution")
    path = ROOT / "scripts/analysis/camels_forcing_check/prepare_data.py"
    spec = importlib.util.spec_from_file_location("has_existing_daymet_formula", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    legacy = module.derive_daymet(frame, latitude, elevation, include_dewpoint=False)
    result = frame[list(SOURCE_FIELDS)].rename(columns=SOURCE_FIELDS).copy()
    # The model interface receives a 24-hour mean; the raw daylight mean is preserved below.
    result['srad'] = frame['srad(W/m2)'] * frame['dayl(s)'] / 86400
    result['pet'] = legacy['potential_evaporation_sum_FAO_PENMAN_MONTEITH']
    return result


def load_forcing(path: Path, start: str, end: str) -> tuple[pd.DataFrame, dict]:
    with path.open() as stream:
        latitude, elevation, area_m2 = [float(next(stream).strip()) for _ in range(3)]
        table = pd.read_csv(stream, sep=r"\s+")
    table.index = pd.to_datetime(dict(year=table.Year, month=table.Mnth, day=table.Day))
    if table.index.has_duplicates or not table.index.is_monotonic_increasing:
        raise ValueError("Forcing dates must be unique and ordered")
    if not np.isfinite(area_m2) or area_m2 <= 0:
        raise ValueError("Native CAMELS forcing header area_m2 must be positive")
    frame = table.reindex(pd.date_range(start, end))
    return frame, {"latitude": latitude, "elevation_m": elevation, "area_m2": area_m2}


def load_training_q(path: Path, gauge: str, area_m2: float, end: str = END) -> pd.Series:
    """Only parse Q values through validation; later rows' values are never converted."""
    end_date = pd.Timestamp(end)
    dates, values, seen = [], [], set()
    with path.open() as stream:
        for line in stream:
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 6 or parts[0] != gauge:
                raise ValueError("Unexpected native discharge row or basin identity")
            date = pd.Timestamp(year=int(parts[1]), month=int(parts[2]), day=int(parts[3]))
            if date > end_date:
                continue
            if date in seen:
                raise ValueError("Duplicate discharge date")
            seen.add(date)
            if date < pd.Timestamp(START):
                continue  # warmup observations are not required for any model input
            q = float(parts[4])
            dates.append(date)
            values.append(q * 0.028316846592 * 86400 * 1000 / area_m2 if np.isfinite(q) and q >= 0 else np.nan)
    return pd.Series(values, index=pd.DatetimeIndex(dates), name="streamflow", dtype=float).sort_index()


def training_statistics(frame: pd.DataFrame) -> dict:
    train = frame.loc[START:TRAIN_END]
    result = {}
    for column in INPUTS + ['streamflow']:
        values = train[column].dropna().to_numpy(float)
        if not len(values):
            raise ValueError(f"No training samples: {column}")
        mean, std = float(values.mean()), float(values.std(ddof=0))
        if column == 'streamflow' and std < 1e-6:
            raise ValueError("Constant/near-constant training discharge")
        result[column] = {"mean": mean, "standard_deviation": std, "valid_count": len(values)}
    return {"fit_start": START, "fit_end": TRAIN_END, "ddof": 0, "warmup_included": False, "variables": result}


def prepare_basin(raw: Path, basin: str, output: Path, warmup_days: int = 365,
                  minimum_q_fraction: float = .95) -> dict:
    gauge = basin.removeprefix('camels_')
    if len(gauge) != 8 or not gauge.isdigit():
        raise ValueError("Expected eight-digit CAMELS identity")
    forcing = list(raw.glob(f"**/basin_mean_forcing/daymet/*/{gauge}_*forcing_leap.txt"))
    discharge = list(raw.glob(f"**/usgs_streamflow/*/{gauge}_streamflow_qc.txt"))
    if len(forcing) != 1 or len(discharge) != 1:
        raise FileNotFoundError(f"{basin}: expected one native Daymet forcing and one USGS discharge file; found {len(forcing)}, {len(discharge)}")
    start = str((pd.Timestamp(START) - pd.Timedelta(days=warmup_days)).date())
    frame, meta = load_forcing(forcing[0], start, END)
    data = derive(frame, meta['latitude'], meta['elevation_m'])
    data['streamflow'] = load_training_q(discharge[0], gauge, meta['area_m2']).reindex(data.index)
    coverage = {label: float(data.loc[a:b, 'streamflow'].notna().mean())
                for label, a, b in [('train', START, TRAIN_END), ('validation', '1997-10-01', END)]}
    if any(value < minimum_q_fraction for value in coverage.values()):
        raise ValueError(f"{basin}: training/validation Q coverage below proposed {minimum_q_fraction}: {coverage}; review reserve list")
    # Fit statistics to exactly the precision that the training view stores.
    data = data.astype(np.float32)
    statistics = training_statistics(data)
    destination = output / 'training_data/timeseries/netcdf/camels' / f'camels_{gauge}.nc'
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Preserve frozen output: {destination}")
    ds = xr.Dataset({key: ('date', data[key].to_numpy(np.float32)) for key in data}, coords={'date': data.index})
    ds['valid_observed_runoff'] = ('date', data['streamflow'].notna().to_numpy(np.int8))
    ds['raw_temperature_inversion'] = ('date', (frame['tmin(C)']>frame['tmax(C)']).to_numpy(np.int8))
    ds['raw_zero_vapor_pressure'] = ('date', (frame['vp(Pa)']==0).to_numpy(np.int8))
    for key, unit in zip(INPUTS + ['streamflow'], ['mm/day','degC','degC','W/m2','Pa','mm/day','mm/day']):
        ds[key].attrs['units'] = unit
    ds.attrs.update(source="native_CAMELS_US_Daymet_USGS", area_m2=meta['area_m2'],
                    pet_method="Priestley-Taylor", pet_alpha=1.26, pet_fallback="forbidden",
                    shortwave_interface="24h_mean_W_m2_from_daylight_mean_times_daylength_div_86400",
                    first_train_date=START, last_exposed_date=END, independent_test_Q_exposed="false",
                    raw_anomaly_policy='user_confirmed_2026-10-28_preserve_values_flag_daily_no_swap_no_imputation',
                    dewpoint_conversion='not_used_native_vp_input')
    ds.to_netcdf(destination)
    statistics_path = output / 'training_statistics' / f'camels_{gauge}.json'
    save(statistics_path, statistics)
    # A native physical property only; no long-term climate or Q statistics admitted.
    return {"basin_id": f'camels_{gauge}', "coverage": coverage, "metadata": meta,
            "file": str(destination.relative_to(output)), "sha256": sha256(destination.read_bytes()).hexdigest(),
            "training_statistics_file": str(statistics_path.relative_to(output)),
            "training_statistics_sha256": sha256(statistics_path.read_bytes()).hexdigest(),
            "formula_sha256": sha256((ROOT/'scripts/analysis/camels_forcing_check/prepare_data.py').read_bytes()).hexdigest(),
            "first_date": start, "last_date": END, "pet_method": "Priestley-Taylor", "alpha": 1.26,
            "raw_anomalies": {"temperature_inversion_dates": [str(d.date()) for d in frame.index[frame['tmin(C)']>frame['tmax(C)']]],
                              "zero_vapor_pressure_dates": [str(d.date()) for d in frame.index[frame['vp(Pa)']==0]]}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--basins', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--settings', type=Path, default=ROOT/'experiments/paper/configs/first_wave_settings.proposed.json')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory; prepared data are never overwritten")
    settings = json.loads(args.settings.read_text())
    basins = [line.strip() for line in args.basins.read_text().splitlines() if line.strip()]
    if len(basins) != len(set(basins)):
        raise ValueError("Duplicate basin identity")
    args.output.mkdir(parents=True)
    result = {"status": "preparing", "settings_confirmed": settings['user_confirmed'],
              "training_launch_ready": False, "training_runs": 0, "independent_test_Q_parsed": False,
              "settings_sha256": sha256(args.settings.read_bytes()).hexdigest(), "records": [], "failures": []}
    for basin in basins:
        try:
            result['records'].append(prepare_basin(args.raw, basin, args.output,
                settings['settings']['available_preperiod_days'], settings['settings']['minimum_train_and_validation_Q_fraction']))
        except (ValueError, FileNotFoundError) as exc:
            result['failures'].append({"basin": basin, "error": str(exc)})
        save(args.output/'data_manifest.json', result)
    result['status'] = 'training_views_prepared_pending_static_attributes_and_runtime_binding' if not result['failures'] else 'data_issues_require_review'
    result['remaining'] = ['native_static_attribute_table_and_encodings', 'fourteen_dimensional_source_fit_and_freeze',
                           'bind_training_only_statistics_to_all_runners', 'sealed_test_preparation_separately']
    save(args.output/'data_manifest.json', result)
    print(json.dumps({"prepared": len(result['records']), "failures": len(result['failures']), "training_runs": 0}))
    if result['failures']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
