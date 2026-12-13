"""Dataset-level capability discovery and caching."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from hydroautoscientist.config.settings import Settings, get_settings
from hydroautoscientist.data.basin_files import resolve_task_basin_file as resolve_basin_file_for_task
from hydroautoscientist.data.feature_capabilities import (
    STATIC_FEATURE_SCHEMA_VERSION,
    resolve_static_feature_capabilities,
)
from hydroautoscientist.domain.architecture_semantics import resolve_gr4j_pet_input_source
from hydroautoscientist.domain.task import Task
from hydroautoscientist.experimentation.feature_aliases import (
    CANONICAL_DYNAMIC_FEATURES,
    canonical_dynamic_input_name,
)


DATE_COLUMNS = {"Year", "Mnth", "Day", "Hr"}
DATASET_CAPABILITY_SCHEMA_VERSION = 2

# Caravan NetCDF → CAMELS standard column name mapping.
# The scanner reports CAMELS-standard names so that conceptual model
# branch.py code (GR4J, HBV, XAJ) and Planner architecture designs can
# reference well-known variable names.  config_generator reverses the
# mapping when writing NH configs because NH's Caravan dataset class
# expects native NetCDF column names.
CARAVAN_TO_CAMELS_COLUMN_MAP: Dict[str, str] = {
    "total_precipitation_sum": "prcp(mm/day)",
    "temperature_2m_max": "tmax(C)",
    "temperature_2m_min": "tmin(C)",
    "temperature_2m_mean": "tmean(C)",
    "surface_net_solar_radiation_mean": "srad(W/m2)",
    "surface_net_solar_radiation_max": "srad_max(W/m2)",
    "surface_net_solar_radiation_min": "srad_min(W/m2)",
    "surface_net_thermal_radiation_mean": "lrad_mean(W/m2)",
    "surface_net_thermal_radiation_max": "lrad_max(W/m2)",
    "surface_net_thermal_radiation_min": "lrad_min(W/m2)",
    "potential_evaporation_sum_FAO_PENMAN_MONTEITH": "pet(mm/day)",
    "potential_evaporation_sum_ERA5_LAND": "pet_era5(mm/day)",
    "dewpoint_temperature_2m_mean": "dewpoint_mean(C)",
    "dewpoint_temperature_2m_max": "dewpoint_max(C)",
    "dewpoint_temperature_2m_min": "dewpoint_min(C)",
    "surface_pressure_mean": "pres_mean(Pa)",
    "surface_pressure_max": "pres_max(Pa)",
    "surface_pressure_min": "pres_min(Pa)",
    "u_component_of_wind_10m_mean": "wind_u_mean(m/s)",
    "u_component_of_wind_10m_max": "wind_u_max(m/s)",
    "u_component_of_wind_10m_min": "wind_u_min(m/s)",
    "v_component_of_wind_10m_mean": "wind_v_mean(m/s)",
    "v_component_of_wind_10m_max": "wind_v_max(m/s)",
    "v_component_of_wind_10m_min": "wind_v_min(m/s)",
    "snow_depth_water_equivalent_mean": "swe(mm)",
    "snow_depth_water_equivalent_max": "swe_max(mm)",
    "snow_depth_water_equivalent_min": "swe_min(mm)",
    "volumetric_soil_water_layer_1_mean": "soil_moisture_l1",
    "volumetric_soil_water_layer_2_mean": "soil_moisture_l2",
    "volumetric_soil_water_layer_3_mean": "soil_moisture_l3",
    "volumetric_soil_water_layer_4_mean": "soil_moisture_l4",
    "streamflow": "QObs(mm/d)",
}

CAMELS_TO_CARAVAN_COLUMN_MAP: Dict[str, str] = {
    v: k for k, v in CARAVAN_TO_CAMELS_COLUMN_MAP.items()
}


class DatasetCapabilityStore:
    """Analyze dataset directories once and reuse compact capability summaries."""

    def __init__(self, settings: Optional[Settings] = None, cache_dir: Optional[Path] = None) -> None:
        self.settings = settings or get_settings()
        self.cache_dir = cache_dir or (self.settings.workspace_path / "dataset_capabilities")

    def get_or_analyze_for_task(self, task: Task, *, refresh: bool = False) -> Dict[str, Any]:
        data_config = task.config.data_config
        summary = self.get_or_analyze(
            dataset=data_config.dataset,
            data_dir=self.resolve_data_dir(data_config.data_dir),
            forcings=data_config.forcings,
            config_dynamic_inputs=data_config.dynamic_inputs,
            config_static_attributes=data_config.static_attributes,
            refresh=refresh,
        )
        return self.with_task_basin_scope(summary, task)

    def get_or_analyze(
        self,
        *,
        dataset: str,
        data_dir: Path,
        forcings: Optional[Iterable[str]] = None,
        config_dynamic_inputs: Optional[Iterable[str]] = None,
        config_static_attributes: Optional[Iterable[str]] = None,
        refresh: bool = False,
    ) -> Dict[str, Any]:
        dataset_name = str(dataset or self.settings.default_dataset).strip().lower()
        forcing_list = [str(item).strip() for item in (forcings or self.settings.default_forcings or []) if str(item).strip()]
        cache_path = self.cache_path(dataset_name, data_dir, forcing_list)
        # TEMPORARY_FALLBACK: unsupported dataset scanners can only reuse
        # config-declared fields. Do not cache those as discovered dataset
        # truth because different tasks may declare different inputs.
        config_dependent_fallback = dataset_name not in {"camels_us", "caravan"} and (
            config_dynamic_inputs is not None or config_static_attributes is not None
        )
        if cache_path.exists() and not refresh and not config_dependent_fallback:
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if cached.get("dataset_capability_schema_version") == DATASET_CAPABILITY_SCHEMA_VERSION:
                    return cached
            except (OSError, json.JSONDecodeError):
                pass

        summary = self.analyze(
            dataset=dataset_name,
            data_dir=data_dir,
            forcings=forcing_list,
            config_dynamic_inputs=config_dynamic_inputs,
            config_static_attributes=config_static_attributes,
        )
        self.write_summary(summary)
        return summary

    def analyze(
        self,
        *,
        dataset: str,
        data_dir: Path,
        forcings: Optional[Iterable[str]] = None,
        config_dynamic_inputs: Optional[Iterable[str]] = None,
        config_static_attributes: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        dataset_name = str(dataset or self.settings.default_dataset).strip().lower()
        forcing_list = [str(item).strip() for item in (forcings or self.settings.default_forcings or []) if str(item).strip()]
        data_dir = Path(data_dir)
        if dataset_name == "camels_us":
            return self._analyze_camels_us(dataset_name, data_dir, forcing_list)
        if dataset_name == "caravan":
            return self._analyze_caravan(dataset_name, data_dir, forcing_list)
        return self._fallback_summary(
            dataset_name,
            data_dir,
            forcing_list,
            config_dynamic_inputs=config_dynamic_inputs,
            config_static_attributes=config_static_attributes,
            issue="unsupported_dataset_scanner",
        )

    def cache_path(self, dataset: str, data_dir: Path, forcings: Iterable[str]) -> Path:
        dataset_id = self.dataset_id(dataset, data_dir, forcings)
        return self.cache_dir / f"{dataset_id}.json"

    def dataset_id(self, dataset: str, data_dir: Path, forcings: Iterable[str]) -> str:
        payload = {
            "dataset": str(dataset or "").strip().lower(),
            "data_dir": str(Path(data_dir).resolve()),
            "forcings": sorted(str(item).strip().lower() for item in forcings if str(item).strip()),
        }
        digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        return f"{payload['dataset']}_{digest}"

    def write_summary(self, summary: Dict[str, Any]) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        dataset_id = str(summary.get("dataset_id") or "dataset")
        path = self.cache_dir / f"{dataset_id}.json"
        path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def camels_us_basin_coverage(self, data_dir: Path, forcings: Iterable[str]) -> Dict[str, Set[str]]:
        """Return basin ids covered by CAMELS-US attributes, streamflow, and forcings."""
        data_dir = Path(data_dir)
        coverage: Dict[str, Set[str]] = {
            "attributes": set(),
            "streamflow": self._scan_basin_ids_from_files(data_dir / "usgs_streamflow"),
        }
        _, attribute_ids = self._scan_camels_attributes(data_dir / "camels_attributes_v2.0")
        coverage["attributes"] = attribute_ids
        for forcing in forcings:
            forcing_name = str(forcing or "").strip()
            if not forcing_name:
                continue
            _, forcing_ids = self._scan_camels_forcing(data_dir / "basin_mean_forcing" / forcing_name)
            coverage[f"forcing:{forcing_name}"] = forcing_ids
        return coverage

    def resolve_data_dir(self, data_dir: Optional[Path | str]) -> Path:
        if data_dir in (None, ""):
            return Path(self.settings.data_path)
        path = data_dir if isinstance(data_dir, Path) else Path(str(data_dir))
        if path.is_absolute():
            return path
        resolved = self.settings.resolve_project_path(path)
        return resolved if resolved is not None else path

    def compact_text(self, summary: Dict[str, Any]) -> str:
        flags = dict(summary.get("support_flags") or {})
        status = str(summary.get("status") or "")
        fallback_marker = "FALLBACK:DATASET_CAPABILITY_FROM_CONFIG" if status == "fallback_from_config" else ""
        dataset_basin_count = summary.get("dataset_basin_count", summary.get("basin_count"))
        effective_basin_count = summary.get("effective_basin_count", summary.get("basin_count"))
        basin_scope_source = summary.get("basin_scope_source", "dataset_all")
        return (
            f"dataset={summary.get('dataset')}; "
            f"status={status}; "
            f"fallback_marker={fallback_marker or 'none'}; "
            f"data_dir={summary.get('data_dir')}; "
            f"forcings={summary.get('forcings') or []}; "
            f"basin_count={summary.get('basin_count')}; "
            f"dataset_basin_count={dataset_basin_count}; "
            f"effective_basin_count={effective_basin_count}; "
            f"basin_scope_source={basin_scope_source}; "
            f"dynamic_inputs={summary.get('dynamic_inputs') or []}; "
            f"static_attributes={len(summary.get('static_attributes') or [])}; "
            f"static_features={sorted((summary.get('static_feature_capabilities') or {}).keys())}; "
            f"targets={summary.get('target_variables') or []}; "
            f"has_precipitation={flags.get('has_precipitation')}; "
            f"has_native_pet={flags.get('has_native_pet')}; "
            f"can_infer_pet={flags.get('can_infer_pet')}; "
            f"gr4j_pet_input_source={flags.get('gr4j_pet_input_source') or 'none'}; "
            f"issues={summary.get('issues') or []}"
        )

    def with_task_basin_scope(self, summary: Dict[str, Any], task: Task) -> Dict[str, Any]:
        """Attach task-level basin scope without changing cached dataset-level truth."""
        scoped = dict(summary or {})
        dataset_basin_count = scoped.get("basin_count")
        scoped["dataset_basin_count"] = dataset_basin_count
        scoped["effective_basin_count"] = dataset_basin_count
        scoped["basin_scope_source"] = "dataset_all"

        basin_file = (task.config.data_config.basin_file if task and task.config else None)
        if basin_file in (None, ""):
            return scoped

        resolved = self.resolve_task_basin_file(task, basin_file)
        basin_count = self._count_basin_file(resolved)
        scoped["basin_file"] = str(resolved)
        if basin_count is not None:
            scoped["effective_basin_count"] = basin_count
            scoped["basin_scope_source"] = "basin_file"
        return scoped

    def resolve_task_basin_file(self, task: Task, basin_file: Path | str) -> Path:
        return resolve_basin_file_for_task(task, basin_file, settings=self.settings)

    def _count_basin_file(self, basin_file: Path) -> Optional[int]:
        try:
            return len(
                [
                    line
                    for line in basin_file.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")
                ]
            )
        except OSError:
            return None

    def _analyze_camels_us(self, dataset: str, data_dir: Path, forcings: List[str]) -> Dict[str, Any]:
        issues: List[str] = []
        if not data_dir.exists():
            return self._fallback_summary(dataset, data_dir, forcings, issue="data_dir_missing")

        forcing_root = data_dir / "basin_mean_forcing"
        available_forcings = sorted(path.name for path in forcing_root.iterdir() if path.is_dir()) if forcing_root.exists() else []
        selected_forcings = forcings or available_forcings
        selected_forcings = [forcing for forcing in selected_forcings if forcing]
        if not available_forcings:
            issues.append("forcing_root_missing")

        dynamic_by_forcing: Dict[str, List[str]] = {}
        forcing_basin_ids: Set[str] = set()
        for forcing in selected_forcings:
            forcing_dir = forcing_root / forcing
            if not forcing_dir.exists():
                issues.append(f"forcing_missing:{forcing}")
                dynamic_by_forcing[forcing] = []
                continue
            headers, basin_ids = self._scan_camels_forcing(forcing_dir)
            forcing_basin_ids.update(basin_ids)
            dynamic_by_forcing[forcing] = sorted(set().union(*headers)) if headers else []
            if not headers:
                issues.append(f"forcing_header_missing:{forcing}")
            elif len({tuple(header) for header in headers}) > 1:
                issues.append(f"forcing_header_inconsistent:{forcing}")

        dynamic_inputs = sorted(set().union(*(set(values) for values in dynamic_by_forcing.values()))) if dynamic_by_forcing else []
        static_attributes, attribute_basin_ids = self._scan_camels_attributes(data_dir / "camels_attributes_v2.0")
        streamflow_ids = self._scan_basin_ids_from_files(data_dir / "usgs_streamflow")
        if not streamflow_ids:
            issues.append("streamflow_missing")

        basin_ids = forcing_basin_ids or streamflow_ids or attribute_basin_ids
        target_variables = ["QObs(mm/d)"] if streamflow_ids else []
        return self._summary(
            dataset=dataset,
            data_dir=data_dir,
            forcings=selected_forcings,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
            target_variables=target_variables,
            basin_count=len(basin_ids),
            support_flags=self._support_flags(dynamic_inputs),
            issues=issues,
            status="discovered" if dynamic_inputs else "incomplete",
        )

    def _analyze_caravan(self, dataset: str, data_dir: Path, forcings: List[str]) -> Dict[str, Any]:
        """Scan a Caravan dataset directory and report CAMELS-standard names.

        Caravan stores per-basin NetCDF files under
        ``timeseries/netcdf/<subdataset>/``.  A single sample file is opened
        to discover available variables; the column names are mapped to
        CAMELS-standard equivalents so conceptual branches and search can
        reference well-known names like ``prcp(mm/day)``. Prepared Daymet
        files can use this layout with short names such as ``prcp`` and
        ``pet``. Retain the observed spelling for generated training configs;
        the directory layout alone does not establish forcing or PET availability.
        """
        import xarray as xr

        issues: List[str] = []
        if not data_dir.exists():
            return self._fallback_summary(dataset, data_dir, forcings, issue="data_dir_missing")

        # Discover available sub-datasets (camels, camelsgb, etc.)
        subdataset_dirs = [
            d for d in (data_dir / "timeseries" / "netcdf").glob("*") if d.is_dir()
        ]
        subdataset_names = sorted(d.name for d in subdataset_dirs)

        # Scan Caravan attributes (CSV-based, unlike CAMELS-US text files)
        static_attributes: List[str] = []
        attribute_basin_ids: Set[str] = set()
        attrs_root = data_dir / "attributes"
        if attrs_root.exists():
            for sub_name in subdataset_names:
                sub_attrs = attrs_root / sub_name
                if not sub_attrs.is_dir():
                    continue
                for csv_file in sorted(sub_attrs.glob("*.csv")):
                    try:
                        import pandas as pd
                        df = pd.read_csv(csv_file, nrows=1)
                    except Exception:
                        continue
                    for col in df.columns:
                        if col != "gauge_id":
                            static_attributes.append(str(col).strip())
                    # Basin IDs are in the gauge_id column
                    try:
                        ids = pd.read_csv(csv_file, usecols=["gauge_id"])
                        for gid in ids["gauge_id"].dropna():
                            attribute_basin_ids.add(str(gid).strip())
                    except Exception:
                        pass

        # Discover variables from a sample NetCDF file (one per subdataset)
        camels_dynamic_inputs: Set[str] = set()
        target_variables: Set[str] = set()
        native_column_names: Dict[str, str] = {}
        basin_ids: Set[str] = set()
        for sub_name in subdataset_names:
            nc_dir = data_dir / "timeseries" / "netcdf" / sub_name
            if not nc_dir.is_dir():
                continue
            nc_files = sorted(nc_dir.glob("*.nc"))
            if not nc_files:
                continue
            # Collect basin IDs from filenames
            for nc_file in nc_files:
                basin_id = nc_file.stem  # e.g. "camels_01013500"
                if basin_id:
                    basin_ids.add(basin_id)
            # Open first file to discover variables
            try:
                ds = xr.open_dataset(nc_files[0])
            except Exception:
                issues.append(f"caravan_nc_read_error:{sub_name}")
                continue
            with ds:
                for var_name in sorted(ds.data_vars):
                    camels_name = CARAVAN_TO_CAMELS_COLUMN_MAP.get(var_name)
                    if camels_name is None:
                        canonical = canonical_dynamic_input_name(var_name)
                        if canonical in CANONICAL_DYNAMIC_FEATURES:
                            camels_name = canonical
                    if camels_name is None:
                        continue  # Quality flags and unknown columns are not forcings.
                    native_column_names.setdefault(camels_name, var_name)
                    if camels_name == "QObs(mm/d)":
                        target_variables.add(camels_name)
                    else:
                        camels_dynamic_inputs.add(camels_name)

        dynamic_inputs = sorted(camels_dynamic_inputs)
        static_attributes_list = sorted(set(static_attributes))
        all_basin_ids = basin_ids or attribute_basin_ids

        # Preserve a declared forcing such as Daymet. ERA5-Land is only the
        # legacy default; NH's Caravan loader ignores this virtual label.
        resolved_forcings = forcings if forcings else ["era5_land"]

        summary = self._summary(
            dataset=dataset,
            data_dir=data_dir,
            forcings=resolved_forcings,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes_list,
            target_variables=sorted(target_variables),
            basin_count=len(all_basin_ids) if all_basin_ids else (671 if "camels" in subdataset_names else 0),
            support_flags=self._caravan_support_flags(dynamic_inputs),
            issues=issues,
            status="discovered" if dynamic_inputs else "incomplete",
        )
        summary["native_column_names"] = native_column_names
        return summary

    def _fallback_summary(
        self,
        dataset: str,
        data_dir: Path,
        forcings: Iterable[str],
        *,
        config_dynamic_inputs: Optional[Iterable[str]] = None,
        config_static_attributes: Optional[Iterable[str]] = None,
        issue: str,
    ) -> Dict[str, Any]:
        # TEMPORARY_FALLBACK: this low-confidence summary keeps planning
        # possible before a dataset-specific scanner exists. Downstream code
        # must treat status=fallback_from_config differently from discovered.
        dynamic_inputs = [str(item).strip() for item in (config_dynamic_inputs or []) if str(item).strip()]
        static_attributes = [str(item).strip() for item in (config_static_attributes or []) if str(item).strip()]
        return self._summary(
            dataset=dataset,
            data_dir=data_dir,
            forcings=list(forcings or []),
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
            target_variables=["QObs(mm/d)"],
            basin_count=0,
            support_flags=self._support_flags(dynamic_inputs),
            issues=[issue],
            status="fallback_from_config" if dynamic_inputs or static_attributes else "incomplete",
        )

    def _summary(
        self,
        *,
        dataset: str,
        data_dir: Path,
        forcings: List[str],
        dynamic_inputs: List[str],
        static_attributes: List[str],
        target_variables: List[str],
        basin_count: int,
        support_flags: Dict[str, Any],
        issues: List[str],
        status: str,
    ) -> Dict[str, Any]:
        dataset_id = self.dataset_id(dataset, data_dir, forcings)
        static_feature_capabilities = resolve_static_feature_capabilities(
            dataset=dataset,
            static_attributes=static_attributes,
        )
        return {
            "dataset_id": dataset_id,
            "dataset_capability_schema_version": DATASET_CAPABILITY_SCHEMA_VERSION,
            "dataset": dataset,
            "data_dir": str(Path(data_dir).resolve()),
            "forcings": list(forcings),
            "dynamic_inputs": list(dynamic_inputs),
            "static_attributes": list(static_attributes),
            "static_feature_schema_version": STATIC_FEATURE_SCHEMA_VERSION,
            "static_feature_capabilities": static_feature_capabilities,
            "target_variables": list(target_variables),
            "basin_count": int(basin_count),
            "support_flags": dict(support_flags),
            "issues": list(issues),
            "status": status,
            "analyzed_at": datetime.now().isoformat(timespec="seconds"),
        }

    def _support_flags(self, dynamic_inputs: Iterable[str]) -> Dict[str, Any]:
        normalized = {str(item or "").strip().lower() for item in dynamic_inputs}
        pet_source = resolve_gr4j_pet_input_source(dynamic_inputs)
        return {
            "has_precipitation": bool(normalized.intersection({"prcp", "prcp(mm/day)", "precip", "precipitation", "precipitation(mm/day)"})),
            "has_native_pet": bool(normalized.intersection({"pet", "pet(mm/day)", "potential_evapotranspiration", "potential_evapotranspiration(mm/day)"})),
            "can_infer_pet": {"tmax(c)", "tmin(c)", "srad(w/m2)"}.issubset(normalized),
            "gr4j_pet_input_source": pet_source,
        }

    def _caravan_support_flags(self, dynamic_inputs: Iterable[str]) -> Dict[str, Any]:
        """Derive availability from observed variables, not the file layout."""
        flags = self._support_flags(dynamic_inputs)
        flags["dataset_variant"] = "caravan"
        return flags

    def _scan_camels_forcing(self, forcing_dir: Path, sample_limit: int = 20) -> tuple[List[List[str]], Set[str]]:
        headers: List[List[str]] = []
        basin_ids: Set[str] = set()
        for path in sorted(forcing_dir.rglob("*_forcing_leap.txt")):
            match = re.match(r"^(\d{8})_", path.name)
            if match:
                basin_ids.add(match.group(1))
            if len(headers) >= sample_limit:
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            if len(lines) < 4:
                continue
            columns = [column for column in lines[3].strip().split() if column not in DATE_COLUMNS]
            if columns:
                headers.append(columns)
        return headers, basin_ids

    def _scan_camels_attributes(self, attributes_dir: Path) -> tuple[List[str], Set[str]]:
        if not attributes_dir.exists():
            return [], set()
        columns: Set[str] = set()
        basin_ids: Set[str] = set()
        for path in sorted(attributes_dir.glob("camels_*.txt")):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            if not lines:
                continue
            header = lines[0].strip().split(";")
            columns.update(column for column in header if column not in {"gauge_id", "huc_02"})
            try:
                gauge_index = header.index("gauge_id")
            except ValueError:
                continue
            for line in lines[1:]:
                parts = line.strip().split(";")
                if len(parts) > gauge_index and parts[gauge_index]:
                    basin_ids.add(parts[gauge_index])
        return sorted(columns), basin_ids

    def _scan_basin_ids_from_files(self, root: Path) -> Set[str]:
        if not root.exists():
            return set()
        basin_ids: Set[str] = set()
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            match = re.match(r"^(\d{8})_", path.name)
            if match:
                basin_ids.add(match.group(1))
        return basin_ids
