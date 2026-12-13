"""Regression coverage for Daymet forcing names in the Caravan file layout."""

import asyncio
import json

import pytest
import xarray as xr
from ruamel.yaml import YAML

from hydroautoscientist.config.settings import Settings
from hydroautoscientist.data.dataset_capabilities import (
    DATASET_CAPABILITY_SCHEMA_VERSION,
    DatasetCapabilityStore,
)
from hydroautoscientist.domain.experiment import Experiment
from hydroautoscientist.domain.task import DataConfig, Task, TaskConfig
from hydroautoscientist.experimentation.config_generator import ConfigGenerator
from hydroautoscientist.experimentation.mechanism_graph.search_space import (
    build_graph_search_space,
    candidate_architecture,
)
from hydroautoscientist.experimentation.module_library import ModuleRegistry
from hydroautoscientist.skills.loader import SkillConfig


NATIVE = {
    "prcp(mm/day)": "prcp", "tmax(C)": "tmax", "tmin(C)": "tmin",
    "srad(W/m2)": "srad", "vp(Pa)": "vp", "pet(mm/day)": "pet",
}
LEGACY = {
    "prcp(mm/day)": "total_precipitation_sum", "tmax(C)": "temperature_2m_max",
    "tmin(C)": "temperature_2m_min", "srad(W/m2)": "surface_net_solar_radiation_mean",
    "dewpoint_mean(C)": "dewpoint_temperature_2m_mean",
    "pet(mm/day)": "potential_evaporation_sum_FAO_PENMAN_MONTEITH",
}


def dataset_fixture(tmp_path, columns):
    root = tmp_path / "data"
    nc = root / "timeseries/netcdf/camels/camels_01013500.nc"
    nc.parent.mkdir(parents=True)
    names = [*columns.values(), "streamflow", "raw_temperature_inversion", "valid_observed_runoff"]
    xr.Dataset({name: ("date", [1.0, 2.0]) for name in names}).to_netcdf(nc)
    settings = Settings(workspace_path=tmp_path / "workspace", data_path=root,
                        project_config_path=tmp_path / "missing.yaml")
    return root, settings, DatasetCapabilityStore(settings=settings)


@pytest.mark.parametrize("columns", [NATIVE, LEGACY], ids=["native_daymet", "legacy_caravan"])
def test_observed_forcing_names_round_trip_to_training_columns(tmp_path, columns):
    root, settings, store = dataset_fixture(tmp_path, columns)
    summary = store.get_or_analyze(dataset="caravan", data_dir=root, forcings=["daymet"])
    assert summary["dynamic_inputs"] == sorted(columns)
    assert summary["target_variables"] == ["QObs(mm/d)"]
    assert summary["native_column_names"] == {**columns, "QObs(mm/d)": "streamflow"}
    assert summary["support_flags"]["has_precipitation"]
    assert summary["support_flags"]["has_native_pet"]
    task = Task(id="round_trip", name="round_trip", config=TaskConfig(data_config=DataConfig(dataset="caravan", data_dir=root)))
    generator = ConfigGenerator(skill=SkillConfig(name="experimenter", description="test"))
    generator._settings = settings
    capabilities = generator._discover_dataset_capabilities(task)
    assert generator._map_to_dataset_column_names(task, list(columns), capabilities) == list(columns.values())
    assert generator._map_to_dataset_column_names(task, ["QObs(mm/d)"], capabilities) == ["streamflow"]
    assert generator._map_to_dataset_column_names(task, ["vp(Pa)"], capabilities) == [
        columns.get("vp(Pa)", columns.get("dewpoint_mean(C)"))]


def test_caravan_layout_does_not_invent_native_pet(tmp_path):
    root, _, store = dataset_fixture(tmp_path, {"prcp(mm/day)": "prcp"})
    summary = store.get_or_analyze(dataset="caravan", data_dir=root, forcings=["daymet"])
    assert summary["support_flags"]["has_native_pet"] is False
    assert summary["support_flags"]["can_infer_pet"] is False
    assert not summary["support_flags"]["gr4j_pet_input_source"]


def test_pre_fix_cache_is_rebuilt_without_a_manual_refresh(tmp_path):
    root, _, store = dataset_fixture(tmp_path, NATIVE)
    old = store.analyze(dataset="caravan", data_dir=root, forcings=["daymet"])
    old.pop("dataset_capability_schema_version")
    old.pop("native_column_names")
    old["dynamic_inputs"] = ["QObs(mm/d)"]
    old["support_flags"]["has_precipitation"] = False
    store.write_summary(old)
    current = store.get_or_analyze(dataset="caravan", data_dir=root, forcings=["daymet"])
    assert current["dynamic_inputs"] == sorted(NATIVE)
    assert current["dataset_capability_schema_version"] == DATASET_CAPABILITY_SCHEMA_VERSION
    saved = json.loads(store.cache_path("caravan", root, ["daymet"]).read_text())
    assert saved == current


def test_real_discovery_restores_search_and_physical_config_inputs(tmp_path):
    root, settings, store = dataset_fixture(tmp_path, NATIVE)
    summary = store.get_or_analyze(dataset="caravan", data_dir=root, forcings=["daymet"])
    registry = ModuleRegistry()
    space = build_graph_search_space(
        module_registry=registry, dataset_summary=summary,
        options={"backbones": ["lstm", "gru"],
                 "families": ["pure_data_driven", "hybrid", "physics_guided"]})
    candidates = space["available_candidates"]
    assert {c["architecture_family"] for c in candidates} == {"pure_data_driven", "hybrid", "physics_guided"}
    modules = {m for c in candidates for m in c["selected_module_ids"]}
    assert {"cm.gr4j_production.reference", "cm.snow_process.reference", "phy.water_balance.constraint"} <= modules
    chain = next(c for c in candidates if "cm.differentiable_muskingum.reference" in c["selected_module_ids"])
    assert "cm.gr4j_production.reference" in chain["selected_module_ids"]
    basin_file = tmp_path / "basin.txt"
    basin_file.write_text("camels_01013500\n")
    task = Task(id="native_integration", name="native_integration", workspace_path=tmp_path / "task", config=TaskConfig(
        data_config=DataConfig(dataset="caravan", data_dir=root, basin_file=basin_file,
                               forcings=["daymet"], dynamic_inputs=list(NATIVE.values()), static_attributes=[])))
    generator = ConfigGenerator(skill=SkillConfig(name="experimenter", description="test"))
    generator._settings = settings
    generator._module_registry = registry
    representatives = [chain, next(c for c in candidates if c["architecture_family"] == "physics_guided")]
    for index, candidate in enumerate(representatives):
        experiment = Experiment(id=f"exp_{index}", task_id=task.id, name=f"exp_{index}")
        experiment.config_path = tmp_path / f"experiment_{index}/config.yml"
        experiment.results_path = tmp_path / f"experiment_{index}/results"
        experiment.config_path.parent.mkdir()
        config_path = asyncio.run(generator.generate_config(
            task, candidate_architecture(candidate), experiment, use_llm=False))
        config = YAML().load(config_path.read_text())
        assert set(config["dynamic_inputs"]) == set(NATIVE.values())
        assert config["target_variables"] == ["streamflow"]
        assert config["duplicate_features"]
        assert set(config["duplicate_features"]) <= set(NATIVE.values())
        for name in config["dynamic_conceptual_inputs"]:
            assert name.removesuffix("_copy1") in NATIVE.values()
            assert config["custom_normalization"][name] == {"centering": None, "scaling": None}
