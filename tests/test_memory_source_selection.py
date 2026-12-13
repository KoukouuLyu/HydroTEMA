from __future__ import annotations

from collections import Counter
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hydroautoscientist.agents.navigator import NavigatorAgent
from hydroautoscientist.domain.task import Task, TaskConfig
from hydroautoscientist.experimentation.protocol import (
    experiment_protocol_from_constraints, protocol_constraints_payload,
)
from hydroautoscientist.memory.hydrologic_vector import (
    HYDROLOGIC_VECTOR_COLUMNS, HYDROLOGIC_VECTOR_SCHEMA, HydrologicMemorySnapshot,
    expected_outcome_semantics, sha256_file,
)
from hydroautoscientist.memory.source_selection import (
    bind_task_memory, export_source_subset, make_source_selection, read_source_list,
)


ROOT = Path(__file__).resolve().parents[1]


def vector(value=0.0):
    return {column: value for column in HYDROLOGIC_VECTOR_COLUMNS}


def master_snapshot(root, ids):
    root.mkdir()
    rows = [{"snapshot_id": "test_master", "canonical_experience_hash": f"{basin}_{i}",
             "source_task_id": f"task_{basin}", "basin_ids": basin,
             "vector": vector(float(index)),
             "experience": {"experience_id": f"{basin}_{i}", "task_id": f"task_{basin}",
                 "task_profile": {"source_basin": basin}, "basin_regime_profile": {},
                 "architecture": {"architecture_family": "hybrid"},
                 "action": {"action_type": "fine_tune"},
                 "outcome_label": "validated_full_positive", "final_outcome": {"NSE": 0.6}}}
            for index, basin in enumerate(ids) for i in range(5)]
    path = root / "snapshot.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    semantics = expected_outcome_semantics()
    manifest = {"schema_version": 1, "snapshot_id": "test_master", "snapshot_file": path.name,
        "snapshot_sha256": sha256_file(path), "row_count": len(rows),
        "vector_columns": list(HYDROLOGIC_VECTOR_COLUMNS), "vector_schema": HYDROLOGIC_VECTOR_SCHEMA,
        "normalization": {"mean": vector(2), "std": vector(3)},
        "outcome_semantics": semantics, "source": {"projection_sha256": "test_projection"},
        "selection_policy": {"outcome_label_policy": {
            key: value for key, value in semantics.items() if key not in {"version", "source_label_field"}}}}
    manifest_path = root / "snapshot.manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    return manifest_path


def task_for_binding(root, binding_path):
    template = {"task_type": "runoff_prediction", "data_config": {"basin_file": None},
        "constraints": {"seed_override": 91611, "max_training_runs": 18,
            "experiment_protocol": {"experiment_seed": 91611},
            "basin_representation": {"basin_id": "camels_99999999", "continuous_embedding": vector()},
            "architecture_search_space": {"available_candidates": []}}}
    config = bind_task_memory(template, binding_path, project_root=root)
    return Task(id=binding_path.parent.name, name="test", workspace_path=root / "tasks" / binding_path.parent.name,
                config=TaskConfig(**config))


def navigator(root):
    agent = NavigatorAgent.__new__(NavigatorAgent)
    agent.settings = SimpleNamespace(resolve_project_path=lambda path: root / path,
                                     workspace_path=root / "workspace")
    agent._get_search_tree_manager = lambda _: None
    agent._build_basin_regime_profile = lambda _: {
        "basin_count": 1, "continuous_basin_representation": {"embedding": vector()}}
    return agent


def unexpected(*args, **kwargs):
    raise AssertionError("unselected external history must not be read")


def test_selected_sources_are_filtered_before_ranking_and_keep_original_evidence(tmp_path):
    ids = [f"camels_{i:08d}" for i in range(1, 5)]
    master = master_snapshot(tmp_path / "master", ids)
    before = master.read_bytes()
    selection = make_source_selection("sources_a", ["00000003", "00000004"])
    binding = export_source_subset(master, selection, tmp_path / "subset")
    snapshot = HydrologicMemorySnapshot(tmp_path / "subset/snapshot.manifest.json",
                                       expected_snapshot_id=binding["protocol"]["history_snapshot_id"])
    hits = snapshot.query(vector(), top_k=6, max_per_basin=4, query_basin_id="99999999")
    assert len(hits) == 6  # More-nearby excluded sources cannot consume retrieval slots.
    counts = Counter(hit["memory_retrieval"]["source_basin_id"] for hit in hits)
    assert set(counts) == set(ids[2:]) and max(counts.values()) == 4
    assert snapshot.last_query_audit["selected_source_basin_ids"] == ids[2:]
    original = HydrologicMemorySnapshot(master, expected_snapshot_id="test_master")
    assert snapshot.manifest["normalization"] == original.manifest["normalization"]
    by_hash = {row["canonical_experience_hash"]: row for row in original.rows}
    for row in snapshot.rows:
        old = by_hash[row["canonical_experience_hash"]]
        assert row["experience"] == old["experience"] and row["vector"] == old["vector"]
    assert master.read_bytes() == before
    with pytest.raises(FileExistsError):
        export_source_subset(master, selection, tmp_path / "subset")
    with pytest.raises(ValueError, match="overlaps"):
        snapshot.query(vector(), query_basin_id=ids[2])


def test_unknown_duplicate_and_multi_basin_sources_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        make_source_selection("bad", ["00000001", "camels_00000001"])
    with pytest.raises(ValueError, match="eight-digit"):
        make_source_selection("bad", [123])
    source = tmp_path / "list.txt"
    source.write_text("01013500\ncamels_00000001\n")
    assert read_source_list(source) == ["camels_00000001", "camels_01013500"]
    master = master_snapshot(tmp_path / "master", ["camels_00000001"])
    with pytest.raises(ValueError, match="no records"):
        export_source_subset(master, make_source_selection("bad", ["00000002"]), tmp_path / "unknown")
    rows_path = master.parent / "snapshot.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    rows[0]["basin_ids"] = "camels_00000001,camels_00000002"
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = json.loads(master.read_text())
    manifest["snapshot_sha256"] = sha256_file(rows_path)
    master.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="eight-digit"):
        export_source_subset(master, make_source_selection("bad", ["00000001"]), tmp_path / "pooled")


def test_zero_sources_skip_all_external_memory_and_keep_local_scope(tmp_path):
    export_source_subset(None, make_source_selection("zero", []), tmp_path / "zero")
    task = task_for_binding(tmp_path, tmp_path / "zero/binding.json")
    agent = navigator(tmp_path)
    agent._load_frozen_vector_experiences = unexpected
    agent._load_intervention_evidence_packet = unexpected
    agent._mechanism_evidence_packet_payload = unexpected
    result = agent._build_memory_support(task=task, architecture={}, evidence={}, historical_success_rates={"fine_tune": 1.0})
    assert result["similar_count"] == 0 and result["historical_success_rates"] == {}
    assert result["memory_evidence_packet"]["source_selection"]["source_count"] == 0
    assert result["memory_scope"] == "task_local"
    local_memories = agent._value_guided_experience_memories(task)
    assert len(local_memories) == 1
    assert str(task.workspace_path) in str(local_memories[0].experience_path)
    assert not (tmp_path / "zero/snapshot.jsonl").exists()
    assert agent._attach_learned_value_prediction(task=task, iteration=1, architecture={},
        evidence={}, memory_support=result, planner_policy_output=None) is None


@pytest.mark.parametrize("extra", [
    {"graph_search": {"graph_experience": {"source_path": "global.json"}}},
    {"graph_search": {"historical_graph_cases": {"mode": "linked", "source_path": "global.json"}}},
    {"intervention_snapshot_path": "global.json", "intervention_snapshot_id": "global"},
])
def test_separate_history_channels_cannot_bypass_the_list(tmp_path, extra):
    binding = export_source_subset(tmp_path / "unused", make_source_selection("zero", []), tmp_path / "zero")
    constraints = {"experiment_protocol": binding["protocol"], **extra}
    with pytest.raises(ValueError, match="excludes"):
        experiment_protocol_from_constraints(constraints, strict=True)


def test_binding_rejects_scope_changes_and_removes_stale_flat_configuration(tmp_path):
    master = master_snapshot(tmp_path / "master", ["camels_00000001", "camels_00000002"])
    binding = export_source_subset(master, make_source_selection("one", ["00000001"]), tmp_path / "one")
    path = tmp_path / "one/binding.json"
    config = bind_task_memory({"constraints": {"historical_memory_mode": "disabled", "memory_scope": "combined"}},
                              path, project_root=tmp_path)
    assert "historical_memory_mode" not in config["constraints"]
    protocol = experiment_protocol_from_constraints(config["constraints"], strict=True)
    round_trip = protocol_constraints_payload(protocol.to_dict())
    assert round_trip["memory_source_selection"] == binding["protocol"]["memory_source_selection"]
    flattened = {key: value for key, value in round_trip.items() if key != "experiment_protocol"}
    assert experiment_protocol_from_constraints(flattened, strict=True).enabled
    task = task_for_binding(tmp_path, path)
    agent = navigator(tmp_path)
    hits, _ = agent._load_frozen_vector_experiences(task, agent._build_basin_regime_profile(task))
    assert len(hits) == 4
    wrong = task.config.constraints["experiment_protocol"]["memory_source_selection"]
    wrong.update(make_source_selection("another", ["00000002"]))
    with pytest.raises(ValueError, match="does not match"):
        agent._load_frozen_vector_experiences(task, agent._build_basin_regime_profile(task))
    with pytest.raises(ValueError, match="fresh task template"):
        bind_task_memory({"constraints": {"memory_evidence_packet": {}}}, path, project_root=tmp_path)


def test_all_six_levels_and_another_twenty_use_independent_runtime_snapshots(tmp_path):
    spec = importlib.util.spec_from_file_location("prepare_source_memory",
        ROOT / "scripts/analysis/select_100basin_panel/prepare_memory.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    panel_path = ROOT / "experiments/paper/configs/panel.json"
    panel = json.loads(panel_path.read_text())
    plan_path = tmp_path / "plan.json"
    plan = module.prepare_plan(panel_path, plan_path)
    assert len(plan["assignments"]) == 120
    assert sum(row["reuse_main_has_full_result"] for row in plan["assignments"]) == 20
    assert {row["flow_seed"] for row in plan["assignments"]} == {91611}
    assert not any(row["dispatch"] for row in plan["assignments"])
    master = master_snapshot(tmp_path / "master", panel["source_basins"])
    built = module.build_plan(plan_path, master, tmp_path / "subsets")
    agent = navigator(tmp_path)
    for row, selection in zip(built["bindings"], plan["selections"]):
        binding_path = tmp_path / "subsets" / row["binding_file"]
        task = task_for_binding(tmp_path, binding_path)
        if selection["source_count"] == 0:
            continue
        agent._mechanism_evidence_packet_payload = unexpected
        agent._load_intervention_evidence_packet = unexpected
        # Full Navigator evidence construction, without training or LLM calls.
        result = agent._build_memory_support(task=task, architecture={}, evidence={},
                                             historical_success_rates={"foreign_action": 1.0})
        audit = result["snapshot_retrieval"]
        assert audit["source_selection"]["source_count"] == selection["source_count"]
        assert audit["snapshot_candidate_count"] == selection["source_count"] * 5
        assert set(audit["selected_source_basin_ids"]).issubset(selection["source_basin_ids"])
        assert audit["selected_count"] == 20
        assert "foreign_action" not in result["historical_success_rates"]
        assert result["memory_evidence_packet"]["mechanism_evidence"]["pairings"] == {}
        # Local workflow feedback remains available; no global replay files.
        assert len(agent._value_guided_experience_memories(task)) == 1
    assert len(agent._hydrologic_memory_snapshots) == 5
    first_twenty = set(plan["selections"][1]["source_basin_ids"])
    other_twenty = [row["basin_id"] for stratum in panel["strata"]
        for row in [r for r in panel["records"] if r["role"] == "source"
                    and r["stratum"] == stratum and r["basin_id"] not in first_twenty][:5]]
    module.check_panel_sources(panel, other_twenty)
    export_source_subset(master, make_source_selection("twenty_b", other_twenty), tmp_path / "twenty_b")
    task_b = task_for_binding(tmp_path, tmp_path / "twenty_b/binding.json")
    hits_b, audit_b = agent._load_frozen_vector_experiences(task_b, agent._build_basin_regime_profile(task_b))
    assert len(hits_b) == 20 and not set(audit_b["selected_source_basin_ids"]).intersection(first_twenty)
    assert len(agent._hydrologic_memory_snapshots) == 6
    task_a = task_for_binding(tmp_path, tmp_path / "subsets/order_1_sources_020/binding.json")
    _, audit_a = agent._load_frozen_vector_experiences(task_a, agent._build_basin_regime_profile(task_a))
    assert set(audit_a["selected_source_basin_ids"]).issubset(first_twenty)
    assert len(agent._hydrologic_memory_snapshots) == 6
    plan["assignments"][0]["flow_seed"] = 999
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Prepared plan differs"):
        module.build_plan(plan_path, master, tmp_path / "changed_plan")
