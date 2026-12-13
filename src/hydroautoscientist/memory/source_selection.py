"""Task-scoped CAMELS source lists and immutable subsets of frozen memory.

This module only prepares/validates evidence. It never runs training or an LLM.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


def canonical_basin_id(value: str) -> str:
    """Accept an eight-digit station ID or its CAMELS-prefixed equivalent."""
    if not isinstance(value, str) or not re.fullmatch(r"(?:camels_)?[0-9]{8}", value):
        raise ValueError(f"Expected an eight-digit CAMELS basin ID, got {value!r}")
    return value if value.startswith("camels_") else "camels_" + value


def canonical_source_ids(values: Sequence[str]) -> list[str]:
    if not isinstance(values, (list, tuple)):
        raise ValueError("Source basin IDs must be an explicit list")
    ids = [canonical_basin_id(value) for value in values]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source basin IDs")
    return sorted(ids)


def read_source_list(path: Path | str) -> list[str]:
    return canonical_source_ids([
        line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ])


def source_list_digest(ids: Sequence[str]) -> str:
    # Canonical ordering makes selection independent of text-file line order.
    return hashlib.sha256("".join(basin + "\n" for basin in canonical_source_ids(ids)).encode()).hexdigest()


def make_source_selection(selection_id: str, ids: Sequence[str]) -> dict[str, Any]:
    if not isinstance(selection_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", selection_id):
        raise ValueError("selection_id must contain only letters, digits, underscores or hyphens")
    sources = canonical_source_ids(ids)
    return {"schema_version": 1, "selection_id": selection_id,
            "source_basin_ids": sources, "source_count": len(sources),
            "source_list_sha256": source_list_digest(sources)}


def validate_source_selection(selection: Mapping[str, Any]) -> None:
    if not isinstance(selection, Mapping):
        raise ValueError("memory_source_selection must be a mapping")
    expected = make_source_selection(selection.get("selection_id"), selection.get("source_basin_ids"))
    if any(selection.get(key) != value for key, value in expected.items()):
        raise ValueError("memory_source_selection identity, source count or list checksum mismatch")


def row_source_basin(row: Mapping[str, Any]) -> str:
    """Require single-source records; do not silently attribute a pooled model."""
    value = row.get("basin_ids")
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return canonical_basin_id(value)


def validate_selected_snapshot(snapshot: Any, selection: Mapping[str, Any]) -> None:
    validate_source_selection(selection)
    if not selection["source_basin_ids"]:
        raise ValueError("Zero-source selection must disable historical memory")
    if snapshot.manifest.get("memory_source_selection") != dict(selection):
        raise ValueError("Memory snapshot does not match the task source selection")
    if selection.get("subset_snapshot_id") != snapshot.snapshot_id:
        raise ValueError("Source selection subset snapshot ID mismatch")
    for key in ("master_snapshot_id", "master_snapshot_sha256", "master_manifest_sha256"):
        if not selection.get(key):
            raise ValueError(f"Source selection requires {key}")
    actual = {row_source_basin(row) for row in snapshot.rows}
    if actual != set(selection["source_basin_ids"]):
        raise ValueError("Memory source coverage differs from the allowed basin list")


def validate_selection_channels(
    constraints: Mapping[str, Any], selection: Mapping[str, Any],
) -> None:
    """Prevent separately supplied history from bypassing the selected subset.

    Local graph trials remain available. Auxiliary *external* packets need a
    future explicit subset exporter; this study keeps those channels closed.
    """
    validate_source_selection(selection)
    graph = constraints.get("graph_search") or {}
    if (graph.get("graph_experience") or {}).get("source_path"):
        raise ValueError("Source-scoped memory excludes external graph_experience source_path")
    if (graph.get("historical_graph_cases") or {}).get("mode"):
        raise ValueError("Source-scoped memory excludes separate historical_graph_cases")


def export_source_subset(
    master_manifest: Path | str | None, selection: Mapping[str, Any], output_dir: Path | str,
) -> dict[str, Any]:
    """Copy eligible rows without refitting vectors or changing source evidence."""
    from hydroautoscientist.memory.hydrologic_vector import HydrologicMemorySnapshot, sha256_file

    validate_source_selection(selection)
    output = Path(output_dir)
    selected = deepcopy(dict(selection))
    sources = set(selected["source_basin_ids"])
    protocol: dict[str, Any] = {
        "historical_memory_mode": "disabled", "memory_scope": "task_local",
        "history_snapshot_id": "", "memory_snapshot_path": "",
        "intervention_snapshot_id": "", "intervention_snapshot_path": "",
        "memory_applicability": {}, "memory_top_k": 20, "memory_max_per_basin": 4,
        "memory_source_selection": selected,
    }
    rows = []
    manifest = None
    if sources:
        if master_manifest is None:
            raise ValueError("Nonzero source selections require a completed master manifest")
        parent_path = Path(master_manifest)
        parent = json.loads(parent_path.read_text(encoding="utf-8"))
        master = HydrologicMemorySnapshot(parent_path, expected_snapshot_id=parent["snapshot_id"])
        available = {row_source_basin(row) for row in master.rows}
        if not sources.issubset(available):
            raise ValueError(f"Requested sources have no records in the master: {sorted(sources - available)}")
        selected.update(master_snapshot_id=master.snapshot_id,
                        master_snapshot_sha256=master.manifest["snapshot_sha256"],
                        master_manifest_sha256=sha256_file(parent_path))
        identity = json.dumps(selected, sort_keys=True, separators=(",", ":"))
        snapshot_id = "hydromem_sources_" + hashlib.sha256(identity.encode()).hexdigest()[:24]
        selected["subset_snapshot_id"] = snapshot_id
        for old in master.rows:
            basin = row_source_basin(old)
            if basin in sources:
                rows.append({**deepcopy(old), "snapshot_id": snapshot_id, "basin_ids": basin})
        # Inherit only contracts, not full-library aggregate outcomes/statistics.
        manifest = {key: deepcopy(master.manifest[key]) for key in (
            "schema_version", "vector_schema", "vector_columns", "normalization",
            "outcome_semantics", "selection_policy",
        ) if key in master.manifest}
        manifest.update(snapshot_id=snapshot_id, snapshot_file="snapshot.jsonl", row_count=len(rows),
                        source_task_count=len({row.get("source_task_id") for row in rows}),
                        memory_source_selection=selected,
                        source={"derived_from_snapshot_id": master.snapshot_id,
                                "derived_from_snapshot_sha256": master.manifest["snapshot_sha256"],
                                "projection_sha256": (master.manifest.get("source") or {}).get("projection_sha256"),
                                "derivation": "Source-list subset; evidence, vectors and normalization unchanged."})
        protocol.update(historical_memory_mode="advisory", memory_scope="frozen_vector",
                        history_snapshot_id=snapshot_id, memory_snapshot_path="snapshot.manifest.json")
    # Refuse replacement, including interrupted or previously frozen exports.
    output.mkdir(parents=True, exist_ok=False)
    if manifest is not None:
        snapshot_file = output / "snapshot.jsonl"
        # Legacy source outcomes can contain NaN; retain their original meaning.
        snapshot_file.write_text("".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
                                         for row in rows), encoding="utf-8")
        manifest["snapshot_sha256"] = sha256_file(snapshot_file)
        _save(output / "snapshot.manifest.json", manifest)
        snapshot = HydrologicMemorySnapshot(output / "snapshot.manifest.json",
                                            expected_snapshot_id=manifest["snapshot_id"])
        validate_selected_snapshot(snapshot, selected)
    binding = {"schema_version": 1, "status": "memory_binding_ready", "training_started": False,
               "path_base": "binding_file_parent", "protocol": protocol}
    _save(output / "binding.json", binding)
    return binding


def bind_task_memory(
    task_config: Mapping[str, Any], binding_path: Path | str, *, project_root: Path | str,
) -> dict[str, Any]:
    """Merge a prepared binding into a fresh task config; never execute the task."""
    from hydroautoscientist.experimentation.protocol import experiment_protocol_from_constraints
    from hydroautoscientist.memory.hydrologic_vector import HydrologicMemorySnapshot

    path = Path(binding_path).resolve()
    binding = json.loads(path.read_text(encoding="utf-8"))
    if binding.get("status") != "memory_binding_ready" or binding.get("path_base") != "binding_file_parent":
        raise ValueError("Expected a completed memory binding")
    memory_protocol = deepcopy(binding["protocol"])
    selection = memory_protocol["memory_source_selection"]
    validate_source_selection(selection)
    if memory_protocol["memory_snapshot_path"]:
        manifest_path = (path.parent / memory_protocol["memory_snapshot_path"]).resolve()
        snapshot = HydrologicMemorySnapshot(manifest_path, expected_snapshot_id=memory_protocol["history_snapshot_id"])
        validate_selected_snapshot(snapshot, selection)
        memory_protocol["memory_snapshot_path"] = str(manifest_path.relative_to(Path(project_root).resolve()))
    config = deepcopy(dict(task_config))
    constraints = config.setdefault("constraints", {})
    # Only bind clean templates. Resumed task packets may contain another scope.
    stale = {"memory_evidence_packet", "memory_snapshot_retrieval", "historical_graph_case_context",
             "graph_experience_context", "graph_relation_experience"}.intersection(constraints)
    if stale:
        raise ValueError(f"Bind a fresh task template, not cached task context: {sorted(stale)}")
    target = (constraints.get("basin_representation") or {}).get("basin_id")
    if target and canonical_basin_id(target) in selection["source_basin_ids"]:
        raise ValueError("Target basin overlaps historical sources")
    for key in memory_protocol:
        constraints.pop(key, None)
    constraints.setdefault("experiment_protocol", {}).update(memory_protocol)
    experiment_protocol_from_constraints(constraints, strict=True)
    return config


def _save(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
