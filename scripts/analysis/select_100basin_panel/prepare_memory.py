"""Prepare source-list plans, frozen subsets and task configs; never train."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from hydroautoscientist.memory.source_selection import (
    bind_task_memory, canonical_source_ids, export_source_subset,
    make_source_selection, read_source_list, row_source_basin,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PANEL = ROOT / "experiments/paper/configs/panel.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_new(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def check_panel_sources(panel: dict, ids: list[str]) -> None:
    if not set(ids).issubset(canonical_source_ids(panel["source_basins"])):
        raise ValueError("Source list contains basins outside the frozen source panel")
    if set(ids).intersection(canonical_source_ids(panel["target_basins"])):
        raise ValueError("Sources and targets must be disjoint")
    strata = {row["basin_id"]: row["stratum"] for row in panel["records"]}
    counts = Counter(strata[basin] for basin in ids)
    if len(ids) % 4 or any(counts[stratum] != len(ids) // 4 for stratum in panel["strata"]):
        raise ValueError("Source lists must have equal counts in all four climate strata")


def _plan_payload(panel_path: Path, output: Path) -> dict:
    panel = read(panel_path)
    execution = panel["execution_design"]
    if (execution["active_source_orders"] != ["order_1"] or execution["flow_seeds"] != [91611]
            or execution["runs_per_setting"] != 1 or execution["second_run_scheduled"]):
        raise ValueError("This preparation is scoped to one source order and one run, seed 91611")
    if panel["experience_levels"] != [0, 20, 40, 60, 80, 100]:
        raise ValueError("Expected the prespecified 0/20/40/60/80/100 levels")
    targets = canonical_source_ids(panel["mechanism_target_basins"])
    if len(targets) != 20 or not set(targets).issubset(panel["target_basins"]):
        raise ValueError("Expected the fixed 20-target mechanism subset")
    selections = []
    previous = set()
    for count in panel["experience_levels"]:
        source_file = panel_path.parent / f"basin_lists/order_1/sources_{count:03d}.txt"
        ids = read_source_list(source_file)
        if ids != canonical_source_ids(panel["nested_source_sets"]["order_1"][str(count)]):
            raise ValueError("Source file and frozen panel disagree")
        if len(ids) != count or not previous.issubset(ids):
            raise ValueError("Source levels must be nested and have the specified count")
        check_panel_sources(panel, ids)
        selection = make_source_selection(f"order_1_sources_{count:03d}", ids)
        selection["source_list_file"] = os.path.relpath(source_file, output.parent)
        selections.append(selection)
        previous = set(ids)
    assignments = [
        {"id": f"{target}__seed91611__{selection['selection_id']}",
         "target_basin_id": target, "flow_seed": 91611, "run_index": 1,
         "selection_id": selection["selection_id"], "source_count": selection["source_count"],
         "reuse_main_has_full_result": selection["source_count"] == 100,
         "dispatch": False}
        for selection in selections for target in targets
    ]
    plan = {"schema_version": 1, "study_id": panel["study_id"],
            "status": "source_lists_prepared_master_memory_pending", "training_launch_ready": False,
            "training_started": False, "panel_file": os.path.relpath(panel_path, output.parent),
            "panel_sha256": hashlib.sha256(panel_path.read_bytes()).hexdigest(),
            "runs_per_setting": 1, "flow_seeds": [91611], "source_order_count": 1,
            "memory_top_k": 20, "memory_max_per_basin": 4,
            "auxiliary_external_history": "disabled", "selections": selections,
            "assignments": assignments, "workflow_count": len(assignments),
            "reused_main_workflows": 20, "incremental_workflows": 100,
            "remaining_before_training": ["collect_and_freeze_100_source_master",
                "prepare_native_timeseries_and_target_representations", "freeze_training_budgets_and_task_templates"]}
    return plan


def prepare_plan(panel_path: Path, output: Path) -> dict:
    plan = _plan_payload(panel_path, output)
    save_new(output, plan)
    return plan


def build_plan(plan_path: Path, master_manifest: Path, output: Path) -> dict:
    from hydroautoscientist.memory.hydrologic_vector import HydrologicMemorySnapshot

    plan = read(plan_path)
    panel_path = plan_path.parent / plan["panel_file"]
    if hashlib.sha256(panel_path.read_bytes()).hexdigest() != plan["panel_sha256"]:
        raise ValueError("Panel changed since source-list preparation; prepare a new plan")
    if plan != _plan_payload(panel_path, plan_path):
        raise ValueError("Prepared plan differs from the frozen panel, source lists or task assignments")
    panel = read(panel_path)
    parent = read(master_manifest)
    master = HydrologicMemorySnapshot(master_manifest, expected_snapshot_id=parent["snapshot_id"])
    if {row_source_basin(row) for row in master.rows} != set(panel["source_basins"]):
        raise ValueError("The master must cover exactly the frozen 100 source basins")
    # Validate all source files before creating any outputs.
    for selection in plan["selections"]:
        ids = read_source_list(plan_path.parent / selection["source_list_file"])
        if ids != selection["source_basin_ids"]:
            raise ValueError("Source list changed since preparation")
        check_panel_sources(panel, ids)
    if output.exists():
        raise FileExistsError(output)
    bindings = []
    for selection in plan["selections"]:
        definition = make_source_selection(selection["selection_id"], selection["source_basin_ids"])
        directory = output / selection["selection_id"]
        export_source_subset(master_manifest, definition, directory)
        bindings.append({"selection_id": selection["selection_id"],
                         "binding_file": str(directory.relative_to(output) / "binding.json")})
    result = {"schema_version": 1, "status": "memory_bindings_prepared",
              "training_launch_ready": False, "training_started": False, "bindings": bindings,
              "assignments": plan["assignments"],
              "note": "Memory bindings only. Use bind on fresh, finalized task templates; no dispatch performed."}
    save_new(output / "bindings.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Prepare the six source lists and 120 task assignments")
    plan.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    plan.add_argument("--output", type=Path, required=True)
    build = commands.add_parser("build", help="Export all six bindings from the completed 100-source master")
    build.add_argument("--plan", type=Path, required=True)
    build.add_argument("--master-manifest", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    subset = commands.add_parser("subset", help="Export another named source subset, e.g. a different set of 20")
    subset.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    subset.add_argument("--source-list", type=Path, required=True)
    subset.add_argument("--selection-id", required=True)
    subset.add_argument("--master-manifest", type=Path, help="Required for nonzero source lists")
    subset.add_argument("--output", type=Path, required=True)
    bind = commands.add_parser("bind", help="Write a fresh task YAML with its selected memory; do not run it")
    bind.add_argument("--binding", type=Path, required=True)
    bind.add_argument("--task-config", type=Path, required=True)
    bind.add_argument("--project-root", type=Path, default=ROOT)
    bind.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        result = prepare_plan(args.panel.resolve(), args.output.resolve())
    elif args.command == "build":
        result = build_plan(args.plan.resolve(), args.master_manifest.resolve(), args.output.resolve())
    elif args.command == "subset":
        ids = read_source_list(args.source_list)
        check_panel_sources(read(args.panel), ids)
        result = export_source_subset(args.master_manifest, make_source_selection(args.selection_id, ids), args.output)
    else:
        from ruamel.yaml import YAML

        yaml = YAML(typ="safe")
        result = bind_task_memory(yaml.load(args.task_config), args.binding, project_root=args.project_root)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            yaml.dump(result, stream)
    print(json.dumps({"command": args.command, "output": str(args.output),
                      "status": result.get("status", "task_config_prepared"), "training_started": False}))


if __name__ == "__main__":
    main()
