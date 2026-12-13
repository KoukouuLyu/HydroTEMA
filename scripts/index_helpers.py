#!/usr/bin/env python3
"""Build an auditable hydrologic-vector index beside raw experience memory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from ruamel.yaml import YAML

from hydroautoscientist.memory.experience_memory import derive_mechanism_arm
from hydroautoscientist.memory.hydrologic_vector import (
    HYDROLOGIC_VECTOR_COLUMNS,
    expected_outcome_semantics,
    validate_snapshot_outcome_semantics,
)


REMOTE_WORKSPACE_PREFIX = "/workspace/"
VECTOR_PREFIXES = ("CL", "PH", "HY")
OUTCOME_SEMANTICS = expected_outcome_semantics()
POSITIVE_FULL_NSE_FLOOR = float(OUTCOME_SEMANTICS["positive_nse_floor"])
VALIDATED_FULL_POSITIVE_LABEL = str(
    OUTCOME_SEMANTICS["full_run_positive_label"]
)
VALIDATED_FULL_NONPOSITIVE_LABEL = str(
    OUTCOME_SEMANTICS["full_run_nonpositive_label"]
)
VECTOR_SCHEMA = "basin_multiview_pca_v2_full14"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument(
        "--global-experiences",
        type=Path,
        default=Path("remote_results/workspace/memory/global_experiences.jsonl"),
    )
    parser.add_argument(
        "--task-root",
        type=Path,
        default=Path("remote_results/workspace/tasks"),
    )
    parser.add_argument(
        "--embedding",
        type=Path,
        default=Path("workspace/analysis/basin_clustering/basin_embedding.csv"),
    )
    parser.add_argument(
        "--workflow-memory",
        type=Path,
        default=Path(
            "remote_results/workspace/memory/"
            "runoff_prediction_caravan_daily_auto.jsonl"
        ),
    )
    parser.add_argument(
        "--basin-root",
        action="append",
        type=Path,
        dest="basin_roots",
        default=None,
        help=(
            "Repeatable basin-list root. Defaults to the archived legacy lists, "
            "remote_results, and workspace roots."
        ),
    )
    parser.add_argument(
        "--relabel-snapshot-manifest",
        type=Path,
        default=None,
        help=(
            "Migrate an immutable snapshot in place of rebuilding from task "
            "artifacts; vectors and source rows are preserved exactly."
        ),
    )
    parser.add_argument(
        "--snapshot-output-stem",
        default="hydrologic_memory_snapshot_outcome_v3",
    )
    parser.add_argument(
        "--mechanism-status",
        type=Path,
        default=Path("workspace/memory/mechanism_mapping_status.json"),
        help=(
            "Mechanism evidence ledger status (schema v2) used to annotate "
            "snapshot rows with verified/excluded mechanism mapping states."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("workspace/analysis/memory_vectorization"),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    output_dir = resolve_path(repo_root, args.output_dir)
    if args.relabel_snapshot_manifest is not None:
        audit = relabel_memory_snapshot(
            source_manifest_path=resolve_path(
                repo_root, args.relabel_snapshot_manifest
            ),
            output_dir=output_dir,
            output_stem=args.snapshot_output_stem,
        )
        print(json.dumps(audit["summary"], indent=2, ensure_ascii=False))
        print(f"Outputs written to {output_dir}")
        return 0
    basin_roots = [
        resolve_path(repo_root, path)
        for path in (
            args.basin_roots
            or [
                Path("workspace/analysis/memory_vectorization/legacy_basin_lists"),
                Path("remote_results/workspace/basins"),
                Path("workspace/basins"),
            ]
        )
    ]
    audit = build_memory_vector_index(
        repo_root=repo_root,
        global_path=resolve_path(repo_root, args.global_experiences),
        task_root=resolve_path(repo_root, args.task_root),
        embedding_path=resolve_path(repo_root, args.embedding),
        workflow_path=resolve_path(repo_root, args.workflow_memory),
        basin_roots=basin_roots,
        output_dir=output_dir,
        mechanism_status_path=resolve_path(repo_root, args.mechanism_status),
    )
    print(json.dumps(audit["summary"], indent=2, ensure_ascii=False))
    print(f"Outputs written to {output_dir}")
    return 0


def build_memory_vector_index(
    *,
    repo_root: Path,
    global_path: Path,
    task_root: Path,
    embedding_path: Path,
    workflow_path: Path,
    basin_roots: Sequence[Path],
    output_dir: Path,
    mechanism_status_path: Path | None = None,
) -> dict[str, Any]:
    for path in (global_path, task_root, embedding_path):
        if not path.exists():
            raise FileNotFoundError(path)
    mechanism_status = load_mechanism_status(mechanism_status_path)

    vector_columns, embeddings = load_embeddings(embedding_path)
    single_signature_map = {
        basin_signature([basin_id]): [basin_id]
        for basin_id in embeddings
    }
    basin_lists = discover_basin_lists(basin_roots)
    current_tasks = load_current_tasks(
        task_root=task_root,
        repo_root=repo_root,
        basin_roots=basin_roots,
    )
    for task in current_tasks.values():
        basin_ids = list(task.get("basin_ids") or [])
        if basin_ids:
            register_basin_list(
                basin_lists,
                basin_ids,
                source=str(task.get("basin_file_path") or "task_config"),
            )

    current_task_ids = set(current_tasks)
    remote_workspace = task_root.parent
    vector_rows: list[dict[str, Any]] = []
    unvectorized_rows: list[dict[str, Any]] = []
    task_stats: dict[str, Counter[str]] = defaultdict(Counter)
    task_names: dict[str, str] = {}
    counts: Counter[str] = Counter()
    resolution_counts: Counter[str] = Counter()
    provenance_counts: Counter[str] = Counter()
    stage_counts: Counter[str] = Counter()
    regime_counts: Counter[str] = Counter()
    seen_experience_ids: set[str] = set()
    seen_content_ids: set[str] = set()
    global_experience_ids: set[str] = set()
    global_evidence_ids: set[str] = set()
    global_fingerprints: set[str] = set()
    global_content_ids: set[str] = set()
    experience_by_content: dict[str, dict[str, Any]] = {}

    for line_number, experience in iter_jsonl(global_path):
        counts["global_experiences"] += 1
        experience_id = str(experience.get("experience_id") or f"line_{line_number:08d}")
        global_experience_ids.add(experience_id)
        if experience.get("evidence_id"):
            global_evidence_ids.add(str(experience["evidence_id"]))
        if experience.get("experiment_fingerprint"):
            global_fingerprints.add(str(experience["experiment_fingerprint"]))
        content_id = canonical_experience_identity(experience)
        global_content_ids.add(content_id)
        if experience_id in seen_experience_ids:
            counts["duplicate_experience_ids"] += 1
            continue
        seen_experience_ids.add(experience_id)

        task_id = str(experience.get("task_id") or "unknown")
        task_name = str(experience.get("task_name") or "unknown")
        task_names[task_id] = task_name
        is_current_task = task_id in current_task_ids
        counts[
            "raw_current_task_experiences"
            if is_current_task
            else "raw_legacy_task_experiences"
        ] += 1
        if content_id in seen_content_ids:
            counts["duplicate_content_experiences"] += 1
            continue
        seen_content_ids.add(content_id)
        experience_by_content[content_id] = experience
        counts["unique_experience_contents"] += 1
        counts["current_task_experiences" if is_current_task else "legacy_task_experiences"] += 1
        task_stats[task_id]["total"] += 1
        task_stats[task_id]["current_task"] = int(is_current_task)

        profile = (
            experience.get("basin_regime_profile")
            if isinstance(experience.get("basin_regime_profile"), dict)
            else {}
        )
        signature = str(profile.get("basin_signature") or "unknown")
        basin_count = safe_int(profile.get("basin_count"))
        regime = str(profile.get("regime_label") or "unknown")
        regime_counts[regime] += 1
        if isinstance(profile.get("continuous_basin_representation"), dict):
            counts["already_continuous"] += 1

        resolution = resolve_experience_vector(
            signature=signature,
            basin_count=basin_count,
            single_signature_map=single_signature_map,
            basin_lists=basin_lists,
            embeddings=embeddings,
        )
        resolution_counts[resolution["status"]] += 1
        stage = evidence_stage(experience)
        stage_counts[stage] += 1
        run_dir = str(experience.get("run_dir") or "")
        # The mirrored task root is authoritative only for the current task IDs.
        # A deleted legacy task can reuse the same task-name directory as a rerun,
        # so path existence alone must not validate its historical provenance.
        run_available = is_current_task and run_dir_exists(run_dir, remote_workspace)
        provenance = provenance_status(
            is_current_task=is_current_task,
            run_dir=run_dir,
            run_available=run_available,
        )
        provenance_counts[provenance] += 1
        task_stats[task_id]["run_dir_available"] += int(run_available)

        if resolution.get("vector") is None:
            counts["unvectorized_experiences"] += 1
            task_stats[task_id]["unvectorized"] += 1
            unvectorized_rows.append(
                {
                    "experience_id": experience_id,
                    "task_id": task_id,
                    "task_name": task_name,
                    "is_current_task": is_current_task,
                    "basin_signature": signature,
                    "basin_count": basin_count,
                    "regime_label": regime,
                    "reason": resolution["status"],
                    "basin_ids": ",".join(resolution.get("basin_ids") or []),
                    "missing_embedding_basins": ",".join(
                        resolution.get("missing_embedding_basins") or []
                    ),
                    "basin_list_sources": "|".join(resolution.get("sources") or []),
                }
            )
            continue

        counts["vectorized_experiences"] += 1
        counts[
            "vectorized_current_task_experiences"
            if is_current_task
            else "vectorized_legacy_task_experiences"
        ] += 1
        task_stats[task_id]["vectorized"] += 1
        vector = np.asarray(resolution["vector"], dtype=np.float32)
        architecture = architecture_summary(experience)
        metrics = metrics_for_experience(experience, stage)
        row: dict[str, Any] = {
            "experience_id": experience_id,
            "canonical_experience_hash": content_id,
            "source_line": line_number,
            "task_id": task_id,
            "task_name": task_name,
            "is_current_task": is_current_task,
            "memory_scope": "current_tasks" if is_current_task else "legacy_global",
            "basin_id": (resolution.get("basin_ids") or [""])[0]
            if len(resolution.get("basin_ids") or []) == 1
            else "",
            "basin_ids": ",".join(resolution.get("basin_ids") or []),
            "basin_count": basin_count,
            "basin_signature": signature,
            "vector_resolution": resolution["status"],
            "vector_schema": VECTOR_SCHEMA,
            "regime_label_for_audit_only": regime,
            "evidence_stage": stage,
            "execution_mode": str(experience.get("execution_mode") or "unknown"),
            "independent_sample": bool(experience.get("independent_sample", False)),
            "outcome_label": str(experience.get("outcome_label") or "unknown"),
            "nse": finite_number(metrics.get("NSE") or metrics.get("nse")),
            "run_dir": run_dir,
            "run_dir_available_in_snapshot": run_available,
            "provenance_status": provenance,
            "basin_list_sources": "|".join(resolution.get("sources") or []),
            **architecture,
        }
        row.update({name: float(value) for name, value in zip(vector_columns, vector)})
        row["mechanism_arm"] = derive_mechanism_arm(experience.get("architecture") or {})
        row["mapping_status"] = mechanism_mapping_status_for(
            basin_id=str((resolution.get("basin_ids") or [""])[0]),
            arm=str(row["mechanism_arm"] or ""),
            status=mechanism_status,
        )
        vector_rows.append(row)

    task_local = audit_task_local_experiences(
        task_root,
        global_experience_ids=global_experience_ids,
        global_evidence_ids=global_evidence_ids,
        global_fingerprints=global_fingerprints,
        global_content_ids=global_content_ids,
    )
    retrieval_safety: Counter[str] = Counter()
    for row in vector_rows:
        scope = str(row["memory_scope"])
        retrieval_safety[f"{scope}_vectorized"] += 1
        artifact_backed = (
            bool(row["independent_sample"])
            and bool(row["run_dir_available_in_snapshot"])
            and row["nse"] is not None
        )
        retrieval_safety[
            f"{scope}_artifact_backed_independent_with_nse"
            if artifact_backed
            else f"{scope}_not_artifact_backed"
        ] += 1
    snapshot_rows = [
        row
        for row in vector_rows
        if row["memory_scope"] == "current_tasks"
        and bool(row["independent_sample"])
        and bool(row["run_dir_available_in_snapshot"])
        and row["nse"] is not None
    ]
    normalization = vector_normalization(embeddings, vector_columns)
    source_experiences_sha = sha256_file(global_path)
    source_embedding_sha = sha256_file(embedding_path)
    selection_policy = {
        "memory_scope": "current_tasks",
        "require_current_task_id": True,
        "require_run_dir_available": True,
        "require_independent_sample": True,
        "require_nse": True,
        "legacy_records_included": False,
        "hard_cluster_labels_used_for_retrieval": False,
        "mechanism_ledger_version": mechanism_status.get("schema_version"),
        "outcome_label_policy": {
            "full_run_positive_label": VALIDATED_FULL_POSITIVE_LABEL,
            "full_run_nonpositive_label": VALIDATED_FULL_NONPOSITIVE_LABEL,
            "positive_nse_floor": POSITIVE_FULL_NSE_FLOOR,
            "proxy_labels_preserved_as_non_success_recommendations": True,
        },
    }
    snapshot_id = build_snapshot_id(
        vector_columns=vector_columns,
        source_experiences_sha=source_experiences_sha,
        source_embedding_sha=source_embedding_sha,
        selection_policy=selection_policy,
        rows=snapshot_rows,
    )

    task_coverage_rows = []
    for task_id in sorted(task_stats):
        stats = task_stats[task_id]
        task_coverage_rows.append(
            {
                "task_id": task_id,
                "task_name": task_names.get(task_id, "unknown"),
                "is_current_task": bool(stats.get("current_task")),
                "experience_count": stats.get("total", 0),
                "vectorized_count": stats.get("vectorized", 0),
                "unvectorized_count": stats.get("unvectorized", 0),
                "run_dir_available_count": stats.get("run_dir_available", 0),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    index_csv = output_dir / "hydrologic_experience_vector_index_v1.csv"
    index_npz = output_dir / "hydrologic_experience_vector_index_v1.npz"
    unvectorized_csv = output_dir / "unvectorized_experiences.csv"
    task_coverage_csv = output_dir / "task_memory_coverage.csv"
    snapshot_jsonl = output_dir / "hydrologic_memory_snapshot_v1.jsonl"
    snapshot_manifest_json = output_dir / "hydrologic_memory_snapshot_v1.manifest.json"
    audit_json = output_dir / "memory_vectorization_audit.json"

    vector_metadata_columns = [
        "experience_id", "canonical_experience_hash", "source_line", "task_id", "task_name", "is_current_task",
        "memory_scope", "basin_id", "basin_ids", "basin_count", "basin_signature",
        "vector_resolution", "vector_schema", "regime_label_for_audit_only",
        "evidence_stage", "execution_mode", "independent_sample", "outcome_label",
        "nse", "run_dir", "run_dir_available_in_snapshot", "provenance_status",
        "basin_list_sources", "architecture_family", "data_driven_backbone",
        "conceptual_module", "physics_formula", "coupling_strategy",
        "mechanism_arm", "mapping_status",
    ]
    write_csv(index_csv, vector_rows, [*vector_metadata_columns, *vector_columns])
    write_csv(
        unvectorized_csv,
        unvectorized_rows,
        [
            "experience_id", "task_id", "task_name", "is_current_task",
            "basin_signature", "basin_count", "regime_label", "reason",
            "basin_ids", "missing_embedding_basins", "basin_list_sources",
        ],
    )
    write_csv(
        task_coverage_csv,
        task_coverage_rows,
        [
            "task_id", "task_name", "is_current_task", "experience_count",
            "vectorized_count", "unvectorized_count", "run_dir_available_count",
        ],
    )
    write_npz(index_npz, vector_rows, vector_columns)
    write_memory_snapshot(
        snapshot_jsonl,
        rows=snapshot_rows,
        experience_by_content=experience_by_content,
        snapshot_id=snapshot_id,
        vector_columns=vector_columns,
    )
    snapshot_manifest = {
        "schema_version": 1,
        "snapshot_id": snapshot_id,
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "snapshot_file": snapshot_jsonl.name,
        "snapshot_sha256": sha256_file(snapshot_jsonl),
        "row_count": len(snapshot_rows),
        "source_task_count": len({row["task_id"] for row in snapshot_rows}),
        "vector_schema": VECTOR_SCHEMA,
        "vector_columns": list(vector_columns),
        "vector_dimension": len(vector_columns),
        "normalization": normalization,
        "distance_metric": "standardized_rms_euclidean_14d",
        "selection_policy": selection_policy,
        "outcome_semantics": OUTCOME_SEMANTICS,
        "source": {
            "global_experiences_sha256": source_experiences_sha,
            "embedding_sha256": source_embedding_sha,
        },
    }
    write_json(snapshot_manifest_json, snapshot_manifest)

    vectorized = counts.get("vectorized_experiences", 0)
    total = counts.get("unique_experience_contents", 0)
    audit = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "status": "derived_frozen_snapshot_available_for_explicit_runtime_use",
        "vector_schema": VECTOR_SCHEMA,
        "vector_columns": vector_columns,
        "vector_dimension": len(vector_columns),
        "source": {
            "global_experiences": str(global_path),
            "global_experiences_sha256": source_experiences_sha,
            "embedding": str(embedding_path),
            "embedding_sha256": source_embedding_sha,
            "workflow_memory": str(workflow_path),
            "workflow_memory_bytes": workflow_path.stat().st_size
            if workflow_path.exists() else None,
            "workflow_memory_parsed": False,
            "task_root": str(task_root),
            "basin_roots": [str(path) for path in basin_roots],
            "run_provenance_policy": "current_task_id_and_path_must_both_match",
        },
        "summary": {
            **dict(counts),
            "vector_coverage": round(vectorized / max(1, total), 6),
            "eligible_embedding_basins": len(embeddings),
            "current_tasks": len(current_tasks),
            "task_local_experiences": task_local["total"],
            "task_local_same_experience_id": task_local["same_experience_id"],
            "task_local_present_by_evidence_id": task_local["present_by_evidence_id"],
            "task_local_present_by_fingerprint": task_local["present_by_fingerprint"],
            "task_local_present_by_content": task_local["present_by_content"],
            "frozen_snapshot_experiences": len(snapshot_rows),
            "frozen_snapshot_id": snapshot_id,
        },
        "vector_resolution_counts": dict(resolution_counts),
        "provenance_counts": dict(provenance_counts),
        "evidence_stage_counts": dict(stage_counts),
        "regime_counts_for_audit_only": dict(regime_counts),
        "retrieval_safety": {
            "recommended_default_scope": (
                "current_tasks_artifact_backed_independent_with_nse"
            ),
            "legacy_policy": "quarantine_unless_artifact_backed",
            "counts": dict(retrieval_safety),
        },
        "task_local_global_identity": {
            **task_local,
            "dedupe_warning": (
                "Task-local and global copies have different experience_id values; "
                "deduplicate by canonical content or stable evidence identity."
            ),
        },
        "outputs": {
            "index_csv": str(index_csv),
            "index_npz": str(index_npz),
            "unvectorized_csv": str(unvectorized_csv),
            "task_coverage_csv": str(task_coverage_csv),
            "snapshot_jsonl": str(snapshot_jsonl),
            "snapshot_manifest": str(snapshot_manifest_json),
        },
    }
    write_json(audit_json, audit)
    return audit


def load_mechanism_status(
    path: Path | None,
) -> dict[str, Any]:
    """Load the mechanism evidence ledger status table (schema v2).

    Missing file or unknown schema degrades to an empty table so snapshot
    construction never fails because the ledger is unavailable.
    """
    if path is None or not path.exists():
        return {"schema_version": None, "pairings": {}, "group_pairings": {}, "basin_response_cluster": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"schema_version": None, "pairings": {}, "group_pairings": {}, "basin_response_cluster": {}}
    if not isinstance(payload, dict):
        return {"schema_version": None, "pairings": {}, "group_pairings": {}, "basin_response_cluster": {}}
    payload.setdefault("pairings", {})
    payload.setdefault("group_pairings", {})
    payload.setdefault("basin_response_cluster", {})
    return payload


def mechanism_mapping_status_for(
    *,
    basin_id: str,
    arm: str,
    status: dict[str, Any],
) -> str:
    """Resolve the strongest mechanism verification state for one basin-arm.

    Same-basin verification wins; response-cluster group verification is the
    fallback for basins without their own seed repeats. Unknown pairings stay
    ``candidate`` so retrieval never treats missing evidence as verified.
    """
    if not arm:
        return "candidate"
    pairings = status.get("pairings") or {}
    same_basin: list[dict[str, Any]] = []
    for value in pairings.values():
        if (
            str(value.get("basin_id") or "") == str(basin_id)
            and str(value.get("arm") or "") == arm
        ):
            same_basin.append(value)
    rank = {"verified": 3, "excluded": 2, "candidate": 1}
    best_same = max(
        same_basin,
        key=lambda item: rank.get(str(item.get("mapping_status") or "candidate"), 1),
        default=None,
    )
    if best_same is not None:
        label = str(best_same.get("mapping_status") or "candidate")
        if label == "verified":
            return "verified_same_basin"
        if label == "excluded":
            return "excluded_same_basin"
    basin_cluster = status.get("basin_response_cluster") or {}
    cluster = str(basin_cluster.get(str(basin_id)) or "").strip()
    if cluster:
        groups = [
            value
            for value in (status.get("group_pairings") or {}).values()
            if (
                str(value.get("arm") or "") == arm
                and str(value.get("response_cluster") or "") == cluster
            )
        ]
        best_group = max(
            groups,
            key=lambda item: rank.get(str(item.get("mapping_status") or "candidate"), 1),
            default=None,
        )
        if best_group is not None:
            label = str(best_group.get("mapping_status") or "candidate")
            if label == "verified":
                return "verified_group"
            if label == "excluded":
                return "excluded_group"
    return "candidate"


def load_embeddings(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        vector_columns = [
            name
            for name in fieldnames
            if name.startswith(VECTOR_PREFIXES)
            and name[len(name.rstrip("0123456789")) :].isdigit()
        ]
        rows = list(reader)
    if len(vector_columns) != 14:
        raise ValueError(f"Expected 14 CL/PH/HY embedding dimensions, found {vector_columns}")
    embeddings: dict[str, np.ndarray] = {}
    for row in rows:
        basin_id = str(row.get("basin_id") or "").strip()
        vector = np.asarray([float(row[name]) for name in vector_columns], dtype=np.float32)
        if basin_id and np.isfinite(vector).all():
            embeddings[basin_id] = vector
    if not embeddings:
        raise ValueError(f"No finite basin embeddings found in {path}")
    return vector_columns, embeddings


def discover_basin_lists(roots: Sequence[Path]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.txt")):
            basin_ids = read_basin_ids(path)
            if basin_ids:
                register_basin_list(result, basin_ids, source=str(path))
    return result


def register_basin_list(
    registry: dict[str, dict[str, Any]],
    basin_ids: Sequence[str],
    *,
    source: str,
) -> None:
    normalized = [str(item).strip() for item in basin_ids if str(item).strip()]
    signature = basin_signature(normalized)
    existing = registry.get(signature)
    if existing is not None and sorted(existing["basin_ids"]) != sorted(normalized):
        raise ValueError(f"Basin signature collision for {signature}: {source}")
    if existing is None:
        registry[signature] = {"basin_ids": normalized, "sources": []}
    if source not in registry[signature]["sources"]:
        registry[signature]["sources"].append(source)


def load_current_tasks(
    *,
    task_root: Path,
    repo_root: Path,
    basin_roots: Sequence[Path],
) -> dict[str, dict[str, Any]]:
    yaml = YAML(typ="safe")
    tasks: dict[str, dict[str, Any]] = {}
    workspace_roots = [repo_root, repo_root / "workspace", task_root.parent]
    workspace_roots.extend(path.parent for path in basin_roots)
    for task_dir in sorted(path for path in task_root.iterdir() if path.is_dir()):
        manifest_path = task_dir / "manifest.json"
        config_path = task_dir / "task_config.yaml"
        if not manifest_path.exists() or not config_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        task_meta = manifest.get("task") if isinstance(manifest.get("task"), dict) else {}
        config = yaml.load(config_path.read_text(encoding="utf-8")) or {}
        data_config = config.get("data_config") or config.get("data") or {}
        task_id = str(task_meta.get("task_id") or config.get("task_id") or "").strip()
        if not task_id:
            continue
        basin_file = Path(str(data_config.get("basin_file") or ""))
        resolved = resolve_existing_file(basin_file, workspace_roots)
        tasks[task_id] = {
            "task_name": str(task_meta.get("task_name") or config.get("task_name") or task_dir.name),
            "task_dir": str(task_dir),
            "basin_file": str(basin_file),
            "basin_file_path": str(resolved) if resolved else None,
            "basin_ids": read_basin_ids(resolved) if resolved else [],
        }
    return tasks


def resolve_experience_vector(
    *,
    signature: str,
    basin_count: int,
    single_signature_map: dict[str, list[str]],
    basin_lists: dict[str, dict[str, Any]],
    embeddings: dict[str, np.ndarray],
) -> dict[str, Any]:
    if signature in single_signature_map:
        basin_ids = single_signature_map[signature]
        return {
            "status": "single_basin_signature",
            "basin_ids": basin_ids,
            "sources": ["embedding_basin_id_signature"],
            "vector": embeddings[basin_ids[0]],
        }
    matched = basin_lists.get(signature)
    if matched is None:
        return {
            "status": "no_exact_basin_membership_list",
            "basin_ids": [],
            "sources": [],
            "vector": None,
        }
    basin_ids = list(matched["basin_ids"])
    if basin_count > 0 and len(basin_ids) != basin_count:
        return {
            "status": "basin_count_mismatch",
            "basin_ids": basin_ids,
            "sources": list(matched["sources"]),
            "vector": None,
        }
    missing = [basin_id for basin_id in basin_ids if basin_id not in embeddings]
    if missing:
        return {
            "status": "basin_members_missing_from_embedding",
            "basin_ids": basin_ids,
            "missing_embedding_basins": missing,
            "sources": list(matched["sources"]),
            "vector": None,
        }
    matrix = np.vstack([embeddings[basin_id] for basin_id in basin_ids])
    return {
        "status": "multi_basin_exact_centroid" if len(basin_ids) > 1 else "single_basin_list",
        "basin_ids": basin_ids,
        "sources": list(matched["sources"]),
        "vector": matrix.mean(axis=0),
    }


def audit_task_local_experiences(
    task_root: Path,
    *,
    global_experience_ids: set[str],
    global_evidence_ids: set[str],
    global_fingerprints: set[str],
    global_content_ids: set[str],
) -> dict[str, int]:
    total = 0
    matches: Counter[str] = Counter()
    for path in sorted(task_root.glob("*/memory/experiences.jsonl")):
        for _, item in iter_jsonl(path):
            total += 1
            if str(item.get("experience_id") or "") in global_experience_ids:
                matches["same_experience_id"] += 1
            if str(item.get("evidence_id") or "") in global_evidence_ids:
                matches["present_by_evidence_id"] += 1
            if str(item.get("experiment_fingerprint") or "") in global_fingerprints:
                matches["present_by_fingerprint"] += 1
            if canonical_experience_identity(item) in global_content_ids:
                matches["present_by_content"] += 1
    return {
        "total": total,
        "same_experience_id": matches["same_experience_id"],
        "present_by_evidence_id": matches["present_by_evidence_id"],
        "present_by_fingerprint": matches["present_by_fingerprint"],
        "present_by_content": matches["present_by_content"],
    }


def architecture_summary(experience: dict[str, Any]) -> dict[str, str]:
    architecture = experience.get("architecture")
    if not isinstance(architecture, dict):
        architecture = experience.get("architecture_signature") or {}
    body = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
    data_driven = body.get("data_driven_model") if isinstance(body.get("data_driven_model"), dict) else {}
    conceptual = body.get("conceptual_model") if isinstance(body.get("conceptual_model"), dict) else {}
    coupling = body.get("coupling") if isinstance(body.get("coupling"), dict) else {}
    return {
        "architecture_family": normalize_token(
            body.get("architecture_family") or body.get("architecture_type") or body.get("type")
        ),
        "data_driven_backbone": normalize_token(
            body.get("data_driven_backbone") or data_driven.get("model_type")
        ),
        "conceptual_module": normalize_token(
            body.get("conceptual_module") or conceptual.get("model_type")
        ),
        "physics_formula": normalize_token(body.get("physics_formula") or body.get("physics_module")),
        "coupling_strategy": normalize_token(
            body.get("coupling_strategy") or coupling.get("strategy")
        ),
    }


def evidence_stage(experience: dict[str, Any]) -> str:
    value = str(
        experience.get("budget_stage")
        or experience.get("evidence_stage")
        or experience.get("run_level")
        or "unknown"
    ).strip().lower()
    return {
        "proxy_5": "proxy_run",
        "extended_proxy_15": "extended_proxy",
        "full_evaluated": "full_run",
        "fine_tuned": "full_run",
    }.get(value, value)


def metrics_for_experience(experience: dict[str, Any], stage: str) -> dict[str, Any]:
    if stage == "full_run":
        candidates = [
            experience.get("final_outcome"),
            (experience.get("evaluation") or {}).get("metrics")
            if isinstance(experience.get("evaluation"), dict) else None,
            experience.get("metrics"),
        ]
    else:
        candidates = [
            experience.get("early_evidence"),
            experience.get("metric_snapshot"),
            experience.get("metrics"),
        ]
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate:
            return candidate
    return {}


def provenance_status(*, is_current_task: bool, run_dir: str, run_available: bool) -> str:
    scope = "current_task" if is_current_task else "legacy_task"
    if not run_dir:
        return f"{scope}_no_run_dir"
    return f"{scope}_run_available" if run_available else f"{scope}_run_missing"


def run_dir_exists(run_dir: str, remote_workspace: Path) -> bool:
    if not run_dir:
        return False
    if run_dir.startswith(REMOTE_WORKSPACE_PREFIX):
        return (remote_workspace / run_dir[len(REMOTE_WORKSPACE_PREFIX) :]).exists()
    path = Path(run_dir)
    return path.exists() if path.is_absolute() else False


def basin_signature(basin_ids: Iterable[str]) -> str:
    content = ",".join(sorted(str(item).strip() for item in basin_ids if str(item).strip()))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12] if content else "unknown"


def read_basin_ids(path: Path | None) -> list[str]:
    if path is None or not path.is_file():
        return []
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def resolve_existing_file(value: Path, roots: Sequence[Path]) -> Path | None:
    candidates = [value] if value.is_absolute() else [root / value for root in roots]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def iter_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                yield line_number, value


def vector_normalization(
    embeddings: dict[str, np.ndarray],
    vector_columns: Sequence[str],
) -> dict[str, dict[str, float]]:
    matrix = np.asarray(list(embeddings.values()), dtype=np.float64)
    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0)
    stds = np.where(stds > 1e-12, stds, 1.0)
    return {
        "mean": {
            column: round(float(value), 12)
            for column, value in zip(vector_columns, means)
        },
        "std": {
            column: round(float(value), 12)
            for column, value in zip(vector_columns, stds)
        },
        "population": "eligible_unique_basins",
        "population_count": int(matrix.shape[0]),
    }


def build_snapshot_id(
    *,
    vector_columns: Sequence[str],
    source_experiences_sha: str,
    source_embedding_sha: str,
    selection_policy: dict[str, Any],
    rows: Sequence[dict[str, Any]],
) -> str:
    basis = {
        "vector_schema": VECTOR_SCHEMA,
        "vector_columns": list(vector_columns),
        "source_experiences_sha256": source_experiences_sha,
        "source_embedding_sha256": source_embedding_sha,
        "selection_policy": selection_policy,
        "canonical_experience_hashes": sorted(
            str(row["canonical_experience_hash"]) for row in rows
        ),
    }
    payload = json.dumps(
        basis,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return "hydromem_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def relabel_memory_snapshot(
    *,
    source_manifest_path: Path,
    output_dir: Path,
    output_stem: str,
) -> dict[str, Any]:
    """Migrate outcome labels while preserving the exact frozen row population."""

    if not source_manifest_path.is_file():
        raise FileNotFoundError(source_manifest_path)
    source_manifest = json.loads(
        source_manifest_path.read_text(encoding="utf-8")
    )
    if not isinstance(source_manifest, dict):
        raise ValueError("source snapshot manifest must be a JSON object")
    source_file = str(source_manifest.get("snapshot_file") or "").strip()
    source_snapshot_path = source_manifest_path.parent / source_file
    if not source_file or not source_snapshot_path.is_file():
        raise FileNotFoundError(source_snapshot_path)
    source_sha = sha256_file(source_snapshot_path)
    expected_source_sha = str(
        source_manifest.get("snapshot_sha256") or ""
    ).strip()
    if source_sha != expected_source_sha:
        raise ValueError(
            "source memory snapshot checksum mismatch: "
            f"expected {expected_source_sha or 'missing'}, found {source_sha}"
        )
    if source_manifest.get("vector_schema") != VECTOR_SCHEMA:
        raise ValueError("source snapshot must use the full 14D vector schema")
    if tuple(source_manifest.get("vector_columns") or ()) != tuple(
        HYDROLOGIC_VECTOR_COLUMNS
    ):
        raise ValueError("source snapshot vector columns do not match full14")

    source_snapshot_id = str(
        source_manifest.get("snapshot_id") or ""
    ).strip()
    rows = [row for _, row in iter_jsonl(source_snapshot_path)]
    expected_count = int(source_manifest.get("row_count") or 0)
    if len(rows) != expected_count:
        raise ValueError(
            "source snapshot row-count mismatch: "
            f"expected {expected_count}, found {len(rows)}"
        )
    canonical_hashes = [
        str(row.get("canonical_experience_hash") or "").strip()
        for row in rows
    ]
    if (
        not all(canonical_hashes)
        or len(set(canonical_hashes)) != len(canonical_hashes)
    ):
        raise ValueError(
            "source snapshot canonical identities must be present and unique"
        )
    if any(
        str(row.get("snapshot_id") or "") != source_snapshot_id
        for row in rows
    ):
        raise ValueError("source snapshot contains a row with a mismatched id")

    selection_policy = dict(
        source_manifest.get("selection_policy") or {}
    )
    selection_policy["outcome_label_policy"] = {
        key: value
        for key, value in OUTCOME_SEMANTICS.items()
        if key not in {"version", "source_label_field"}
    }
    identity_payload = {
        "source_snapshot_id": source_snapshot_id,
        "source_snapshot_sha256": source_sha,
        "outcome_semantics": OUTCOME_SEMANTICS,
        "canonical_experience_hashes": sorted(canonical_hashes),
    }
    migrated_snapshot_id = "hydromem_" + hashlib.sha256(
        json.dumps(
            identity_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:20]

    source_labels: Counter[str] = Counter()
    migrated_labels: Counter[str] = Counter()
    changed = 0
    migrated_rows: list[dict[str, Any]] = []
    for row in rows:
        migrated = dict(row)
        experience = migrated.get("experience")
        if not isinstance(experience, dict):
            raise ValueError(
                "source snapshot row is missing its experience payload"
            )
        experience = dict(experience)
        source_label = str(experience.get("outcome_label") or "unknown")
        migrated_label = snapshot_outcome_label(experience)
        source_labels[source_label] += 1
        migrated_labels[migrated_label] += 1
        if migrated_label != source_label:
            changed += 1
            experience.setdefault("source_outcome_label", source_label)
            experience["outcome_label"] = migrated_label
        migrated["snapshot_id"] = migrated_snapshot_id
        migrated["experience"] = experience
        migrated_rows.append(migrated)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_dir / f"{output_stem}.jsonl"
    output_manifest = output_dir / f"{output_stem}.manifest.json"
    output_audit = output_dir / f"{output_stem}.relabel_audit.json"
    with output_jsonl.open("w", encoding="utf-8", newline="\n") as handle:
        for row in sorted(
            migrated_rows,
            key=lambda item: str(item["canonical_experience_hash"]),
        ):
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                )
                + "\n"
            )

    migrated_manifest = dict(source_manifest)
    migrated_manifest.update(
        {
            "snapshot_id": migrated_snapshot_id,
            "generated_at": datetime.now(timezone.utc)
            .replace(microsecond=0)
            .isoformat(),
            "snapshot_file": output_jsonl.name,
            "snapshot_sha256": sha256_file(output_jsonl),
            "selection_policy": selection_policy,
            "outcome_semantics": OUTCOME_SEMANTICS,
            "source": {
                **dict(source_manifest.get("source") or {}),
                "derived_from_snapshot_id": source_snapshot_id,
                "derived_from_snapshot_sha256": source_sha,
                "derivation": "outcome_label_semantic_alignment_only",
            },
        }
    )
    validate_snapshot_outcome_semantics(migrated_manifest)
    write_json(output_manifest, migrated_manifest)
    audit = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat(),
        "source_manifest": str(source_manifest_path),
        "output_manifest": str(output_manifest),
        "summary": {
            "source_snapshot_id": source_snapshot_id,
            "migrated_snapshot_id": migrated_snapshot_id,
            "row_count": len(migrated_rows),
            "changed_outcome_label_count": changed,
            "source_outcome_labels": dict(sorted(source_labels.items())),
            "migrated_outcome_labels": dict(sorted(migrated_labels.items())),
            "outcome_semantics_version": OUTCOME_SEMANTICS["version"],
        },
    }
    write_json(output_audit, audit)
    return audit


def write_memory_snapshot(
    path: Path,
    *,
    rows: Sequence[dict[str, Any]],
    experience_by_content: dict[str, dict[str, Any]],
    snapshot_id: str,
    vector_columns: Sequence[str],
) -> None:
    ordered = sorted(rows, key=lambda row: str(row["canonical_experience_hash"]))
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in ordered:
            content_hash = str(row["canonical_experience_hash"])
            experience = experience_by_content.get(content_hash)
            if not isinstance(experience, dict):
                raise ValueError(
                    f"Missing raw experience for canonical hash {content_hash}"
                )
            snapshot_experience = dict(experience)
            derived_label = snapshot_outcome_label(snapshot_experience)
            source_label = str(snapshot_experience.get("outcome_label") or "unknown")
            if derived_label != source_label:
                snapshot_experience["source_outcome_label"] = source_label
                snapshot_experience["outcome_label"] = derived_label

            payload = {
                "schema_version": 1,
                "snapshot_id": snapshot_id,
                "canonical_experience_hash": content_hash,
                "source_experience_id": row["experience_id"],
                "source_task_id": row["task_id"],
                "source_task_name": row["task_name"],
                "basin_ids": row["basin_ids"],
                "vector_schema": VECTOR_SCHEMA,
                "vector": {
                    column: float(row[column]) for column in vector_columns
                },
                "mechanism_arm": str(row.get("mechanism_arm") or ""),
                "mapping_status": str(row.get("mapping_status") or "candidate"),
                "experience": snapshot_experience,
            }
            handle.write(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                )
                + "\n"
            )


def snapshot_outcome_label(experience: dict[str, Any]) -> str:
    """Derive an evidence outcome without treating a next-step recommendation as success."""
    source_label = str(experience.get("outcome_label") or "unknown")
    if evidence_stage(experience) != "full_run":
        return source_label
    metrics = metrics_for_experience(experience, "full_run")
    raw_nse = metrics.get("NSE") if metrics.get("NSE") is not None else metrics.get("nse")
    nse = finite_number(raw_nse)
    if nse is None:
        return source_label
    return (
        VALIDATED_FULL_POSITIVE_LABEL
        if float(nse) >= POSITIVE_FULL_NSE_FLOOR
        else VALIDATED_FULL_NONPOSITIVE_LABEL
    )


def write_npz(path: Path, rows: Sequence[dict[str, Any]], vector_columns: Sequence[str]) -> None:
    matrix = np.asarray(
        [[float(row[column]) for column in vector_columns] for row in rows],
        dtype=np.float32,
    )
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        vectors=matrix,
        vector_columns=np.asarray(vector_columns),
        experience_ids=np.asarray([row["experience_id"] for row in rows]),
        task_ids=np.asarray([row["task_id"] for row in rows]),
        basin_ids=np.asarray([row["basin_ids"] for row in rows]),
        is_current_task=np.asarray([bool(row["is_current_task"]) for row in rows]),
    )
    temporary.replace(path)


def write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(root: Path, path: Path) -> Path:
    return path.expanduser().resolve() if path.is_absolute() else (root / path).resolve()


def safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def normalize_token(value: Any) -> str:
    text = str(value or "none").strip().lower().replace("-", "_")
    return text or "none"


def canonical_experience_identity(experience: dict[str, Any]) -> str:
    """Identify the same evidence copied into task-local and global stores."""
    volatile_fields = {
        "experience_id",
        "created_at",
        "canonical_experience_hash",
        "similarity",
        "vector_similarity",
        "hydrologic_vector_similarity",
        "hydrologic_vector_distance",
        "memory_retrieval",
    }
    stable = {
        key: value
        for key, value in experience.items()
        if key not in volatile_fields
    }
    payload = json.dumps(
        stable,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
