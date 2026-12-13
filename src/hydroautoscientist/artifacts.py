"""Artifact layout helpers for HydroAutoScientist outputs."""

from __future__ import annotations

import hashlib
import json
import platform
import socket
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from hydroautoscientist.experimentation.protocol import experiment_protocol_from_constraints


def _stable_json(payload: Any) -> str:
    return json.dumps(payload or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _runtime_provenance(task_workspace: Path) -> Dict[str, Any]:
    git_commit = None
    for candidate in [task_workspace, *task_workspace.parents]:
        if not (candidate / ".git").exists():
            continue
        try:
            completed = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=candidate,
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            git_commit = completed.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            git_commit = None
        break
    return {
        "git_commit": git_commit,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
    }


@dataclass(frozen=True)
class ArtifactPaths:
    """Canonical v2 artifact paths plus old-layout fallback readers."""

    task_workspace: Path
    workspace_root: Path

    @classmethod
    def for_task(cls, task_workspace: Path, workspace_root: Optional[Path] = None) -> "ArtifactPaths":
        task_workspace = Path(task_workspace)
        if workspace_root is None:
            if task_workspace.parent.name == "tasks":
                workspace_root = task_workspace.parent.parent
            else:
                workspace_root = task_workspace.parent
        return cls(task_workspace=task_workspace, workspace_root=Path(workspace_root))

    def manifest_path(self) -> Path:
        return self.task_workspace / "manifest.json"

    def state_dir(self) -> Path:
        return self.task_workspace / "state"

    def checkpoint_path(self) -> Path:
        return self.state_dir() / "workflow_checkpoint.json"

    def legacy_checkpoint_path(self) -> Path:
        return self.task_workspace / "workflow_checkpoint.json"

    def existing_checkpoint_path(self) -> Path:
        return self.checkpoint_path() if self.checkpoint_path().exists() else self.legacy_checkpoint_path()

    def search_tree_path(self) -> Path:
        return self.state_dir() / "search_tree.json"

    def legacy_search_tree_path(self) -> Path:
        return self.task_workspace / "search_tree.json"

    def existing_search_tree_path(self) -> Path:
        return self.search_tree_path() if self.search_tree_path().exists() else self.legacy_search_tree_path()

    def memory_dir(self) -> Path:
        return self.task_workspace / "memory"

    def experiences_path(self) -> Path:
        return self.memory_dir() / "experiences.jsonl"

    def legacy_experiences_path(self) -> Path:
        return self.task_workspace / "experiences.jsonl"

    def experiment_fingerprints_path(self) -> Path:
        return self.memory_dir() / "experiment_fingerprints.jsonl"

    def legacy_experiment_fingerprints_path(self) -> Path:
        return self.task_workspace / "experiment_fingerprints.jsonl"

    def proxy_full_pairs_path(self) -> Path:
        return self.memory_dir() / "proxy_full_pairs.jsonl"

    def legacy_proxy_full_pairs_path(self) -> Path:
        return self.task_workspace / "proxy_full_pairs.jsonl"

    def evidence_dir(self) -> Path:
        return self.task_workspace / "evidence"

    def candidate_experiences_path(self) -> Path:
        """Shadow candidates kept outside formal task and global memory."""

        return self.evidence_dir() / "candidate_experiences.jsonl"

    def controlled_test_schedules_path(self) -> Path:
        """Durable research-test schedules; never an executable queue by itself."""

        return self.evidence_dir() / "controlled_test_schedules.jsonl"

    def controlled_research_v1_state_path(self) -> Path:
        """Task-local resumable state for the bounded controlled-research loop."""

        return self.state_dir() / "controlled_research_v1.json"

    def memory_indexes_dir(self) -> Path:
        return self.memory_dir() / "indexes"

    def path_statistics_path(self) -> Path:
        return self.memory_indexes_dir() / "path_statistics.json"

    def retrieval_index_path(self) -> Path:
        return self.memory_indexes_dir() / "retrieval_index.json"

    def meta_learner_dir(self) -> Path:
        return self.task_workspace / "meta_learner"

    def meta_learner_records_path(self) -> Path:
        return self.meta_learner_dir() / "records.jsonl"

    def meta_learner_calibration_pairs_path(self) -> Path:
        return self.meta_learner_dir() / "calibration_pairs.jsonl"

    def reports_dir(self) -> Path:
        return self.task_workspace / "reports"

    def final_summary_path(self) -> Path:
        return self.reports_dir() / "final_summary.md"

    def iteration_details_path(self) -> Path:
        return self.reports_dir() / "iteration_details.md"

    def workflow_log_path(self) -> Path:
        return self.reports_dir() / "workflow_log.txt"

    def controlled_research_v1_report_path(self) -> Path:
        return self.reports_dir() / "controlled_research_v1.md"

    def debug_latest_dir(self) -> Path:
        return self.task_workspace / "debug" / "latest"

    def debug_latest_path(self, artifact_name: str) -> Path:
        return self.debug_latest_dir() / f"{artifact_name}.json"

    def architecture_design_path(self) -> Path:
        return self.debug_latest_dir() / "architecture_design.yaml"

    def llm_interactions_path(self) -> Path:
        return self.debug_latest_dir() / "llm_interactions.txt"

    def debug_iterations_dir(self) -> Path:
        return self.task_workspace / "debug" / "iterations"

    def debug_iteration_path(self, artifact_name: str, iteration: int) -> Path:
        return self.debug_iterations_dir() / f"{artifact_name}_iter_{int(iteration):03d}.json"

    def global_memory_dir(self) -> Path:
        return self.workspace_root / "memory"

    def global_meta_learner_dir(self) -> Path:
        return self.global_memory_dir() / "meta_learner"

    def global_meta_learner_records_path(self) -> Path:
        return self.global_meta_learner_dir() / "records.jsonl"

    def global_meta_learner_calibration_pairs_path(self) -> Path:
        return self.global_meta_learner_dir() / "calibration_pairs.jsonl"

    def architecture_search_space_cache_dir(self) -> Path:
        return self.workspace_root / "cache" / "architecture_search_space"


@dataclass(frozen=True)
class RetentionPolicy:
    """Output retention decisions for standard, minimal, and debug runs."""

    retention: str = "standard"
    write_iteration_debug: str = "latest"
    write_meta_learner_dataset: bool = True
    architecture_space_cache: bool = True
    manage_neuralhydrology_results: bool = False

    @classmethod
    def from_config(cls, config: Optional[Dict[str, Any]]) -> "RetentionPolicy":
        outputs = (config or {}).get("outputs") if isinstance(config, dict) else {}
        outputs = outputs if isinstance(outputs, dict) else {}
        retention = str(outputs.get("retention") or "standard").strip().lower()
        if retention not in {"minimal", "standard", "debug"}:
            retention = "standard"
        write_debug = str(outputs.get("write_iteration_debug") or "").strip().lower()
        if not write_debug:
            write_debug = "full" if retention == "debug" else ("none" if retention == "minimal" else "latest")
        if write_debug not in {"none", "latest", "full"}:
            write_debug = "latest"
        return cls(
            retention=retention,
            write_iteration_debug=write_debug,
            write_meta_learner_dataset=bool(outputs.get("write_meta_learner_dataset", True)),
            architecture_space_cache=bool(outputs.get("architecture_space_cache", True)),
            manage_neuralhydrology_results=bool(outputs.get("manage_neuralhydrology_results", False)),
        )

    def write_debug_artifact(
        self,
        paths: ArtifactPaths,
        artifact_name: str,
        payload: Dict[str, Any],
        *,
        iteration: int,
    ) -> Optional[Path]:
        if self.write_iteration_debug == "none":
            return None
        latest = _write_json(paths.debug_latest_path(artifact_name), payload)
        if self.write_iteration_debug == "full":
            _write_json(paths.debug_iteration_path(artifact_name, iteration), payload)
        return latest


@dataclass(frozen=True)
class ArchitectureSearchSpaceCacheEntry:
    cache_key: str
    json_path: Path
    markdown_path: Path


class ArchitectureSearchSpaceCache:
    """Content-addressed cache for static architecture search spaces."""

    # 与搜索空间生成逻辑版本绑定。提升版本会让旧缓存 key 全部失效、重新生成。
    # v2: 折叠 temporal_convolutional_network -> tcn（见 architecture_semantics.DATA_DRIVEN_BACKBONE_ALIASES），
    # 消除 hybrid/physics_guided 候选的 tcn 别名双生。
    BUILDER_VERSION = "tcn-dedup-v2"

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)

    def key_for(
        self,
        *,
        module_catalog_payload: Any,
        dataset_summary: Dict[str, Any],
        data_requirement_signature: Dict[str, Any],
    ) -> str:
        payload = {
            "builder_version": self.BUILDER_VERSION,
            "module_catalog": module_catalog_payload,
            "dataset_summary": dataset_summary or {},
            "data_requirement_signature": data_requirement_signature or {},
        }
        return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()[:20]

    def write(
        self,
        search_space: Dict[str, Any],
        *,
        module_catalog_payload: Any,
        dataset_summary: Dict[str, Any],
        data_requirement_signature: Dict[str, Any],
        markdown: Optional[str] = None,
    ) -> ArchitectureSearchSpaceCacheEntry:
        cache_key = self.key_for(
            module_catalog_payload=module_catalog_payload,
            dataset_summary=dataset_summary,
            data_requirement_signature=data_requirement_signature,
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.cache_dir / f"{cache_key}.json"
        markdown_path = self.cache_dir / f"{cache_key}.md"
        if not json_path.exists():
            _write_json(json_path, search_space)
        if markdown is not None and not markdown_path.exists():
            markdown_path.write_text(markdown, encoding="utf-8")
        return ArchitectureSearchSpaceCacheEntry(cache_key=cache_key, json_path=json_path, markdown_path=markdown_path)


def _relative_if_exists(path: Path, base: Path) -> Optional[str]:
    if not path.exists():
        return None
    try:
        return str(path.relative_to(base)).replace("\\", "/")
    except ValueError:
        return str(path)


def _experiment_summaries(task_workspace: Path) -> list[Dict[str, Any]]:
    experiments_dir = task_workspace / "experiments"
    if not experiments_dir.exists():
        return []
    summaries: list[Dict[str, Any]] = []
    for item in sorted(experiments_dir.iterdir(), key=lambda path: path.name):
        if not item.is_dir() or not item.name.startswith("exp_"):
            continue
        summaries.append(
            {
                "experiment_id": item.name,
                "has_results": (item / "results").exists(),
            }
        )
    return summaries


def write_task_manifest(
    task: Any,
    *,
    workspace_root: Optional[Path] = None,
    retention_policy: Optional[RetentionPolicy] = None,
) -> Dict[str, Any]:
    """Write a compact v2 manifest for task-level artifacts."""
    task_workspace = Path(task.workspace_path)
    from hydroautoscientist.workflow.task_identity import (
        assert_task_workspace_owner,
        requested_task_name,
    )

    task_id = str(getattr(task, "id", ""))
    assert_task_workspace_owner(task_workspace, task_id, allow_legacy=True)
    original_name = requested_task_name(task_workspace)
    paths = ArtifactPaths.for_task(task_workspace, workspace_root=workspace_root)
    policy = retention_policy or RetentionPolicy.from_config({})
    constraints = getattr(getattr(task, "config", None), "constraints", {}) or {}
    experiment_protocol = experiment_protocol_from_constraints(constraints)
    manifest = {
        "layout_version": 2,
        "generated_at": datetime.utcnow().isoformat(),
        "task": {
            "task_id": getattr(task, "id", ""),
            "task_name": getattr(task, "name", ""),
            "requested_name": original_name or getattr(task, "name", ""),
            "task_type": getattr(getattr(task, "config", None), "task_type", ""),
            "dataset": getattr(getattr(getattr(task, "config", None), "data_config", None), "dataset", None),
            "time_scale": getattr(getattr(task, "config", None), "time_scale", None),
        },
        "retention": asdict(policy),
        "runtime_provenance": _runtime_provenance(task_workspace),
        "experiment_protocol": experiment_protocol.to_dict(),
        "artifacts": {
            "task_config": _relative_if_exists(task_workspace / "task_config.yaml", task_workspace),
            "checkpoint": _relative_if_exists(paths.checkpoint_path(), task_workspace),
            "search_tree": _relative_if_exists(paths.search_tree_path(), task_workspace),
            "reports": {
                "final_summary": _relative_if_exists(paths.final_summary_path(), task_workspace),
                "iteration_details": _relative_if_exists(paths.iteration_details_path(), task_workspace),
                "workflow_log": _relative_if_exists(paths.workflow_log_path(), task_workspace),
                "value_guided_search_report": _relative_if_exists(paths.reports_dir() / "value_guided_search_report.md", task_workspace),
            },
            "memory": {
                "experiences": _relative_if_exists(paths.experiences_path(), task_workspace),
                "experiment_fingerprints": _relative_if_exists(paths.experiment_fingerprints_path(), task_workspace),
                "proxy_full_pairs": _relative_if_exists(paths.proxy_full_pairs_path(), task_workspace),
                "path_statistics": _relative_if_exists(paths.path_statistics_path(), task_workspace),
                "retrieval_index": _relative_if_exists(paths.retrieval_index_path(), task_workspace),
            },
            "meta_learner": {
                "records": _relative_if_exists(paths.meta_learner_records_path(), task_workspace),
                "calibration_pairs": _relative_if_exists(paths.meta_learner_calibration_pairs_path(), task_workspace),
            },
            "debug_latest": {
                "architecture_design": _relative_if_exists(paths.architecture_design_path(), task_workspace),
                "llm_interactions": _relative_if_exists(paths.llm_interactions_path(), task_workspace),
                "experiment_protocol_audit": _relative_if_exists(
                    paths.debug_latest_path("experiment_protocol_audit"),
                    task_workspace,
                ),
            },
            "architecture_search_space": {
                "cache_key": constraints.get("architecture_search_space_cache_key"),
                "json": constraints.get("architecture_search_space_path"),
                "markdown": constraints.get("architecture_search_space_report_path"),
            },
        },
        "experiments": _experiment_summaries(task_workspace),
    }
    _write_json(paths.manifest_path(), manifest)
    return manifest
