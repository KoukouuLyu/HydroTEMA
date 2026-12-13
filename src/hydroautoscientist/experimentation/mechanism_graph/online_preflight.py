"""Reusable online G4/G5 preflight for bounded functional-action graphs."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

from hydroautoscientist.domain.mechanism_graph import FunctionalActionGraphSet
from hydroautoscientist.experimentation.mechanism_graph.candidate_preflight import (
    FunctionalActionCandidatePreflightAuditor,
)
from hydroautoscientist.experimentation.mechanism_graph.preflight import GraphPreflight
from hydroautoscientist.experimentation.mechanism_graph.runtime import (
    HydroGraphRuntimeFactory,
)
from hydroautoscientist.experimentation.mechanism_graph.validator import GraphValidator
from hydroautoscientist.experimentation.model_validator import NHModelValidator
from hydroautoscientist.experimentation.module_library import ModuleRegistry
from hydroautoscientist.experimentation.physical_target_scaler import (
    physical_target_scaler_scope,
)
from hydroautoscientist.search.contracts import DataActionContext


class FunctionalActionOnlinePreflight:
    """Run deterministic CPU scenarios without starting an NH training run."""

    def __init__(
        self,
        *,
        validator: GraphValidator,
        module_registry: ModuleRegistry,
    ):
        if not validator.module_gate_configured:
            raise ValueError("online preflight requires the strict M3 graph validator")
        self.validator = validator
        self.modules = module_registry

    def audit(
        self,
        graph_sets: Iterable[FunctionalActionGraphSet],
        *,
        data_context: DataActionContext,
        hidden_size: int,
        output_dir: Path,
    ) -> tuple[tuple[FunctionalActionGraphSet, ...], dict[str, Any]]:
        graph_sets = tuple(graph_sets)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        cfg, batches = build_preflight_context(
            data_context=data_context,
            hidden_size=hidden_size,
        )
        auditor = FunctionalActionCandidatePreflightAuditor(
            validator=self.validator,
            preflight=GraphPreflight(
                node_factory=HydroGraphRuntimeFactory(cfg, self.modules),
            ),
        )
        audited: list[FunctionalActionGraphSet] = []
        rows: list[dict[str, Any]] = []
        targets = list(cfg.target_variables)
        with physical_target_scaler_scope(
            targets,
            [0.0] * len(targets),
            [1.0] * len(targets),
            source="controlled_research_v1_online_preflight",
        ):
            for graph_set in graph_sets:
                family_dir = output_dir / _safe_name(graph_set.action_family)
                result = auditor.audit(
                    graph_set,
                    batches=batches,
                    output_dir=family_dir,
                )
                audited.append(result)
                rows.append(
                    {
                        "action_family": result.action_family,
                        "parent_graph_hash": result.parent_graph_hash,
                        "candidate_count": len(result.candidates),
                        "passed_count": sum(
                            item.preflight_status == "passed"
                            for item in result.candidates
                        ),
                        "failed_count": sum(
                            item.preflight_status == "failed"
                            for item in result.candidates
                        ),
                        "artifact_dir": family_dir.as_posix(),
                    }
                )
        summary = {
            "schema_version": 1,
            "stage": "controlled_research_v1_g4_g5",
            "status": (
                "passed"
                if rows and all(item["passed_count"] > 0 for item in rows)
                else "partial"
                if any(item["passed_count"] > 0 for item in rows)
                else "failed"
            ),
            "graph_set_count": len(graph_sets),
            "candidate_count": sum(item["candidate_count"] for item in rows),
            "passed_count": sum(item["passed_count"] for item in rows),
            "failed_count": sum(item["failed_count"] for item in rows),
            "scenario_count": len(batches),
            "training_run": 0,
            "new_epochs": 0,
            "metric_split": "none_cpu_preflight",
            "test_access": "forbidden",
            "rows": rows,
        }
        (output_dir / "online_preflight_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return tuple(audited), summary


def build_preflight_context(
    *,
    data_context: DataActionContext,
    hidden_size: int,
    training_config: dict[str, Any] | None = None,
) -> tuple[Any, Sequence[dict[str, Any]]]:
    """Build three deterministic NH-shaped hydrologic scenarios."""

    dynamic_inputs = list(data_context.dynamic_inputs)
    target_variables = list(data_context.target_variables)
    if not dynamic_inputs:
        raise ValueError("online preflight requires explicit dynamic inputs")
    if not target_variables:
        raise ValueError("online preflight requires explicit target variables")
    validator = NHModelValidator()
    validator._ensure_neuralhydrology_import_path()
    from neuralhydrology.utils.config import Config

    preflight_config = {
                "model": "controlled_research_v1_preflight",
                "head": "regression",
                "target_variables": target_variables,
                "dynamic_inputs": dynamic_inputs,
                "static_attributes": list(data_context.static_attributes),
                "hidden_size": max(1, int(hidden_size)),
                "initial_forget_bias": 3,
                "output_dropout": 0.0,
                "seq_length": 30,
                "batch_size": 2,
                "learning_rate": {0: 0.001},
                "epochs": 1,
            }
    if training_config is not None:
        preflight_config.update(deepcopy(training_config))
        # Keep real model dimensions and embeddings, with short CPU scenarios.
        preflight_config.update({"seq_length": 30, "batch_size": 2, "predict_last_n": 1})
        preflight_config.pop("config_path", None)
    cfg = Config(
        validator._build_preflight_config(preflight_config, None),
        dev_mode=True,
    )
    base_batch = validator._build_dummy_batch(cfg)
    batches: list[dict[str, Any]] = []
    for scenario in ("mixed_storm", "cold_accumulation", "dry_recession"):
        batch = deepcopy(base_batch)
        for index, (feature_name, tensor) in enumerate(
            batch["x_d"].items(),
            start=1,
        ):
            normalized = str(feature_name).strip().lower()
            values = _scenario_values(
                normalized,
                scenario=scenario,
                steps=tensor.shape[1],
                offset=index * 0.01,
            )
            tensor.copy_(values.reshape(1, -1, 1).expand_as(tensor))
        if "x_s" in batch and batch["x_s"].numel() > 0:
            batch["x_s"].copy_(
                torch.linspace(
                    0.1,
                    1.0,
                    steps=batch["x_s"].numel(),
                ).reshape(batch["x_s"].shape)
            )
        reference = next(iter(batch["x_d"].values()))
        batch["y"] = torch.linspace(
            0.1,
            1.0,
            steps=reference.shape[0] * int(cfg.seq_length) * len(target_variables),
        ).reshape(-1, int(cfg.seq_length), len(target_variables))
        batches.append(batch)
    return cfg, tuple(batches)


def _scenario_values(
    feature_name: str,
    *,
    scenario: str,
    steps: int,
    offset: float,
) -> torch.Tensor:
    if "tmax" in feature_name or "temperature_2m_max" in feature_name:
        bounds = {
            "mixed_storm": (-4.0, 8.0),
            "cold_accumulation": (-8.0, -2.0),
            "dry_recession": (5.0, 15.0),
        }[scenario]
    elif "tmin" in feature_name or "temperature_2m_min" in feature_name:
        bounds = {
            "mixed_storm": (-8.0, 4.0),
            "cold_accumulation": (-12.0, -5.0),
            "dry_recession": (1.0, 10.0),
        }[scenario]
    elif any(
        token in feature_name
        for token in ("prcp", "precip", "infiltration", "runoff", "inflow")
    ):
        bounds = {
            "mixed_storm": (20.0, 160.0),
            "cold_accumulation": (5.0, 30.0),
            "dry_recession": (0.0, 0.2),
        }[scenario]
    elif "pet" in feature_name or "evap" in feature_name:
        bounds = {
            "mixed_storm": (0.5, 4.0),
            "cold_accumulation": (0.0, 0.5),
            "dry_recession": (2.0, 6.0),
        }[scenario]
    else:
        bounds = (0.1 + offset, 1.0 + offset)
    return torch.linspace(*bounds, steps=steps)


def _safe_name(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in {"_", "-"} else "_"
        for character in str(value)
    ).strip("_") or "action"
