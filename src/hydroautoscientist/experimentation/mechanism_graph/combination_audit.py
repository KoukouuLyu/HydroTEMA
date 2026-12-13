"""Declared legacy-coupling combination matrix for E5 preparation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from hydroautoscientist.experimentation.mechanism_graph.canonical import (
    canonicalize_graph,
)
from hydroautoscientist.experimentation.mechanism_graph.compiler import (
    HydroGraphCompiler,
)
from hydroautoscientist.experimentation.mechanism_graph.legacy import (
    LegacyArchitectureToHydroGraph,
)
from hydroautoscientist.experimentation.mechanism_graph.preflight import GraphPreflight
from hydroautoscientist.experimentation.mechanism_graph.validator import GraphValidator
from hydroautoscientist.experimentation.module_library import ModuleRegistry, ModuleSpec


class DeclaredCouplingCombinationAuditor:
    """Audit each active, runtime-declared legacy coupling combination separately."""

    MODULE_TYPES = ("data_driven", "conceptual", "physics", "coupling_template")

    def __init__(
        self,
        *,
        module_registry: Optional[ModuleRegistry] = None,
        validator: Optional[GraphValidator] = None,
    ):
        self.modules = module_registry or ModuleRegistry()
        self.validator = validator or GraphValidator()
        self.translator = LegacyArchitectureToHydroGraph(self.modules)
        self.compiler = HydroGraphCompiler(validator=self.validator)

    def audit(
        self,
        *,
        preflight: Optional[GraphPreflight] = None,
        batch: Any = None,
    ) -> dict[str, Any]:
        if preflight is not None and batch is None:
            raise ValueError("A batch is required when combination preflight is requested")
        candidates = self._declared_candidates()
        rows = [
            self._audit_candidate(candidate, preflight=preflight, batch=batch)
            for candidate in candidates
            if candidate.get("coupling_strategy")
        ]
        status_counts = Counter(row["status"] for row in rows)
        strategy_counts = Counter(row["coupling_strategy"] for row in rows)
        supported_count = len(rows) - status_counts.get("excluded", 0)
        return {
            "schema_version": 1,
            "scope": "active_runtime_declared_legacy_couplings",
            "summary": {
                "combination_count": len(rows),
                "supported_count": supported_count,
                "excluded_count": status_counts.get("excluded", 0),
                "status_counts": dict(sorted(status_counts.items())),
                "strategy_counts": dict(sorted(strategy_counts.items())),
                "all_passed": bool(rows) and status_counts.get("passed", 0) == len(rows),
                "all_supported_passed": (
                    supported_count > 0
                    and status_counts.get("passed", 0) == supported_count
                    and status_counts.get("failed", 0) == 0
                ),
                "preflight_requested": preflight is not None,
            },
            "rows": rows,
        }

    def write(self, result: dict[str, Any], path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _declared_candidates(self) -> list[dict[str, Any]]:
        available_by_type: dict[str, list[ModuleSpec]] = {}
        for module_type in self.MODULE_TYPES:
            available_by_type[module_type] = [
                module
                for module in self.modules.list_modules(module_type)
                if self.modules.module_new_experiment_issue(module) is None
                and self.modules._module_runtime_support_issue(module) is None
            ]
        # This is the same deterministic contract enumerator used by the
        # public dataset-conditioned search-space builder, but without binding
        # the matrix to one basin dataset's available variables.
        return self.modules._build_available_architecture_candidates(available_by_type)

    def _audit_candidate(
        self,
        candidate: dict[str, Any],
        *,
        preflight: Optional[GraphPreflight],
        batch: Any,
    ) -> dict[str, Any]:
        module_plan = self._module_plan(candidate)
        row = {
            "candidate_id": candidate["candidate_id"],
            "coupling_strategy": candidate["coupling_strategy"],
            "selected_module_ids": list(candidate.get("selected_module_ids") or []),
            "canonical_graph_hash": None,
            "static_status": "not_run",
            "preflight_status": "not_run",
            "status": "failed",
            "issues": [],
        }
        try:
            graph = self.translator.translate(
                self._architecture(candidate),
                module_plan=module_plan,
            )
            validation = self.validator.validate(graph)
            if not validation.passed:
                excluded = bool(validation.issues) and all(
                    issue.code == "graph_combination_excluded"
                    for issue in validation.issues
                )
                row["static_status"] = "excluded" if excluded else "failed"
                row["status"] = "excluded" if excluded else "failed"
                row["issues"] = [
                    {
                        "stage": "compatibility" if excluded else "static",
                        "gate": issue.gate,
                        "code": issue.code,
                        "message": issue.message,
                    }
                    for issue in validation.issues
                ]
                return row
            canonical = canonicalize_graph(graph)
            plan = self.compiler.compile_canonical(canonical)
            row["canonical_graph_hash"] = canonical.canonical_graph_hash
            row["static_status"] = "passed"
            if preflight is None:
                row["status"] = "passed"
                return row
            report = (
                preflight.run_scenarios(plan, batch)
                if isinstance(batch, (list, tuple))
                else preflight.run(plan, batch)
            )
            row["preflight_status"] = report.status
            row["status"] = report.status
            row["issues"] = [
                {
                    "stage": "preflight",
                    "gate": issue.gate,
                    "code": issue.code,
                    "message": issue.message,
                }
                for issue in report.issues
            ]
            return row
        except Exception as exc:
            row["issues"].append(
                {
                    "stage": "construction",
                    "code": type(exc).__name__,
                    "message": str(exc),
                }
            )
            return row

    def _module_plan(self, candidate: dict[str, Any]) -> dict[str, Any]:
        selected: dict[str, str] = {}
        key_by_type = {
            "data_driven": "selected_data_driven_module",
            "conceptual": "selected_conceptual_module",
            "physics": "selected_physics_module",
            "coupling_template": "selected_coupling_template",
        }
        for module_id in candidate.get("selected_module_ids") or []:
            module = self.modules.get_module(str(module_id))
            if module is not None and module.module_type in key_by_type:
                selected[key_by_type[module.module_type]] = module.module_id
        selected["selected_module_ids"] = list(candidate.get("selected_module_ids") or [])
        selected["coupling_strategy"] = str(candidate.get("coupling_strategy") or "")
        return selected

    @staticmethod
    def _architecture(candidate: dict[str, Any]) -> dict[str, Any]:
        architecture = {
            "architecture_type": candidate.get("architecture_family"),
            "data_driven_model": {
                "model_type": candidate.get("data_driven_backbone"),
                "hidden_size": 16,
            },
            "coupling": {
                "strategy": candidate.get("coupling_strategy"),
                "constraint_type": candidate.get("coupling_constraint_type"),
            },
        }
        if candidate.get("conceptual_module"):
            architecture["conceptual_model"] = {
                "model_type": candidate["conceptual_module"]
            }
        if candidate.get("physics_module"):
            architecture["physics_module"] = {
                "module_type": candidate["physics_module"]
            }
        return architecture
