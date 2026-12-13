"""Promote static functional-action graph sets with auditable G4/G5 evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from hydroautoscientist.domain.mechanism_graph import FunctionalActionGraphSet
from hydroautoscientist.experimentation.mechanism_graph.compiler import (
    HydroGraphCompiler,
)
from hydroautoscientist.experimentation.mechanism_graph.mutations import (
    graph_from_canonical,
)
from hydroautoscientist.experimentation.mechanism_graph.preflight import GraphPreflight
from hydroautoscientist.experimentation.mechanism_graph.validator import GraphValidator


class FunctionalActionCandidatePreflightAuditor:
    """Run CPU forward/backward for every candidate and retain every failure."""

    def __init__(
        self,
        *,
        validator: GraphValidator,
        preflight: GraphPreflight,
    ):
        if not validator.module_gate_configured:
            raise ValueError("Candidate preflight requires a strict implementation-lineage gate")
        self.validator = validator
        self.compiler = HydroGraphCompiler(validator)
        self.preflight = preflight

    def audit(
        self,
        graph_set: FunctionalActionGraphSet,
        *,
        batches: Sequence[Any],
        output_dir: Path,
    ) -> FunctionalActionGraphSet:
        if not batches:
            raise ValueError("Candidate preflight requires at least one CPU batch")
        output_dir = Path(output_dir)
        report_dir = output_dir / "preflight_reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        audited = []
        for candidate in graph_set.candidates:
            relative_ref = f"preflight_reports/{candidate.candidate_graph_id}.json"
            report_path = output_dir / relative_ref
            try:
                graph = graph_from_canonical(candidate.graph)
                self.validator.require_valid(graph)
                plan = self.compiler.compile(graph)
                report = self.preflight.run_scenarios(plan, list(batches))
                payload = report.model_dump(mode="json")
                status = report.status
            except Exception as exc:
                status = "failed"
                payload = {
                    "status": "failed",
                    "canonical_graph_hash": candidate.graph.canonical_graph_hash,
                    "checked_gates": ["G4", "G5"],
                    "issues": [
                        {
                            "gate": "G4",
                            "code": "preflight_setup_failed",
                            "message": f"{type(exc).__name__}: {exc}",
                        }
                    ],
                }
            report_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            audited.append(
                candidate.model_copy(
                    update={
                        "preflight_status": status,
                        "preflight_evidence_ref": relative_ref,
                    }
                )
            )
        result = graph_set.model_copy(update={"candidates": audited})
        (output_dir / "functional_action_graph_set.json").write_text(
            json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        summary = {
            "schema_version": 1,
            "action_family": graph_set.action_family,
            "parent_graph_hash": graph_set.parent_graph_hash,
            "candidate_count": len(audited),
            "passed_count": sum(item.preflight_status == "passed" for item in audited),
            "failed_count": sum(item.preflight_status == "failed" for item in audited),
            "training_run": 0,
            "new_epochs": 0,
            "sealed_test_used": False,
        }
        (output_dir / "preflight_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return result
