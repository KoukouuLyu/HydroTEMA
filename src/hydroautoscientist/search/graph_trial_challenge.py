"""Local measured references and falsifiable proposals for native graph search.

Reference loading/retention and the measured trial packet are common services.
The optional challenge changes Planner's comparison procedure, not the graph
space, training service, or final-retention metric. Claims concern the observed
training opportunity; a failed trial never rules out an architecture family.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def data_contract(data: dict) -> dict:
    return {key: value for key, value in data.items() if key != "basin_file"}


def load_local_reference(task: Any) -> dict:
    options = (task.config.constraints.get("graph_search") or {}).get("local_reference") or {}
    if not options:
        return {}
    raw = Path(options["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != options["sha256"]:
        raise ValueError("Local measured reference checksum changed")
    packet = json.loads(raw)
    if packet.get("schema_version") != 1 or packet.get("metric_split") != "validation":
        raise ValueError("Only declared validation reference packets are supported")
    if data_contract(task.config.data_config.model_dump(mode="json")) != packet["data_contract"]:
        raise ValueError("Local reference and task data contracts differ")
    if Path(task.config.data_config.basin_file).read_text().split() != packet["basins"]:
        raise ValueError("Local reference belongs to a different basin")
    if not packet.get("trials") or not packet.get("retained_result"):
        raise ValueError("Reference needs measured trials and a retained model")
    retained = packet["retained_result"]
    if not math.isfinite(float(retained["metrics"]["NSE"])) or retained.get("budget_stage") != "full_run":
        raise ValueError("Reference must have a finite full-stage validation result")
    if not Path(retained["model_path"]).is_file():
        raise ValueError("Measured reference checkpoint is unavailable")
    return packet


def reference_history_event(packet: dict) -> dict:
    result = deepcopy(packet["retained_result"])
    result.update(execution_mode="reused_evidence", independent_sample=False,
                  local_reference_source=packet["source"], local_reference_cost=packet["cost"])
    return {"iteration": 0, "agent": "experimenter", "action": "retain_measured_local_reference",
            "result": result}


def full_stage(attempt: dict) -> bool:
    return str(attempt.get("budget_stage") or attempt.get("run_level") or "").lower() in {
        "full", "full_run", "complete_run"}


def build_trial_packet(reference: dict, tree: dict) -> dict:
    """Expose actual graph identities/stages and evaluate earlier trial claims."""
    rows = []
    incumbent = {"evidence_id": reference["source"]["evidence_id"],
                 "NSE": float(reference["retained_result"]["metrics"]["NSE"]),
                 "model": reference["retained_result"].get("model_name"), "source": "local_reference"}
    claims = []
    for node_id, node in (tree.get("nodes") or {}).items():
        architecture = node.get("architecture") or {}
        graph = architecture.get("hydrograph_execution") or {}
        node_rows = []
        for attempt in node.get("training_attempts") or []:
            score = (attempt.get("metrics") or {}).get("NSE")
            if score is None or not math.isfinite(float(score)):
                continue
            row = {"evidence_id": f"local:{node_id}:{attempt.get('iteration')}", "node_id": node_id,
                   "candidate_id": graph.get("candidate_graph_id"), "graph_hash": graph.get("canonical_graph_hash"),
                   "modules": [item["module_id"] for item in (architecture.get("canonical_graph_ir") or {}).get("nodes", [])],
                   "iteration": attempt.get("iteration"), "NSE": float(score),
                   "metrics": attempt.get("metrics"), "budget_stage": attempt.get("budget_stage"),
                   "full_stage": full_stage(attempt), "parameters": attempt.get("training_parameters")}
            if attempt.get('imported_source'):
                # Already represented in reference_trials with its real source ID.
                continue
            rows.append(row)
            node_rows.append(row)
            if row["full_stage"] and row["NSE"] > incumbent["NSE"]:
                incumbent = {key: row[key] for key in ("evidence_id", "NSE", "candidate_id", "graph_hash")}
                incumbent["source"] = "current_task_full_trial"
        claim = graph.get("trial_challenge")
        if claim:
            eligible = [r for r in node_rows if r["full_stage"]]
            best = max((r["NSE"] for r in eligible), default=None)
            claims.append({"node_id": node_id, "claim": claim, "best_observed_full_NSE": best,
                           "outcome": "not_yet_full_stage" if best is None else (
                               "observed_improvement" if best > claim["incumbent_NSE"] else
                               "not_supported_by_observed_training"),
                           "boundary": "Only these parameter attempts and data; not a family exclusion or a physical-cause test."})
    return {"schema_version": 1, "reference_trials": [
                {k: v for k, v in row.items() if k != 'training_config'} for row in reference["trials"]],
            "source_graphs": {key: {'modules': [n['module_id'] for n in item['architecture']['canonical_graph_ir']['nodes']],
                'edges': item['architecture']['canonical_graph_ir']['edges'],
                'best_evidence_id': item.get('best_evidence_id')}
                for key, item in reference.get('portfolio_graphs', {}).items()},
            "reference_cost": reference["cost"], "incumbent": incumbent,
            "local_trials": rows, "previous_trial_claims": claims,
            "data_contract": reference["data_contract"],
            "comparison_boundary": "Validation checkpoint selection; short-stage scores are not final architecture quality."
            " Both policies can retain the identical measured local reference without retraining it."}


def shared_trial_prompt(packet: dict) -> str:
    return ("\nMeasured local reference and graph trials for this configured task:\n"
            + json.dumps(packet, ensure_ascii=False, default=str)
            + "\nUse actual local evidence when choosing the next graph. The reference is retained by "
            "the ordinary final-model selection. Its preparation cost is shared and reported. "
            "When source_graphs is present, these are prior same-basin observations, not new trials. "
            "Use both successful and failed configurations, and consider edits from several measured graphs. "
            "More mechanisms need not improve validation performance. Missing evidence is not a negative result.\n")


def challenge_prompt(candidate_count: int) -> str:
    count = min(3, candidate_count)
    return (
        "\nFor this proposal use an incumbent-relative trial comparison. Compare " + str(count) +
        " distinct legal candidate IDs before choosing one. For each, state (1) which measured "
        "reference or local trial supports or challenges it; (2) the concrete module/connection "
        "change and expected process response; (3) why the allocated architecture-adaptive training "
        "could exceed the retained full-stage validation NSE, and its main alternative explanation. "
        "Revise earlier unsupported claims when their module/connection and training context apply; "
        "do not generalize a failed parameter attempt to a whole family. Choose the most worthwhile "
        "trial, allowing uncertainty and exploration; do not force a mechanistic candidate. "
        "The measurable primary claim is that its best full-stage result under this task's "
        "training opportunity will exceed the incumbent at proposal time; otherwise that trial "
        "claim is unsupported. Process expectations are hypotheses until independently checked. "
        "Return ONLY JSON with candidate_id, rationale, and comparisons (exactly " + str(count) +
        " objects). Each object has candidate_id, evidence_ids (nonempty list of IDs from the "
        "measured packet), process_expectation, training_condition, alternative_explanation, "
        "and why_worth_trial. Use 'unknown' explicitly where evidence cannot predict a process. "
        "The selected candidate must be one of these comparisons."
    )


def validate_challenge(choice: dict, candidates: list[dict], packet: dict) -> dict:
    by_id = {row["candidate_id"] for row in candidates}
    comparisons = choice.get("comparisons")
    if not isinstance(comparisons, list) or len(comparisons) != min(3, len(by_id)):
        raise ValueError("Provide the requested distinct candidate comparisons")
    ids = [row["candidate_id"] for row in comparisons]
    if len(set(ids)) != len(ids) or not set(ids) <= by_id or choice["candidate_id"] not in ids:
        raise ValueError("Comparisons must contain distinct legal IDs and the chosen ID")
    evidence_ids = {row["evidence_id"] for row in packet["reference_trials"] + packet["local_trials"]}
    evidence_ids.add(packet["incumbent"]["evidence_id"])
    for row in comparisons:
        cited = row.get("evidence_ids")
        if not isinstance(cited, list) or not cited or not set(cited) <= evidence_ids:
            raise ValueError("Every comparison must cite actual measured evidence IDs")
        for field in ("process_expectation", "training_condition", "alternative_explanation", "why_worth_trial"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Comparison lacks {field}")
    return {"schema_version": 1, "incumbent_NSE": packet["incumbent"]["NSE"],
            "incumbent_evidence_id": packet["incumbent"]["evidence_id"],
            "selected_candidate_id": choice["candidate_id"], "comparisons": deepcopy(comparisons),
            "primary_claim": "best full-stage validation NSE under allocated training exceeds proposal-time incumbent",
            "falsifier": "best observed full-stage NSE <= proposal-time incumbent; no full trial means unresolved"}
