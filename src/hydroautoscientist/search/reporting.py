"""Markdown report generation for value-guided search."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from hydroautoscientist.artifacts import ArtifactPaths
from hydroautoscientist.search.bandit import BanditSearchState


def write_value_guided_search_report(
    task_workspace: Path,
    *,
    search_tree: Dict[str, Any],
    planner_outputs: Optional[List[Dict[str, Any]]] = None,
    evidence_outputs: Optional[List[Dict[str, Any]]] = None,
    value_outputs: Optional[List[Dict[str, Any]]] = None,
    memory_path: Optional[str] = None,
) -> Path:
    """Write a compact value-guided search report in the task reports folder."""
    reports_dir = Path(task_workspace) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "value_guided_search_report.md"
    nodes = list((search_tree or {}).get("nodes", {}).values())
    planner_outputs = _merge_saved_outputs(
        Path(task_workspace),
        "planner_policy_prior_iter_*.json",
        planner_outputs or [],
    )
    state_outputs = _merge_saved_outputs(
        Path(task_workspace),
        "search_state_iter_*.json",
        [],
    )
    evidence_outputs = _merge_saved_outputs(
        Path(task_workspace),
        "experimenter_evidence_iter_*.json",
        evidence_outputs or [],
    )
    value_outputs = _merge_saved_outputs(
        Path(task_workspace),
        "evaluator_value_iter_*.json",
        value_outputs or [],
    )
    priority_decision_outputs = _merge_saved_outputs(
        Path(task_workspace),
        "value_guided_priority_decision_iter_*.json",
        [],
    )
    root_node = (search_tree or {}).get("nodes", {}).get((search_tree or {}).get("root_id") or "root") or {}
    value_by_iteration = {
        int(value.get("iteration") or 0): value
        for value in value_outputs
        if isinstance(value, dict)
    }

    lines = [
        "# Value-Guided Search Report",
        "",
        "## 1. Search Tree Overview",
        "",
        f"- nodes: `{len(nodes)}`",
        f"- active_node: `{(search_tree or {}).get('active_node_id') or '-'}`",
        f"- best_node: `{(search_tree or {}).get('best_node_id') or '-'}`",
        f"- best_metric_node: `{(search_tree or {}).get('best_metric_node_id') or '-'}`",
        f"- best_value_node: `{(search_tree or {}).get('best_value_node_id') or '-'}`",
        f"- root_value: `{root_node.get('value_score')}`",
        f"- root_visits: `{root_node.get('visit_count', 0)}`",
        f"- root_proxy_sweep_completed: `{(search_tree or {}).get('root_proxy_sweep_completed', '-')}`",
        "",
        "## 2. State Records",
        "",
    ]
    if state_outputs:
        for state in state_outputs:
            state_path = f"debug/iterations/search_state_iter_{int(state.get('iteration') or 0):03d}.json"
            lines.append(
                f"- `{state_path}` state=`{state.get('state_id') or '-'}` "
                f"path=`{state.get('path_id') or '-'}` metrics=`{state.get('latest_metrics') or {}}`"
            )
    else:
        lines.append("- No search state artifacts recorded.")
    lines.extend([
        "",
        "## 3. Iteration Records",
        "",
    ])
    if not value_outputs and not planner_outputs and not evidence_outputs:
        lines.append("No value-guided iteration records were written yet.")
    for output in planner_outputs:
        actions = output.get("candidate_actions") or []
        lines.extend([
            f"### Planner Iteration {output.get('iteration', '-')}",
            "",
            f"- state_id: `{output.get('state_id', '-')}`",
            f"- selected_default_action: `{output.get('selected_default_action', '-')}`",
            f"- candidate_action_source: `{output.get('candidate_action_source', '-')}`",
            "- candidate_actions:",
        ])
        for action in actions:
            lines.append(
                f"  - `{action.get('action_id')}` {action.get('action_type')} "
                f"prior=`{action.get('policy_prior')}` target=`{action.get('target_component')}` "
                f"risk=`{action.get('risk', '-')}`"
            )
        hypotheses = output.get("architecture_hypotheses") or []
        if hypotheses:
            lines.append("- architecture_hypotheses:")
            for hypothesis in hypotheses:
                display_name = (
                    hypothesis.get("architecture_display_name")
                    or hypothesis.get("tree_hypothesis_id")
                    or hypothesis.get("architecture_signature")
                    or hypothesis.get("hypothesis_id")
                    or "-"
                )
                tick = chr(96)
                short_id = hypothesis.get("hypothesis_id")
                id_suffix = f" id={tick}{short_id}{tick}" if short_id and short_id != display_name else ""
                lines.append(
                    f"  - {tick}{display_name}{tick}{id_suffix} "
                    f"prior={tick}{hypothesis.get('policy_prior')}{tick} "
                    f"description={tick}{hypothesis.get('description') or '-'}{tick}"
                )

        lines.append("")
    for evidence in evidence_outputs:
        future = evidence.get("future_performance") or {}
        promotion = evidence.get("promotion") or {}
        physics_diagnostics = evidence.get("physics_diagnostics") or {}
        metric_availability = (
            evidence.get("metric_availability_report")
            or physics_diagnostics.get("metric_availability_report")
            or {}
        )
        lines.extend([
            f"### Evidence Iteration {evidence.get('iteration', '-')}",
            "",
            f"- run_level: `{evidence.get('run_level', '-')}`",
            f"- budget_stage: `{evidence.get('budget_stage') or '-'}`",
            f"- target_full_epochs: `{evidence.get('target_full_epochs') or '-'}`",
            f"- budget_source: `{evidence.get('budget_source') or '-'}`",
            f"- adaptive_scale_band: `{evidence.get('adaptive_scale_band') or '-'}`",
            f"- estimated_train_windows: `{evidence.get('estimated_train_windows') or '-'}`",
            f"- budget_rationale: `{evidence.get('budget_rationale') or '-'}`",
            f"- metrics: `{evidence.get('metric_snapshot') or {}}`",
            f"- curve_features: `{evidence.get('curve_features') or {}}`",
            f"- physics_diagnostics: `{evidence.get('physics_diagnostics') or {}}`",
            f"- metric_availability: `{metric_availability or '-'}`",
            f"- predicted_full_nse: `{future.get('predicted_full_nse', '-')}`",
            f"- prediction_interval: `{future.get('prediction_interval', '-')}`",
            f"- prediction_confidence: `{future.get('prediction_confidence', '-')}`",
            f"- promotion_reason: `{promotion.get('reason', '-')}`",
            f"- checkpoint_reused: `{evidence.get('checkpoint_reused', '-')}`",
            f"- checkpoint_reuse_error: `{evidence.get('checkpoint_reuse_error', '-')}`",
            f"- calibration_error: `{(future.get('calibration') or {}).get('bias', '-')}`",
            f"- calibration_sample_count: `{future.get('calibration_sample_count', '-')}`",
            f"- calibration_fallback_reason: `{future.get('calibration_fallback_reason', '-')}`",
            f"- failure: `{evidence.get('failure') or '-'}`",
            "",
        ])
    for value in value_outputs:
        diagnosis = value.get("diagnosis") if isinstance(value.get("diagnosis"), dict) else {}
        calibration = diagnosis.get("value_calibration") if isinstance(diagnosis.get("value_calibration"), dict) else {}
        defect_context = value.get("defect_context") or diagnosis.get("defect_context") or {}
        lines.extend([
            f"### Value Iteration {value.get('iteration', '-')}",
            "",
            f"- path_value: `{value.get('path_value')}`",
            f"- confidence: `{value.get('value_confidence')}`",
            f"- decision: `{value.get('decision')}`",
            f"- value_calibration: `{calibration.get('source') or 'heuristic'}`",
            f"- raw_value_decision: `{value.get('raw_value_decision') or value.get('decision') or '-'}`",
            f"- workflow_effective_decision: `{value.get('workflow_effective_decision') or '-'}`",
            f"- effective_next_agent: `{value.get('effective_next_agent') or '-'}`",
            f"- reason: {value.get('main_reason') or '-'}",
            f"- learned_value_prediction: `{value.get('learned_value_prediction') or '-'}`",
            f"- evidence_summary: {value.get('evidence_summary') or '-'}",
            f"- defect_context: `{defect_context or '-'}`",
            "",
        ])
    for decision in priority_decision_outputs:
        lines.extend([
            f"### Navigator Priority Decision Iteration {decision.get('iteration', '-')}",
            "",
            f"- selected_node: `{decision.get('selected_node_id') or '-'}`",
            f"- selected_action: `{decision.get('selected_action_type') or '-'}`",
            (
                f"- continue_gain=`{decision.get('continue_gain')}` "
                f"redesign_gain=`{decision.get('redesign_gain')}` "
                f"route=`{decision.get('gain_route') or '-'}`"
            ),
            f"- gain_reason: `{decision.get('gain_reason') or '-'}`",
            "",
        ])
    lines.extend([
        "## 4. Candidate Model Summary",
        "",
    ])
    lines.extend(_candidate_model_summary_lines(evidence_outputs))
    lines.append("")
    lines.extend([
        "## 5. Navigator Decision Trace",
        "",
    ])
    if nodes:
        for node in sorted(nodes, key=lambda item: (int(item.get("iteration") or 0), str(item.get("node_id") or ""))):
            if node.get("node_id") == (search_tree or {}).get("root_id"):
                continue
            action = node.get("action_from_parent") or {}
            value = _node_value_output(Path(task_workspace), node, value_by_iteration)
            lines.append(
                f"- node `{node.get('node_id')}` status=`{node.get('status')}` "
                f"decision=`{node.get('decision') or '-'}` priority=`{node.get('search_priority')}` "
                f"action=`{action.get('action_type') or '-'}` reason=`{node.get('prune_reason') or node.get('decision') or '-'}` "
                f"proxy_equivalent_reason=`{node.get('proxy_equivalent_reason') or '-'}` "
                f"path_value=`{value.get('path_value', node.get('value_score'))}` "
                f"confidence=`{value.get('value_confidence', node.get('value_confidence'))}` "
                f"navigator_reason=`{value.get('main_reason') or node.get('stop_reason') or node.get('prune_reason') or node.get('decision') or '-'}`"
            )
    else:
        lines.append("- No search tree nodes recorded.")
    lines.extend([
        "",
        "## 6. Memory Support",
        "",
        f"- experiences: `{memory_path or '-'}`",
    ])
    memory_summary = _memory_file_summary(Path(task_workspace), memory_path)
    lines.extend([
        f"- memory_written: `{str(memory_summary.get('written')).lower()}`",
        f"- memory_experience_count: `{memory_summary.get('count', 0)}`",
    ])
    latest_experience = memory_summary.get("latest_experience") or {}
    if latest_experience:
        action = latest_experience.get("action") if isinstance(latest_experience.get("action"), dict) else {}
        evaluator = latest_experience.get("evaluator_output") if isinstance(latest_experience.get("evaluator_output"), dict) else {}
        lines.append(
            f"- latest_experience_id: `{latest_experience.get('experience_id') or '-'}` "
            f"outcome=`{latest_experience.get('outcome_label') or '-'}` "
            f"action=`{action.get('action_type') or '-'}` decision=`{evaluator.get('decision') or '-'}`"
        )
    else:
        lines.append("- latest_experience_id: `-`")
    memory_support = _first_memory_support(planner_outputs, value_outputs)
    if memory_support:
        lines.extend([
            f"- similar_count: `{memory_support.get('similar_count', 0)}`",
            f"- similar_success_rate: `{memory_support.get('similar_success_rate', '-')}`",
            f"- vector_similar_count: `{memory_support.get('vector_similar_count', 0)}`",
            f"- historical_success_rates: `{memory_support.get('historical_success_rates') or {}}`",
            "- similar_experiences:",
        ])
        for item in memory_support.get("similar_experiences") or []:
            lines.append(
                f"  - `{item.get('experience_id') or '-'}` action=`{item.get('action_type') or '-'}` "
                f"outcome=`{item.get('outcome_label') or '-'}` path_value=`{item.get('path_value')}` "
                f"similarity=`{item.get('similarity')}`"
            )
        lines.append("- vector_similar_experiences:")
        for item in memory_support.get("vector_similar_experiences") or []:
            lines.append(
                f"  - `{item.get('experience_id') or '-'}` action=`{item.get('action_type') or '-'}` "
                f"outcome=`{item.get('outcome_label') or '-'}` path_value=`{item.get('path_value')}` "
                f"vector_similarity=`{item.get('vector_similarity')}`"
            )
        lines.extend(_memory_evidence_summary_lines(memory_support.get("memory_evidence_packet") or {}))
    else:
        lines.append("- memory_support: `-`")
    lines.extend([
        "",
        "## 7. Pruned Paths",
        "",
    ])
    pruned_nodes = [
        node for node in nodes
        if str(node.get("status") or "").strip().lower() == "pruned"
    ]
    if pruned_nodes:
        for node in sorted(pruned_nodes, key=_node_sort_key):
            lines.append(
                f"- node `{node.get('node_id')}` reason=`{node.get('prune_reason') or node.get('decision') or '-'}` "
                f"priority=`{node.get('search_priority')}`"
            )
    else:
        lines.append("- No pruned paths recorded.")

    lines.extend([
        "",
        "## 8. Redesign Decisions",
        "",
    ])
    recommended_redesigns = [
        value for value in value_outputs
        if str(value.get("workflow_effective_decision") or value.get("decision") or "").strip().lower()
        in {"redesign", "local_redesign", "global_redesign", "add_physics_constraint"}
    ]
    executed_redesigns = [
        evidence for evidence in evidence_outputs
        if str((evidence.get("path_history") or {}).get("decision_type") or evidence.get("executed_action") or "").strip().lower()
        in {"redesign", "local_redesign", "global_redesign", "add_physics_constraint"}
    ]
    for value in recommended_redesigns:
        lines.append(
            f"- recommended redesign iteration=`{value.get('iteration') or '-'}` "
            f"path=`{value.get('path_id') or '-'}` decision=`{value.get('workflow_effective_decision') or value.get('decision')}`"
        )
    for evidence in executed_redesigns:
        lines.append(
            f"- executed redesign iteration=`{evidence.get('iteration') or '-'}` "
            f"path=`{evidence.get('path_id') or '-'}` outcome=`{evidence.get('metric_snapshot') or evidence.get('failure') or '-'}`"
        )
    if not recommended_redesigns and not executed_redesigns:
        lines.append("- No redesign lifecycle records.")

    lines.extend([
        "",
        "## 9. Highest-NSE Evaluated Path",
        "",
    ])
    best_node = _best_node(search_tree or {})
    if best_node:
        lines.extend([
            f"- node_id: `{best_node.get('node_id')}`",
            f"- status: `{best_node.get('status')}`",
            f"- decision: `{best_node.get('decision') or '-'}`",
            f"- value_score: `{best_node.get('value_score')}`",
            f"- value_confidence: `{best_node.get('value_confidence')}`",
            f"- search_priority: `{best_node.get('search_priority')}`",
        ])
    else:
        lines.append("- No best path recorded.")

    lines.extend([
        "",
        "## 10. Scientific Trade-off Frontier",
        "",
        "The following evaluated nodes are non-dominated across NSE, KGE, absolute bias, and path value; no weighted scientific winner is implied.",
    ])
    frontier = _scientific_tradeoff_frontier(nodes)
    if frontier:
        for node in frontier:
            metrics = _node_scientific_metrics(node)
            lines.append(
                f"- node=`{node.get('node_id') or '-'}` NSE=`{metrics.get('NSE')}` "
                f"KGE=`{metrics.get('KGE')}` Bias=`{metrics.get('Bias')}` "
                f"value=`{node.get('value_score')}` status=`{node.get('status') or '-'}`"
            )
    else:
        lines.append("- No evaluated trade-off candidates recorded.")

    lines.extend([
        "",
        "## 11. Lessons for Future Tasks",
        "",
    ])
    if memory_support:
        lines.append(
            f"- similar_success_rate: `{memory_support.get('similar_success_rate', '-')}` "
            f"from `{memory_support.get('similar_count', 0)}` similar experiences"
        )
    if best_node and _node_is_positive_lesson(best_node):
        lines.append(
            f"- Prefer actions near node `{best_node.get('node_id')}` when future tasks share similar task and architecture signatures."
        )
    if pruned_nodes:
        lines.append(
            f"- Avoid repeating `{len(pruned_nodes)}` pruned path pattern(s) unless new evidence changes the diagnosis."
        )
    if not memory_support and not best_node and not pruned_nodes:
        lines.append("- No reusable lessons recorded yet.")
    bandit = _bandit_from_search_tree(search_tree or {})
    selected_arm = bandit.select_arm()
    lines.extend([
        "",
        "## 12. Bandit Search Snapshot",
        "",
        f"- total_pulls: `{bandit.total_pulls}`",
        f"- selected_arm: `{(selected_arm or {}).get('arm_id') or '-'}`",
        "- arms:",
    ])
    if bandit.arms:
        for arm in sorted(bandit.arms.values(), key=lambda item: str(item.get("arm_id") or "")):
            lines.append(
                f"  - `{arm.get('arm_id')}` pulls=`{arm.get('pull_count')}` "
                f"avg_reward=`{arm.get('average_reward')}` ucb=`{arm.get('ucb_score')}`"
            )
    else:
        lines.append("  - none")
    lines.extend(_failure_attribution_audit_lines(evidence_outputs, value_outputs))
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return report_path


def _merge_saved_outputs(
    task_workspace: Path,
    pattern: str,
    current_outputs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    outputs_by_iteration: Dict[str, Dict[str, Any]] = {}
    artifact_paths = ArtifactPaths.for_task(task_workspace)
    output_dirs = [artifact_paths.debug_iterations_dir(), task_workspace / "agent_outputs"]
    for outputs_dir in output_dirs:
        if not outputs_dir.exists():
            continue
        for path in sorted(outputs_dir.glob(pattern)):
            output = _load_json_object(path)
            if output:
                outputs_by_iteration[_output_key(output, path.name)] = output
    for output in current_outputs:
        if isinstance(output, dict):
            outputs_by_iteration[_output_key(output, "")] = output
    return sorted(outputs_by_iteration.values(), key=lambda item: (int(item.get("iteration") or 0), str(item.get("state_id") or "")))


def _load_json_object(path: Path) -> Dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _node_value_output(
    task_workspace: Path,
    node: Dict[str, Any],
    value_by_iteration: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    for key in ("evaluator_output_path", "value_output_path"):
        raw_path = node.get(key)
        if not raw_path:
            continue
        path = Path(str(raw_path))
        if not path.is_absolute():
            path = task_workspace / path
        loaded = _load_json_object(path)
        is_debug_latest = "debug/latest/" in str(path).replace("\\", "/").lower()
        if loaded and (not is_debug_latest or _value_output_matches_node(loaded, node)):
            return loaded
    fallback = value_by_iteration.get(int(node.get("iteration") or 0), {})
    if fallback and _value_output_matches_node(fallback, node):
        return fallback
    return {}


def _value_output_matches_node(output: Dict[str, Any], node: Dict[str, Any]) -> bool:
    if not isinstance(output, dict):
        return False
    output_node_id = output.get("search_node_id") or output.get("node_id")
    node_id = node.get("node_id")
    if output_node_id:
        return str(output_node_id) == str(node_id)
    output_path_id = output.get("path_id")
    node_path_id = node.get("path_id")
    if output_path_id and node_path_id and str(output_path_id) != str(node_path_id):
        return False
    output_iteration = output.get("iteration")
    node_iteration = node.get("last_evaluation_iteration") or node.get("evaluator_output_iteration") or node.get("iteration")
    if output_iteration is not None and node_iteration is not None:
        try:
            return int(output_iteration) == int(node_iteration)
        except (TypeError, ValueError):
            return str(output_iteration) == str(node_iteration)
    return bool(output_path_id and node_path_id and str(output_path_id) == str(node_path_id))


def _output_key(output: Dict[str, Any], fallback: str) -> str:
    iteration = output.get("iteration")
    state_id = output.get("state_id")
    if iteration is not None:
        return f"iter:{iteration}"
    if state_id:
        return f"state:{state_id}"
    return fallback or str(id(output))


def _candidate_model_summary_lines(evidence_outputs: List[Dict[str, Any]]) -> List[str]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for evidence in evidence_outputs:
        path_id = str(evidence.get("path_id") or "").strip()
        if not path_id:
            continue
        grouped.setdefault(path_id, []).append(evidence)
    if not grouped:
        return ["- No candidate-stage evidence recorded."]

    lines: List[str] = []
    for path_id, items in sorted(grouped.items(), key=lambda pair: _candidate_sort_key(pair[1])):
        ordered = sorted(items, key=lambda item: int(item.get("iteration") or 0))
        iterations = [str(item.get("iteration") or "-") for item in ordered]
        stages = [_candidate_stage(item) for item in ordered]
        best_nse = _best_candidate_nse(ordered)
        lines.extend([
            f"- path_id: `{path_id}`",
            f"  - iteration_sequence: `{' -> '.join(iterations)}`",
            f"  - stage_sequence: `{' -> '.join(stages)}`",
            f"  - best_observed_nse: `{_format_report_value(best_nse)}`",
            "  - stages:",
        ])
        for item in ordered:
            future = item.get("future_performance") or {}
            promotion = item.get("promotion") or {}
            metrics = item.get("metric_snapshot") or {}
            lines.append(
                "    - "
                f"`iter={item.get('iteration') or '-'} "
                f"stage={_candidate_stage(item)} "
                f"epochs={item.get('observed_epochs') or '-'} "
                f"nse={_format_report_value(metrics.get('NSE'))} "
                f"predicted={_format_report_value(future.get('predicted_full_nse'))} "
                f"promotion={promotion.get('action') or '-'}`"
            )
    return lines


def _candidate_sort_key(items: List[Dict[str, Any]]) -> tuple[int, str]:
    if not items:
        return 0, ""
    first = min(items, key=lambda item: int(item.get("iteration") or 0))
    return int(first.get("iteration") or 0), str(first.get("path_id") or "")


def _candidate_stage(evidence: Dict[str, Any]) -> str:
    return str(evidence.get("budget_stage") or evidence.get("run_level") or "-")


def _best_candidate_nse(items: List[Dict[str, Any]]) -> Optional[float]:
    values = []
    for item in items:
        metrics = item.get("metric_snapshot") or {}
        try:
            values.append(float(metrics.get("NSE")))
        except (TypeError, ValueError):
            continue
    return max(values) if values else None


def _format_report_value(value: Any) -> str:
    if value is None:
        return "-"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{numeric:.6f}".rstrip("0").rstrip(".")


def _failure_attribution_audit_lines(
    evidence_outputs: List[Dict[str, Any]],
    value_outputs: List[Dict[str, Any]],
) -> List[str]:
    entries_by_key: Dict[tuple, Dict[str, Any]] = {}
    for evidence in evidence_outputs:
        if isinstance(evidence, dict):
            attribution = evidence.get("failure_attribution") if isinstance(evidence.get("failure_attribution"), dict) else {}
            observations = evidence.get("failure_observations") if isinstance(evidence.get("failure_observations"), dict) else {}
            if attribution or observations:
                key = (evidence.get("iteration"), evidence.get("path_id"))
                entries_by_key[key] = {
                    "iteration": evidence.get("iteration"),
                    "path_id": evidence.get("path_id"),
                    "failure_attribution": attribution,
                    "failure_observations": observations,
                }
    for value in value_outputs:
        if not isinstance(value, dict):
            continue
        diagnosis = value.get("diagnosis") if isinstance(value.get("diagnosis"), dict) else {}
        attribution = diagnosis.get("failure_attribution") if isinstance(diagnosis.get("failure_attribution"), dict) else {}
        if attribution:
            key = (value.get("iteration"), value.get("path_id"))
            entry = entries_by_key.setdefault(
                key,
                {
                    "iteration": value.get("iteration"),
                    "path_id": value.get("path_id"),
                    "failure_attribution": {},
                    "failure_observations": {},
                },
            )
            if not entry.get("failure_attribution"):
                entry["failure_attribution"] = attribution
    entries = list(entries_by_key.values())
    if not entries:
        return []

    lines = [
        "",
        "## 12. Failure Attribution Audit",
        "",
    ]
    for entry in entries:
        attribution = entry.get("failure_attribution") or {}
        observations = entry.get("failure_observations") or {}
        tags = list(observations.get("summary_tags") or [])
        targets = [
            item for item in list(attribution.get("intervention_targets") or [])
            if isinstance(item, dict)
        ]
        lines.append(
            f"- iteration=`{entry.get('iteration') or '-'}` path=`{entry.get('path_id') or '-'}` "
            f"primary_cause=`{attribution.get('primary_cause') or '-'}` "
            f"confidence=`{attribution.get('confidence', '-')}` locked=`{attribution.get('locked', '-')}` "
            f"observations=`{tags or '-'}`"
        )
        if targets:
            for target in targets[:4]:
                lines.append(
                    f"  - target=`{target.get('target') or '-'}` "
                    f"priority=`{target.get('priority', '-')}` "
                    f"reason=`{target.get('reason') or '-'}`"
                )
    return lines


def _first_memory_support(
    planner_outputs: List[Dict[str, Any]],
    value_outputs: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    for output in [*planner_outputs, *value_outputs]:
        support = output.get("memory_support")
        if isinstance(support, dict) and support:
            return support
    return None


def _memory_evidence_summary_lines(packet: Dict[str, Any]) -> List[str]:
    if not isinstance(packet, dict) or not packet:
        return []
    profile = packet.get("basin_regime_profile") if isinstance(packet.get("basin_regime_profile"), dict) else {}
    current = packet.get("current_node_evidence") if isinstance(packet.get("current_node_evidence"), dict) else {}
    meta_prior = packet.get("meta_prior") if isinstance(packet.get("meta_prior"), dict) else {}
    priors = meta_prior.get("architecture_prior") if isinstance(meta_prior.get("architecture_prior"), list) else []
    prototypes = packet.get("top_prototypes") if isinstance(packet.get("top_prototypes"), list) else []
    gaps = packet.get("evidence_gaps") if isinstance(packet.get("evidence_gaps"), list) else []
    requirements = packet.get("regime_data_requirements") if isinstance(packet.get("regime_data_requirements"), dict) else {}
    candidate_guidance = (
        packet.get("candidate_memory_guidance")
        if isinstance(packet.get("candidate_memory_guidance"), dict)
        else {}
    )
    lines = [
        "",
        "### Memory Evidence",
        "",
        f"- profile_label: `{packet.get('profile_label') or (packet.get('task_memory_context') or {}).get('run_profile') or '-'}`",
        f"- computed_regime: `{packet.get('computed_regime') or profile.get('regime_label', 'unknown')}`",
        f"- memory_regime: `{packet.get('memory_regime') or packet.get('computed_regime') or profile.get('regime_label', 'unknown')}`",
        f"- regime_profile_mismatch: `{packet.get('regime_profile_mismatch', False)}`",
        f"- regime: `{profile.get('regime_label', 'unknown')}`",
        f"- secondary_regimes: `{profile.get('secondary_regimes') or []}`",
        f"- regime_confidence: `{profile.get('regime_confidence', '-')}`",
        f"- meta_prior_method: `{meta_prior.get('method', '-')}`",
        f"- neural_model: `{meta_prior.get('neural_model', False)}`",
        f"- current_evidence_stage: `{current.get('evidence_stage', '-')}`",
        (
            "- regime_data_requirements: "
            f"dynamic=`{requirements.get('dynamic_inputs') or []}` "
            f"static=`{requirements.get('static_attributes') or []}` "
            f"static_features=`{requirements.get('static_features') or []}`"
        ),
        "- top_prototypes:",
    ]
    if prototypes:
        for prototype in prototypes[:3]:
            lines.append(
                f"  - `{prototype.get('prototype_id', '-')}` "
                f"support=`{prototype.get('support_count', 0)}` "
                f"full=`{prototype.get('full_run_count', 0)}` "
                f"uncertainty=`{prototype.get('uncertainty', '-')}`"
            )
    elif priors:
        for prior in priors[:3]:
            architecture = prior.get("architecture") if isinstance(prior.get("architecture"), dict) else {}
            lines.append(
                f"  - `{_architecture_label(architecture)}` "
                f"score=`{prior.get('prior_score', '-')}` "
                f"uncertainty=`{prior.get('uncertainty', '-')}` "
                f"support=`{prior.get('support_count', 0)}`"
            )
    else:
        lines.append("  - none")
    lines.append("- candidate_memory_guidance:")
    if candidate_guidance:
        for status in ("blocked", "downweighted", "novel_applicable", "recommended"):
            for item in list(candidate_guidance.get(status) or [])[:3]:
                if not isinstance(item, dict):
                    continue
                lines.append(
                    f"  - `{status}` candidate=`{item.get('candidate_id') or '-'}` "
                    f"reason=`{item.get('selection_guidance') or '-'}`"
                )
    else:
        lines.append("  - none")
    lines.append("- evidence_gaps:")
    if gaps:
        for gap in gaps[:5]:
            if not isinstance(gap, dict):
                continue
            lines.append(
                f"  - gap=`{gap.get('type', 'unknown')}` "
                f"hint=`{gap.get('information_gain_hint', '-')}` "
                f"scope=`{gap.get('scope', '-')}`"
            )
    else:
        lines.append("  - none")
    return lines


def _architecture_label(architecture: Dict[str, Any]) -> str:
    return "-".join(
        str(architecture.get(key) or "none").strip().lower()
        for key in (
            "architecture_family",
            "data_driven_backbone",
            "conceptual_module",
            "coupling_strategy",
        )
    )


def _memory_file_summary(task_workspace: Path, memory_path: Optional[str]) -> Dict[str, Any]:
    if not memory_path:
        return {"written": False, "count": 0, "latest_experience": None}
    path = Path(memory_path)
    if not path.is_absolute():
        path = task_workspace / path
    entries: List[Dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                loaded = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(loaded, dict):
                entries.append(loaded)
    return {
        "written": bool(entries),
        "count": len(entries),
        "latest_experience": entries[-1] if entries else None,
    }


def _node_sort_key(node: Dict[str, Any]) -> tuple[int, str]:
    return int(node.get("iteration") or 0), str(node.get("node_id") or "")


def _best_node(search_tree: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    nodes = search_tree.get("nodes") or {}
    best_node_id = search_tree.get("best_metric_node_id") or search_tree.get("best_node_id")
    if (
        best_node_id
        and isinstance(nodes.get(best_node_id), dict)
        and _node_is_best_path_candidate(nodes[best_node_id])
    ):
        return nodes[best_node_id]
    candidates = [
        node for node in nodes.values()
        if isinstance(node, dict)
        and node.get("value_score") is not None
        and _node_is_best_path_candidate(node)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda node: float(node.get("value_score") or 0.0))


def _node_is_best_path_candidate(node: Dict[str, Any]) -> bool:
    return _node_is_positive_lesson(node)


def _node_is_positive_lesson(node: Dict[str, Any]) -> bool:
    status = str(node.get("status") or "").strip().lower()
    decision = str(node.get("decision") or "").strip().lower()
    if status in {"pruned", "hard_pruned", "stopped", "terminal", "redesign_failed", "failed"}:
        return False
    if decision in {"prune", "stop", "abort"}:
        return False
    return _metric_value(_node_scientific_metrics(node).get("NSE")) is not None


def _node_scientific_metrics(node: Dict[str, Any]) -> Dict[str, Any]:
    metrics = node.get("metric_snapshot") if isinstance(node.get("metric_snapshot"), dict) else {}
    if not metrics:
        metrics = node.get("best_metric_snapshot") if isinstance(node.get("best_metric_snapshot"), dict) else {}
    bias = metrics.get("Bias")
    if bias is None:
        bias = metrics.get("Beta-NSE")
    return {"NSE": metrics.get("NSE"), "KGE": metrics.get("KGE"), "Bias": bias}


def _metric_value(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed == parsed and parsed not in {float("inf"), float("-inf")} else None


def _scientific_tradeoff_frontier(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    candidates = [node for node in nodes if isinstance(node, dict) and _node_is_positive_lesson(node)]

    def vector(node: Dict[str, Any]) -> tuple[float, float, float, float]:
        metrics = _node_scientific_metrics(node)
        nse = _metric_value(metrics.get("NSE"))
        kge = _metric_value(metrics.get("KGE"))
        bias = _metric_value(metrics.get("Bias"))
        value = _metric_value(node.get("value_score"))
        return (
            nse if nse is not None else float("-inf"),
            kge if kge is not None else float("-inf"),
            -abs(bias) if bias is not None else float("-inf"),
            value if value is not None else float("-inf"),
        )

    frontier: List[Dict[str, Any]] = []
    for candidate in candidates:
        candidate_vector = vector(candidate)
        dominated = any(
            all(left >= right for left, right in zip(vector(other), candidate_vector))
            and any(left > right for left, right in zip(vector(other), candidate_vector))
            for other in candidates
            if other is not candidate
        )
        if not dominated:
            frontier.append(candidate)
    return sorted(frontier, key=vector, reverse=True)


def _bandit_from_search_tree(search_tree: Dict[str, Any]) -> BanditSearchState:
    bandit = BanditSearchState()
    root_id = search_tree.get("root_id")
    for node in (search_tree.get("nodes") or {}).values():
        if not isinstance(node, dict):
            continue
        node_id = node.get("node_id")
        if not node_id or node_id == root_id:
            continue
        metadata = {
            "node_id": node_id,
            "path_id": node.get("path_id"),
            "iteration": node.get("iteration"),
            "action": node.get("action_from_parent") or {},
        }
        value_score = node.get("value_score")
        visit_count = int(node.get("visit_count") or 0)
        if value_score is None or visit_count <= 0:
            bandit.register_arm(str(node_id), metadata=metadata)
            continue
        for _ in range(visit_count):
            bandit.update_arm(str(node_id), reward=float(value_score), metadata=metadata)
    return bandit
