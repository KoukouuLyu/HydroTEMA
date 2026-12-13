"""Decision routing for value-guided search outputs."""

from typing import Any, Dict


DECISION_ROUTES = {
    "promote_budget": "call_experimenter_promote_budget",
    "continue_fine_tune": "call_experimenter_with_current_path",
    "local_redesign": "call_planner_with_redesign_target",
    "global_redesign": "call_planner_with_redesign_target",
    "add_physics_constraint": "call_planner_with_redesign_target",
    "prune": "mark_node_pruned_and_select_next_path",
    "fix_engineering_failure": "call_experimenter_to_fix_runtime_issue",
    "request_diagnostic": "call_experimenter_diagnostic_only",
    "stop": "finalize_report",
}


def route_next_step(evaluator_output: Dict[str, Any]) -> str:
    """Map Evaluator value decisions to Navigator actions."""
    decision = str((evaluator_output or {}).get("decision") or "").strip()
    if decision not in DECISION_ROUTES:
        raise ValueError(f"Unknown evaluator decision: {decision}")
    return DECISION_ROUTES[decision]
