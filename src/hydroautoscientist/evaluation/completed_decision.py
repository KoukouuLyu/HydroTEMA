"""Optional ordinary arbitration using HAS's existing completed-trial advice."""
from __future__ import annotations

from copy import deepcopy
from typing import Any


def arbitrate_completed_graph_decision(
    *, value_output: dict[str, Any], evaluation: dict[str, Any],
    evidence: dict[str, Any], source: str = 'path_value',
) -> dict[str, Any]:
    """Choose the existing advice source without bypassing training safeguards.

    This is an internal control, not a new attribution or value estimator.
    Scores remain unchanged. Both original and selected decisions are recorded.
    The Navigator still enforces budget, tree legality and promotion obligations.
    """
    if source not in {'path_value', 'evaluator'}:
        raise ValueError(f'Unknown completed graph decision source: {source}')
    result = deepcopy(value_output)
    previous = str(result.get('decision') or '')
    requested = str(evaluation.get('decision') or '')
    context = evaluation.get('path_context') or {}
    diagnosis = result.get('diagnosis') or {}
    full = evidence.get('run_level') == 'full_run' or evidence.get('budget_stage') == 'full_run'
    protected = (
        not full or bool(evidence.get('failure'))
        or evidence.get('evidence_role') == 'historical_duplicate_reference'
        or previous not in {'continue_fine_tune', 'request_diagnostic', 'local_redesign', 'global_redesign', 'add_physics_constraint'}
        or (diagnosis.get('failure_attribution_gate') or {}).get('active')
        or diagnosis.get('search_budget_exhausted')
        or evaluation.get('fine_tune_space_exhausted')
        or context.get('fine_tune_space_exhausted') or context.get('should_stop_finetune')
        or (requested == 'redesign' and evaluation.get('planner_allowed') is False)
    )
    eligible = not protected and requested in {'fine_tune', 'redesign'}
    applied = source == 'evaluator' and eligible
    chosen = {'fine_tune': 'continue_fine_tune', 'redesign': 'local_redesign'}.get(requested)
    result['completed_decision_arbitration'] = {
        'source': source, 'eligible': bool(eligible), 'applied': applied,
        'original_value_decision': previous, 'evaluator_decision': requested,
        'chosen_decision': chosen if applied else previous,
        'route': ('planner' if requested == 'redesign' else 'experimenter') if applied else None,
        'reason': 'existing_evaluator_full_stage_advice' if applied else
                  'original_path_value' if source == 'path_value' else 'protected_or_ineligible_evidence',
    }
    if applied:
        result['decision'] = chosen
        result['original_value_reason'] = result.get('main_reason')
        result['main_reason'] = 'Completed-trial arbitration uses the original Evaluator: ' + str(evaluation.get('reasoning') or requested)
        result['recommended_next_actions'] = [{
            'action_type': 'local_redesign' if requested == 'redesign' else 'fine_tune',
            'target': evaluation.get('redesign_target') if requested == 'redesign' else 'training_parameters',
            'suggestion': str(evaluation.get('reasoning') or requested),
        }]
        if requested == 'redesign':
            result['redesign_target'] = evaluation.get('redesign_target') or result.get('redesign_target')
    return result
