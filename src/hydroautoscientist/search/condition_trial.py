"""Condition-specific claims for the existing native graph trial comparison.

Annual profiles are shared evidence, not a new model-ranking score. A claim
concerns a declared parameter adaptation opportunity and remains unresolved
until the matching full trial is evaluated. No physical cause is inferred.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


def load_condition_profiles(options: dict, trial_packet: dict) -> dict:
    raw = Path(options['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != options['sha256']:
        raise ValueError('Condition evidence changed')
    data = json.loads(raw)
    if data.get('schema_version') != 1 or data.get('metric_split') != 'validation':
        raise ValueError('Require declared validation condition profiles')
    known = {r['evidence_id']: r for r in trial_packet['reference_trials'] + trial_packet['local_trials']}
    seen = set()
    for row in data['profiles']:
        eid = row['evidence_id']
        if eid in seen or eid not in known:
            raise ValueError('Condition profile references duplicate or unavailable trial evidence')
        seen.add(eid)
        expected = float(known[eid]['NSE'])
        if not math.isfinite(row['pooled_nse']) or abs(row['pooled_nse'] - expected) > 1e-5:
            raise ValueError('Condition profile does not match its measured checkpoint')
        if not row.get('full_stage') or row.get('selected_checkpoint_epoch') is None:
            raise ValueError('This version requires an explicit completed checkpoint')
        if [a['year'] for a in row['annual']] != data['years']:
            raise ValueError('All declared water years must be present in order')
        if any(not math.isfinite(a['nse']) or a['sample_count'] < 365 for a in row['annual']):
            raise ValueError('Require finite full-year scores')
    if not seen or trial_packet['incumbent']['evidence_id'] not in seen:
        raise ValueError('The observed incumbent needs its own condition profile')
    return data


def condition_claim_prompt() -> str:
    return (
        '\nIn addition to the existing three candidate comparisons, return condition_claim for the chosen graph. '
        'Use the shared annual profiles to identify an observed performance tradeoff, without treating a year label '
        'or streamflow statistic as a unique physical cause. condition_claim must have reference_evidence_id '
        '(one supplied full-stage profile), target_years and protected_years (nonempty disjoint integer lists '
        'partitioning all three supplied years), process_rationale, training_condition, and alternative_explanation '
        '(nonempty text). Explain why the actual module/connection could improve the target years while preserving '
        'the other years after architecture-adaptive training. The fixed, computable trial claim is: mean target-year '
        'NSE exceeds this reference and each protected-year NSE drops by at most 0.02. The original overall '
        'incumbent claim remains separate. No full trial means unresolved; failure applies only to the allocated '
        'training opportunity, not the whole architecture. These are hypotheses, not guaranteed gains. '
        'Do not choose a reference absent from the supplied profiles and do not add evidence from later trials.'
    )


def validate_condition_claim(choice: dict, profiles: dict) -> dict:
    claim = choice.get('condition_claim')
    if not isinstance(claim, dict):
        raise ValueError('Provide condition_claim for the selected graph')
    source = {r['evidence_id']: r for r in profiles['profiles']}
    reference = source.get(claim.get('reference_evidence_id'))
    if reference is None:
        raise ValueError('Condition claim cites an unavailable checkpoint')
    target, protected = claim.get('target_years'), claim.get('protected_years')
    if (not isinstance(target, list) or not target or not isinstance(protected, list) or not protected
            or any(type(y) is not int for y in target + protected)
            or len(set(target + protected)) != len(target + protected)
            or set(target + protected) != set(profiles['years'])):
        raise ValueError('Target and protected years must partition the declared years')
    for field in ('process_rationale', 'training_condition', 'alternative_explanation'):
        if not isinstance(claim.get(field), str) or not claim[field].strip():
            raise ValueError('Condition claim lacks ' + field)
    return {**deepcopy(claim), 'schema_version': 1, 'selected_candidate_id': choice['candidate_id'],
        'reference_checkpoint_epoch': reference['selected_checkpoint_epoch'],
        'reference_model_identity': reference['model_identity'],
        'reference_annual': deepcopy(reference['annual']), 'required_target_mean_delta_nse': 0.0,
        'target_comparison': 'strictly_greater', 'maximum_protected_drop_nse': 0.02,
        'scope': 'Allocated full-stage parameter adaptation and declared validation years only.'}


def assess_condition_claim(claim: dict, measured_profile: dict | None, *, full_stage: bool) -> dict:
    """Compute the outcome when matching post-training annual evidence arrives."""
    if not full_stage or measured_profile is None:
        return {'outcome': 'unresolved', 'reason': 'matching_full_stage_condition_profile_missing'}
    if measured_profile.get('candidate_id') != claim['selected_candidate_id']:
        raise ValueError('The measured graph does not match this proposal')
    reference = {a['year']: a['nse'] for a in claim['reference_annual']}
    actual = {a['year']: a['nse'] for a in measured_profile['annual']}
    if set(actual) != set(reference) or not all(math.isfinite(v) for v in actual.values()):
        raise ValueError('Require all matching finite annual scores')
    delta = {y: actual[y] - reference[y] for y in reference}
    target = sum(delta[y] for y in claim['target_years']) / len(claim['target_years'])
    protected = min(delta[y] for y in claim['protected_years'])
    supported = target > 0 and protected >= -claim['maximum_protected_drop_nse']
    return {'outcome': 'supported_by_observed_trial' if supported else 'not_supported_by_observed_trial',
        'target_mean_delta_nse': target, 'worst_protected_delta_nse': protected,
        'annual_deltas': delta, 'boundary': 'Not a family exclusion or physical-cause confirmation.'}
