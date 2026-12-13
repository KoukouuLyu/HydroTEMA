"""Opt-in reuse of frozen local observations, without writing global memory."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

from hydroautoscientist.domain.mechanism_graph import architecture_graph_hash
from hydroautoscientist.search.graph_trial_challenge import load_local_reference


def portfolio(task):
    if not (task.config.constraints.get('graph_search') or {}).get('import_local_portfolio'):
        return {}
    packet = load_local_reference(task)
    if packet.get('portfolio_version') != 1 or not packet.get('portfolio_graphs'):
        raise ValueError('Local portfolio import requires a frozen graph portfolio')
    return packet


def import_portfolio(task, manager):
    """Register evaluated editable graphs; imported attempts cost no new runs."""
    packet = portfolio(task)
    if not packet:
        return []
    constraints = task.config.constraints
    checksum = constraints['graph_search']['local_reference']['sha256']
    constraints['comparison_source_graph_opportunities'] = dict(Counter(row['graph_hash'] for row in packet['trials']))
    if manager.tree.get('local_portfolio_sha256'):
        if manager.tree['local_portfolio_sha256'] != checksum:
            raise ValueError('Cannot replace a portfolio after search starts')
        return list(packet['portfolio_graphs'])
    trials = {row['evidence_id']: row for row in packet['trials']}
    usable = {key: item for key, item in packet['portfolio_graphs'].items() if item.get('best_evidence_id')}
    root = manager.ensure_root()
    nodes = manager.expand_architecture_hypotheses(parent_id=root['node_id'], iteration=0,
        state_id='imported_local_portfolio', hypotheses=[{
            'hypothesis_id': 'imported_' + key, 'architecture': deepcopy(item['architecture']),
            'description': 'Previously measured local structure; editable source, not a new trial',
            'policy_prior': 0.5} for key, item in usable.items()])
    for node in nodes:
        key = architecture_graph_hash(node['architecture'])
        best = trials[usable[key]['best_evidence_id']]
        resume_dir = clone_source_for_resume(task, key, best)
        manager.update_node_after_evaluation(node['node_id'], status='full_evaluated',
            metric_snapshot=best['metrics'], budget_stage='full_run', run_level='full_run',
            run_dir=str(resume_dir) if resume_dir else None,
            value_score=max(0., min(1., best['NSE'])), iteration=0)
        node.update(imported_source=True, imported_value_rule='clipped_validation_NSE_initialization',
                    source_evidence_id=best['evidence_id'], source_model_path=best['model_path'],
                    source_resume_available=resume_dir is not None)
        for row in packet['trials']:
            if row['graph_hash'] != key:
                continue
            attempt = manager.record_training_attempt(node['node_id'],
                experiment_fingerprint='imported:' + row['evidence_id'], iteration=0,
                training_parameters=row['parameters'], metrics=row['metrics'],
                budget_stage=row['budget_stage'], run_level=row['budget_stage'],
                run_dir=str(Path(row['model_path']).parent) if row.get('model_path') else None)
            attempt.update(imported_source=True, evidence_id=row['evidence_id'],
                source_task_id=row['source_task_id'], status=row['status'], error=row.get('error'))
        # The editable node starts at its selected source checkpoint. Keep its
        # metrics, parameters and training-state evidence bound to that trial.
        node['last_training_attempt'] = next(a for a in node['training_attempts']
                                            if a['evidence_id'] == best['evidence_id'])
    manager.tree['local_portfolio_sha256'] = checksum
    manager.save()
    constraints['local_portfolio_import'] = {'sha256': checksum, 'graphs': len(usable),
        'source_observations': len(trials), 'new_training_runs': 0, 'new_graphs': 0}
    return list(packet['portfolio_graphs'])


def clone_source_for_resume(task, graph_hash, best):
    """Continuation may create files under its source; give it a local copy.

    Only the selected validation epoch is exposed, never a later checkpoint.
    An observation lacking optimizer/scaler files remains useful for fresh tuning.
    """
    model = Path(best['model_path'])
    try:
        epoch = int(model.stem.rsplit('epoch', 1)[1])
    except (IndexError, ValueError):
        return None
    source = model.parent
    names = ('config.yml', 'optimizer_update_budget.json', model.name, f'optimizer_state_epoch{epoch:03d}.pt')
    if not all((source / name).is_file() for name in names) or not (source / 'train_data').is_dir():
        return None
    clone = task.workspace_path / 'imported_sources' / graph_hash
    if not clone.exists():
        clone.mkdir(parents=True)
        for name in names:
            shutil.copy2(source / name, clone / name)
        shutil.copytree(source / 'train_data', clone / 'train_data')
        (clone / 'source_identity.json').write_text(json.dumps({
            'model_path': str(model), 'model_sha256': hashlib.sha256(model.read_bytes()).hexdigest(),
            'selected_epoch': epoch, 'evidence_id': best['evidence_id']}))
    return clone


def known_graph_opportunities(constraints):
    """Prior observations inform routing; never add them to the new-run ledger."""
    result = Counter(constraints.get('comparison_source_graph_opportunities') or {})
    result.update(constraints.get('comparison_graph_opportunities') or {})
    return dict(result)


def best_source_parameters(task, architecture):
    packet = portfolio(task)
    graph = packet.get('portfolio_graphs', {}).get(architecture_graph_hash(architecture)) or {}
    return next((deepcopy(row['parameters']) for row in packet.get('trials', [])
                 if row['evidence_id'] == graph.get('best_evidence_id')), {})


def source_tuning_entries(task, memory_store):
    packet = portfolio(task)
    entries = []
    for row in packet.get('trials', []):
        if not row.get('training_config'):
            continue
        architecture = packet['portfolio_graphs'][row['graph_hash']]['architecture']
        signature = memory_store.build_experiment_signature(
            architecture=architecture, experiment_settings=row['training_config'])
        entries.append({'task_id': str(task.id), 'imported_observation': True,
            'source_task_id': row['source_task_id'], 'source_evidence_id': row['evidence_id'],
            'architecture': architecture, 'experiment_signature': signature,
            'experiment_settings': row['training_config'],
            'evaluation': {'metrics': row['metrics'], 'experiment_id': row['evidence_id']},
            'tuning_metadata': {'training_curve_summary': row['curve_summary']}})
    return entries
