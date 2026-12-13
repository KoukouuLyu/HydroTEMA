"""Opt-in configuration accounting and stage contracts for CAMELS comparisons.

Normal HAS tasks and old frozen runs retain their original behavior. A new
configuration is charged at the real training boundary, after parameter and
promotion alignment, rather than at each Navigator/Experimenter call.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

KEY = 'configuration_budget'
SIDECAR = 'configuration_budget_context.json'


class DuplicateConfigurationError(ValueError):
    """A scheduling rejection before training, not a model execution failure."""


def enabled(constraints):
    return bool((constraints.get(KEY) or {}).get('enabled'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')
    temp.replace(path)


def load_ledger(constraints):
    path = Path(constraints[KEY]['ledger_path'])
    return json.loads(path.read_text()) if path.exists() else {'configurations': {}, 'segments': []}


def sync_counts(task):
    if not enabled(task.config.constraints):
        return None
    ledger = load_ledger(task.config.constraints)
    rows = [r for r in ledger['configurations'].values() if r['first_phase'] == 'search']
    counts = {}
    for row in rows:
        counts[row['graph_hash']] = counts.get(row['graph_hash'], 0) + 1
    task.config.constraints['comparison_graph_opportunities'] = counts
    return len(rows)


def stage_budget(constraints, budget):
    if not enabled(constraints):
        return budget
    result = dict(budget)
    result.pop('max_minutes', None)
    result.update(evaluation_period='validation', time_window='full_training_record')
    level = result.get('level', 'full_run')
    if level == 'full_run':
        final = constraints[KEY].get('phase', 'search') == 'final'
        floor, ceiling, patience = (80, 300, 30) if final else (50, 200, 20)
        result.update(budget_stage='full_run', min_epochs=floor, max_epochs=ceiling,
                      target_full_epochs=ceiling, early_stopping=True,
                      early_stopping_floor_epochs=floor, patience_early_stopping=patience,
                      early_stopping_mode='global_best', early_stopping_metric='loss')
    elif level == 'proxy_run':
        result.update(target_full_epochs=200, early_stopping=True,
                      early_stopping_floor_epochs=1,
                      patience_early_stopping=int(result.get('max_epochs') or 8))
        result.pop('min_epochs', None)
    return result


def write_context(task, architecture, config_path):
    if not enabled(task.config.constraints):
        return
    from hydroautoscientist.domain.mechanism_graph import architecture_graph_hash
    save(Path(config_path).parent / SIDECAR, {
        'settings': task.config.constraints[KEY],
        'graph_hash': architecture_graph_hash(architecture),
        'data_identity': task.config.constraints[KEY]['data_identity'],
    })


def configuration_identity(config, context):
    # These are the shared optimization dimensions plus fixed model/loss state.
    # Epoch caps and continuation paths are deliberately absent.
    fields = ('learning_rate', 'hidden_size', 'batch_size', 'seq_length', 'output_dropout',
              'seed', 'optimizer', 'loss', 'head', 'initial_forget_bias', 'clip_gradient_norm',
              'dynamic_inputs', 'static_attributes', 'target_variables')
    config = dict(config)
    if isinstance(config.get('learning_rate'), dict):
        schedule=config['learning_rate']
        config['learning_rate']=schedule[min(schedule,key=int)]
    record = {'graph_hash': context['graph_hash'], 'data_identity': context['data_identity'],
              'parameters': {k: config.get(k) for k in fields}}
    encoded = json.dumps(record, sort_keys=True, default=str, separators=(',', ':'))
    return hashlib.sha256(encoded.encode()).hexdigest(), record


def existing_configuration(constraints, graph_hash, config):
    """Use the training ledger's identity at proposal time as well."""
    if not enabled(constraints):
        return None
    context = {'graph_hash': graph_hash,
               'data_identity': constraints[KEY]['data_identity']}
    identity, _ = configuration_identity(config, context)
    ledger = load_ledger(constraints)
    entry = ledger['configurations'].get(identity)
    if entry is None:
        return None
    return {'configuration_id': identity, 'entry': entry,
            'segments': [s for s in ledger['segments'] if s['configuration_id'] == identity]}


def seed_reference(task, row):
    if not enabled(task.config.constraints):
        return
    from ruamel.yaml import YAML
    from hydroautoscientist.domain.mechanism_graph import architecture_graph_hash
    context={'graph_hash':architecture_graph_hash(row['architecture']),
             'data_identity':task.config.constraints[KEY]['data_identity']}
    config=YAML(typ='safe').load(Path(row['result']['model_path']).parent/'config.yml')
    identity,record=configuration_identity(config,context)
    ledger=load_ledger(task.config.constraints)
    ledger['configurations'].setdefault(identity,{**record,'first_phase':'shared_start','ordinal':0})
    save(task.config.constraints[KEY]['ledger_path'],ledger)


@contextmanager
def training_scope(config_path, budget):
    """Charge one distinct configuration; export a contract for this segment."""
    config_path = Path(config_path)
    sidecar = config_path.parent / SIDECAR
    if not sidecar.exists():
        yield None
        return
    from ruamel.yaml import YAML
    context = json.loads(sidecar.read_text())
    settings = context['settings']
    budget = stage_budget({KEY: settings}, budget)
    if budget.get('level') == 'static_check':
        raise ValueError('Static checks cannot enter the training subprocess')
    phase = settings.get('phase', 'search')
    config = YAML(typ='safe').load(config_path)
    identity, record = configuration_identity(config, context)
    ledger_path = Path(settings['ledger_path'])
    ledger = load_ledger({KEY: settings})
    entry = ledger['configurations'].get(identity)
    if entry is None:
        used = sum(r['first_phase'] == phase for r in ledger['configurations'].values())
        limit = settings.get('max_configurations', 18) if phase == 'search' else 4
        if used >= limit:
            raise ValueError('distinct_configuration_budget_exhausted')
        entry = {**record, 'first_phase': phase, 'ordinal': 1 + sum(r['first_phase'] != 'shared_start' for r in ledger['configurations'].values())}
        ledger['configurations'][identity] = entry
    elif not budget.get('resume_run_dir'):
        raise DuplicateConfigurationError('duplicate_configuration_cold_restart_blocked')
    segment = {'configuration_id': identity, 'configuration_ordinal': entry['ordinal'],
               'phase': phase, 'level': budget['level'], 'config_path': str(config_path),
               'resume_run_dir': budget.get('resume_run_dir'),
               'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running'}
    ledger['segments'].append(segment)
    save(ledger_path, ledger)
    full = budget['level'] == 'full_run'
    contract = {'mode': 'absolute_epochs_v1',
                'min_epochs': int(budget['min_epochs']) if full else 1,
                'max_epochs': int(budget['max_epochs']),
                'patience_epochs': int(budget['patience_early_stopping']),
                'retain_selected_and_latest_only': True,
                'study_root': settings['study_root'],
                'configuration_id': identity, 'budget_level': budget['level']}
    contract_path = config_path.parent / 'stage_training_contract.json'
    save(contract_path, contract)
    previous = os.environ.get('HAS_TRAINING_UPDATE_CONTRACT')
    os.environ['HAS_TRAINING_UPDATE_CONTRACT'] = str(contract_path)
    start = time.monotonic()
    result = {'configuration_id': identity, 'configuration_ordinal': entry['ordinal'],
              'configuration_phase': phase, 'configuration_ledger': str(ledger_path),
              'search_configurations_seen': sum(r['first_phase']=='search' for r in ledger['configurations'].values())}
    try:
        yield result
        segment['status'] = 'completed'
    except Exception as exc:
        segment.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        segment['elapsed_training_validation_seconds'] = time.monotonic() - start
        save(ledger_path, ledger)
        if previous is None:
            os.environ.pop('HAS_TRAINING_UPDATE_CONTRACT', None)
        else:
            os.environ['HAS_TRAINING_UPDATE_CONTRACT'] = previous
