"""Reconcile frozen source trials without training, inference, or score filtering."""
from __future__ import annotations
import collections
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_CONFIG = ROOT / 'experiments/paper/configs'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor')]
from index_helpers import canonical_experience_identity, write_memory_snapshot
from hydroautoscientist.memory.hydrologic_vector import (
    HYDROLOGIC_VECTOR_COLUMNS as C, HYDROLOGIC_VECTOR_SCHEMA,
    expected_outcome_semantics, HydrologicMemorySnapshot, sha256_file,
)
from hydroautoscientist.memory.source_selection import export_source_subset, make_source_selection


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def completion(states, contexts):
    observed = max(int(s['last_epoch']) for s in states)
    if observed >= 135:
        return observed, 'maximum_epochs', True
    if any(s.get('early_stopped') and int(s['last_epoch']) >= 20 for s in states):
        return observed, 'ordinary_early_stopping', True
    target = max(int(c['stage_epoch_target']) for c in contexts)
    return observed, ('incomplete_stage' if observed < target else 'stage_screened'), False


def summarize(basin, candidate_id, experiences, ledger_rows, run_info):
    """A configuration is one independent unit; continuation is evidence of it."""
    origins = [e for e in experiences if e.get('independent_sample')
               and e.get('execution_mode') == 'fresh_training']
    if not origins:
        raise ValueError('missing_fresh_origin')
    origins.sort(key=lambda e: (int((e.get('training_context') or {}).get('observed_epochs') or 0), str(e.get('created_at'))))
    architectures = {json.dumps(e.get('architecture'), sort_keys=True) for e in experiences}
    if len(architectures) != 1:
        raise ValueError('configuration_architecture_mismatch')
    if len({r['validation_dates_sha256'] for r in ledger_rows}) != 1:
        raise ValueError('validation_date_mismatch')
    def lineage(path):
        return str(path).split('/continue_training_from_epoch')[0]
    origin_roots = {lineage(e['run_dir']) for e in origins}
    chains = {}
    for root in sorted(origin_roots):
        chain = [r for r in run_info if lineage(r['path']) == root]
        if chain:
            chains[root] = completion([r['state'] for r in chain], [r['context'] for r in chain])
    mature_roots = {root for root, (_, _, full) in chains.items() if full}
    selection_roots = mature_roots or set(chains)
    eligible = [r for r in ledger_rows if lineage(r['run_dir']) in selection_roots]
    if not eligible:
        raise ValueError('no_validation_on_independently_started_chain')
    best = min(eligible, key=lambda r: (-r['validation_NSE'], r['consumed_at_validation_seconds'], r['candidate_id']))
    selected_root = lineage(best['run_dir'])
    observed, reason, full = chains[selected_root]
    origin = next(e for e in origins if lineage(e['run_dir']) == selected_root)
    # Keep only facts tied to this candidate. Earlier diagnoses/recommendations
    # cannot be presented as diagnoses of its later validation outcome.
    fields = ('task_id', 'task_name', 'task_profile', 'basin_regime_profile',
              'architecture', 'data_conditions', 'action')
    e = {k: copy.deepcopy(origin[k]) for k in fields if k in origin}
    selected_rows = [r for r in ledger_rows if lineage(r['run_dir']) == selected_root]
    first = min(selected_rows, key=lambda r: r['epoch'])
    early_rows = [r for r in selected_rows if r['epoch'] <= 5]
    early = min(early_rows or [first], key=lambda r: (-r['validation_NSE'], r['epoch']))
    score = float(best['validation_NSE'])
    e.update(
        experience_id=f'reconciled_{basin}_{candidate_id}',
        canonical_candidate_id=candidate_id,
        evidence_id=f'reconciled_{candidate_id}',
        execution_mode='independent_candidate_summary', independent_sample=True,
        checkpoint_reused=len(run_info) > 1,
        budget_stage='full_run' if full else ('proxy_5' if observed <= 5 else 'extended_proxy_15'),
        outcome_label='observed_candidate_summary',
        run_dir=best['run_dir'],
        early_evidence={'NSE': float(early['validation_NSE']) if full else score},
        final_outcome={'NSE': score} if full else {},
        training_context={
            'observed_epochs': observed, 'target_full_epochs': 135,
            'selected_checkpoint_epoch': best['epoch'], 'metric_split': 'validation',
            'completion_reason': reason, 'completed_training_protocol': full,
            'execution_mode': 'independent_candidate_summary',
        },
        initial_stage_evidence={'NSE': float(early['validation_NSE']), 'epoch': early['epoch']},
        aggregation_provenance={
            'schema': 'one_configuration_chain_linked_stage_evidence_v2',
            'source_basin': basin, 'candidate_id': candidate_id,
            'raw_experience_ids': [x.get('experience_id') for x in experiences],
            'raw_record_count': len(experiences),
            'runs': [r['path'] for r in run_info],
            'selected_training_chain': selected_root,
            'independent_chain_count': len(chains),
            'mature_chain_count': len(mature_roots),
            'selection_rule': 'best_validation_within_completed_independent_chains_if_any_else_best_available_independent_chain',
            'validation_dates_sha256': best['validation_dates_sha256'],
            'selected_checkpoint': best['checkpoint'],
            'selected_checkpoint_sha256_recorded': best['checkpoint_sha256'],
            'selected_checkpoint_present': Path(best['checkpoint']).is_file(),
            'selected_consumed_seconds': best['consumed_at_validation_seconds'],
            'raw_fields_omitted': ['placeholder_KGE', 'placeholder_Bias', 'stale_stage_diagnoses'],
        },
    )
    # The forecast must have been recorded BEFORE completion. Do not fabricate
    # a prediction from the known full score or count repeated stages as trials.
    prediction = (origin.get('future_performance') or {}).get('predicted_full_nse')
    if full and prediction is not None and math.isfinite(float(prediction)) and int((origin.get('training_context') or {}).get('observed_epochs') or 0) < observed:
        e['future_performance'] = {'predicted_full_nse': float(prediction),
            'source_experience_id': origin['experience_id'],
            'forecast_observed_epochs': (origin.get('training_context') or {}).get('observed_epochs')}
    return e


def main():
    old = ROOT.parent / 'has_first_wave_20261028_v10'
    old_bank = ROOT.parents[1] / 'deployment/experience_wave_20261029/bank/snapshot.manifest.json'
    panel = read(PAPER_CONFIG / 'panel.json')
    rep = {r['basin_id']: r['continuous_embedding'] for r in read(PAPER_CONFIG / 'representations.json')['rows']}
    out = ROOT / 'memory/bank'
    out.mkdir(exist_ok=False)
    rows, raw, audit, exclusions = [], {}, [], []
    totals = collections.Counter()
    inputs = {}
    def tracked(path):
        path = Path(path); inputs[str(path)] = sha256_file(path)
        return read(path)
    old_manifest = tracked(old_bank)
    for basin in panel['source_basins']:
        job = old / 'runs' / f'source_collection__{basin}__seed91611'
        status = tracked(job / 'worker_status.json')
        assert status['status'] in {'budget_finished', 'workflow_completed'}
        assert status.get('independent_test_Q_read') is False
        ledger = tracked(job / 'compute_ledger.json')
        assert ledger['active_segment'] is None
        source = job / 'workspace/tasks' / f'source_collection__{basin}' / 'memory/experiences.jsonl'
        inputs[str(source)] = sha256_file(source)
        es = [json.loads(s) for s in source.read_text().splitlines() if s.strip()]
        totals['raw_stage_records'] += len(es)
        by_candidate, runs, grouped = collections.defaultdict(list), {}, collections.defaultdict(list)
        def info(p):
            p = Path(p).resolve()
            assert p.is_relative_to(job), str(p)
            if str(p) not in runs:
                runs[str(p)] = {'path': str(p), 'context': tracked(p / 'first_wave_context.json'),
                                'state': tracked(p / 'first_wave_training_state.json')}
                inputs[str(p / 'config.yml')] = sha256_file(p / 'config.yml')
            return runs[str(p)]
        for e in es:
            if not e.get('run_dir'):
                totals['raw_without_run'] += 1; continue
            p = Path(e['run_dir'])
            if not (p / 'first_wave_context.json').exists():
                exclusions.append({'basin': basin, 'experience_id': e.get('experience_id'), 'reason': 'missing_run_context'}); continue
            cid = info(p)['context']['candidate_id']
            by_candidate[cid].append(e)
        for c in ledger['candidates']:
            if not c['eligible'] or c['consumed_at_validation_seconds'] > ledger['limit_seconds']:
                continue
            assert math.isfinite(float(c['validation_NSE']))
            ri = info(c['run_dir'])
            assert ri['context']['candidate_id'] == c['candidate_id']
            assert ri['context']['basin'] == basin
            assert ri['context']['validation_dates_sha256'] == c['validation_dates_sha256']
            grouped[c['candidate_id']].append(c)
        source_count = 0
        for cid, records in sorted(grouped.items()):
            refs = [runs[p] for p in sorted({r['run_dir'] for r in records})]
            try:
                e = summarize(basin, cid, by_candidate[cid], records, refs)
            except ValueError as exc:
                exclusions.append({'basin': basin, 'candidate_id': cid, 'reason': str(exc), 'validated_epochs': len(records)})
                continue
            key = canonical_experience_identity(e)
            assert key not in raw
            raw[key] = e
            rows.append({'canonical_experience_hash': key, 'experience_id': e['experience_id'],
                         'task_id': e['task_id'], 'task_name': e['task_name'], 'basin_ids': basin, **rep[basin]})
            totals[e['budget_stage']] += 1
            totals[e['training_context']['completion_reason']] += 1
            totals['with_recorded_early_forecast'] += int('future_performance' in e)
            totals['selected_checkpoint_present'] += int(e['aggregation_provenance']['selected_checkpoint_present'])
            source_count += 1
        assert source_count > 0, basin
        audit.append({'basin': basin, 'eligible_records': source_count, 'raw_file': str(source),
                      'raw_sha256': inputs[str(source)], 'ledger_sha256': inputs[str(job / 'compute_ledger.json')]})
        print(json.dumps({'source_complete': len(audit), 'basin': basin, 'candidate_summaries': source_count}), flush=True)
    identity = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    sid = 'has100_reconciled_v11_chain_v2_' + identity[:16]
    write_memory_snapshot(out / 'snapshot.jsonl', rows=rows, experience_by_content=raw, snapshot_id=sid, vector_columns=C)
    semantics = expected_outcome_semantics()
    manifest = {'schema_version': 1, 'snapshot_id': sid, 'snapshot_file': 'snapshot.jsonl',
        'snapshot_sha256': sha256_file(out / 'snapshot.jsonl'), 'row_count': len(rows), 'source_task_count': 100,
        'vector_schema': HYDROLOGIC_VECTOR_SCHEMA, 'vector_columns': list(C),
        'normalization': old_manifest['normalization'], 'outcome_semantics': semantics,
        'selection_policy': {**old_manifest['selection_policy'], 'aggregation': 'one_configuration_chain_linked_stage_evidence_v2'},
        'source': {'projection_sha256': sha256_file(ROOT / 'features/projection.json'), 'provenance': audit}}
    write(out / 'snapshot.manifest.json', manifest)
    HydrologicMemorySnapshot(out / 'snapshot.manifest.json', expected_snapshot_id=sid)
    bindings = []
    for k in [0, 20, 40, 60, 80, 100]:
        dest = PAPER_CONFIG / 'bindings' / f'sources_{k:03d}'
        ids = panel['nested_source_sets']['order_1'][str(k)]
        export_source_subset(out / 'snapshot.manifest.json', make_source_selection(f'order_1_sources_{k:03d}', ids), dest)
        if k:
            m = read(dest / 'snapshot.manifest.json'); m['retrieval_rank_quotas'] = [4, 4, 3, 3, 2, 2, 1, 1]
            write(dest / 'snapshot.manifest.json', m)
            bindings.append({'sources': k, 'rows': m['row_count'], 'snapshot_id': m['snapshot_id']})
    changed = [p for p, h in inputs.items() if sha256_file(Path(p)) != h]
    assert not changed, changed
    write(ROOT / 'checks/source_input_hashes.json', inputs)
    report = {'status': 'rebuilt_without_training', 'snapshot_id': sid, 'source_count': len(audit),
              'independent_configuration_count': len(rows), 'counts': dict(totals), 'bindings': bindings,
              'exclusions': exclusions, 'old_inputs_unchanged': True, 'training_started': False,
              'test_data_read': False, 'inputs_checked': len(inputs),
              'calibration_note': 'Recorded early forecasts retained; existing same-basin/architecture calibration guards are unchanged.'}
    write(ROOT / 'checks/memory_rebuild.json', report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
