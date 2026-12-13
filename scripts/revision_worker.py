"""One HAS revision task; preparation is the default, training is locked."""
from __future__ import annotations
import argparse
import asyncio
import fcntl
import json
import signal
import sys
import time
from pathlib import Path
from revision_contract import ROOT, read, digest, get_job, settings, configure_environment, make_task_config, validate_launch
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor')]


async def run(args):
    job = get_job(args.job_id)
    if not args.execute:
        print(json.dumps({'job': job, 'status': 'prepared_only', 'training_started': False})); return
    validate_launch(worker=True)  # MUST precede any run directory/ledger creation.
    output = ROOT / job['output']
    configure_environment(output)
    from hydroautoscientist.config.settings import get_settings
    get_settings.cache_clear()
    from hydroautoscientist.experimentation.study_execution import ComputeLedger, StudyBudgetExhausted, StudyServicePaused, save_json, finalize_worker_output
    from hydroautoscientist.experimentation.study_runner import StudyTrainingRunner
    from hydroautoscientist.experimentation.study_agents import StudyExperimenter, StudyNavigator
    from hydroautoscientist.model_clients.study_flash import StudyFlashClient
    from hydroautoscientist.agents.planner import PlannerAgent
    from hydroautoscientist.agents.evaluator import EvaluatorAgent
    import xarray as xr
    import neuralhydrology
    if not Path(neuralhydrology.__file__).resolve().is_relative_to(ROOT / 'vendor'):
        raise ValueError('Wrong NeuralHydrology implementation imported')
    manifest = read(ROOT / 'data/data_manifest.json')
    rec = next(r for r in manifest['records'] if r['basin_id'] == job['basin'])
    if digest(ROOT / 'data' / rec['file']) != rec['sha256']:
        raise ValueError('Frozen native data changed')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'worker.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (output / 'worker_status.json').exists():
        previous = read(output / 'worker_status.json')
        if previous['status'] in {'workflow_completed', 'budget_finished'}:
            raise ValueError('Completed task must not rerun')
        if not args.resume:
            raise ValueError('Existing unfinished task requires explicit same-task --resume')
    elif args.resume:
        raise ValueError('Cannot resume a task that has not run')
    s = settings(); ledger = output / 'compute_ledger.json'
    ComputeLedger(ledger, 7200, snapshot_seconds=[3600], accounting=s['compute_time_accounting'])
    basin_file = output / 'basin.txt'; basin_file.write_text(job['basin'] + '\n')
    config = make_task_config(job, basin_file)
    save_json(output / 'revision_runtime_binding.json', {'job': job,
        'protocol': config.constraints['experiment_protocol'], 'settings': s,
        'package_manifest_sha256': digest(ROOT / 'package_manifest.json')})
    with xr.open_dataset(ROOT / 'data' / rec['file']) as ds:
        q = ds.streamflow.sel(date=slice('1997-10-01', '1999-09-30')).to_series()
        dates = [str(d.date()) for d in q.index[q.notna()]]
    runner = StudyTrainingRunner(ledger_path=ledger, settings=s, basin=job['basin'], validation_dates=dates)
    started = time.monotonic(); nav = None
    state = {'status': 'running', 'job_id': job['id'], 'method': job['method'], 'basin': job['basin'],
        'budget_seconds': 7200, 'started_unix': time.time(), 'formal_training': True,
        'independent_test_Q_read': False, 'seed': 91611, 'resumed': args.resume}
    save_json(output / 'worker_status.json', state)
    def partial(status, error):
        if nav:
            try: nav.build_partial_results(status=status, error=error)
            except Exception as exc: state['workflow_report_error'] = f'{type(exc).__name__}: {exc}'
    try:
        client = StudyFlashClient(event_log=output / 'llm_events.jsonl')
        exp = StudyExperimenter(runner=runner, settings=s, llm_client=client, progressive=True)
        nav = StudyNavigator(ledger_path=ledger, study_settings=s, llm_client=client,
            planner=PlannerAgent(llm_client=client), evaluator=EvaluatorAgent(llm_client=client), experimenter=exp)
        name = job['id']
        if args.resume:
            if not (get_settings().tasks_path / name).is_dir():
                raise RuntimeError('Existing ledger lacks its workflow checkpoint; do not restart from zero')
            await nav.resume_workflow(name)
        else:
            await nav.run_workflow(config, name)
        state['status'] = 'workflow_completed'
    except StudyBudgetExhausted:
        state['status'] = 'budget_finished'; partial('completed', 'approved_compute_budget_finished')
    except StudyServicePaused as exc:
        state.update(status='paused_service', error=str(exc)); partial('interrupted', str(exc))
    except BaseException as exc:
        state.update(status='paused_execution', error=f'{type(exc).__name__}: {exc}')
        partial('interrupted', state['error'])
        raise
    finally:
        try: state = finalize_worker_output(output, state, started)
        finally: lock.close()
    print(json.dumps(state))


async def with_signals(args):
    loop = asyncio.get_running_loop(); task = asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, task.cancel)
    try: await run(args)
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT): loop.remove_signal_handler(sig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job-id', required=True)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--resume', action='store_true')
    asyncio.run(with_signals(p.parse_args()))
