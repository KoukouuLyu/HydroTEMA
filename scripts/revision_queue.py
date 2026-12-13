"""HAS-only queue; no auto-resume of interrupted workers, no completed reruns."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from revision_contract import ROOT, jobs, read, validate_launch
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor')]


def save(path, value):
    temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(value, indent=2)); temp.replace(path)


def existing_status(job):
    output = ROOT / job['output']
    if not output.exists(): return 'pending'
    p = output / 'worker_status.json'
    for attempt in range(3):
        try: return read(p)['status']
        except (OSError, ValueError):
            if attempt < 2: time.sleep(.2)
    # An interrupted/ambiguous task is held for reconciliation, never restarted.
    return 'held_unreconciled'


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--execute', action='store_true')
    args = p.parse_args(); all_jobs = jobs()
    if not args.execute:
        print(json.dumps({'status': 'prepared_only', 'jobs': len(all_jobs), 'training_started': False})); return
    binding = validate_launch(); runtime = ROOT / 'runtime'; runtime.mkdir(exist_ok=True)
    lock = (runtime / 'queue.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = runtime / 'queue_status.json'
    if previous.exists():
        for worker in read(previous).get('active', []):
            proc = ROOT.__class__(f"/proc/{worker['pid']}/cmdline")
            if proc.exists() and worker['job_id'].encode() in proc.read_bytes():
                raise RuntimeError('Previous worker still alive; require explicit adoption before queue restart')
    states = {j['id']: existing_status(j) for j in all_jobs}
    pending = [j for j in all_jobs if states[j['id']] == 'pending']
    active = {}; stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    signalled = False
    while pending or active:
        for jid, item in list(active.items()):
            if item['process'].poll() is not None:
                item['log'].close(); states[jid] = existing_status(item['job'])
                if states[jid] == 'running': states[jid] = 'held_unreconciled'
                del active[jid]
        if stopping and not signalled:
            for item in active.values(): item['process'].send_signal(signal.SIGTERM)
            signalled = True
        if not stopping:
            for gpu in range(8):
                count = sum(x['gpu'] == gpu for x in active.values())
                while pending and count < binding['workers_per_gpu']:
                    job = pending.pop(0); env = dict(os.environ); env['CUDA_VISIBLE_DEVICES'] = str(gpu)
                    logs = runtime / 'worker_logs'; logs.mkdir(exist_ok=True)
                    log = (logs / (job['id'] + '.log')).open('a')
                    command = [sys.executable, str(ROOT / 'scripts/revision_worker.py'), '--job-id', job['id'], '--execute']
                    process = subprocess.Popen(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    active[job['id']] = {'process': process, 'job': job, 'gpu': gpu, 'log': log}
                    states[job['id']] = 'running'; count += 1
        save(previous, {'updated_unix': time.time(), 'status': 'stopping' if stopping else 'running',
            'total_jobs': len(all_jobs), 'pending': [j['id'] for j in pending], 'states': states,
            'active': [{'job_id': k, 'pid': v['process'].pid, 'gpu': v['gpu']} for k,v in active.items()],
            'automatic_retry': False, 'local_llm_slots': 32})
        if stopping and not active: break
        if pending or active: time.sleep(5)
    save(previous, {'updated_unix': time.time(), 'status': 'stopped' if stopping else 'queue_terminal',
        'total_jobs': len(all_jobs), 'pending': [j['id'] for j in pending], 'states': states, 'active': [],
        'automatic_retry': False, 'local_llm_slots': 32})


if __name__ == '__main__': main()
