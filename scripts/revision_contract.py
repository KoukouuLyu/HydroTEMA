"""Frozen HAS-only task identities, settings, and explicit launch guard."""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_CONFIG = ROOT / 'experiments/paper/configs'
METHODS = ('HAS_zero', 'HAS_020', 'HAS_040', 'HAS_060', 'HAS_080', 'HAS_100')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jobs():
    return read(PAPER_CONFIG / 'jobs.json')['jobs']


def settings():
    return read(PAPER_CONFIG / 'revision_settings.json')['settings']


def get_job(job_id):
    found = [x for x in jobs() if x['id'] == job_id]
    if len(found) != 1:
        raise ValueError('Job is not one of the 200 frozen HAS-only tasks')
    job = found[0]
    assert job['method'] in METHODS
    assert job['budget_seconds'] == 7200 and job['snapshot_seconds'] == [3600] and job['seed'] == 91611
    assert (ROOT / job['output']).resolve().is_relative_to(ROOT / 'runs')
    return job


def memory_protocol(method):
    count = 0 if method == 'HAS_zero' else int(method.split('_')[1])
    directory = PAPER_CONFIG / 'bindings' / f'sources_{count:03d}'
    protocol = read(directory / 'binding.json')['protocol']
    if count:
        protocol['memory_snapshot_path'] = str(directory / 'snapshot.manifest.json')
    return {**protocol, 'experiment_seed': 91611, 'budget_mode': 'progressive'}


def configure_environment(output):
    os.environ.update(HAS_WORKSPACE_PATH=str(output / 'workspace'),
        HAS_PROJECT_CONFIG_PATH=str(ROOT / 'config/project_config.yaml'),
        NEURALHYDROLOGY_PATH=str(ROOT / 'vendor'),
        HAS_REQUIRE_PRECOMPUTED_PET='1', HAS_SCALER_TRAIN_ONLY='1', OMP_NUM_THREADS='1',
        HAS_FIRST_WAVE_LLM_LOCK_DIR=str(ROOT / 'runtime/llm_slots'), HAS_FIRST_WAVE_LLM_SLOTS='32',
        MPLCONFIGDIR=str(output / 'matplotlib_cache'))


def make_task_config(job, basin_file):
    from hydroautoscientist.domain.task import TaskConfig
    panel = read(PAPER_CONFIG / 'panel.json')
    expected = panel['target_basins'] if job['method'] == 'HAS_100' else panel['mechanism_target_basins']
    assert job['basin'] in expected and job['basin'] not in panel['source_basins']
    s = settings()
    representation = next(r for r in read(PAPER_CONFIG / 'representations.json')['rows'] if r['basin_id'] == job['basin'])
    return TaskConfig(data_config={
        'dataset': 'caravan', 'data_dir': str(ROOT / 'data/training_data'), 'basin_file': basin_file,
        'train_start_date': '01/10/1990', 'train_end_date': '30/09/1997',
        'validation_start_date': '01/10/1997', 'validation_end_date': '30/09/1999',
        'test_start_date': '01/10/1997', 'test_end_date': '30/09/1999',
        'dynamic_inputs': ['prcp', 'tmax', 'tmin', 'srad', 'vp', 'pet'], 'static_attributes': [],
    }, constraints={
        'seed_override': 91611, 'evaluation_period': 'validation', 'comparison_evaluation_period': 'validation',
        'max_training_runs': 1000000000, 'max_search_rounds': 1000000000, 'max_iterations': 1000000000,
        'experiment_protocol': memory_protocol(job['method']), 'first_wave_settings': s,
        'graph_search': {'enabled': True, 'backbones': ['lstm', 'gru'],
            'families': ['pure_data_driven', 'hybrid', 'physics_guided'],
            'initial_process_compositions': True, 'internal_flux_partitions': True,
            'expand_evaluated_graphs': True, 'comparison_graph_limits': s['graph_limits']},
        'basin_representation': representation,
    }, research_notes='Frozen HAS revision v11. Original sources only; independently restart each target task. Validation-only search. No lagged observed flow, target result import, cross-task memory, or test Q access.')


def validate_launch(*, worker=False):
    if not (ROOT / 'launch_authorization.json').is_file():
        raise ValueError('Training is disabled in the public research snapshot')
    auth = read(ROOT / 'launch_authorization.json')
    if not auth.get('formal_training_enabled'):
        raise ValueError('Training is disabled: package preparation only; await user launch authorization')
    if auth.get('package_manifest_sha256') != digest(ROOT / 'package_manifest.json'):
        raise ValueError('Authorization does not match the frozen package')
    manifest = read(ROOT / 'package_manifest.json')
    for relative, expected in manifest['sha256'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Frozen package changed: ' + relative)
    binding = read(ROOT / 'runtime/hardware_binding.json')
    if not binding.get('approved') or binding.get('gpu_count') != 8:
        raise ValueError('The future eight-GPU server is not bound and approved')
    if auth.get('hardware_binding_sha256') != digest(ROOT / 'runtime/hardware_binding.json'):
        raise ValueError('Hardware binding changed')
    if binding.get('local_llm_slots') != 32 or not 1 <= binding.get('workers_per_gpu', 0) <= 8:
        raise ValueError('Invalid concurrency binding')
    import torch
    if str(torch.__version__) != binding['torch']:
        raise ValueError('Torch version differs from the approved runtime')
    if str(torch.__version__) != '2.13.0+cu126':
        raise ValueError('Revision preserves the v10 declared Torch/CUDA version')
    actual_uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    if actual_uuids != binding.get('gpu_uuids'):
        raise ValueError('GPU identities differ from the bound server')
    count = 1 if worker else 8
    if torch.cuda.device_count() != count or any('4090' not in torch.cuda.get_device_name(i) for i in range(count)):
        raise ValueError('Expected the explicitly bound RTX 4090 device allocation')
    if not os.environ.get('LLM_API_KEY') or not os.environ.get('DEEPSEEK_API_KEY'):
        raise ValueError('External inference credentials are missing; no training started')
    return binding
