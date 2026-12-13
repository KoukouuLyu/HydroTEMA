"""Opt-in shared limits for the four-arm research comparison."""
from __future__ import annotations
from copy import deepcopy
import math
from pathlib import Path
from typing import Any, Mapping


def graph_within_limits(architecture: Mapping[str, Any], limits: Mapping[str, Any]) -> bool:
    if not limits:
        return True
    graph = architecture.get('canonical_graph_ir') or {}
    nodes = graph.get('nodes') or []
    return (sum(n.get('role') == 'data_driven' for n in nodes) == limits['neural_backbones']
            and sum(n.get('node_type') in {'process', 'conceptual'} for n in nodes) <= limits['process_nodes']
            and sum(n.get('node_type') == 'constraint' for n in nodes) <= limits['constraint_nodes']
            and (limits.get('edit_depth') is None or
                 int(architecture.get('comparison_edit_depth', 0)) <= limits['edit_depth']))


def normalize_parameters(config: dict, family: str) -> dict:
    """Project proposed settings into the same declared domain; record changes."""
    before = deepcopy(config)
    def nearest(value, allowed):
        return min(allowed, key=lambda x: (abs(float(value) - x), x))
    lr = config.get('learning_rate', .001)
    if isinstance(lr, dict):
        lr = lr[min(lr, key=int)]
    if not math.isfinite(float(lr)):
        raise ValueError('Non-finite proposed learning rate')
    config['learning_rate'] = min(.001, max(.0001, float(lr)))
    config['hidden_size'] = nearest(config.get('hidden_size', 64), range(32, 257, 32))
    config['batch_size'] = nearest(config.get('batch_size', 64), [32, 64, 128])
    config['seq_length'] = nearest(config.get('seq_length', 365),
                                   [180, 365, 730] if family == 'pure_data_driven' else [90, 180, 365])
    config['output_dropout'] = min(.5, max(0., float(config.get('output_dropout', .2))))
    # Same numerical defaults; these are not additional tuning dimensions.
    config.update(optimizer='Adam', initial_forget_bias=3, clip_gradient_norm=1,
                  num_workers=0, log_tensorboard=False, save_train_data=False,
                  save_validation_results=False, validate_every=1, save_weights_every=1)
    return {k: {'proposed': before.get(k), 'effective': v} for k, v in config.items() if before.get(k) != v}


def apply_config_limits(task, architecture, config_path):
    if task.config.constraints.get('first_wave_settings'):
        from hydroautoscientist.experimentation.study_agents import normalize_study_parameters
        from hydroautoscientist.experimentation.study_execution import save_json
        from ruamel.yaml import YAML
        path=Path(config_path);yaml=YAML();config=yaml.load(path)
        changes=normalize_study_parameters(config,task.config.constraints['first_wave_settings'])
        yaml.dump(config,path)
        save_json(path.parent/'study_parameter_projection_latest.json',{'changes':changes})
        return changes
    if not task.config.constraints.get('comparison_limits', {}).get('enabled'):
        return {}
    from ruamel.yaml import YAML
    import json
    path = Path(config_path)
    yaml = YAML()
    config = yaml.load(path)
    changes = normalize_parameters(config, architecture['architecture_type'])
    with path.open('w') as stream:
        yaml.dump(config, stream)
    record = path.parent / 'comparison_parameter_projection.jsonl'
    with record.open('a') as stream:
        stream.write(json.dumps({'changes': changes}, default=str) + '\n')
    return changes


def minimum_retry_required(constraints, architecture, exp_result, training_runs):
    limits = constraints.get('comparison_limits') or {}
    if not limits.get('enabled') or not exp_result.get('model_path') or exp_result.get('repeat_config_blocked'):
        return False
    from hydroautoscientist.domain.mechanism_graph import architecture_graph_hash
    graph_hash = architecture_graph_hash(architecture or {})
    from hydroautoscientist.search.local_trial_portfolio import known_graph_opportunities
    count = known_graph_opportunities(constraints).get(graph_hash, 0)
    return bool(graph_hash and count < limits['minimum_configurations']
                and training_runs < int(constraints['max_training_runs']))
