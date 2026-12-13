"""Shared module-derived composition space and upstream BOHB suggestions.

Graph choices are freshly enumerated from registered modules to operator
closure. No historical graphs, training results or weights define this space.
Random search never receives scores for proposing its next configuration.
"""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace


def plain_configuration(config):
    return {str(k):v.item() if hasattr(v,'item') else v for k,v in dict(config).items()}


class StudySearchSpace:
    def __init__(self, directory: Path, settings: dict, seed: int, *, lstm_only=False):
        import ConfigSpace as CS
        self.directory=Path(directory)
        state=json.loads((self.directory/'space.json').read_text())
        if state['status']!='closed_under_registered_operators':
            raise ValueError('Composition grammar enumeration is incomplete')
        self.graphs={key:json.loads((self.directory/'graphs'/(key+'.json')).read_text()) for key in sorted(state['queue'])}
        if lstm_only:
            roots=[k for k in state['seed_hashes'] if self.graphs[k]['architecture_family']=='pure_data_driven'
                   and self.graphs[k]['data_driven_backbone']=='lstm']
            if len(roots)!=1:raise ValueError('Expected one registered pure LSTM root')
            self.graphs={roots[0]:self.graphs[roots[0]]}
        self.cs=CS.ConfigurationSpace(seed=seed)
        self.cs.add_hyperparameter(CS.CategoricalHyperparameter('graph',list(self.graphs)))
        for name,field in [('hidden_size','hidden_sizes'),('batch_size','batch_sizes'),
                           ('seq_length','sequence_lengths'),('output_dropout','output_dropouts')]:
            self.cs.add_hyperparameter(CS.CategoricalHyperparameter(name,settings[field]))
        self.cs.add_hyperparameter(CS.UniformFloatHyperparameter('learning_rate',
            settings['learning_rate']['minimum'],settings['learning_rate']['maximum'],log=True))
        constrained=[key for key,row in self.graphs.items() if row['architecture']['hydrograph_execution']['executable_plan'].get('loss_terms')]
        if constrained:
            self.cs.add_hyperparameter(CS.CategoricalHyperparameter('physics_weight_index',list(range(len(settings['physics_weight_options'])))))
            self.cs.add_condition(CS.InCondition(self.cs['physics_weight_index'],self.cs['graph'],constrained))
        self.settings=settings

    def random_configuration(self):
        return plain_configuration(self.cs.sample_configuration())

    def architecture(self, config):
        return deepcopy(self.graphs[config['graph']]['architecture'])

    def active_parameters(self, config):
        return {k:v for k,v in config.items() if k!='graph'}


class StudyBOHB:
    """Use the published HpBandSter density estimator, with its default settings."""
    def __init__(self, space: StudySearchSpace):
        from hpbandster.optimizers.config_generators.bohb import BOHB
        self.generator=BOHB(space.cs)

    def suggest(self, epoch_budget):
        config,info=self.generator.get_config(epoch_budget)
        return plain_configuration(config),info

    def observe(self, config, epoch_budget, score, trial_id):
        # HpBandSter minimizes a loss; NSE is maximized. A failed candidate
        # enters upstream's normal failed-result handling, not a fake score.
        self.generator.new_result(SimpleNamespace(id=trial_id,kwargs={'config':config,'budget':epoch_budget},
            result={'loss':-float(score)} if score is not None else None,exception=None))


def hyperband_bracket(iteration: int, settings: dict):
    """Same bracket counts as HpBandSter BOHB.get_next_iteration (eta=3)."""
    budgets=settings['BOHB_stage_epoch_totals'];eta=settings['BOHB_reduction_factor']
    stages=len(budgets);s=stages-1-iteration%stages
    n0=(stages//(s+1))*eta**s
    return [{'epochs':budget,'count':max(n0//eta**i,1)} for i,budget in enumerate(budgets[-s-1:])]
