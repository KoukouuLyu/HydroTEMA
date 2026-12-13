"""Shared search-domain and upstream BOHB behavior; no hydrology training."""
import json
from pathlib import Path

import numpy as np
import pytest

from hydroautoscientist.experimentation.study_agents import normalize_study_parameters
from hydroautoscientist.search.study_search import hyperband_bracket, plain_configuration

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def settings():
    return json.loads((ROOT/'experiments/paper/configs/first_wave_settings.proposed.json').read_text())['settings']


def test_joint_parameters_share_frozen_bounds(settings):
    config={'seq_length':730,'learning_rate':.01,'hidden_size':256,'batch_size':32,'output_dropout':.5,
            'regularization':[['physics_penalty',{'mode':'adaptive','initial_weight':7}]]}
    changes=normalize_study_parameters(config,settings)
    assert config['seq_length']==365 and config['learning_rate']==.003
    assert config['hidden_size']==128 and config['batch_size']==64 and config['output_dropout']==.4
    assert config['regularization'][0][1]==settings['physics_weight_options'][3]
    assert 'seq_length' in changes


def test_generated_config_cannot_use_observed_flow_or_change_validation(settings):
    config={'dynamic_inputs':['streamflow'],'predict_last_n':90,
            'validation_end_date':'30/09/2009','head':'gmm',
            'dynamics_embedding':{'hiddens':[30,20,64]}}
    normalize_study_parameters(config,settings)
    assert config['dynamic_inputs']==['prcp','tmax','tmin','srad','vp','pet']
    assert config['predict_last_n']==1 and config['head']=='regression'
    assert config['validation_end_date']=='30/09/1999'
    assert config['dynamics_embedding'] is None


def test_bohb_runs_full_cycle_of_brackets(settings):
    schedules=[hyperband_bracket(i,settings) for i in range(4)]
    assert [[v['epochs'] for v in s] for s in schedules]==[[5,15,45,135],[15,45,135],[45,135],[135]]
    assert [[v['count'] for v in s] for s in schedules]==[[27,9,3,1],[9,3,1],[6,2],[4]]
    assert hyperband_bracket(4,settings)==schedules[0]


def test_numpy_parameters_are_plain_reproducible_json():
    value=plain_configuration({'hidden_size':np.int64(64),'learning_rate':np.float64(.001)})
    assert json.loads(json.dumps(value))=={'hidden_size':64,'learning_rate':.001}


def test_upstream_bohb_observations_enable_model_based_proposals():
    CS=pytest.importorskip('ConfigSpace')
    from hpbandster.optimizers.config_generators.bohb import BOHB
    from types import SimpleNamespace
    space=CS.ConfigurationSpace(seed=91611)
    space.add(CS.UniformFloatHyperparameter('x',0,1))
    generator=BOHB(space);np.random.seed(91611)
    model_picks=0
    for i in range(30):
        config,info=generator.get_config(5)
        model_picks+=info['model_based_pick']
        generator.new_result(SimpleNamespace(id=i,kwargs={'config':config,'budget':5},
                                             result={'loss':config['x']**2},exception=None))
    assert generator.kde_models and model_picks>0
