"""Targeted revision regression checks; no training and no network requests."""
import asyncio
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from revision_contract import settings, jobs, get_job, make_task_config, configure_environment
from rebuild_memory import summarize, completion
from hydroautoscientist.experimentation.config_generator import ConfigGenerator
from hydroautoscientist.experimentation.study_agents import normalize_study_parameters, StudyExperimenter
from hydroautoscientist.experimentation.study_runner import StudyTrainingRunner
from hydroautoscientist.experimentation.study_execution import StudyServicePaused


@pytest.fixture(autouse=True)
def isolated_environment():
    before = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear(); os.environ.update(before)
        from hydroautoscientist.config.settings import get_settings
        get_settings.cache_clear()


def test_job_scope_200_unique_independent_tasks():
    js=jobs(); assert len(js)==200 and len({(j['method'],j['basin']) for j in js})==200
    assert sum(j['method']=='HAS_100' for j in js)==100
    for m in ('HAS_zero','HAS_020','HAS_040','HAS_060','HAS_080'):
        assert sum(j['method']==m for j in js)==20
    for j in js: assert get_job(j['id'])==j
    with pytest.raises(ValueError): get_job('BOHB__camels_01')


@pytest.mark.parametrize('script,args', [
    ('revision_queue.py', ['--execute']),
    ('revision_worker.py', ['--job-id',jobs()[0]['id'],'--execute']),
])
def test_launch_lock_precedes_run_creation(script,args):
    assert not (ROOT/'runs').exists()
    r=subprocess.run([sys.executable,str(ROOT/'scripts'/script),*args],capture_output=True,text=True)
    assert r.returncode!=0 and 'Training is disabled' in r.stderr
    assert not (ROOT/'runs').exists()


@pytest.mark.parametrize('seq,width,batch,drop,lr',[(90,32,64,0.,.0001),(180,64,128,.2,.002),(365,128,256,.4,.003)])
def test_all_approved_choices_survive_the_parameter_pipeline(seq,width,batch,drop,lr):
    proposed=dict(seq_length=seq,hidden_size=width,batch_size=batch,dropout=drop,learning_rate=lr)
    accepted=ConfigGenerator._study_hyperparameters(proposed,settings())
    normalize_study_parameters(accepted,settings())
    assert [accepted[k] for k in ('seq_length','hidden_size','batch_size','output_dropout','learning_rate')]==[seq,width,batch,drop,lr]


def test_missing_and_conflicting_choices_do_not_become_silent_defaults():
    p=dict(seq_length=90,hidden_size=32,batch_size=64,dropout=.4,learning_rate=.002)
    with pytest.raises(ValueError): ConfigGenerator._study_hyperparameters({k:v for k,v in p.items() if k!='seq_length'},settings())
    with pytest.raises(ValueError): ConfigGenerator._study_hyperparameters(dict(p,output_dropout=.2),settings())
    with pytest.raises(ValueError): ConfigGenerator._study_hyperparameters(dict(p,learning_rate=float('nan')),settings())


def test_fine_tuning_keeps_approved_range_and_compares_effective_values(tmp_path):
    configure_environment(tmp_path)
    agent=StudyExperimenter(runner=None,settings=settings())
    current=dict(seq_length=90,hidden_size=32,batch_size=64,output_dropout=.2,learning_rate=.001,epochs=5)
    assert agent._sanitize_parameter_updates({'learning_rate':.0025},current)['learning_rate']==.0025
    assert agent._sanitize_parameter_updates({'dropout':0.},current)['output_dropout']==0.
    assert not agent._sanitize_parameter_updates({'seq_length':120},current)
    assert agent._sanitize_parameter_updates({'seq_length':180},current)['seq_length']==180
    assert agent._sanitize_parameter_updates({'output_dropout':.2},dict(current,output_dropout=0.))['output_dropout']==.2


def test_stage_and_hyperparameter_identity_are_different():
    c={'model':'graph_a','epochs':5,'seq_length':90,'hidden_size':32,'batch_size':64,'output_dropout':.4,'learning_rate':.002,'seed':91611}
    identity=StudyTrainingRunner.candidate_identity
    assert identity(c)==identity(dict(c,epochs=135,continue_from_epoch=15))
    for key,value in [('seq_length',180),('learning_rate',.003),('hidden_size',64),('model','graph_b')]:
        assert identity(c)!=identity(dict(c,**{key:value}))


@pytest.mark.asyncio
async def test_old_weights_cannot_be_resumed_into_a_new_task(tmp_path):
    runner=StudyTrainingRunner(ledger_path=tmp_path/'new'/'compute_ledger.json', settings=settings(), basin='camels_01', validation_dates=[])
    with pytest.raises(ValueError,match='this isolated task'):
        await runner.continue_training(config_path=tmp_path/'new'/'config.yml',source_run_dir=tmp_path/'old'/'run')


def test_continuations_are_merged_and_partial_runs_are_not_full(tmp_path):
    e=dict(execution_mode='fresh_training',independent_sample=True,experience_id='first',run_dir=str(tmp_path),
        architecture={'architecture_family':'hybrid'},task_id='source',task_name='source',
        training_context={'observed_epochs':5},future_performance={'predicted_full_nse':.5})
    later=dict(e,experience_id='later',execution_mode='checkpoint_continuation',independent_sample=False)
    r=dict(candidate_id='c',epoch=25,run_dir=str(tmp_path),validation_NSE=-.1,consumed_at_validation_seconds=100,
           validation_dates_sha256='dates',checkpoint=str(tmp_path/'w'),checkpoint_sha256='recorded')
    info=[{'path':str(tmp_path),'context':{'stage_epoch_target':135},'state':{'last_epoch':25,'early_stopped':False}}]
    partial=summarize('camels_01','c',[e,later,later],[r],info)
    assert not partial['final_outcome'] and partial['budget_stage']=='extended_proxy_15'
    assert partial['early_evidence']['NSE']==-.1
    assert partial['aggregation_provenance']['raw_record_count']==3
    info[0]['state']['early_stopped']=True
    complete=summarize('camels_01','c',[e,later],[r],info)
    assert complete['budget_stage']=='full_run' and complete['final_outcome']['NSE']==-.1
    assert complete['future_performance']['predicted_full_nse']==.5
    assert complete['execution_mode']=='independent_candidate_summary'
    with pytest.raises(ValueError,match='missing_fresh'): summarize('camels_01','c',[later],[r],info)
    assert completion([{'last_epoch':10,'early_stopped':True}],[{'stage_epoch_target':135}])[2] is False


def test_full_result_and_early_forecast_cannot_cross_cold_restart_chains(tmp_path):
    a=tmp_path/'a';b=tmp_path/'b'
    ea=dict(execution_mode='fresh_training',independent_sample=True,experience_id='a',run_dir=str(a),
        architecture={'architecture_family':'hybrid'},task_id='source',task_name='source',
        training_context={'observed_epochs':5},future_performance={'predicted_full_nse':.2})
    eb=dict(ea,experience_id='b',run_dir=str(b),future_performance={'predicted_full_nse':.9})
    rows=[dict(candidate_id='c',epoch=25,run_dir=str(a),validation_NSE=.4,consumed_at_validation_seconds=100,
               validation_dates_sha256='dates',checkpoint=str(a/'w'),checkpoint_sha256='a'),
          dict(candidate_id='c',epoch=3,run_dir=str(b),validation_NSE=.8,consumed_at_validation_seconds=200,
               validation_dates_sha256='dates',checkpoint=str(b/'w'),checkpoint_sha256='b')]
    info=[{'path':str(a),'context':{'stage_epoch_target':135},'state':{'last_epoch':25,'early_stopped':True}},
          {'path':str(b),'context':{'stage_epoch_target':5},'state':{'last_epoch':3}}]
    result=summarize('camels_01','c',[ea,eb],rows,info)
    assert result['final_outcome']['NSE']==.4 and result['future_performance']['predicted_full_nse']==.2
    assert result['aggregation_provenance']['selected_training_chain']==str(a)


@pytest.mark.asyncio
async def test_real_config_generator_uses_study_prompt_and_preserves_large_learning_rate(tmp_path):
    configure_environment(tmp_path)
    from hydroautoscientist.config.settings import get_settings
    get_settings.cache_clear()
    from hydroautoscientist.domain.task import Task
    from hydroautoscientist.domain.experiment import Experiment
    # Generic config generation of a standard architecture, with only the LLM
    # boundary replaced. Uses the real task data discovery and YAML writer.
    calls=[]
    class Fake:
        async def chat(self, messages, **kwargs):
            calls.append(messages)
            return json.dumps(dict(seq_length=90,hidden_size=32,batch_size=64,dropout=.4,learning_rate=.0025,physics_weight_index=3))
    f=tmp_path/'basin.txt';f.write_text(jobs()[0]['basin']+'\n')
    task=Task(id='check',name='check',config=make_task_config(jobs()[0],f),workspace_path=tmp_path)
    exp=Experiment(id='exp',name='check',task_id='check',config_path=tmp_path/'config.yml')
    architecture={'architecture_type':'pure_data_driven','model_name':'cudalstm','data_driven_model':{'model_type':'lstm'}}
    generator=ConfigGenerator(llm_client=Fake())
    path=await generator.generate_config(task,architecture,exp)
    config=YAML(typ='safe').load(path);normalize_study_parameters(config,settings())
    assert config['seq_length']==90 and config['output_dropout']==.4 and config['learning_rate']==.0025
    text='\n'.join(m['content'] for c in calls for m in c)
    assert 'Required keys and allowed values' in text and '0.003' in text
    assert generator.last_generation_metadata['parameter_suggestion_audit']['proposed']['dropout']==.4


@pytest.mark.asyncio
async def test_bad_json_pauses_instead_of_training_default_config(tmp_path,monkeypatch):
    configure_environment(tmp_path)
    from hydroautoscientist.config.settings import get_settings
    get_settings.cache_clear()
    from hydroautoscientist.domain.task import Task
    from hydroautoscientist.domain.experiment import Experiment
    f=tmp_path/'basin.txt';f.write_text(jobs()[0]['basin']+'\n')
    task=Task(id='check',name='check',config=make_task_config(jobs()[0],f),workspace_path=tmp_path)
    exp=Experiment(id='exp',name='check',task_id='check',config_path=tmp_path/'config.yml')
    class Fake:
        async def chat(self,*a,**k): return '{}'
    generator=ConfigGenerator(llm_client=Fake())
    with pytest.raises(StudyServicePaused):
        await generator.generate_config(task,{'architecture_type':'pure_data_driven','model_name':'cudalstm','data_driven_model':{'model_type':'lstm'}},exp)
    assert not exp.config_path.exists()
