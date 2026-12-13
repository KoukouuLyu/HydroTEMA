"""Check scientific stop/selection and inference failover without real training/APIs."""
import json
import time

import httpx
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from hydroautoscientist.experimentation.study_execution import (
    ComputeLedger, StudyBudgetExhausted, StudyServicePaused, validation_score,
)
from hydroautoscientist.model_clients.study_flash import StudyFlashClient


def test_failure_charged_resume_preserves_limit_and_negative_score(tmp_path):
    path=tmp_path/'budget.json'
    ledger=ComputeLedger(path,10)
    with pytest.raises(ValueError):
        with ledger.phase('failed',deadline=False):
            time.sleep(.005)
            raise ValueError('deliberate candidate failure')
    assert ledger.consumed>=.005
    checkpoint=tmp_path/'model.pt';torch.save({'weight':torch.tensor([1.])},checkpoint)
    with ledger.phase('valid',deadline=False):
        ledger.admit(checkpoint=checkpoint,score=-2.,candidate_id='a',epoch=1,
                     valid_dates_hash='x',expected_dates_hash='x',run_dir=tmp_path)
    resumed=ComputeLedger(path,10)
    assert resumed.consumed==ledger.consumed
    assert resumed.best()['validation_NSE']==-2
    with pytest.raises(ValueError,match='Cannot change'):
        ComputeLedger(path,11)
    checkpoint.write_bytes(b'altered')
    with pytest.raises(ValueError,match='changed'):
        resumed.best()


def test_expired_deadline_cannot_admit_an_incomplete_candidate(tmp_path):
    ledger=ComputeLedger(tmp_path/'budget.json',.03)
    with pytest.raises(StudyBudgetExhausted):
        with ledger.phase('incomplete_validation'):
            time.sleep(.1)
    assert ledger.best() is None and ledger.remaining==0
    assert ledger.state['segments'][0]['status']=='budget_exhausted'
    assert ComputeLedger(ledger.path).consumed>=.03


def test_common_validation_mask_rejects_missing_date_and_nonfinite_prediction():
    dates=pd.date_range('1997-10-01',periods=4)
    ds=xr.Dataset({'streamflow_obs':('date',[1.,np.nan,3.,4.]),
                   'streamflow_sim':('date',[1.,0.,3.,4.])},coords={'date':dates})
    expected=['1997-10-01','1997-10-03','1997-10-04']
    result={'camels_01':{'1D':{'xr':ds}}}
    assert validation_score(result,'camels_01',expected)[0]==1
    with pytest.raises(ValueError,match='mask'):
        validation_score(result,'camels_01',expected[:-1])
    ds['streamflow_sim'][2]=np.nan
    with pytest.raises(ValueError,match='predictions'):
        validation_score(result,'camels_01',expected)


@pytest.mark.asyncio
async def test_both_routes_keep_contract_three_attempts_each(tmp_path):
    requests=[]
    def respond(request):
        requests.append((str(request.url),json.loads(request.content)))
        return httpx.Response(503,request=request,json={'error':'temporary'})
    client=StudyFlashClient(event_log=tmp_path/'calls.jsonl',primary_base_url='https://primary.example/v1',primary_key='mock',fallback_key='mock',
                            retry_waits=(0,0),transport=httpx.MockTransport(respond))
    with pytest.raises(StudyServicePaused):
        await client._post_completion({'messages':[],'max_tokens':1,'temperature':1})
    assert len(requests)==6
    assert all('primary.example' in r[0] for r in requests[:3])
    assert all('deepseek.com' in r[0] for r in requests[3:])
    for _,body in requests:
        assert body['max_tokens']==131072 and body['thinking']=={'type':'enabled'}
        assert body['reasoning_effort']=='max' and 'temperature' not in body


@pytest.mark.asyncio
@pytest.mark.parametrize('fallback_status',[200,401,503])
async def test_authentication_failure_uses_independent_fallback(tmp_path,fallback_status):
    requests=[]
    def respond(request):
        requests.append((str(request.url),json.loads(request.content)))
        status=401 if 'primary.example' in str(request.url) else fallback_status
        body=({'choices':[{'finish_reason':'stop','message':{'content':'valid'}}]}
              if status==200 else {'error':{'message':'invalid primary-test-secret'}})
        return httpx.Response(status,request=request,json=body)
    client=StudyFlashClient(event_log=tmp_path/'calls.jsonl',primary_base_url='https://primary.example/v1',primary_key='primary-test-secret',fallback_key='fallback-test-secret',
        retry_waits=(0,0),transport=httpx.MockTransport(respond))
    if fallback_status==200:
        response=await client._post_completion({'messages':[]})
        assert response.json()['choices'][0]['message']['content']=='valid'
    else:
        with pytest.raises(StudyServicePaused,match='All configured inference routes'):
            await client._post_completion({'messages':[]})
    assert len(requests)==(4 if fallback_status==503 else 2)
    assert 'primary.example' in requests[0][0]
    assert all('api.deepseek.com' in url for url,_ in requests[1:])
    assert all(body['max_tokens']==131072 and body['thinking']=={'type':'enabled'}
               and body['reasoning_effort']=='max' for _,body in requests)
    records=list(tmp_path.glob('authentication_response_*.json'))
    assert len(records)==(2 if fallback_status==401 else 1)
    assert all('primary-test-secret' not in p.read_text() for p in records)
    event=json.loads((tmp_path/'calls.jsonl').read_text().splitlines()[0])
    assert event['status']=='authentication_failure' and event['route_action']=='try_next_provider'


@pytest.mark.asyncio
@pytest.mark.parametrize('secondary_status',[200,401,429])
async def test_second_account_precedes_official_route(tmp_path,secondary_status):
    calls=[]
    def respond(request):
        key=request.headers['Authorization'];calls.append(key)
        status=401 if key=='Bearer first' else secondary_status if key=='Bearer second' else 200
        return httpx.Response(status,request=request,json={'choices':[{'finish_reason':'stop','message':{'content':'ok'}}]} if status==200 else {'error':{'message':'rejected'}})
    client=StudyFlashClient(event_log=tmp_path/'calls.jsonl',primary_base_url='https://primary.example/v1',primary_key='first',secondary_key='second',fallback_key='official',retry_waits=(0,0),transport=httpx.MockTransport(respond))
    await client._post_completion({'messages':[]})
    assert calls[:2]==['Bearer first','Bearer second']
    if secondary_status==200:assert calls==['Bearer first','Bearer second']
    else:assert calls[-1]=='Bearer official'


@pytest.mark.asyncio
async def test_truncation_is_saved_and_never_returned_to_training(tmp_path):
    client=StudyFlashClient(event_log=tmp_path/'calls.jsonl',primary_base_url='https://primary.example/v1',primary_key='mock',fallback_key='mock',
        transport=httpx.MockTransport(lambda request:httpx.Response(200,request=request,
            json={'choices':[{'finish_reason':'length','message':{'content':'partial'}}]})))
    with pytest.raises(StudyServicePaused,match='Incomplete'):
        await client._post_completion({'messages':[]})
    assert len(list(tmp_path.glob('incomplete_response_*.json')))==1
    assert len((tmp_path/'calls.jsonl').read_text().splitlines())==1


@pytest.mark.asyncio
@pytest.mark.parametrize('empty', ['', '   ', None, [], {'text':'unexpected'}])
async def test_empty_reply_retries_primary_before_returning_valid_text(tmp_path, empty):
    requests=[]
    def respond(request):
        requests.append((str(request.url),json.loads(request.content)))
        content=empty if len(requests)<3 else 'valid model proposal'
        return httpx.Response(200,request=request,json={
            'choices':[{'finish_reason':'stop','message':{'content':content}}]})
    client=StudyFlashClient(event_log=tmp_path/'calls.jsonl',primary_base_url='https://primary.example/v1',primary_key='mock',fallback_key='mock',
        retry_waits=(0,0),transport=httpx.MockTransport(respond))
    response=await client._post_completion({'messages':[]})
    assert response.json()['choices'][0]['message']['content']=='valid model proposal'
    assert len(requests)==3 and all('primary.example' in url for url,_ in requests)
    assert len(list(tmp_path.glob('empty_response_*.json')))==2
    assert [json.loads(line)['status'] for line in (tmp_path/'calls.jsonl').read_text().splitlines()]==[
        'empty_text_output','empty_text_output','success']


@pytest.mark.asyncio
@pytest.mark.parametrize('fallback_succeeds', [False,True])
async def test_empty_primary_reply_uses_fallback_and_preserves_every_attempt(tmp_path, fallback_succeeds):
    requests=[]
    def respond(request):
        requests.append((str(request.url),json.loads(request.content)))
        success=fallback_succeeds and 'api.deepseek.com' in str(request.url)
        return httpx.Response(200,request=request,json={
            'choices':[{'finish_reason':'stop','message':{'content':'valid' if success else None}}]})
    def client():
        return StudyFlashClient(event_log=tmp_path/'calls.jsonl',primary_base_url='https://primary.example/v1',primary_key='mock',fallback_key='mock',
            retry_waits=(0,0),transport=httpx.MockTransport(respond))
    if fallback_succeeds:
        response=await client()._post_completion({'messages':[]})
        assert response.json()['choices'][0]['message']['content']=='valid'
        assert len(requests)==4
    else:
        for _ in range(2):  # Resuming resets call counters, but must not overwrite evidence.
            with pytest.raises(StudyServicePaused,match='All configured inference routes'):
                await client()._post_completion({'messages':[]})
        assert len(requests)==12
    assert all('primary.example' in url for url,_ in requests[:3])
    assert 'api.deepseek.com' in requests[3][0]
    assert len(list(tmp_path.glob('empty_response_*.json')))==(3 if fallback_succeeds else 12)
    assert all(body['max_tokens']==131072 and body['reasoning_effort']=='max'
               and body['thinking']=={'type':'enabled'} for _,body in requests)


def test_configuration_identity_excludes_stage_but_includes_learning_rate():
    from hydroautoscientist.experimentation.study_runner import StudyTrainingRunner as Runner
    config={'epochs':5,'model':'cudalstm','learning_rate':.001,'seq_length':90}
    assert Runner.candidate_identity(config)==Runner.candidate_identity({**config,'epochs':15})
    assert Runner.candidate_identity(config)!=Runner.candidate_identity({**config,'learning_rate':.002})


def test_retention_keeps_best_latest_and_resume_optimizer(tmp_path):
    ledger=ComputeLedger(tmp_path/'budget.json',10)
    for epoch,score in [(1,.6),(2,.4),(3,.5)]:
        model=tmp_path/f'model_epoch{epoch:03d}.pt'
        torch.save({'weight':torch.tensor([epoch])},model)
        torch.save({},tmp_path/f'optimizer_state_epoch{epoch:03d}.pt')
        ledger.admit(checkpoint=model,score=score,candidate_id='a',epoch=epoch,
                     valid_dates_hash='x',expected_dates_hash='x',run_dir=tmp_path)
    ledger.retain_run_checkpoints(tmp_path,3)
    assert ledger.best()['epoch']==1
    assert {p.name for p in tmp_path.glob('model_epoch*.pt')}=={'model_epoch001.pt','model_epoch003.pt'}
    assert {p.name for p in tmp_path.glob('optimizer_state_epoch*.pt')}=={'optimizer_state_epoch003.pt'}
    assert len(ledger.state['candidates'])==3
