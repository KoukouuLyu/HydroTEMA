"""Clock-driven result retention and cancellation checks; no training or network."""
import asyncio
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch

from hydroautoscientist.experimentation import study_execution as execution
from hydroautoscientist.experimentation.study_execution import ComputeLedger, StudyBudgetExhausted


def clock(monkeypatch):
    current=SimpleNamespace(now=0.)
    monkeypatch.setattr(execution,'time',SimpleNamespace(monotonic=lambda:current.now,time=lambda:current.now+100000))
    return current


def admit(ledger,run,epoch,score):
    run.mkdir(exist_ok=True)
    path=run/f'model_epoch{epoch:03d}.pt'
    torch.save({'weight':torch.tensor([epoch])},path)
    (run/'config.yml').write_text('model: cudalstm\n')
    return ledger.admit(checkpoint=path,score=score,candidate_id='same_configuration',epoch=epoch,
        valid_dates_hash='dates',expected_dates_hash='dates',run_dir=run)


def test_snapshot_excludes_later_validation_and_survives_pruning(tmp_path,monkeypatch):
    c=clock(monkeypatch);ledger=ComputeLedger(tmp_path/'compute_ledger.json',7200,snapshot_seconds=[3600])
    run=tmp_path/'run'
    with ledger.phase('epoch1',deadline=False):
        c.now=3590;admit(ledger,run,1,.6);c.now=3595
    with ledger.phase('epoch2',deadline=False):
        c.now=3605;admit(ledger,run,2,.9);c.now=3610
    ledger.retain_run_checkpoints(run,2)
    snapshot=json.loads((tmp_path/'budget_snapshots/compute_03600/selected_model.json').read_text())
    assert snapshot['selected']['epoch']==1 and snapshot['selected']['validation_NSE']==.6
    assert snapshot['selected']['consumed_at_validation_seconds']==3590
    assert not (run/'model_epoch001.pt').exists()
    assert torch.load(snapshot['selected']['checkpoint'],weights_only=True)['weight'].item()==1
    assert ledger.best()['epoch']==2
    with pytest.raises(ValueError,match='intermediate'):
        ComputeLedger(ledger.path,7200,snapshot_seconds=[1800])


def test_budget_ending_mid_epoch_retains_previous_result(tmp_path,monkeypatch):
    c=clock(monkeypatch);ledger=ComputeLedger(tmp_path/'compute_ledger.json',7200,snapshot_seconds=[3600])
    with ledger.phase('epoch1',deadline=False):
        c.now=3400;admit(ledger,tmp_path/'run',1,-.1);c.now=3500
    with pytest.raises(StudyBudgetExhausted):
        with ledger.phase('unfinished_epoch',deadline=False):
            c.now=7201;raise StudyBudgetExhausted()
    state=execution.finalize_worker_output(tmp_path,{'status':'budget_finished'},0)
    assert state['status']=='budget_finished' and not state['active_segment_unreconciled']
    snapshot=json.loads((tmp_path/'budget_snapshots/compute_03600/selected_model.json').read_text())
    assert snapshot['selected']['validation_NSE']==-.1
    assert not snapshot['early_completion_carried_forward']


def test_no_future_model_fills_empty_cutoff(tmp_path,monkeypatch):
    c=clock(monkeypatch);ledger=ComputeLedger(tmp_path/'compute_ledger.json',7200,snapshot_seconds=[3600])
    with ledger.phase('long_epoch',deadline=False):
        c.now=4000;admit(ledger,tmp_path/'run',1,.8)
    snapshot=json.loads((tmp_path/'budget_snapshots/compute_03600/selected_model.json').read_text())
    assert snapshot['selected'] is None and snapshot['status']=='no_eligible_model_at_cutoff'
    assert ledger.best()['validation_NSE']==.8


def test_natural_early_completion_carries_result_forward_without_training(tmp_path,monkeypatch):
    c=clock(monkeypatch);ledger=ComputeLedger(tmp_path/'compute_ledger.json',7200,snapshot_seconds=[3600])
    with ledger.phase('short_workflow',deadline=False):
        c.now=50;admit(ledger,tmp_path/'run',1,.7)
    state=execution.finalize_worker_output(tmp_path,{'status':'workflow_completed'},0)
    snapshot=json.loads((tmp_path/'budget_snapshots/compute_03600/selected_model.json').read_text())
    assert snapshot['early_completion_carried_forward'] and state['consumed_seconds']==50
    assert not snapshot['additional_training'] and not snapshot['additional_validation']


def test_unclean_exit_is_reported_as_paused_never_running_or_complete(tmp_path):
    ledger=ComputeLedger(tmp_path/'compute_ledger.json',7200,snapshot_seconds=[3600])
    ledger.state['active_segment']={'pid':999999,'status':'running'}
    execution.save_json(ledger.path,ledger.state)
    state=execution.finalize_worker_output(tmp_path,{'status':'budget_finished'},time.monotonic())
    assert state['status']=='paused_reconciliation_required' and state['active_segment_unreconciled']
    assert json.loads(ledger.path.read_text())['active_segment']


def test_sigterm_closes_active_ledger_without_training(tmp_path):
    code='''import os,signal,sys
from pathlib import Path
from hydroautoscientist.experimentation.study_execution import ComputeLedger,install_training_interrupt_handler
install_training_interrupt_handler()
ledger=ComputeLedger(Path(sys.argv[1]),7200,snapshot_seconds=[3600])
try:
    with ledger.phase('signal_check',deadline=False):
        os.kill(os.getpid(),signal.SIGTERM)
except KeyboardInterrupt:
    pass
'''
    subprocess.run([sys.executable,'-c',code,str(tmp_path/'compute_ledger.json')],check=True,timeout=15)
    ledger=ComputeLedger(tmp_path/'compute_ledger.json')
    assert ledger.state['active_segment'] is None
    assert ledger.state['segments'][0]['status']=='interrupted_or_failed'


@pytest.mark.asyncio
async def test_parent_cancellation_waits_for_child_ledger_cleanup(tmp_path):
    from hydroautoscientist.experimentation.study_runner import StudyTrainingRunner
    ledger_path=tmp_path/'compute_ledger.json'
    runner=StudyTrainingRunner(ledger_path=ledger_path,settings={},basin='camels_01',validation_dates=[])
    code='''import sys,time
from pathlib import Path
from hydroautoscientist.experimentation.study_execution import ComputeLedger,install_training_interrupt_handler
install_training_interrupt_handler()
ledger=ComputeLedger(Path(sys.argv[1]),7200,snapshot_seconds=[3600])
with ledger.phase('cancel_check',deadline=False):
    time.sleep(30)
'''
    task=asyncio.create_task(runner._run_process([sys.executable,'-c',code,str(ledger_path)]))
    try:
        # Shared-storage imports can take several seconds before the mock
        # process starts. This is a harness startup deadline, not task budget.
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            if ledger_path.exists() and json.loads(ledger_path.read_text()).get('active_segment'):break
            if task.done():
                await task
                pytest.fail('Child exited before entering its mock active phase')
            await asyncio.sleep(.05)
        else:pytest.fail('Child did not enter its mock active phase')
        task.cancel()
        with pytest.raises(asyncio.CancelledError):await task
        ledger=ComputeLedger(ledger_path)
        assert ledger.state['active_segment'] is None
        assert ledger.state['segments'][0]['error_type']=='KeyboardInterrupt'
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)


@pytest.mark.asyncio
async def test_request_gate_allows_thirty_two_and_blocks_thirty_third(tmp_path,monkeypatch):
    from hydroautoscientist.model_clients.study_flash import StudyFlashClient
    monkeypatch.setenv('HAS_FIRST_WAVE_LLM_LOCK_DIR',str(tmp_path/'slots'))
    monkeypatch.setenv('HAS_FIRST_WAVE_LLM_SLOTS','32')
    client=StudyFlashClient(event_log=tmp_path/'events.jsonl',primary_key='fake',fallback_key='fake')
    entered=[];release=asyncio.Event();full=asyncio.Event()
    async def hold(i):
        async with client._request_slot():
            entered.append(i)
            if len(entered)==32:full.set()
            await release.wait()
    tasks=[asyncio.create_task(hold(i)) for i in range(33)]
    try:
        await asyncio.wait_for(full.wait(),2)
        await asyncio.sleep(.02)
        assert len(entered)==32
    finally:
        release.set();await asyncio.gather(*tasks)
    assert len(entered)==33
