"""Opt-in single-GPU time accounting and saved-model admission for the 100-basin study."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import time
from typing import Any


class StudyBudgetExhausted(BaseException):
    """An orderly study stop, not a failed candidate to retry without limit."""


class StudyServicePaused(BaseException):
    """Preserve the workflow at its current phase when inference is unavailable."""


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def file_hash(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


class ComputeLedger:
    """Accumulate active train/validate process time under the recorded GPU allocation.

    Model/optimizer saving inside that phase is charged too. LLM calls and
    inactive workflow time never enter this context. One process owns a ledger;
    the worker lock prevents simultaneous writers. Unclean interruption is
    flagged for recovery, never silently reset or treated as completed.
    """
    def __init__(self, path: Path, limit_seconds: float | None = None,
                 *, snapshot_seconds: list[float] | None = None, accounting: str | None = None):
        self.path=Path(path)
        if self.path.exists():
            self.state=json.loads(self.path.read_text())
            if limit_seconds is not None and self.state['limit_seconds'] != float(limit_seconds):
                raise ValueError('Cannot change a frozen task compute limit on resume')
            if snapshot_seconds is not None and self.state.get('snapshot_seconds',[]) != sorted(set(snapshot_seconds)):
                raise ValueError('Cannot change frozen intermediate result times on resume')
            if accounting is not None and self.state['accounting'] != accounting:
                raise ValueError('Cannot change GPU accounting on resume')
        else:
            if limit_seconds is None or not math.isfinite(limit_seconds) or limit_seconds <= 0:
                raise ValueError('An explicit positive compute limit is required')
            checkpoints=sorted(set(snapshot_seconds or []))
            if any(not math.isfinite(t) or not 0<t<=limit_seconds for t in checkpoints):
                raise ValueError('Intermediate times must be positive and within the task budget')
            self.state={'schema_version':2,'limit_seconds':float(limit_seconds),'consumed_seconds':0.,
                        'segments':[],'candidates':[],'active_segment':None,
                        'snapshot_seconds':checkpoints,'budget_snapshots':{},
                        'accounting':accounting or 'exclusive_single_GPU_active_train_validate_seconds_including_in_phase_checkpoint_IO'}
            save_json(self.path,self.state)
        self.started=None
        if self.state.get('active_segment'):
            raise RuntimeError('Unclean active compute segment: reconcile its recorded end before resuming; never reset its cost')

    @property
    def consumed(self):
        return self.state['consumed_seconds']+(time.monotonic()-self.started if self.started is not None else 0.)

    @property
    def remaining(self):return max(0.,self.state['limit_seconds']-self.consumed)

    def require_remaining(self):
        if self.remaining <= 0:raise StudyBudgetExhausted('Training/validation budget exhausted')

    @contextmanager
    def phase(self, label: str, *, deadline: bool = True):
        self.require_remaining()
        if self.started is not None:raise RuntimeError('Nested compute phases would double-charge time')
        if deadline and (not hasattr(signal,'setitimer') or __import__('threading').current_thread() is not __import__('threading').main_thread()):
            raise RuntimeError('Study deadline requires a POSIX main process thread')
        start=time.monotonic();remaining=self.remaining
        self.started=start
        active={'label':label,'started_unix':time.time(),'pid':os.getpid(),'status':'running'}
        self.state['active_segment']=active;save_json(self.path,self.state)
        prior=None
        if deadline:
            if not hasattr(signal,'setitimer'):raise RuntimeError('POSIX timer required for strict study budget')
            prior=signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(StudyBudgetExhausted('Active compute deadline reached')))
            signal.setitimer(signal.ITIMER_REAL,remaining)
        try:
            yield self
            active['status']='completed'
        except BaseException as exc:
            active['status']='budget_exhausted' if isinstance(exc,StudyBudgetExhausted) else 'interrupted_or_failed'
            active['error_type']=type(exc).__name__
            raise
        finally:
            if deadline:
                signal.setitimer(signal.ITIMER_REAL,0)
                signal.signal(signal.SIGALRM,prior)
            elapsed=time.monotonic()-start
            self.started=None
            active.update(elapsed_seconds=elapsed,ended_unix=time.time())
            self.state['consumed_seconds']+=elapsed
            self.state['segments'].append(active);self.state['active_segment']=None
            self.state['overshoot_seconds']=max(0.,self.state['consumed_seconds']-self.state['limit_seconds'])
            save_json(self.path,self.state)
            self.write_budget_snapshots()

    def admit(self, *, checkpoint: Path, score: float, candidate_id: str, epoch: int,
              valid_dates_hash: str, expected_dates_hash: str, run_dir: Path):
        self.require_remaining()
        # Freeze an earlier cutoff before admitting a later model or pruning the
        # earlier best. This is observation only: no rerun or validation is added.
        self.write_budget_snapshots()
        if not math.isfinite(score) or not checkpoint.is_file() or valid_dates_hash != expected_dates_hash:
            raise ValueError('Model admission requires a saved checkpoint and complete common validation dates')
        import torch
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if not isinstance(weights, dict) or not weights:
            raise ValueError('Checkpoint has no readable model state')
        value={'candidate_id':candidate_id,'checkpoint':str(checkpoint.resolve()),'checkpoint_sha256':file_hash(checkpoint),
               'validation_NSE':float(score),'epoch':int(epoch),'run_dir':str(run_dir.resolve()),
               'validation_dates_sha256':valid_dates_hash,'consumed_at_validation_seconds':self.consumed,
               'eligible':True}
        self.require_remaining()
        self.state['candidates'].append(value)
        save_json(self.path,self.state)
        return value

    def best(self, cutoff_seconds: float | None = None) -> dict | None:
        cutoff=min(self.state['limit_seconds'],cutoff_seconds) if cutoff_seconds is not None else self.state['limit_seconds']
        eligible=[v for v in self.state['candidates'] if v['eligible'] and
                  v['consumed_at_validation_seconds'] <= cutoff]
        for item in sorted(eligible,key=lambda v:(-v['validation_NSE'],v['consumed_at_validation_seconds'],v['candidate_id'])):
            if not Path(item['checkpoint']).is_file() or file_hash(Path(item['checkpoint'])) != item['checkpoint_sha256']:
                raise ValueError('Admitted checkpoint changed after validation')
            return item
        return None

    def write_budget_snapshots(self, *, completed: bool = False) -> None:
        """Freeze the best saved, fully validated model available at each cutoff.

        A deadline can fall inside an epoch. Export at the next safe boundary,
        but select strictly by validation completion time, never by export time.
        Natural early completion carries its result forward without extra work.
        Copies protect the one-hour model against later checkpoint pruning.
        """
        observed=self.consumed
        for cutoff in self.state.get('snapshot_seconds',[]):
            key=f'{cutoff:g}'
            if key in self.state.get('budget_snapshots',{}):continue
            if observed<cutoff and not completed:continue
            best=self.best(cutoff)
            dest=self.path.parent/'budget_snapshots'/f'compute_{int(cutoff):05d}'
            dest.mkdir(parents=True,exist_ok=True)
            selected=dict(best) if best else None
            copied=[]
            if best:
                sources={'model.pt':Path(best['checkpoint'])}
                run=Path(best['run_dir'])
                for name in ['config.yml','first_wave_context.json']:
                    if (run/name).is_file():sources[name]=run/name
                predictions=run/'validation'/f"model_epoch{best['epoch']:03d}"/'validation_results.p'
                if predictions.is_file():sources['validation_results.p']=predictions
                for name,source in sources.items():
                    target=dest/name;temporary=target.with_suffix(target.suffix+'.tmp')
                    shutil.copyfile(source,temporary);temporary.replace(target);copied.append(name)
                if file_hash(dest/'model.pt')!=best['checkpoint_sha256']:
                    raise ValueError('Intermediate checkpoint copy changed')
                selected.update(original_checkpoint=best['checkpoint'],checkpoint=str((dest/'model.pt').resolve()))
            records=[r for r in self.state['candidates'] if r['consumed_at_validation_seconds']<=cutoff]
            snapshot={'cutoff_seconds':cutoff,'recorded_at_consumed_seconds':observed,
                'status':'selected' if selected else 'no_eligible_model_at_cutoff',
                'early_completion_carried_forward':observed<cutoff and completed,
                'selected':selected,'copied_files':copied,
                'completed_validation_count':len(records),
                'validated_configuration_count':len({r['candidate_id'] for r in records}),
                'accounting':self.state['accounting'],
                'selection_rule':'best_complete_validation_saved_within_cutoff',
                'independent_test_read':False,'additional_training':False,'additional_validation':False}
            save_json(dest/'selected_model.json',snapshot)
            self.state.setdefault('budget_snapshots',{})[key]=str(dest/'selected_model.json')
            save_json(self.path,self.state)

    def retain_run_checkpoints(self, run_dir: Path, latest_epoch: int) -> None:
        """Keep this segment's best and latest models plus latest optimizer.

        Validation predictions and scalar histories remain available. Older
        continuation segments are untouched, so their saved references stay valid.
        """
        run_dir=run_dir.resolve()
        rows=[r for r in self.state['candidates'] if r['run_dir']==str(run_dir) and r['eligible']]
        if not rows:return
        best=min(rows,key=lambda r:(-r['validation_NSE'],r['consumed_at_validation_seconds'],r['candidate_id']))
        keep={best['checkpoint'],str(run_dir/f'model_epoch{latest_epoch:03d}.pt')}
        remove=[]
        for row in rows:
            if row['checkpoint'] not in keep:
                row.update(eligible=False,retention='superseded_within_same_training_segment')
                remove.append(Path(row['checkpoint']))
        # Save eligibility before removing files; a crash cannot leave an admitted
        # best checkpoint pointing at a deleted file.
        save_json(self.path,self.state)
        for path in remove:path.unlink(missing_ok=True)
        for path in run_dir.glob('optimizer_state_epoch*.pt'):
            if path.name!=f'optimizer_state_epoch{latest_epoch:03d}.pt':path.unlink()


def validation_score(results: dict, basin: str, expected_dates: list[str]) -> tuple[float,str]:
    import numpy as np
    import pandas as pd
    if set(results) != {basin}:raise ValueError('Single-basin validation returned a different basin set')
    payload=results[basin]
    if len(payload)!=1:raise ValueError('Study expects one daily validation frequency')
    xr=next(iter(payload.values()))['xr']
    obs=xr['streamflow_obs'].values.reshape(len(xr.date),-1)
    sim=xr['streamflow_sim'].values.reshape(len(xr.date),-1)
    if obs.shape[1]!=1 or sim.shape[1]!=1:raise ValueError('Daily single-head validation required')
    dates=[str(pd.Timestamp(v).date()) for v in xr.date.values]
    valid=np.isfinite(obs[:,0]); actual=[d for d,keep in zip(dates,valid) if keep]
    if actual != expected_dates:raise ValueError('Incomplete or altered validation observation mask')
    y,p=obs[valid,0],sim[valid,0]
    denominator=float(np.sum((y-y.mean())**2))
    if not len(y) or denominator <= 0 or not np.isfinite(p).all():raise ValueError('Invalid complete validation predictions')
    score=1.-float(np.sum((p-y)**2))/denominator
    return score,hashlib.sha256(('\n'.join(actual)+'\n').encode()).hexdigest()


def finalize_worker_output(output: Path, state: dict, started: float) -> dict:
    """Always publish an honest terminal status, even after an unclean child exit."""
    output=Path(output)
    state.update(end_to_end_seconds=time.monotonic()-started,ended_unix=time.time(),independent_test_Q_read=False)
    try:
        ledger=ComputeLedger(output/'compute_ledger.json')
        terminal=state['status'] in {'workflow_completed','budget_finished','development_trial_limit'}
        ledger.write_budget_snapshots(completed=terminal)
        best=ledger.best()
        save_json(output/'selected_model.json',{'selected':best,
            'eligible_count':sum(bool(row['eligible']) for row in ledger.state['candidates']),
            'completed_validation_count':len(ledger.state['candidates']),
            'budget_snapshots':ledger.state.get('budget_snapshots',{})})
        state.update(consumed_seconds=ledger.consumed,
                     selected_checkpoint=best['checkpoint'] if best else None,
                     budget_snapshots=ledger.state.get('budget_snapshots',{}),
                     active_segment_unreconciled=False)
        if best is None and terminal:state['status']='failed_no_validated_checkpoint'
    except Exception as exc:
        state.update(status='paused_reconciliation_required',
            finalization_error=f'{type(exc).__name__}: {exc}',selected_checkpoint=None)
        try:
            raw=json.loads((output/'compute_ledger.json').read_text())
            state.update(recorded_consumed_seconds=raw['consumed_seconds'],
                         active_segment_unreconciled=bool(raw.get('active_segment')))
        except (OSError,ValueError,KeyError):
            state['ledger_readable']=False
    save_json(output/'worker_status.json',state)
    return state


def install_training_interrupt_handler() -> None:
    """Convert a requested child termination into normal phase cleanup."""
    def interrupt_training(signum, frame):
        raise KeyboardInterrupt(f'Study training interrupted by signal {signum}')
    signal.signal(signal.SIGTERM,interrupt_training)


def install_training_hook() -> bool:
    """Bind the same train/validate/checkpoint contract to every NH model in this study."""
    raw=os.environ.get('HAS_FIRST_WAVE_CONTEXT')
    if not raw:return False
    import torch
    import neuralhydrology.training.basetrainer as trainers
    marker='_has_first_wave_training_hook'
    if getattr(trainers.BaseTrainer,marker,False):return True
    context=json.loads(Path(raw).read_text())
    # The parent waits for this child's cleanup. Default SIGTERM would bypass
    # phase.finally and leave a running ledger segment after the process died.
    install_training_interrupt_handler()
    def train(self):
        ledger=ComputeLedger(Path(context['ledger']))
        save_json(self.cfg.run_dir/'first_wave_context.json', context)
        settings=context['settings'];candidate=context['candidate_id']
        state_path=self.cfg.run_dir/'first_wave_training_state.json'
        previous=Path(self.cfg.base_run_dir)/'first_wave_training_state.json' if self.cfg.is_continue_training else state_path
        state=json.loads(previous.read_text()) if previous.exists() else {'best':None,'bad_checks':0,'last_epoch':int(self._epoch)}
        maximum=min(int(context['stage_epoch_target']),settings['candidate_max_epochs'])
        start=int(self._epoch)
        if state.get('early_stopped'):
            raise ValueError('Ordinary early stopping already finished this configuration')
        for epoch in range(start+1,maximum+1):
            ledger.require_remaining()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            with ledger.phase(f'{candidate}:epoch:{epoch}'):
                self._train_epoch(epoch=epoch)
                train_metrics=self.experiment_logger.summarise()
                self._save_weights_and_optimizer(epoch)
                result=self.validator.evaluate(epoch=epoch,save_results=True,save_all_output=False,
                    metrics=['NSE','RMSE'],model=self.model,experiment_logger=self.experiment_logger.valid())
                valid_metrics=self.experiment_logger.summarise()
                if torch.cuda.is_available():torch.cuda.synchronize()
                score,dates_hash=validation_score(result,context['basin'],context['validation_dates'])
                ledger.admit(checkpoint=self.cfg.run_dir/f'model_epoch{epoch:03d}.pt',score=score,
                    candidate_id=candidate,epoch=epoch,valid_dates_hash=dates_hash,
                    expected_dates_hash=context['validation_dates_sha256'],run_dir=self.cfg.run_dir)
                rule=settings['ordinary_early_stopping']
                if state['best'] is None or score > state['best']+rule['minimum_NSE_improvement']:
                    state.update(best=score,bad_checks=0)
                else:state['bad_checks']+=1
                state.update(last_epoch=epoch,last_validation_NSE=score)
                def finite(value):
                    return float(value) if value is not None and math.isfinite(float(value)) else None
                state.setdefault('curve',[]).append({'epoch':epoch,
                    'train_loss':finite(train_metrics.get('avg_total_loss')),
                    'val_loss':finite(valid_metrics.get('avg_total_loss')),'val_nse':score})
                if torch.cuda.is_available():
                    ledger.state['active_segment']['peak_allocated_GPU_bytes']=torch.cuda.max_memory_allocated()
                    ledger.state['active_segment']['peak_reserved_GPU_bytes']=torch.cuda.max_memory_reserved()
                save_json(state_path,state)
            ledger.retain_run_checkpoints(self.cfg.run_dir,epoch)
            if epoch>=rule['minimum_epochs'] and state['bad_checks']>=rule['patience_validation_checks']:
                state['early_stopped']=True;save_json(state_path,state);break
        self._epoch=state['last_epoch']
        if self.cfg.log_tensorboard:self.experiment_logger.stop_tb()
    trainers.BaseTrainer.train_and_validate=train
    setattr(trainers.BaseTrainer,marker,True)
    return True
