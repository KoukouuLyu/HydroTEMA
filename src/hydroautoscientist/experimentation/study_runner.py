"""Use existing NH subprocesses with the approved time/validation contract.

This runner is injected only by the explicit first-wave entry point. It never
launches a post-run validation or reads the independent test period.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ruamel.yaml import YAML

from hydroautoscientist.experimentation.training_runner import TrainingRunner
from hydroautoscientist.experimentation.study_execution import (
    ComputeLedger, StudyBudgetExhausted, save_json,
)


class StudyTrainingRunner(TrainingRunner):
    def __init__(self, *, ledger_path: Path, settings: dict, basin: str,
                 validation_dates: list[str]):
        super().__init__()
        self.ledger_path = Path(ledger_path).resolve()
        self.study_settings = settings
        self.basin = basin
        self.validation_dates = validation_dates
        self.context_path = None
        self.subprocess_stop_timeout = 30

    @staticmethod
    def candidate_identity(config: dict) -> str:
        ignored = TrainingRunner._RESUME_MUTABLE_CONFIG_KEYS | {
            'continue_from_epoch', 'commit_hash', 'device', 'verbose',
        }
        # The base resume helper permits learning-rate changes. This comparison
        # treats a changed learning rate as a new configuration instead.
        ignored = ignored - {'learning_rate'}
        record = {k: v for k,v in config.items() if k not in ignored}
        return hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest()

    def _context(self, config_path: Path) -> dict:
        if not Path(config_path).resolve().is_relative_to(self.ledger_path.parent):
            raise ValueError('Training config must belong to this isolated task')
        config = self._load_yaml_mapping(config_path)
        if config.get('checkpoint_path'):
            raise ValueError('Cross-task pretrained weights are forbidden; use same-task continuation')
        ledger = ComputeLedger(self.ledger_path)
        ledger.require_remaining()
        if config.get('loss','').lower() != 'mse':
            raise ValueError('Single-basin study requires the common MSE loss')
        context = {
            'ledger': str(self.ledger_path), 'settings': self.study_settings,
            'candidate_id': self.candidate_identity(config), 'basin': self.basin,
            'stage_epoch_target': int(config['epochs']),
            'validation_dates': self.validation_dates,
            'validation_dates_sha256': hashlib.sha256(('\n'.join(self.validation_dates)+'\n').encode()).hexdigest(),
        }
        self.context_path = config_path.parent/'first_wave_context.json'
        save_json(self.context_path, context)
        return context

    def _early_stopping_env(self, config_path: Path):
        import os
        env = dict(super()._early_stopping_env(config_path) or os.environ)
        if self.context_path is None:
            raise RuntimeError('Missing explicit first-wave training context')
        env.update(HAS_FIRST_WAVE_CONTEXT=str(self.context_path.resolve()),
                   HAS_SCALER_TRAIN_ONLY='1', HAS_REQUIRE_PRECOMPUTED_PET='1')
        env.pop('HAS_TRAINING_UPDATE_CONTRACT', None)
        return env

    def _result(self, run_dir: Path, context: dict, mode: str) -> dict:
        ledger = ComputeLedger(self.ledger_path)
        rows = [v for v in ledger.state['candidates'] if v['candidate_id']==context['candidate_id']
                and v['run_dir']==str(run_dir.resolve()) and v['eligible']]
        if not rows:
            if ledger.remaining <= 0:
                raise StudyBudgetExhausted('No completed validation in the last segment')
            raise RuntimeError('Training returned without an admitted full validation')
        best = min(rows, key=lambda r:(-r['validation_NSE'],r['consumed_at_validation_seconds'],r['candidate_id']))
        result = self._load_results(run_dir, preferred_epoch_override=best['epoch'], period='validation')
        state = json.loads((run_dir/'first_wave_training_state.json').read_text())
        curve=state.get('curve',[])
        if curve:
            series={name:[(r['epoch'],r[name]) for r in curve if r.get(name) is not None]
                    for name in ['train_loss','val_loss','val_nse']}
            evidence=self._build_curve_evidence(train_series=series['train_loss'],
                val_loss_series=series['val_loss'],val_nse_series=series['val_nse'])
            diagnosis=self._diagnose_curve_behavior(state['last_epoch'],series['train_loss'],
                series['val_loss'],series['val_nse'])
            best_curve=max(curve,key=lambda r:r['val_nse'])
            result['training_curve_summary']={'status':'available','source':'explicit_cumulative_epoch_ledger',
                'final_epoch':state['last_epoch'],'final_train_loss':curve[-1]['train_loss'],
                'final_val_loss':curve[-1]['val_loss'],'final_val_nse':curve[-1]['val_nse'],
                'best_val_nse':best_curve['val_nse'],'best_nse_epoch':best_curve['epoch'],
                **diagnosis,**evidence}
            result.update(evidence)
        else:
            # Older development artifacts have no explicit curve. Never infer
            # their epoch count from per-minibatch TensorBoard event counts.
            result['training_curve_summary']={'status':'unavailable','final_epoch':state['last_epoch']}
        result.update(execution_mode=mode, independent_sample=mode=='fresh_training',
                      observed_epochs=state['last_epoch'],
                      study_candidate_id=context['candidate_id'],
                      study_compute_consumed_seconds=ledger.consumed,
                      study_last_trained_epoch=state['last_epoch'],
                      study_ordinary_early_stopped=bool(state.get('early_stopped')),
                      selected_checkpoint_epoch=best['epoch'], model_path=best['checkpoint'])
        result['metrics']['NSE'] = best['validation_NSE']
        return result

    async def run_training(self, config_path, experiment, gpu=0, progress_callback=None,
                           evaluation_period='validation', evaluation_epoch=None):
        if evaluation_period != 'validation' or evaluation_epoch is not None:
            raise ValueError('Study training selects an admitted validation checkpoint only')
        config_path = Path(config_path).resolve()
        context = self._context(config_path)
        run_dir = Path(experiment.results_path).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        if list(run_dir.glob('*/config.yml')):
            raise ValueError('Existing training output requires explicit continuation, never cold restart')
        self._update_config_run_dir(config_path, run_dir)
        try:
            actual = await self._run_training_subprocess(config_path=config_path,run_dir=run_dir,
                experiment_name=experiment.name,gpu=gpu,progress_callback=progress_callback,
                evaluation_period='validation')
        except RuntimeError:
            if ComputeLedger(self.ledger_path).remaining <= 0:
                raise StudyBudgetExhausted('Active train/validation budget ended')
            raise
        return self._result(actual,context,'fresh_training')

    async def continue_training(self, *, config_path, source_run_dir, gpu=0,
                                progress_callback=None, evaluation_period='validation'):
        if evaluation_period != 'validation':
            raise ValueError('Study continuation cannot access independent test data')
        config_path, source_run_dir = Path(config_path).resolve(), Path(source_run_dir).resolve()
        if not source_run_dir.is_relative_to(self.ledger_path.parent):
            raise ValueError('Continuation source must belong to this isolated task')
        config = self._load_yaml_mapping(config_path)
        context = self._context(config_path)
        source_context = json.loads((source_run_dir/'first_wave_context.json').read_text())
        if (Path(source_context['ledger']).resolve() != self.ledger_path or
                source_context['basin'] != self.basin):
            raise ValueError('Continuation cannot import another task budget or basin')
        if context['candidate_id'] != source_context['candidate_id']:
            raise ValueError('Continuation cannot change a structure, training parameter or data identity')
        state = json.loads((source_run_dir/'first_wave_training_state.json').read_text())
        source_epoch = int(state['last_epoch'])
        if state.get('early_stopped') or int(config['epochs']) <= source_epoch:
            return self._result(source_run_dir,context,'reused_evidence')
        override = config_path.parent/'continue_config.yml'
        YAML().dump({'epochs':int(config['epochs'])-source_epoch,
                     'continue_from_epoch':source_epoch,'validate_every':1,'save_weights_every':1}, override)
        try:
            await self._run_continue_training_subprocess(override_config_path=override,
                source_run_dir=source_run_dir,gpu=gpu,progress_callback=progress_callback)
        except RuntimeError:
            if ComputeLedger(self.ledger_path).remaining <= 0:
                raise StudyBudgetExhausted('Active train/validation budget ended')
            raise
        actual = source_run_dir/f'continue_training_from_epoch{source_epoch:03d}'
        return self._result(actual,context,'checkpoint_continuation')

    async def evaluate_existing_run(self, *args, **kwargs):
        raise ValueError('Study workflow must reuse admitted validation results, not add an uncharged evaluation')
