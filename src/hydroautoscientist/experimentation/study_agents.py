"""Thin first-wave adapters over the existing HAS agents and compiler."""
from __future__ import annotations
from copy import deepcopy
import json
import math
from pathlib import Path

from ruamel.yaml import YAML

from hydroautoscientist.agents.experimenter import ExperimenterAgent
from hydroautoscientist.agents.navigator import NavigatorAgent
from hydroautoscientist.experimentation.study_execution import ComputeLedger, save_json


def normalize_study_parameters(config, settings):
    before=deepcopy(config)
    for key,field in [('hidden_size','hidden_sizes'),('batch_size','batch_sizes'),
                       ('seq_length','sequence_lengths'),('output_dropout','output_dropouts')]:
        allowed=settings[field];value=float(config.get(key,allowed[0]))
        if not math.isfinite(value):raise ValueError('Nonfinite proposed '+key)
        config[key]=min(allowed,key=lambda v:(abs(v-value),v))
    lr=config.get('learning_rate',.001)
    if isinstance(lr,dict):lr=lr[min(lr,key=int)]
    if not math.isfinite(float(lr)):raise ValueError('Nonfinite learning rate')
    config['learning_rate']=min(settings['learning_rate']['maximum'],max(settings['learning_rate']['minimum'],float(lr)))
    config.update(optimizer='Adam',loss='MSE',clip_gradient_norm=settings['gradient_clip'],
        save_validation_results=True,validate_every=1,save_weights_every=1,save_train_data=False,
        num_workers=0,log_tensorboard=True,seed=91611,
        dynamic_inputs=['prcp','tmax','tmin','srad','vp','pet'],target_variables=['streamflow'],
        static_attributes=[],hydroatlas_attributes=[],evolving_attributes=[],additional_feature_files=[],
        use_basin_id_encoding=False,predict_last_n=1,head='regression',output_activation='linear',
        initial_forget_bias=3,dynamics_embedding=None,statics_embedding=None,
        train_start_date='01/10/1990',train_end_date='30/09/1997',
        validation_start_date='01/10/1997',validation_end_date='30/09/1999',
        test_start_date='01/10/1997',test_end_date='30/09/1999',
        per_basin_train_periods_file=None,per_basin_validation_periods_file=None,
        per_basin_test_periods_file=None,validate_n_random_basins=1)
    if config.get('regularization'):
        from hydroautoscientist.experimentation.nh_physics_regularization import _parse_regularization_item
        normalized=[]
        for item in config['regularization']:
            name,value=_parse_regularization_item(item)
            if name not in {'physics_penalty','physics_term'}:
                raise ValueError('Undeclared regularization in shared single-basin study')
            weight=value.get('weight',1.) if name=='physics_term' else value
            if isinstance(weight,dict):
                resolved=deepcopy(settings['physics_weight_options'][3])
            else:
                resolved=min([.01,.1,1.],key=lambda v:abs(v-float(weight)))
            normalized.append({'name':name,**value,'weight':resolved} if name=='physics_term' else [name,resolved])
        config['regularization']=normalized
    return {k:{'proposed':before.get(k),'effective':v} for k,v in config.items() if before.get(k)!=v}


class StudyExperimenter(ExperimenterAgent):
    def __init__(self, *, runner, settings, base_config=None, llm_client=None, progressive=True):
        super().__init__(llm_client=llm_client)
        self._training_runner=runner
        self.study_settings=settings
        self.base_config=base_config
        self.progressive=progressive
        self.draw=None
        self.explicit_epoch_target=None

    def _get_hyperparameter_bounds(self):
        bounds=deepcopy(super()._get_hyperparameter_bounds())
        s=self.study_settings
        for key,field in [('seq_length','sequence_lengths'),('hidden_size','hidden_sizes'),
                          ('batch_size','batch_sizes'),('output_dropout','output_dropouts')]:
            bounds[key]={'min':min(s[field]),'max':max(s[field]),'choices':s[field]}
        bounds['hidden_size']['step']=32
        bounds['learning_rate']={'min':s['learning_rate']['minimum'],'max':s['learning_rate']['maximum']}
        bounds['epochs']={'min':1,'max':s['candidate_max_epochs']}
        return bounds

    def _get_family_seq_bounds(self, architecture=None):
        return {'min':min(self.study_settings['sequence_lengths']), 'max':max(self.study_settings['sequence_lengths'])}

    def _sanitize_parameter_updates(self, parameter_updates, current_config, **kwargs):
        updates=dict(parameter_updates or {})
        if 'dropout' in updates:
            if 'output_dropout' in updates and updates['output_dropout']!=updates['dropout']:
                raise ValueError('Conflicting dropout aliases in tuning')
            updates['output_dropout']=updates.pop('dropout')
        result=super()._sanitize_parameter_updates(updates,current_config,**kwargs)
        projected=deepcopy(current_config);projected.update(result)
        normalize_study_parameters(projected,self.study_settings)
        # Fingerprints and duplicate checks must see the configuration that will
        # actually run, not an intermediate value (e.g. window 120 -> 90).
        fields={'seq_length','hidden_size','batch_size','output_dropout','learning_rate'}
        for key in list(result):
            if key in fields:
                value=projected[key]
                old=current_config.get(key)
                if key=='learning_rate' and isinstance(old,dict):old=old[min(old,key=int)]
                if value==old:result.pop(key)
                else:result[key]=value
        return result

    async def generate_config(self, task, architecture, experiment):
        if self.base_config is None:
            path=await super().generate_config(task,architecture,experiment)
            config=self._load_config(path)
        else:
            path=Path(experiment.config_path);path.parent.mkdir(parents=True,exist_ok=True)
            config=deepcopy(self.base_config)
            config['experiment_name']=experiment.name
            config.update({k:v for k,v in (self.draw or {}).items() if k in
                {'hidden_size','batch_size','seq_length','output_dropout','learning_rate'}})
            self._config_generator.last_generation_metadata={'generation_source':'independent_baseline_configuration_no_LLM'}
        changes=normalize_study_parameters(config,self.study_settings)
        suggestion = (self._config_generator.last_generation_metadata.get('parameter_suggestion_audit') or {})
        proposed = suggestion.get('proposed') or {}
        has_physics = bool((architecture.get('hydrograph_execution') or {}).get('executable_plan', {}).get('loss_terms'))
        if self.draw is None and has_physics and suggestion:
            if 'physics_weight_index' not in proposed:
                from hydroautoscientist.experimentation.study_execution import StudyServicePaused
                raise StudyServicePaused('Physical loss requires an explicit approved weight choice; no silent default')
            index=self._config_generator._study_physics_weight_index(proposed['physics_weight_index'],self.study_settings)
            choice=deepcopy(self.study_settings['physics_weight_options'][index])
            weight=choice['weight'] if choice['mode']=='fixed' else choice
            config['regularization']=[['physics_penalty',weight]]
        index=int((self.draw or {}).get('physics_weight_index',0))
        if self.draw is not None and architecture['hydrograph_execution']['executable_plan'].get('loss_terms'):
            choice=deepcopy(self.study_settings['physics_weight_options'][index])
            weight=choice['weight'] if choice['mode']=='fixed' else choice
            config['regularization']=[['physics_penalty',weight]]
        YAML().dump(config,path)
        save_json(path.parent/'study_parameter_projection.json',{
            'changes':changes, 'generator':self._config_generator.last_generation_metadata,
            'effective':{k:config.get(k) for k in ['hidden_size','seq_length','batch_size','output_dropout','learning_rate','regularization']},
            'contract':'approved_first_wave_ranges_v11'})
        return path

    async def _run_progressive_training(self, *, config_path, experiment, experiment_budget):
        """Translate decisions to cumulative rungs; retain original HAS decisions."""
        source=experiment_budget.get('resume_run_dir')
        config=self._load_config(config_path)
        normalize_study_parameters(config,self.study_settings)
        state=None
        if source:
            source=Path(source)
            state=json.loads((source/'first_wave_training_state.json').read_text())
            previous=self._load_config(source/'config.yml')
            if self._is_stage_promotion_budget(experiment_budget):
                # A promotion advances this exact configuration, including its
                # learning rate. Keep only this invocation's stage/path fields.
                for key,value in previous.items():
                    if key not in self._training_runner._RESUME_MUTABLE_CONFIG_KEYS or key=='learning_rate':
                        config[key]=deepcopy(value)
                normalize_study_parameters(config,self.study_settings)
            elif self._training_runner.candidate_identity(config)!=json.loads((source/'first_wave_context.json').read_text())['candidate_id']:
                # A new hyperparameter configuration starts independently.
                source=None;state=None
        rungs=self.study_settings['HAS_stage_epoch_totals']
        if self.explicit_epoch_target is not None:
            target=self.explicit_epoch_target
        elif not self.progressive:
            target=self.study_settings['candidate_max_epochs']
        else:
            last=int(state['last_epoch']) if state else 0
            target=next((n for n in rungs if n>last),rungs[-1])
        config['epochs']=target
        save_json(Path(config_path).parent/'executed_parameter_contract.json',{
            'candidate_id':self._training_runner.candidate_identity(config),
            'effective':{k:config.get(k) for k in ['hidden_size','seq_length','batch_size','output_dropout','learning_rate','regularization']},
            'cumulative_epoch_target':target, 'resume_run_dir':str(source) if source else None})
        YAML().dump(config,Path(config_path))
        gpu=0 if self._training_runner.check_gpu_availability()['cuda_available'] else -1
        if source:
            result=await self._training_runner.continue_training(config_path=config_path,source_run_dir=source,gpu=gpu,evaluation_period='validation')
        else:
            result=await self._training_runner.run_training(config_path,experiment,gpu=gpu,evaluation_period='validation')
        done=result['study_last_trained_epoch']>=rungs[-1] or result['study_ordinary_early_stopped']
        result.update(run_level='full_run' if done else 'proxy_run',
            budget_stage='full_run' if done else 'extended_proxy_15',
            study_stage_epoch_target=target,target_full_epochs=rungs[-1],
            early_stopped=result['study_ordinary_early_stopped'],
            early_stopping_floor_epochs=self.study_settings['ordinary_early_stopping']['minimum_epochs'])
        # extended_proxy_15 is an existing routing identifier; the explicit
        # study_stage_epoch_target and actual last epoch are authoritative.
        return result,{'checkpoint_reused':source is not None,'resume_run_dir':str(source) if source else None}


class StudyNavigator(NavigatorAgent):
    def __init__(self, *, ledger_path, study_settings, **kwargs):
        super().__init__(**kwargs)
        self.study_ledger=Path(ledger_path);self.study_settings=study_settings

    def _adaptive_budget_ladder(self, task):
        def budget(n):
            return {'level':'full_run' if n==135 else 'proxy_run',
                'budget_stage':'full_run' if n==135 else 'extended_proxy_15',
                'max_epochs':n,'target_full_epochs':135,'evaluation_period':'validation',
                'time_window':'full_training_record','early_stopping':True,
                'early_stopping_floor_epochs':20,'patience_early_stopping':10}
        return {'proxy_5':budget(5),'extended_proxy_15':budget(5),'full_run':budget(135),
                'rationale':'Approved cumulative 5/15/45/135; execution adapter resolves the next rung from checkpoint state'}

    def _summarize_best_experiment_results(self, workflow_history):
        summary=super()._summarize_best_experiment_results(workflow_history)
        best=ComputeLedger(self.study_ledger).best()
        if best:
            summary.update(best_metrics={'NSE':best['validation_NSE']},best_result=best,
                best_result_source='in_budget_complete_validation_any_training_stage',
                historical_best_retained=False)
        return summary
