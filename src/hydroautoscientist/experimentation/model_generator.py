"""
Model Code Generator - Generates custom PyTorch models using LLM.

This module generates neuralhydrology-compatible model code based on
architecture specifications from the Planner Agent.
"""

import json
import importlib.util
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from hydroautoscientist.config.model_registry import get_model_registry
from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.domain.architecture_semantics import canonical_component_token
from hydroautoscientist.experimentation.model_blueprint import ModelBlueprint
from hydroautoscientist.experimentation.module_library import ModuleRegistry, get_module_registry
from hydroautoscientist.experimentation.model_validator import NHModelValidator
from hydroautoscientist.model_clients.base import LLMClient
from hydroautoscientist.skills.loader import SkillConfig


class ModelGenerator:
    """
    Generates custom PyTorch model code using LLM.

    The generated models follow neuralhydrology's modelzoo conventions:
    - Inherit from BaseModel
    - Accept Config in constructor
    - Implement forward(data: Dict) -> Dict
    """

    def __init__(self, llm_client: LLMClient, skill: SkillConfig):
        """
        Initialize model generator.

        Parameters
        ----------
        llm_client : LLMClient
            LLM client for code generation.
        skill : SkillConfig
            Skill configuration with prompt templates.
        """
        self._llm_client = llm_client
        self._skill = skill
        self._validator = NHModelValidator()
        self._module_registry: ModuleRegistry = get_module_registry()
        self._last_generation_metadata: Dict[str, Any] = {}

    @property
    def llm_client(self) -> LLMClient:
        """Get LLM client."""
        if self._llm_client is None:
            from hydroautoscientist.model_clients.openai_compatible import OpenAICompatibleClient
            settings = get_settings()
            self._llm_client = OpenAICompatibleClient(
                provider=settings.get_llm_provider_for_agent("experimenter"),
                model=settings.get_llm_model_for_agent("experimenter"),
                timeout=settings.get_llm_timeout_for_agent("experimenter"),
            )
        return self._llm_client

    @property
    def last_generation_metadata(self) -> Dict[str, Any]:
        """Return metadata for the most recent model-generation attempt."""
        return dict(self._last_generation_metadata)

    def _get_architecture_body(self, architecture: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(architecture.get("architecture"), dict):
            return architecture["architecture"]
        return architecture

    def _get_coupling_context(self, architecture: Dict[str, Any]) -> Dict[str, Any]:
        body = self._get_architecture_body(architecture)
        coupling = dict(body.get("coupling") or {})
        strategy = canonical_component_token(coupling.get("strategy", ""))
        level = canonical_component_token(coupling.get("level", ""))
        obj = canonical_component_token(coupling.get("object", ""))
        constraint_type = canonical_component_token(coupling.get("constraint_type", ""))

        if strategy in {"residual_correction", "parallel_fusion"}:
            level = level or "prediction"
            obj = obj or ("prediction_residual" if strategy == "residual_correction" else "prediction")
        elif strategy == "serial_cascade":
            level = level or "state"
            obj = obj or "conceptual_state"
        elif strategy == "differentiable_embedding":
            level = level or "structure"
            obj = obj or "differentiable_conceptual_module"
        elif strategy == "physics_constraint_loss":
            level = level or "constraint"
            if obj == "pde_residual" or constraint_type == "pde_residual":
                obj = "pde_residual"
                constraint_type = "pde_residual"
            else:
                obj = obj or "water_balance"
                constraint_type = constraint_type or "conservation"

        coupling["strategy"] = strategy
        if level:
            coupling["level"] = level
        if obj:
            coupling["object"] = obj
        if constraint_type:
            coupling["constraint_type"] = constraint_type
        return coupling

    def build_model_blueprint(self, architecture: Dict[str, Any]) -> ModelBlueprint:
        body = self._get_architecture_body(architecture)
        arch_type = body.get("architecture_family") or body.get("architecture_type") or body.get("type") or "pure_data_driven"
        arch_type_normalized = str(arch_type).strip().lower()
        conceptual = body.get("conceptual_model") or {}
        physics_module = body.get("physics_module") or {}
        data_driven = body.get("data_driven_model") or {}
        coupling = self._get_coupling_context(architecture)
        module_plan = self._module_registry.build_module_plan(architecture)
        selected_modules = self._module_registry.get_selected_module_specs(module_plan)
        conceptual_model_type = self._normalize_component_name(
            conceptual.get("model_type") or body.get("conceptual_module") or architecture.get("conceptual_module")
        )
        conceptual_model_type = self._normalize_component_name(
            module_plan.get("conceptual_model_type") or conceptual_model_type
        )
        physics_module_type = self._normalize_component_name(
            physics_module.get("module_type")
            or physics_module.get("model_type")
            or body.get("physics_module")
            or architecture.get("physics_module")
        )
        physics_module_type = self._normalize_component_name(
            module_plan.get("physics_module_type") or physics_module_type
        )
        data_driven_model_type = self._normalize_component_name(
            data_driven.get("model_type")
            or body.get("data_driven_backbone")
            or architecture.get("data_driven_backbone")
        )
        data_driven_model_type = self._normalize_component_name(
            module_plan.get("data_driven_model_type") or data_driven_model_type
        )
        strategy = str(coupling.get("strategy") or "").strip().lower()
        uses_conceptual_branch = bool(conceptual_model_type) and (
            arch_type_normalized in {"hybrid", "pure_conceptual"} or strategy == "differentiable_embedding"
        )
        is_pde_residual = strategy == "physics_constraint_loss" and (
            coupling.get("constraint_type") == "pde_residual" or coupling.get("object") == "pde_residual"
        )
        uses_physics_branch = bool(physics_module_type) and strategy == "physics_constraint_loss"

        conceptual_expected_outputs: List[str] = []
        if uses_conceptual_branch:
            if arch_type_normalized == "pure_conceptual" or coupling.get("level") in {"state", "structure"} or strategy == "differentiable_embedding":
                conceptual_expected_outputs.append("conceptual_state")
            if arch_type_normalized == "pure_conceptual" or coupling.get("level") == "prediction" or strategy == "differentiable_embedding":
                conceptual_expected_outputs.append("conceptual_prediction")

        conceptual_branch = {
            "enabled": uses_conceptual_branch,
            "model_type": conceptual_model_type,
            "implementation_mode": "internal_custom_module" if uses_conceptual_branch else "none",
            "parameter_strategy": conceptual.get("parameter_strategy") or "learned_or_calibrated",
            "expected_outputs": conceptual_expected_outputs,
        }

        physics_expected_outputs: List[str] = []
        if is_pde_residual:
            physics_expected_outputs.extend(["physics_penalty", "residual_terms"])
        elif strategy == "physics_constraint_loss":
            physics_expected_outputs.append("physics_penalty")

        physics_branch = {
            "enabled": uses_physics_branch,
            "module_type": physics_module_type,
            "implementation_mode": "internal_custom_module" if uses_physics_branch else "none",
            "equation_family": physics_module.get("equation_family"),
            "state_variables": physics_module.get("state_variables") or [],
            "residual_terms": physics_module.get("residual_terms") or [],
            "expected_outputs": physics_expected_outputs,
        }

        data_driven_expected_outputs = ["y_hat"]
        if data_driven_model_type in {"lstm", "cudalstm", "customlstm"}:
            data_driven_expected_outputs.extend(["h_n", "c_n"])
        elif data_driven_model_type == "gru":
            data_driven_expected_outputs.append("h_n")

        data_driven_branch = {
            "enabled": bool(data_driven_model_type),
            "model_type": data_driven_model_type,
            "implementation_mode": "nh_builtin_or_custom_branch",
            "uses_input_layer": True,
            "expected_outputs": data_driven_expected_outputs,
        }

        coupling_block = {
            "strategy": coupling.get("strategy"),
            "level": coupling.get("level"),
            "object": coupling.get("object"),
            "constraint_type": coupling.get("constraint_type"),
            "conceptual_role": (
                "prediction_partner"
                if coupling.get("level") == "prediction"
                else "state_provider"
                if strategy == "differentiable_embedding" or coupling.get("level") in {"state", "structure"}
                else "constraint_reference"
                if coupling.get("level") == "constraint"
                else "none"
            ),
            "physics_role": (
                "residual_provider"
                if is_pde_residual
                else "constraint_reference"
                if strategy == "physics_constraint_loss"
                else "none"
            ),
        }

        requires_internal_conceptual_states = uses_conceptual_branch
        requires_internal_physics_module = uses_physics_branch

        input_mapping = {
            "dynamic_inputs": [
                {
                    "source": item.get("source"),
                    "variables": item.get("variables") or [],
                }
                for item in (data_driven.get("inputs") or [])
            ],
            "requires_internal_conceptual_states": requires_internal_conceptual_states,
            "requires_internal_physics_module": requires_internal_physics_module,
        }

        data_requirements = self._infer_data_requirements(
            body=body,
            coupling=coupling,
            conceptual_model_type=conceptual_model_type,
            physics_module_type=physics_module_type,
        )
        data_requirements = self._merge_module_data_requirements(data_requirements, selected_modules)

        required_aux_outputs = []
        if uses_conceptual_branch and (
            arch_type_normalized == "pure_conceptual"
            or coupling.get("level") in {"state", "structure"}
            or strategy == "differentiable_embedding"
        ):
            required_aux_outputs.append("conceptual_state")
        if uses_conceptual_branch and (
            arch_type_normalized == "pure_conceptual"
            or coupling.get("level") == "prediction"
            or strategy == "differentiable_embedding"
        ):
            required_aux_outputs.append("conceptual_prediction")
        if strategy == "physics_constraint_loss":
            required_aux_outputs.append("physics_penalty")
        if uses_physics_branch and is_pde_residual:
            required_aux_outputs.append("residual_terms")

        output_contract = {
            "required_outputs": ["y_hat"],
            "required_aux_outputs": list(dict.fromkeys(required_aux_outputs)),
        }

        training_constraints = {
            "allowed_cfg_fields": [
                "dynamic_inputs",
                "head",
                "hidden_size",
                "initial_forget_bias",
                "model",
                "output_dropout",
                "predict_last_n",
                "seq_length",
                "static_attributes",
                "target_variables",
            ],
            "requires_internal_conceptual_states": requires_internal_conceptual_states,
            "requires_internal_physics_module": requires_internal_physics_module,
            "nh_contract": [
                "inherit BaseModel",
                "__init__(self, cfg)",
                "forward(self, data)",
                'return {"y_hat": ...}',
            ],
        }

        generation_mode = str(module_plan.get("generation_mode") or "").strip().lower()
        assembly_capability = str(module_plan.get("assembly_capability") or "").strip().lower()
        requires_custom_model = not (
            (
                generation_mode == "nh_builtin"
                or assembly_capability == "nh_builtin"
            )
            or (
                arch_type_normalized == "pure_data_driven"
                and not conceptual_model_type
                and not physics_module_type
                and not str(coupling.get("strategy") or "").strip()
                and data_driven_model_type in {"lstm", "cudalstm", "customlstm", "gru", "transformer", "mamba", "ealstm", "embcudalstm", "mtslstm", "odelstm", "mclstm"}
            )
        )

        return ModelBlueprint(
            architecture_type=str(arch_type),
            conceptual_model_type=conceptual_model_type,
            physics_module_type=physics_module_type,
            data_driven_model_type=data_driven_model_type,
            coupling=coupling,
            conceptual_branch=conceptual_branch,
            physics_branch=physics_branch,
            data_driven_branch=data_driven_branch,
            coupling_block=coupling_block,
            module_plan=module_plan,
            selected_modules=selected_modules,
            data_requirements=data_requirements,
            input_mapping=input_mapping,
            output_contract=output_contract,
            training_constraints=training_constraints,
            requires_custom_model=requires_custom_model,
        )

    def _normalize_component_name(self, value: Any) -> str | None:
        return ModelBlueprint.normalize_component_name(value)

    def _infer_data_requirements(
        self,
        body: Dict[str, Any],
        coupling: Dict[str, Any],
        conceptual_model_type: str | None,
        physics_module_type: str | None,
    ) -> Dict[str, Any]:
        data_driven = body.get("data_driven_model") or {}
        dynamic_inputs = self._requested_input_variables_from_model(data_driven, "meteorological_forcings")
        static_attributes = self._requested_input_variables_from_model(data_driven, "static_attributes")

        strategy = str(coupling.get("strategy") or "").strip().lower()
        level = str(coupling.get("level") or "").strip().lower()
        obj = str(coupling.get("object") or "").strip().lower()
        constraint_type = str(coupling.get("constraint_type") or "").strip().lower()
        is_pde_residual = strategy == "physics_constraint_loss" and (
            constraint_type == "pde_residual" or obj == "pde_residual"
        )

        required_dynamic_variables = list(dynamic_inputs)
        optional_dynamic_variables: List[str] = []
        required_observable_roles = ["discharge_target"]
        optional_observable_roles: List[str] = []
        proxy_terms: List[str] = []
        required_physics_terms: List[str] = []
        interface_contract = ["dynamic_inputs_from_x_d"]

        available_dyn = set(dynamic_inputs)
        precip_aliases = {"prcp(mm/day)", "prcp", "precipitation", "rainfall"}
        has_precip = any(name in available_dyn for name in precip_aliases)
        met_for_et_proxy = {"tmax(C)", "tmin(C)", "srad(W/m2)", "vp(Pa)", "dayl(s)"}
        has_et_proxy_support = len(available_dyn.intersection(met_for_et_proxy)) >= 2

        if strategy in {"parallel_fusion", "serial_cascade", "residual_correction"} and conceptual_model_type:
            interface_contract.append("conceptual_outputs_internal")

        if strategy == "physics_constraint_loss" and not is_pde_residual:
            if "precipitation" not in required_observable_roles:
                required_observable_roles.append("precipitation")
            optional_observable_roles.extend(["potential_evapotranspiration", "evapotranspiration"])
            if has_et_proxy_support:
                proxy_terms.append("evapotranspiration_from_meteorology")
            interface_contract.append("physics_penalty_required")
            if not has_precip:
                interface_contract.append("precipitation_feature_missing")

        if is_pde_residual:
            optional_observable_roles.extend(["precipitation", "potential_evapotranspiration", "evapotranspiration"])
            residual_terms = (
                ((body.get("physics_module") or {}).get("residual_terms"))
                or ((body.get("physics_module") or {}).get("state_variables"))
                or []
            )
            required_physics_terms = [str(term) for term in residual_terms]
            if has_et_proxy_support:
                proxy_terms.append("physics_residual_aux_terms_from_meteorology")
            interface_contract.append("physics_penalty_required")
            interface_contract.append("physics_module_required")

        if strategy == "differentiable_embedding":
            interface_contract.append("embedded_conceptual_branch")

        return {
            "required_dynamic_variables": required_dynamic_variables,
            "optional_dynamic_variables": sorted(set(optional_dynamic_variables)),
            "required_static_attributes": list(static_attributes),
            "required_target_variables": ["QObs(mm/d)"],
            "required_observable_roles": required_observable_roles,
            "optional_observable_roles": sorted(set(optional_observable_roles)),
            "required_physics_terms": required_physics_terms,
            "proxy_terms": sorted(set(proxy_terms)),
            "interface_contract": interface_contract,
        }

    def _requested_input_variables_from_model(self, model_spec: Dict[str, Any], source: str) -> List[str]:
        variables: List[str] = []
        for input_spec in model_spec.get("inputs", []) or []:
            if input_spec.get("source") == source:
                variables.extend(list(input_spec.get("variables") or []))
        return variables

    def _merge_module_data_requirements(
        self,
        base_requirements: Dict[str, Any],
        selected_modules: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        merged = dict(base_requirements or {})
        list_fields = [
            "required_dynamic_variables",
            "optional_dynamic_variables",
            "required_static_attributes",
            "required_target_variables",
            "required_observable_roles",
            "optional_observable_roles",
            "required_input_roles",
            "input_support_modes",
            "required_physics_terms",
            "proxy_terms",
            "interface_contract",
        ]
        for field in list_fields:
            values = list(merged.get(field) or [])
            for module in (selected_modules or {}).values():
                module_requirements = (module or {}).get("data_requirements") or {}
                values.extend(list(module_requirements.get(field) or []))
            merged[field] = list(dict.fromkeys(str(value) for value in values if str(value).strip()))
        return merged

    def _derive_missing_asset_requirements(
        self,
        blueprint: ModelBlueprint,
        missing_module_specs: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        requirements: Dict[str, Dict[str, Any]] = {}
        for key, spec in missing_module_specs.items():
            module_type = str(spec.get("module_type") or "").strip().lower()
            if module_type == "data_driven":
                requirements[key] = {
                    "module_id": spec.get("module_id"),
                    "module_type": module_type,
                    "asset_type": "branch.py",
                    "export_name": "DataDrivenBranch",
                    "expected_outputs": ["sequence_features"],
                    "layout_contract": (
                        "DataDrivenBranch.forward(sequence) receives NH sequence-first tensors "
                        "[seq, batch, features]. Return sequence_features, h_n, and c_n as "
                        "batch-first tensors [batch, seq, hidden] or [batch, 1, hidden]. "
                        "Do not define BaseModel, InputLayer, or get_head in a branch asset."
                    ),
                }
            elif module_type == "conceptual":
                requirements[key] = {
                    "module_id": spec.get("module_id"),
                    "module_type": module_type,
                    "asset_type": "branch.py",
                    "export_name": "ConceptualBranch",
                    "data_requirements": dict((spec.get("data_requirements") or {})),
                    "expected_outputs": list(
                        (spec.get("output_contract") or {}).get("expected_outputs")
                        or ["conceptual_state", "base_flow", "conceptual_prediction"]
                    ),
                    "layout_contract": (
                        "ConceptualBranch.forward(data) reads named dynamic inputs from data[\"x_d\"]. "
                        "Each feature tensor is [batch, seq, 1]. Return conceptual_state, base_flow, "
                        "and conceptual_prediction as batch-first tensors [batch, seq, ...]."
                    ),
                }
            elif module_type == "physics":
                requirements[key] = {
                    "module_id": spec.get("module_id"),
                    "module_type": module_type,
                    "asset_type": "spec.yaml",
                    "export_name": None,
                    "expected_outputs": list(
                        (spec.get("output_contract") or {}).get("expected_outputs")
                        or list(blueprint.physics_branch.get("expected_outputs") or [])
                    ),
                }
        return requirements

    async def _attempt_branch_completion(
        self,
        *,
        architecture: Dict[str, Any],
        model_name: str,
        blueprint: ModelBlueprint,
        missing_module_specs: Dict[str, Dict[str, Any]],
        selected_module_assets: str,
        missing_module_assets: str,
        generation_mode: str,
        max_retries: int,
    ) -> Dict[str, Any]:
        requirements = self._derive_missing_asset_requirements(blueprint, missing_module_specs)
        if not requirements:
            return {"success": False, "attempts": [], "error": RuntimeError("No branch-completion requirements derived.")}

        attempt_trace: List[Dict[str, Any]] = []
        current_prompt = self._skill.get_prompt(
            "generate_missing_module_assets",
            model_name=model_name,
            model_blueprint=blueprint.to_json(),
            module_plan=json.dumps(blueprint.module_plan, ensure_ascii=False, indent=2),
            selected_modules=json.dumps(blueprint.selected_modules, ensure_ascii=False, indent=2),
            missing_modules=json.dumps(missing_module_specs, ensure_ascii=False, indent=2),
            selected_module_assets=selected_module_assets,
            missing_module_assets=missing_module_assets,
            missing_asset_requirements=json.dumps(requirements, ensure_ascii=False, indent=2),
            previous_assets="{}",
            validation_error="",
        )
        last_error: Exception | None = None
        previous_assets_payload = "{}"

        for attempt in range(1, max_retries + 1):
            response_payload = ""
            try:
                response = await self.llm_client.chat(
                    messages=[
                        {"role": "system", "content": self._skill.system_prompt},
                        {"role": "user", "content": current_prompt},
                    ],
                    temperature=0.2,
                )
                response_payload = response
                generated_assets = self._parse_generated_module_assets_response(response, requirements)
                self._validate_generated_module_assets(generated_assets, requirements)
                assembled = self._assemble_from_module_library(
                    architecture,
                    model_name,
                    blueprint,
                    generated_module_assets=generated_assets,
                )
                if assembled is None:
                    raise RuntimeError("Renderer assembly still failed after generating the missing module assets.")
                attempt_trace.append(
                    {
                        "attempt": attempt,
                        "prompt_type": "generate_missing_module_assets" if attempt == 1 else "repair_missing_module_assets",
                        "prompt": current_prompt,
                        "response": response,
                        "status": "passed",
                        "generated_assets": {
                            key: {
                                "module_id": value.get("module_id"),
                                "asset_files": list((value.get("asset_files") or {}).keys()),
                            }
                            for key, value in generated_assets.items()
                        },
                    }
                )
                return {
                    "success": True,
                    "attempts": attempt_trace,
                    "result": assembled,
                    "generated_assets": generated_assets,
                }
            except Exception as exc:
                last_error = exc
                attempt_trace.append(
                    {
                        "attempt": attempt,
                        "prompt_type": "generate_missing_module_assets" if attempt == 1 else "repair_missing_module_assets",
                        "prompt": current_prompt,
                        "response": response_payload,
                        "status": "failed",
                        "error": str(exc),
                    }
                )
                previous_assets_payload = response_payload or previous_assets_payload
                if attempt < max_retries:
                    current_prompt = self._skill.get_prompt(
                        "repair_missing_module_assets",
                        model_name=model_name,
                        model_blueprint=blueprint.to_json(),
                        module_plan=json.dumps(blueprint.module_plan, ensure_ascii=False, indent=2),
                        selected_modules=json.dumps(blueprint.selected_modules, ensure_ascii=False, indent=2),
                        missing_modules=json.dumps(missing_module_specs, ensure_ascii=False, indent=2),
                        selected_module_assets=selected_module_assets,
                        missing_module_assets=missing_module_assets,
                        missing_asset_requirements=json.dumps(requirements, ensure_ascii=False, indent=2),
                        previous_assets=previous_assets_payload,
                        validation_error=str(exc),
                    )

        return {"success": False, "attempts": attempt_trace, "error": last_error}

    def _parse_generated_module_assets_response(
        self,
        response: str,
        requirements: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        json_match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
        if json_match:
            payload = json.loads(json_match.group(1))
        else:
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if not json_match:
                raise ValueError("No valid JSON found in missing-module asset response")
            payload = json.loads(json_match.group(0))

        assets = payload.get("assets") if isinstance(payload, dict) else None
        if not isinstance(assets, dict):
            raise ValueError('Missing-module response must contain an "assets" object')

        parsed: Dict[str, Dict[str, Any]] = {}
        for key, requirement in requirements.items():
            item = assets.get(key)
            if not isinstance(item, dict):
                raise ValueError(f"Missing generated asset for {key}")
            asset_type = str(item.get("asset_type") or requirement["asset_type"]).strip()
            content = str(item.get("content") or item.get("code") or "").strip()
            if asset_type != requirement["asset_type"]:
                raise ValueError(f"{key} must be returned as {requirement['asset_type']}, got {asset_type}")
            if not content:
                raise ValueError(f"Generated asset for {key} is empty")
            parsed[key] = {
                "module_id": requirement["module_id"],
                "module_type": requirement["module_type"],
                "asset_files": {asset_type: content},
            }
        return parsed

    def _validate_generated_module_assets(
        self,
        generated_assets: Dict[str, Dict[str, Any]],
        requirements: Dict[str, Dict[str, Any]],
    ) -> None:
        for key, requirement in requirements.items():
            asset_spec = generated_assets.get(key) or {}
            asset_files = asset_spec.get("asset_files") or {}
            content = str(asset_files.get(requirement["asset_type"]) or "")
            self._validator.validate_module_asset_or_raise(
                content,
                asset_type=requirement["asset_type"],
                module_type=str(requirement["module_type"]),
                expected_outputs=requirement.get("expected_outputs"),
            )

    async def generate_model_code(
        self,
        architecture: Dict[str, Any],
        max_retries: int = 3,
        trace_path: Path | None = None,
        repair_context: Dict[str, str] | None = None,
    ) -> Tuple[str, str, str]:
        """
        Generate model code using LLM.

        Parameters
        ----------
        architecture : Dict[str, Any]
            Architecture specification from Planner.
        max_retries : int
            Maximum number of LLM retry attempts.

        Returns
        -------
        Tuple[str, str, str]
            (model_name, class_name, model_code)

        Raises
        ------
        RuntimeError
            If LLM fails to generate valid code after max_retries.
        """
        body = self._get_architecture_body(architecture)
        arch_type = body.get("architecture_type") or body.get("type") or "pure_data_driven"
        conceptual = body.get("conceptual_model", {})
        physics_module = body.get("physics_module", {})
        data_driven = body.get("data_driven_model", {})
        coupling = self._get_coupling_context(architecture)
        blueprint = self.build_model_blueprint(architecture)
        model_name = architecture.get("model_name") or self.generate_model_name(architecture)
        missing_module_specs = self._module_registry.get_missing_module_specs(blueprint.module_plan or {})
        generation_mode = str((blueprint.module_plan or {}).get("generation_mode") or "full_llm_generation")
        selected_module_assets = self._build_prompt_asset_references(blueprint.selected_modules or {})
        missing_module_assets = self._build_prompt_asset_references(missing_module_specs)
        if generation_mode == "llm_branch_completion" and not missing_module_specs:
            raise RuntimeError(
                "Invalid generation mode: llm_branch_completion requires at least one missing executable module."
            )
        blueprint_issues = blueprint.validate_semantics()
        attempt_trace: List[Dict[str, Any]] = []
        self._last_generation_metadata = {}

        if blueprint_issues:
            self._write_generation_trace(
                trace_path=trace_path,
                model_name=model_name,
                blueprint=blueprint,
                attempts=attempt_trace,
                status="invalid_blueprint",
                generation_source="invalid_blueprint",
                source_label="invalid_blueprint",
                error="; ".join(blueprint_issues),
                generation_mode="invalid_blueprint",
                missing_modules=missing_module_specs,
            )
            self._last_generation_metadata = {
                "generation_source": "invalid_blueprint",
                "source_label": "invalid_blueprint",
                "attempt_count": 0,
                "used_template": False,
                "generation_mode": "invalid_blueprint",
                "used_module_library": False,
                "selected_module_ids": list((blueprint.module_plan or {}).get("selected_modules") or []),
                "missing_module_ids": list((blueprint.module_plan or {}).get("missing_module_ids") or []),
            }
            raise RuntimeError("Invalid model blueprint: " + "; ".join(blueprint_issues))

        assembled = self._assemble_from_module_library(architecture, model_name, blueprint)
        if assembled is not None:
            generation_source = self._module_registry.determine_generation_source(blueprint.module_plan)
            self._write_generation_trace(
                trace_path=trace_path,
                model_name=model_name,
                blueprint=blueprint,
                attempts=[],
                status="module_library_assembled",
                generation_source=generation_source,
                source_label=generation_source,
                error=None,
                generation_mode=generation_mode,
                missing_modules=missing_module_specs,
            )
            self._last_generation_metadata = {
                "generation_source": generation_source,
                "source_label": generation_source,
                "attempt_count": 0,
                "used_template": False,
                "used_module_library": True,
                "generation_mode": generation_mode,
                "selected_module_ids": list((blueprint.module_plan or {}).get("selected_modules") or []),
                "missing_module_ids": list((blueprint.module_plan or {}).get("missing_module_ids") or []),
            }
            return assembled

        if generation_mode == "llm_branch_completion" and not repair_context:
            branch_completion = await self._attempt_branch_completion(
                architecture=architecture,
                model_name=model_name,
                blueprint=blueprint,
                missing_module_specs=missing_module_specs,
                selected_module_assets=selected_module_assets,
                missing_module_assets=missing_module_assets,
                generation_mode=generation_mode,
                max_retries=max_retries,
            )
            attempt_trace.extend(branch_completion.get("attempts") or [])
            if branch_completion.get("success"):
                generation_source = "llm_branch_completion"
                self._write_generation_trace(
                    trace_path=trace_path,
                    model_name=model_name,
                    blueprint=blueprint,
                    attempts=attempt_trace,
                    status="passed",
                    generation_source=generation_source,
                    source_label=generation_source,
                    error=None,
                    generation_mode=generation_mode,
                    missing_modules=missing_module_specs,
                )
                self._last_generation_metadata = {
                    "generation_source": generation_source,
                    "source_label": generation_source,
                    "attempt_count": len(attempt_trace),
                    "used_template": False,
                    "used_module_library": True,
                    "generation_mode": generation_mode,
                    "selected_module_ids": list((blueprint.module_plan or {}).get("selected_modules") or []),
                    "missing_module_ids": list((blueprint.module_plan or {}).get("missing_module_ids") or []),
                    "generated_branch_assets": branch_completion.get("generated_assets") or {},
                }
                return branch_completion["result"]
            last_error = branch_completion.get("error") or RuntimeError("Missing module asset completion failed.")
            error_message = f"LLM branch completion failed: {last_error}"
            self._write_generation_trace(
                trace_path=trace_path,
                model_name=model_name,
                blueprint=blueprint,
                attempts=attempt_trace,
                status="failed",
                generation_source="llm_branch_completion_failed",
                source_label="llm_branch_completion_failed",
                error=error_message,
                generation_mode=generation_mode,
                missing_modules=missing_module_specs,
            )
            self._last_generation_metadata = {
                "generation_source": "llm_branch_completion_failed",
                "source_label": "llm_branch_completion_failed",
                "attempt_count": len(attempt_trace),
                "used_template": False,
                "used_module_library": True,
                "generation_mode": generation_mode,
                "selected_module_ids": list((blueprint.module_plan or {}).get("selected_modules") or []),
                "missing_module_ids": list((blueprint.module_plan or {}).get("missing_module_ids") or []),
            }
            raise RuntimeError(error_message)

        if generation_mode == "llm_branch_completion" and repair_context:
            error_message = (
                "LLM branch completion preflight repair failed: refusing to repair a branch-completion model "
                "as a full custom model. Add or repair the missing module asset instead."
            )
            self._write_generation_trace(
                trace_path=trace_path,
                model_name=model_name,
                blueprint=blueprint,
                attempts=attempt_trace,
                status="failed",
                generation_source="llm_branch_completion_preflight_failed",
                source_label="llm_branch_completion_preflight_failed",
                error=error_message,
                generation_mode=generation_mode,
                missing_modules=missing_module_specs,
            )
            self._last_generation_metadata = {
                "generation_source": "llm_branch_completion_preflight_failed",
                "source_label": "llm_branch_completion_preflight_failed",
                "attempt_count": len(attempt_trace),
                "used_template": False,
                "used_module_library": True,
                "generation_mode": generation_mode,
                "selected_module_ids": list((blueprint.module_plan or {}).get("selected_modules") or []),
                "missing_module_ids": list((blueprint.module_plan or {}).get("missing_module_ids") or []),
            }
            raise RuntimeError(error_message)

        prompt = self._skill.get_prompt(
            "generate_custom_model",
            architecture_type=arch_type,
            conceptual_model=json.dumps(conceptual, indent=2) if conceptual else "None",
            physics_module=json.dumps(physics_module, indent=2) if physics_module else "None",
            data_driven_model=json.dumps(data_driven, indent=2) if data_driven else "None",
            coupling_strategy=coupling.get("strategy", "None"),
            coupling_level=coupling.get("level", "None"),
            coupling_object=coupling.get("object", "None"),
            coupling_constraint_type=coupling.get("constraint_type", "None"),
            model_blueprint=blueprint.to_json(),
            data_requirements=json.dumps(blueprint.data_requirements, ensure_ascii=False, indent=2),
            conceptual_branch=json.dumps(blueprint.conceptual_branch, ensure_ascii=False, indent=2),
            physics_branch=json.dumps(blueprint.physics_branch, ensure_ascii=False, indent=2),
            data_driven_branch=json.dumps(blueprint.data_driven_branch, ensure_ascii=False, indent=2),
            coupling_block=json.dumps(blueprint.coupling_block, ensure_ascii=False, indent=2),
            module_plan=json.dumps(blueprint.module_plan, ensure_ascii=False, indent=2),
            selected_modules=json.dumps(blueprint.selected_modules, ensure_ascii=False, indent=2),
            missing_modules=json.dumps(missing_module_specs, ensure_ascii=False, indent=2),
            selected_module_assets=selected_module_assets,
            missing_module_assets=missing_module_assets,
            generation_mode=generation_mode,
            nh_contract_guidance=self._build_full_llm_nh_contract_guidance(blueprint),
            model_name=model_name,
        )
        last_error = None
        current_prompt = prompt
        if repair_context:
            current_prompt = self._skill.get_prompt(
                "repair_custom_model",
                model_name=model_name,
                model_blueprint=blueprint.to_json(),
                data_requirements=json.dumps(blueprint.data_requirements, ensure_ascii=False, indent=2),
                conceptual_branch=json.dumps(blueprint.conceptual_branch, ensure_ascii=False, indent=2),
                physics_branch=json.dumps(blueprint.physics_branch, ensure_ascii=False, indent=2),
                data_driven_branch=json.dumps(blueprint.data_driven_branch, ensure_ascii=False, indent=2),
                coupling_block=json.dumps(blueprint.coupling_block, ensure_ascii=False, indent=2),
                module_plan=json.dumps(blueprint.module_plan, ensure_ascii=False, indent=2),
                selected_modules=json.dumps(blueprint.selected_modules, ensure_ascii=False, indent=2),
                missing_modules=json.dumps(missing_module_specs, ensure_ascii=False, indent=2),
                selected_module_assets=selected_module_assets,
                missing_module_assets=missing_module_assets,
                generation_mode=generation_mode,
                nh_contract_guidance=self._build_full_llm_nh_contract_guidance(blueprint),
                previous_code=repair_context.get("previous_code") or "None",
                validation_error=repair_context.get("validation_error") or "Unknown preflight failure",
            )
        last_attempt_payload = ""
        last_attempt_code = ""

        for attempt in range(1, max_retries + 1):
            response_payload = ""
            try:
                response = await self.llm_client.chat(
                    messages=[
                        {"role": "system", "content": self._skill.system_prompt},
                        {"role": "user", "content": current_prompt},
                    ],
                    temperature=0.3,
                )
                last_attempt_payload = response
                response_payload = response
                attempt_record: Dict[str, Any] = {
                    "attempt": attempt,
                    "prompt_type": "repair_custom_model" if repair_context or attempt > 1 else "generate_custom_model",
                    "prompt": current_prompt,
                    "response": response,
                }

                generated_model_name, class_name, code = self._parse_model_response(response)
                last_attempt_code = code
                self._validate_model_code(code, blueprint)
                source_label = "llm_repaired" if repair_context or attempt > 1 else "llm_generated"
                attempt_record.update(
                    {
                        "status": "passed",
                        "generated_model_name": generated_model_name or model_name,
                        "class_name": class_name,
                    }
                )
                attempt_trace.append(attempt_record)
                self._write_generation_trace(
                    trace_path=trace_path,
                    model_name=model_name,
                    blueprint=blueprint,
                    attempts=attempt_trace,
                    status="passed",
                    generation_source=source_label,
                    source_label=source_label,
                    error=None,
                    generation_mode=generation_mode,
                    missing_modules=missing_module_specs,
                )
                self._last_generation_metadata = {
                    "generation_source": source_label,
                    "source_label": source_label,
                    "attempt_count": attempt,
                    "used_template": False,
                    "used_module_library": False,
                    "generation_mode": generation_mode,
                    "selected_module_ids": list((blueprint.module_plan or {}).get("selected_modules") or []),
                    "missing_module_ids": list((blueprint.module_plan or {}).get("missing_module_ids") or []),
                }
                return generated_model_name or model_name, class_name, code

            except Exception as e:
                last_error = e
                attempt_trace.append(
                    {
                        "attempt": attempt,
                        "prompt_type": "repair_custom_model" if repair_context or attempt > 1 else "generate_custom_model",
                        "prompt": current_prompt,
                        "response": response_payload,
                        "previous_code": last_attempt_code,
                        "status": "failed",
                        "error": str(e),
                    }
                )
                if attempt == max_retries:
                    self._write_generation_trace(
                        trace_path=trace_path,
                        model_name=model_name,
                        blueprint=blueprint,
                        attempts=attempt_trace,
                        status="failed",
                        generation_source="llm_failed",
                        source_label="llm_failed",
                        error=str(last_error),
                        generation_mode=generation_mode,
                        missing_modules=missing_module_specs,
                    )
                    self._last_generation_metadata = {
                        "generation_source": "llm_failed",
                        "source_label": "llm_failed",
                        "attempt_count": attempt,
                        "used_template": False,
                        "used_module_library": False,
                        "generation_mode": generation_mode,
                        "selected_module_ids": list((blueprint.module_plan or {}).get("selected_modules") or []),
                        "missing_module_ids": list((blueprint.module_plan or {}).get("missing_module_ids") or []),
                    }
                    raise RuntimeError(
                        f"Failed to generate model code after {max_retries} attempts. "
                        f"Last error: {str(last_error)}"
                    )
                current_prompt = self._skill.get_prompt(
                    "repair_custom_model",
                    model_name=model_name,
                    model_blueprint=blueprint.to_json(),
                    data_requirements=json.dumps(blueprint.data_requirements, ensure_ascii=False, indent=2),
                    conceptual_branch=json.dumps(blueprint.conceptual_branch, ensure_ascii=False, indent=2),
                    physics_branch=json.dumps(blueprint.physics_branch, ensure_ascii=False, indent=2),
                    data_driven_branch=json.dumps(blueprint.data_driven_branch, ensure_ascii=False, indent=2),
                    coupling_block=json.dumps(blueprint.coupling_block, ensure_ascii=False, indent=2),
                    module_plan=json.dumps(blueprint.module_plan, ensure_ascii=False, indent=2),
                    selected_modules=json.dumps(blueprint.selected_modules, ensure_ascii=False, indent=2),
                    missing_modules=json.dumps(missing_module_specs, ensure_ascii=False, indent=2),
                    selected_module_assets=selected_module_assets,
                    missing_module_assets=missing_module_assets,
                    generation_mode=generation_mode,
                    nh_contract_guidance=self._build_full_llm_nh_contract_guidance(blueprint),
                    previous_code=last_attempt_code or last_attempt_payload or "None",
                    validation_error=str(last_error),
                )

        raise RuntimeError("Unexpected state in generate_model_code")

    def _build_full_llm_nh_contract_guidance(self, blueprint: ModelBlueprint) -> str:
        generation_mode = str((blueprint.module_plan or {}).get("generation_mode") or "").strip().lower()
        if generation_mode != "full_llm_generation":
            return (
                "## NH Tensor Layout Contract\n"
                "- `InputLayer(cfg)(data)` returns sequence-first tensors `[seq, batch, features]`.\n"
                "- Full model outputs consumed by NH must be batch-first: `y_hat` shape `[batch, seq, out]`; "
                "auxiliary sequence outputs such as `conceptual_state`, `base_flow`, `conceptual_prediction`, "
                "and `physics_penalty` must also use `[batch, seq, ...]` when they vary over time.\n"
                "- When combining `InputLayer` output with conceptual branch outputs from `data[\"x_d\"]`, first use "
                "`embedded = self.embedding_net(data).transpose(0, 1)` because named forcing tensors are "
                "`[batch, seq, 1]`.\n"
                "- When calling reusable recurrent branches from the module library, pass sequence-first input, e.g. "
                "`branch_input = combined.transpose(0, 1)`, then read batch-first `neural[\"sequence_features\"]`.\n"
                "- For Conv1d/TCN logic, use batch-first features `[batch, seq, channels]`, transpose to "
                "`[batch, channels, seq]` only around the convolution, and transpose back before `self.head(...)`.\n"
                "- If preflight reports `appears sequence-first` or `expected seq got batch`, fix the transposes; "
                "do not reshape tensors by guessing dimensions from `InputLayer` output."
            )

        data_requirements = blueprint.data_requirements or {}
        output_contract = blueprint.output_contract or {}
        required_dynamic = [str(item) for item in data_requirements.get("required_dynamic_variables") or []]
        proxy_terms = [str(item) for item in data_requirements.get("proxy_terms") or []]
        required_outputs = [str(item) for item in output_contract.get("required_outputs") or ["y_hat"]]
        aux_outputs = [str(item) for item in output_contract.get("required_aux_outputs") or []]
        for branch in (blueprint.conceptual_branch, blueprint.physics_branch, blueprint.data_driven_branch):
            for output_name in (branch or {}).get("expected_outputs") or []:
                output_name = str(output_name)
                if output_name not in required_outputs and output_name not in aux_outputs:
                    aux_outputs.append(output_name)

        if required_dynamic:
            dynamic_examples = "\n".join(
                f'  - `{name}`: read as `data["x_d"]["{name}"]`.' for name in required_dynamic
            )
        else:
            dynamic_examples = (
                "  - No fixed dynamic variable list was declared in the blueprint. "
                "Use exact names from `cfg.dynamic_inputs` as dict keys, e.g. "
                "`feature_name = self.dynamic_inputs[0]` then `feature = data[\"x_d\"][feature_name]`."
            )

        aux_dict_entries = "".join(f'\n        "{name}": {name},' for name in aux_outputs)
        return (
            "## Full-Model NH Contract\n"
            "Generate one complete NH `BaseModel`, not a branch-only module.\n\n"
            "### Required class shell\n"
            "- Inherit `BaseModel`; implement `__init__(self, cfg)` and `forward(self, data)`.\n"
            "```python\n"
            "from neuralhydrology.modelzoo.basemodel import BaseModel\n"
            "from neuralhydrology.modelzoo.head import get_head\n"
            "from neuralhydrology.modelzoo.inputlayer import InputLayer\n"
            "```\n"
            "### NH module construction\n"
            "- Use `self.embedding_net = InputLayer(cfg)` in `__init__`; call it as `x_d = self.embedding_net(data)`.\n"
            "- `InputLayer(cfg)(data)` returns sequence-first tensors `[seq, batch, features]` for NH recurrent modules.\n"
            "- Do not treat `InputLayer` output as a dict; do not index it with `\"x_d\"` or `\"x_s\"`.\n"
            "- In `__init__`, use `self.head = get_head(cfg=cfg, n_in=feature_size, n_out=self.output_size)`.\n"
            "- Do not define a custom head class such as `HeadDict`.\n"
            "- Do not use `nn.Linear` as `self.head`; always assign `self.head = get_head(...)`.\n"
            "- Do not use unsupported cfg fields such as `cfg.output_size`; use `self.output_size`, `cfg.hidden_size`, declared fields only.\n"
            "- For RNN/LSTM modules, keep NH sequence layout. Do not set `batch_first=True`.\n\n"
            "### Dynamic forcing access\n"
            "- `data[\"x_d\"]` maps feature names to tensors; it is not a dense tensor.\n"
            "- `data[\"x_d\"][name]` tensors are batch-first `[batch, seq, 1]` and must be aligned with batch-first outputs.\n"
            "- `y_hat` must be batch-first `[batch, seq, out]`; transpose recurrent outputs before passing them to `self.head(...)`.\n"
            "- Do not read `data[\"x_s\"]` directly; static attributes are handled by `InputLayer(cfg)`.\n"
            "- Never use positional slicing such as `data[\"x_d\"][:, :, 0]` or `x_raw[:, :, 0]`.\n"
            "- Read named variables with string keys or runtime string variables:\n"
            f"{dynamic_examples}\n"
            "- Each named dynamic feature tensor has shape [batch, seq, 1]. Use `feature = feature.squeeze(-1)` before "
            "`batch_size, seq_len = feature.shape`; otherwise unpack `batch_size, seq_len, _ = feature.shape`.\n"
            "- Never write `batch_size, seq_len = data[\"x_d\"][name].shape` or `batch_size, seq_len = feature.shape` "
            "unless the feature was squeezed first.\n"
            f"- Proxy terms, if any, must be derived from named forcings: {json.dumps(proxy_terms, ensure_ascii=False)}.\n\n"
            "### Differentiable parameter safety\n"
            "- Use `torch.nn.functional.softplus(...)` or `F.softplus(...)`; do not call `torch.softplus(...)`.\n"
            "- Do not call `.item()` on tensors or `nn.Parameter` values inside model code.\n"
            "- `torch.where` evaluates both branches; before any fractional power, clamp the base first, e.g. "
            "`safe_x = torch.clamp(x, min=0.0)`.\n\n"
            "### Head and output merge pattern\n"
            "- NH heads return a dict; extract `y_hat` explicitly:\n"
            "```python\n"
            "head_out = self.head(model_features)\n"
            "y_hat = head_out[\"y_hat\"]\n"
            "output = {\n"
            "    \"y_hat\": y_hat,"
            f"{aux_dict_entries}\n"
            "}\n"
            "return output\n"
            "```\n"
            "- Do not use dict unpacking of head outputs and do not rely on implicit merging to provide `y_hat`.\n"
            f"- Required outputs: {json.dumps(required_outputs, ensure_ascii=False)}.\n"
            f"- Required auxiliary outputs: {json.dumps(aux_outputs, ensure_ascii=False)}."
        )

    def _write_generation_trace(
        self,
        trace_path: Path | None,
        model_name: str,
        blueprint: ModelBlueprint,
        attempts: List[Dict[str, Any]],
        status: str,
        generation_source: str,
        source_label: str,
        error: str | None,
        generation_mode: str,
        missing_modules: Dict[str, Any],
    ) -> None:
        """Persist model-generation attempts so failures remain inspectable."""
        if trace_path is None:
            return

        trace = {
            "model_name": model_name,
            "status": status,
            "generation_source": generation_source,
            "source_label": source_label,
            "generation_mode": generation_mode,
            "error": error,
            "attempt_count": len(attempts),
            "module_plan": blueprint.module_plan,
            "selected_modules": blueprint.selected_modules,
            "missing_modules": missing_modules,
            "blueprint": blueprint.to_dict(),
            "attempts": attempts,
        }
        trace_path.write_text(
            json.dumps(trace, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _assemble_from_module_library(
        self,
        architecture: Dict[str, Any],
        model_name: str,
        blueprint: ModelBlueprint,
        generated_module_assets: Dict[str, Dict[str, Any]] | None = None,
    ) -> Tuple[str, str, str] | None:
        """Assemble a complete model from reusable library modules when possible."""
        module_plan = blueprint.module_plan or {}
        assembly_capability = str(module_plan.get("assembly_capability") or "").strip().lower()
        generation_mode = str(module_plan.get("generation_mode") or "").strip().lower()
        if assembly_capability != "library_assembled" and not (
            generated_module_assets and generation_mode == "llm_branch_completion"
        ):
            return None

        class_name = "".join(part.capitalize() for part in model_name.split("_"))
        selected_modules = blueprint.selected_modules or {}
        coupling_spec = selected_modules.get("selected_coupling_template") or {}
        if blueprint.architecture_type == "pure_data_driven" and not coupling_spec:
            data_spec = selected_modules.get("selected_data_driven_module") or {}
            module_sources = {
                "selected_data_driven_module": self._read_module_asset_bundle(data_spec)
            }
            generated_data = (generated_module_assets or {}).get("selected_data_driven_module") or {}
            module_sources["selected_data_driven_module"].update(
                generated_data.get("asset_files") or {}
            )
            if not module_sources["selected_data_driven_module"].get("branch.py"):
                return None
            code = self._render_pure_data_from_asset_branch(
                class_name=class_name,
                module_sources=module_sources,
            )
            if not isinstance(code, str) or not code.strip():
                raise RuntimeError("Pure data-driven asset assembly returned empty model code")
            return model_name, class_name, code

        if blueprint.architecture_type == "pure_conceptual" and not coupling_spec:
            conceptual_spec = selected_modules.get("selected_conceptual_module") or {}
            conceptual_branch = self._get_asset_file_path(conceptual_spec, "branch.py")
            if conceptual_branch is None:
                return None
            module_sources = {
                key: self._read_module_asset_bundle(spec)
                for key, spec in selected_modules.items()
                if isinstance(spec, dict)
            }
            code = self._render_pure_conceptual_from_asset_branch(
                class_name=class_name,
                module_sources=module_sources,
                module_specs=selected_modules,
            )
            if not isinstance(code, str) or not code.strip():
                raise RuntimeError("Pure conceptual asset assembly returned empty model code")
            return model_name, class_name, code

        renderer_path = self._get_asset_file_path(coupling_spec, "renderer.py")
        if renderer_path is None:
            return None

        renderer_module = self._load_renderer_asset(renderer_path, coupling_spec.get("module_id") or "renderer_asset")
        render_model = getattr(renderer_module, "render_model", None)
        if render_model is None:
            raise RuntimeError(f"Renderer asset {renderer_path} does not expose render_model(...)")

        module_sources = {
            key: self._read_module_asset_bundle(spec)
            for key, spec in selected_modules.items()
            if isinstance(spec, dict)
        }
        for key, generated in (generated_module_assets or {}).items():
            if key not in module_sources:
                module_sources[key] = {}
            module_sources[key].update((generated or {}).get("asset_files") or {})

        renderer_requirements = {
            "selected_data_driven_module": bool(getattr(renderer_module, "REQUIRES_DATA_DRIVEN", False)),
            "selected_conceptual_module": bool(getattr(renderer_module, "REQUIRES_CONCEPTUAL", False)),
            "selected_physics_module": bool(getattr(renderer_module, "REQUIRES_PHYSICS", False)),
        }
        for key, required in renderer_requirements.items():
            if required and not module_sources.get(key):
                raise RuntimeError(f"Renderer requires {key}, but no module asset was available for assembly.")

        code = render_model(
            class_name=class_name,
            model_name=model_name,
            blueprint=blueprint.to_dict(),
            module_sources=module_sources,
            module_specs=selected_modules,
            architecture=architecture,
        )
        if not isinstance(code, str) or not code.strip():
            raise RuntimeError(f"Renderer asset {renderer_path} returned empty model code")
        return model_name, class_name, code

    def _render_pure_data_from_asset_branch(
        self,
        *,
        class_name: str,
        module_sources: Dict[str, Dict[str, str]],
    ) -> str:
        data_branch = module_sources["selected_data_driven_module"]["branch.py"]
        return f'''from typing import Dict

import torch
import torch.nn as nn

from neuralhydrology.modelzoo.basemodel import BaseModel
from neuralhydrology.modelzoo.head import get_head
from neuralhydrology.modelzoo.inputlayer import InputLayer
from neuralhydrology.utils.config import Config

{data_branch}


class {class_name}(BaseModel):
    """Asset-assembled data-driven model."""

    module_parts = ["embedding_net", "data_branch", "head"]

    def __init__(self, cfg: Config):
        super().__init__(cfg=cfg)
        self.embedding_net = InputLayer(cfg)
        self.data_branch = DataDrivenBranch(
            input_size=self.embedding_net.output_size,
            hidden_size=cfg.hidden_size,
            initial_forget_bias=getattr(cfg, "initial_forget_bias", None),
        )
        self.dropout = nn.Dropout(p=cfg.output_dropout)
        self.head = get_head(cfg=cfg, n_in=cfg.hidden_size, n_out=self.output_size)

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        embedded = self.embedding_net(data)
        neural = self.data_branch(embedded)
        head_output = self.head(self.dropout(neural["sequence_features"]))
        return {{
            "y_hat": head_output["y_hat"],
            "h_n": neural.get("h_n"),
            "c_n": neural.get("c_n"),
        }}
'''

    def _render_pure_conceptual_from_asset_branch(
        self,
        *,
        class_name: str,
        module_sources: Dict[str, Dict[str, str]],
        module_specs: Dict[str, Dict[str, Any]],
    ) -> str:
        conceptual_branch = module_sources["selected_conceptual_module"]["branch.py"]
        conceptual_module_id = str(
            (module_specs.get("selected_conceptual_module") or {}).get("module_id")
            or "conceptual_model"
        )
        return f'''from typing import Dict

import torch

from neuralhydrology.modelzoo.basemodel import BaseModel
from neuralhydrology.utils.config import Config
from hydroautoscientist.experimentation.mechanism_participation import MechanismParticipationTracker

{conceptual_branch}


class {class_name}(BaseModel):
    """Asset-assembled pure conceptual model."""

    module_parts = ["conceptual_branch"]

    def __init__(self, cfg: Config):
        super().__init__(cfg=cfg)
        self.conceptual_branch = ConceptualBranch()
        self._mechanism_participation = MechanismParticipationTracker(
            cfg,
            mechanism={conceptual_module_id!r},
            signal="conceptual_prediction",
        )

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        self._mechanism_participation.record_parameters(
            self.conceptual_branch.named_parameters()
        )
        conceptual = self.conceptual_branch(data)
        y_hat = self._mechanism_participation.record(
            conceptual["conceptual_prediction"]
        )
        return {{
            "y_hat": y_hat,
            "conceptual_state": conceptual["conceptual_state"],
            "base_flow": conceptual["base_flow"],
            "conceptual_prediction": conceptual["conceptual_prediction"],
        }}
'''

    def _get_asset_file_path(self, module_spec: Dict[str, Any], filename: str) -> Path | None:
        asset_files = module_spec.get("asset_files") or {}
        path = asset_files.get(filename)
        if not path:
            return None
        return Path(str(path))

    def _read_module_asset_bundle(self, module_spec: Dict[str, Any]) -> Dict[str, str]:
        asset_files = module_spec.get("asset_files") or {}
        bundle: Dict[str, str] = {}
        for filename, path_value in asset_files.items():
            path = Path(str(path_value))
            if path.exists() and path.is_file():
                bundle[filename] = path.read_text(encoding="utf-8")
        return bundle

    def _build_prompt_asset_references(self, module_specs: Dict[str, Dict[str, Any]]) -> str:
        references: Dict[str, Dict[str, Any]] = {}
        for key, spec in module_specs.items():
            if not isinstance(spec, dict):
                continue
            asset_bundle = self._read_module_asset_bundle(spec)
            references[key] = {
                "module_id": spec.get("module_id"),
                "module_type": spec.get("module_type"),
                "implementation_mode": spec.get("implementation_mode"),
                "entrypoint": spec.get("entrypoint"),
                "assets": {
                    filename: content
                    for filename, content in asset_bundle.items()
                    if filename in {"branch.py", "renderer.py", "spec.yaml"}
                },
            }
        return json.dumps(references, ensure_ascii=False, indent=2)

    def _load_renderer_asset(self, renderer_path: Path, module_id: str):
        module_name = f"has_renderer_{re.sub(r'[^a-zA-Z0-9_]', '_', module_id)}"
        spec = importlib.util.spec_from_file_location(module_name, renderer_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load renderer asset from {renderer_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _parse_model_response(self, response: str) -> Tuple[str, str, str]:
        """
        Parse LLM response to extract model information.

        Parameters
        ----------
        response : str
            LLM response text.

        Returns
        -------
        Tuple[str, str, str]
            (model_name, class_name, code)
        """
        json_match = re.search(r'```json\s*(.*?)\s*```', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                raise ValueError("No valid JSON found in LLM response")

        data = json.loads(json_str)

        model_name = data.get("model_name", "custom_model")
        class_name = data.get("class_name", "CustomModel")
        code = data.get("code", "")

        if not code:
            raise ValueError("No model code found in LLM response")

        return model_name, class_name, code

    def _validate_model_code(self, code: str, blueprint: ModelBlueprint | None = None) -> None:
        """
        Validate generated model code.

        Parameters
        ----------
        code : str
            Generated Python code.

        Raises
        ------
        ValueError
            If code is invalid.
        """
        self._validator.validate_or_raise(code, blueprint)

    def run_preflight_check(
        self,
        code: str,
        class_name: str,
        config_dict: Dict[str, Any],
        blueprint: ModelBlueprint | None = None,
    ) -> Dict[str, Any]:
        return self._validator.run_preflight(code, class_name, config_dict, blueprint)

    def build_validation_report(
        self,
        code: str,
        blueprint: ModelBlueprint | None = None,
        preflight_report: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        issues = self._validator.validate(code, blueprint)
        if preflight_report is None:
            preflight_report = {
                "status": "runtime_not_run",
                "issues": [],
                "reason": "Runtime preflight was not executed; this report only confirms static NH compatibility checks.",
            }
        merged_issues = list(issues)
        merged_issues.extend(preflight_report.get("issues") or [])
        preflight_status = str(preflight_report.get("status") or "").strip().lower()
        status = "failed"
        if not merged_issues:
            status = "passed" if preflight_status in {"passed", "skipped"} else "static_passed_runtime_not_run"
        return {
            "status": status,
            "issues": merged_issues,
            "blueprint": blueprint.to_dict() if blueprint else None,
            "preflight": preflight_report,
        }

    def generate_model_name(self, architecture: Dict[str, Any]) -> str:
        """
        Generate a model name from architecture specification.

        Parameters
        ----------
        architecture : Dict[str, Any]
            Architecture specification.

        Returns
        -------
        str
            Generated model name.
        """
        registry = get_model_registry()
        return registry.resolve_model_for_architecture(architecture)["model_name"]
