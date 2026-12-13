"""
NH custom model compatibility validator.
"""

from __future__ import annotations

import ast
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from hydroautoscientist.experimentation.model_blueprint import ModelBlueprint


class NHModelValidator:
    """Validate generated model code against a minimum NH compatibility contract."""

    SUPPORTED_MODELZOO_MODULES: Set[str] = {
        "arlstm",
        "baseconceptualmodel",
        "basemodel",
        "cudalstm",
        "customlstm",
        "ealstm",
        "embcudalstm",
        "fc",
        "gru",
        "handoff_forecast_lstm",
        "head",
        "hybridmodel",
        "inputlayer",
        "mamba",
        "mclstm",
        "mtslstm",
        "multihead_forecast_lstm",
        "odelstm",
        "positional_encoding",
        "sequential_forecast_lstm",
        "shm",
        "stacked_forecast_lstm",
        "template",
        "transformer",
        "x_lstm",
    }

    DEFAULT_ALLOWED_CFG_FIELDS: Set[str] = {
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
    }
    DEFAULT_PREFLIGHT_BATCH_SIZE = 2

    def validate(self, code: str, blueprint: Optional[ModelBlueprint] = None) -> List[str]:
        issues: List[str] = []

        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return [f"syntax_error: {exc}"]
        self._annotate_parents(tree)
        string_literals = self._string_literals(tree)

        class_def = self._find_basemodel_class(tree)
        if class_def is None:
            issues.append("missing BaseModel subclass")
            return issues
        output_keys = self._collect_output_keys(class_def)
        architecture_type = str(getattr(blueprint, "architecture_type", "") or "").strip().lower()
        is_pure_conceptual = architecture_type == "pure_conceptual"
        coupling_strategy = str(
            ((getattr(blueprint, "coupling", {}) or {}).get("strategy") if blueprint else "")
            or ""
        ).strip().lower()

        method_names = {node.name for node in class_def.body if isinstance(node, ast.FunctionDef)}
        if "__init__" not in method_names:
            issues.append("missing __init__ method")
        if "forward" not in method_names:
            issues.append("missing forward method")

        init_method = next(
            (node for node in class_def.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"),
            None,
        )
        if init_method is not None:
            arg_names = [arg.arg for arg in init_method.args.args]
            if arg_names[:2] != ["self", "cfg"] or len(arg_names) != 2:
                issues.append("__init__ must accept only (self, cfg)")

        forward_method = next(
            (node for node in class_def.body if isinstance(node, ast.FunctionDef) and node.name == "forward"),
            None,
        )
        if forward_method is not None:
            arg_names = [arg.arg for arg in forward_method.args.args]
            if arg_names[:2] != ["self", "data"]:
                issues.append("forward signature should start with (self, data)")

        if "y_hat" not in output_keys:
            issues.append('forward output must include "y_hat"')

        if not is_pure_conceptual and not self._uses_named_symbol(tree, "InputLayer"):
            issues.append("missing InputLayer usage")
        if (
            not is_pure_conceptual
            and coupling_strategy != "dynamic_parameterization"
            and not self._uses_named_symbol(tree, "get_head")
        ):
            issues.append("missing get_head usage")
        if self._has_batch_first_true(tree):
            issues.append("avoid batch_first=True for NH sequence tensors unless explicitly adapted")
        if self._has_head_output_merge_issue(tree):
            issues.append('head outputs should be merged correctly; NH heads return dicts such as {"y_hat": ...}')

        invalid_cfg_fields = self._invalid_cfg_fields(tree, blueprint)
        if invalid_cfg_fields:
            issues.append(f"unsupported cfg fields: {', '.join(sorted(invalid_cfg_fields))}")

        invalid_modelzoo_imports = self._invalid_modelzoo_imports(tree)
        if invalid_modelzoo_imports:
            issues.append(
                "unsupported neuralhydrology.modelzoo imports: "
                + ", ".join(sorted(invalid_modelzoo_imports))
                + " (implement conceptual logic inside the custom model instead of importing non-existent NH modules)"
            )

        direct_data_access = self._invalid_data_access(tree)
        allowed_direct_keys: Set[str] = set()
        if blueprint is not None:
            if coupling_strategy == "physics_constraint_loss":
                # Supervised physics constraints (e.g. peak-weighted MSE) need
                # observed discharge to define the high-flow weight. NH passes
                # data["y"] during training; models must guard with
                # `if "y" in data` so evaluation without observations stays safe.
                allowed_direct_keys.add("y")
        disallowed_data_access = direct_data_access - allowed_direct_keys
        if disallowed_data_access:
            issues.append(
                "unsupported direct data access keys: "
                + ", ".join(sorted(disallowed_data_access))
                + ' (use data["x_d"] for dynamic inputs)'
            )

        if self._has_inputlayer_output_indexing_issue(tree):
            issues.append(
                'do not treat InputLayer output as a dict; use `x_d = self.embedding_net(data)` and do not index it with keys like "x_d" or "x_s"'
            )
        if self._has_inputlayer_output_transposed_before_rnn(tree):
            issues.append(
                "InputLayer output is already sequence-first [seq, batch, features]; do not transpose it before passing it to NH LSTM/GRU modules"
            )
        if self._has_x_d_tensor_slicing_issue(tree):
            issues.append(
                'do not treat `data["x_d"]` as a dense tensor; access named dynamic features from the x_d dict instead of slicing it like `x_raw[:, :, 0]`'
            )
        if self._has_x_d_feature_two_dim_shape_unpack_issue(tree):
            issues.append(
                'x_d feature tensors are [batch, seq, 1]; use `feature = feature.squeeze(-1)` before `batch_size, seq_len = feature.shape`, or unpack three dimensions'
            )
        if self._has_torch_softplus_call(tree):
            issues.append("use torch.nn.functional.softplus or F.softplus; torch.softplus is not available")
        if self._has_tensor_item_call(tree):
            issues.append("avoid .item() on tensors/parameters inside differentiable model code; it detaches values and can break gradients")
        if self._has_unclamped_fractional_power_in_torch_where(tree):
            issues.append(
                "fractional powers inside torch.where must clamp or transform the power base to be non-negative first; torch.where evaluates both branches and can create NaN gradients"
            )

        if blueprint:
            coupling_level = str(blueprint.coupling.get("level") or "").lower()
            has_x_d_access = self._has_x_d_access(tree)
            supervised_constraint_access = (
                coupling_strategy == "physics_constraint_loss" and "y" in direct_data_access
            )
            if is_pure_conceptual:
                if self._uses_named_symbol(class_def, "InputLayer"):
                    issues.append("pure_conceptual models must not use InputLayer; read named forcings inside the conceptual branch")
                if self._uses_named_symbol(class_def, "get_head") or self._basemodel_uses_self_attr(class_def, "head"):
                    issues.append("pure_conceptual models must not use a neural head; y_hat must come directly from conceptual_prediction")
                if not self._basemodel_y_hat_from_conceptual_prediction(class_def):
                    issues.append('pure_conceptual models must return "y_hat" directly from "conceptual_prediction"')
            if coupling_level == "constraint" and "physics_penalty" not in output_keys:
                issues.append('constraint-level models must return "physics_penalty"')
            if blueprint.training_constraints.get("requires_internal_conceptual_states") and not has_x_d_access:
                issues.append('models requiring internal conceptual states should access data["x_d"]')
            if (
                blueprint.training_constraints.get("requires_internal_physics_module")
                and not has_x_d_access
                and not supervised_constraint_access
            ):
                issues.append('models requiring internal physics modules should access data["x_d"]')
            if self._has_positional_evapotranspiration_inference_issue(tree, blueprint):
                issues.append("conceptual models must not infer evapotranspiration from cfg.dynamic_inputs[1]; use named forcings or an explicitly declared PET variable")
            for output_name in blueprint.conceptual_branch.get("expected_outputs") or []:
                if output_name not in output_keys:
                    issues.append(f'conceptual branch must expose expected output "{output_name}"')
            for output_name in blueprint.physics_branch.get("expected_outputs") or []:
                if output_name not in output_keys:
                    issues.append(f'physics branch must expose expected output "{output_name}"')
            for output_name in blueprint.output_contract.get("required_aux_outputs") or []:
                if output_name not in output_keys:
                    issues.append(f'model must expose required auxiliary output "{output_name}"')

        issues.extend(self._recurrent_contract_issues(tree, output_keys))

        return issues

    def validate_or_raise(self, code: str, blueprint: Optional[ModelBlueprint] = None) -> None:
        issues = self.validate(code, blueprint)
        if issues:
            raise ValueError("NH compatibility validation failed: " + "; ".join(issues))

    def validate_module_asset(
        self,
        content: str,
        *,
        asset_type: str,
        module_type: str,
        expected_outputs: Optional[List[str]] = None,
    ) -> List[str]:
        if asset_type == "spec.yaml":
            return [] if str(content).strip() else ["spec asset is empty"]
        if asset_type != "branch.py":
            return []

        try:
            tree = ast.parse(content)
        except SyntaxError as exc:
            return [f"branch syntax_error: {exc}"]

        self._annotate_parents(tree)
        issues: List[str] = []
        if self._find_basemodel_class(tree) is not None:
            issues.append("branch asset must not inherit BaseModel")
        if self._uses_named_symbol(tree, "InputLayer"):
            issues.append("branch asset must not use InputLayer")
        if self._uses_named_symbol(tree, "get_head"):
            issues.append("branch asset must not use get_head")
        if any(self._is_head_call(node) for node in ast.walk(tree)):
            issues.append("branch asset must not call self.head(...)")
        if self._has_inputlayer_output_indexing_issue(tree):
            issues.append("branch asset must not index InputLayer outputs like emb['x_d']")
        direct_dynamic_keys = self._collect_direct_data_dynamic_keys(tree)
        if direct_dynamic_keys:
            joined = ", ".join(direct_dynamic_keys[:4])
            issues.append(
                f'branch asset must read dynamic inputs from data["x_d"][name], not data[name]: {joined}'
            )

        required_alias = {
            "data_driven": "DataDrivenBranch",
            "conceptual": "ConceptualBranch",
            "physics": "PhysicsBranch",
        }.get(module_type)
        if required_alias and not self._has_module_level_symbol(tree, required_alias):
            issues.append(f'branch asset must export "{required_alias}"')

        output_keys = self._collect_output_keys(tree)
        for output_name in expected_outputs or []:
            if output_name not in output_keys:
                issues.append(f'branch asset must expose expected output "{output_name}"')

        return issues

    def validate_module_asset_or_raise(
        self,
        content: str,
        *,
        asset_type: str,
        module_type: str,
        expected_outputs: Optional[List[str]] = None,
    ) -> None:
        issues = self.validate_module_asset(
            content,
            asset_type=asset_type,
            module_type=module_type,
            expected_outputs=expected_outputs,
        )
        if issues:
            raise ValueError("Module asset validation failed: " + "; ".join(issues))

    def run_preflight(
        self,
        code: str,
        class_name: str,
        config_dict: Dict[str, Any],
        blueprint: Optional[ModelBlueprint] = None,
    ) -> Dict[str, Any]:
        """Run a lightweight runtime forward-pass check against NH contracts."""
        self._ensure_neuralhydrology_import_path()
        import torch
        from neuralhydrology.utils.config import Config

        preflight_config = self._build_preflight_config(config_dict, blueprint)
        input_summary = {
            "batch_size": self.DEFAULT_PREFLIGHT_BATCH_SIZE,
            "seq_length": int(preflight_config["seq_length"]),
            "dynamic_inputs": list(self._flatten_dynamic_inputs(preflight_config["dynamic_inputs"])),
            "static_feature_count": len(preflight_config["static_attributes"])
            + len(preflight_config["hydroatlas_attributes"])
            + len(preflight_config["evolving_attributes"]),
        }

        try:
            namespace: Dict[str, Any] = {}
            exec(compile(code, f"<preflight:{class_name}>", "exec"), namespace, namespace)
            model_cls = namespace.get(class_name)
            if model_cls is None:
                model_cls = self._find_runtime_basemodel_subclass(namespace)
            if model_cls is None:
                raise ValueError(f"Unable to locate generated model class {class_name}")

            cfg = Config(preflight_config, dev_mode=True)
            from hydroautoscientist.experimentation.physical_target_scaler import (
                physical_target_scaler_scope,
            )

            targets = list(preflight_config["target_variables"])
            with physical_target_scaler_scope(
                targets,
                [0.0] * len(targets),
                [1.0] * len(targets),
                source="model_preflight_identity_scaler",
            ):
                model = model_cls(cfg)
                model.eval()

                data = self._build_dummy_batch(cfg)
                model.zero_grad(set_to_none=True)
                output = model(data)

            issues = self._validate_runtime_output(output, input_summary, blueprint)
            issues.extend(self._run_backward_smoke_test(model, output))
            return {
                "status": "passed" if not issues else "failed",
                "issues": issues,
                "input_summary": input_summary,
                "output_summary": self._summarize_output(output),
                "class_name": getattr(model_cls, "__name__", class_name),
            }
        except Exception as exc:
            return {
                "status": "failed",
                "issues": [f"runtime_preflight_error: {type(exc).__name__}: {exc}"],
                "input_summary": input_summary,
                "output_summary": {},
                "class_name": class_name,
            }

    def _run_backward_smoke_test(self, model, output: Dict[str, Any]) -> List[str]:
        issues: List[str] = []
        try:
            y_hat = output.get("y_hat") if isinstance(output, dict) else None
            if y_hat is None:
                return issues
            if not hasattr(y_hat, "float"):
                return issues

            import torch

            loss = y_hat.float().pow(2).mean()
            if not torch.isfinite(loss):
                issues.append("runtime_preflight_gradient_error: non-finite loss before backward")
                return issues

            loss.backward()

            nonfinite_gradients: List[str] = []
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    continue
                if not torch.isfinite(parameter.grad).all():
                    nonfinite_gradients.append(name)
            if nonfinite_gradients:
                preview = ", ".join(nonfinite_gradients[:5])
                issues.append(
                    f"runtime_preflight_gradient_error: non-finite gradients detected in {preview}"
                )
        except Exception as exc:
            issues.append(f"runtime_preflight_backward_error: {type(exc).__name__}: {exc}")
        finally:
            if hasattr(model, "zero_grad"):
                model.zero_grad(set_to_none=True)
        return issues

    def _find_basemodel_class(self, tree: ast.AST) -> Optional[ast.ClassDef]:
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for base in node.bases:
                if isinstance(base, ast.Name) and base.id == "BaseModel":
                    return node
                if isinstance(base, ast.Attribute) and base.attr == "BaseModel":
                    return node
        return None

    def _find_runtime_basemodel_subclass(self, namespace: Dict[str, Any]) -> Optional[type]:
        try:
            from neuralhydrology.modelzoo.basemodel import BaseModel
        except Exception:
            return None

        for value in namespace.values():
            if isinstance(value, type) and issubclass(value, BaseModel) and value is not BaseModel:
                return value
        return None

    def _has_module_level_symbol(self, tree: ast.AST, symbol_name: str) -> bool:
        for node in getattr(tree, "body", []):
            if isinstance(node, ast.ClassDef) and node.name == symbol_name:
                return True
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == symbol_name:
                        return True
        return False

    def _annotate_parents(self, tree: ast.AST) -> None:
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                setattr(child, "parent", parent)

    def _ensure_neuralhydrology_import_path(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        nh_repo_root = repo_root.parent / "neuralhydrology"
        nh_repo_str = str(nh_repo_root)
        if nh_repo_root.exists() and nh_repo_str not in sys.path:
            sys.path.insert(0, nh_repo_str)

    def _invalid_cfg_fields(self, tree: ast.AST, blueprint: Optional[ModelBlueprint]) -> Set[str]:
        allowed = set(self.DEFAULT_ALLOWED_CFG_FIELDS)
        if blueprint:
            allowed.update(blueprint.training_constraints.get("allowed_cfg_fields") or [])

        used: Set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            if isinstance(node.value, ast.Name) and node.value.id == "cfg":
                used.add(node.attr)
            elif (
                isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "self"
                and node.value.attr == "cfg"
            ):
                used.add(node.attr)

        return {field for field in used if field not in allowed}

    def _invalid_data_access(self, tree: ast.AST) -> Set[str]:
        invalid: Set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript):
                continue
            if not isinstance(node.value, ast.Name) or node.value.id != "data":
                continue
            key = self._subscript_key(node)
            if key and key != "x_d":
                invalid.add(key)
        return invalid

    def _collect_direct_data_dynamic_keys(self, tree: ast.AST) -> List[str]:
        direct_keys: List[str] = []
        for key in sorted(self._invalid_data_access(tree)):
            if key in {"y", "x_s", "x_one_hot", "attributes"}:
                continue
            direct_keys.append(key)
        return direct_keys

    def _has_x_d_access(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript):
                continue
            if not isinstance(node.value, ast.Name) or node.value.id != "data":
                continue
            if self._subscript_key(node) == "x_d":
                return True
        return False

    def _invalid_modelzoo_imports(self, tree: ast.AST) -> Set[str]:
        invalid: Set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            module = node.module or ""
            prefix = "neuralhydrology.modelzoo."
            if not module.startswith(prefix):
                continue
            module_name = module[len(prefix):]
            if module_name and module_name not in self.SUPPORTED_MODELZOO_MODULES:
                invalid.add(module_name)
        return invalid

    def _string_literals(self, tree: ast.AST) -> Set[str]:
        return {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }

    def _collect_output_keys(self, tree: ast.AST) -> Set[str]:
        keys: Set[str] = set()
        if isinstance(tree, ast.ClassDef):
            forward_method = next(
                (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "forward"),
                None,
            )
        else:
            forward_method = next(
                (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "forward"),
                None,
            )
        if forward_method is None:
            return keys

        for node in ast.walk(forward_method):
            if isinstance(node, ast.Dict):
                for key_node in node.keys:
                    if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                        keys.add(key_node.value)

            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Subscript):
                        key = self._subscript_key(target)
                        if key is not None:
                            keys.add(key)

            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update":
                for arg in node.args:
                    if isinstance(arg, ast.Dict):
                        for key_node in arg.keys:
                            if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                                keys.add(key_node.value)

        return keys

    def _uses_named_symbol(self, tree: ast.AST, symbol_name: str) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == symbol_name:
                return True
            if isinstance(node, ast.Attribute) and node.attr == symbol_name:
                return True
        return False

    def _basemodel_uses_self_attr(self, class_def: ast.ClassDef, attr_name: str) -> bool:
        for node in ast.walk(class_def):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == attr_name
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
            ):
                return True
        return False

    def _basemodel_y_hat_from_conceptual_prediction(self, class_def: ast.ClassDef) -> bool:
        forward_method = next(
            (node for node in class_def.body if isinstance(node, ast.FunctionDef) and node.name == "forward"),
            None,
        )
        if forward_method is None:
            return False

        conceptual_prediction_aliases: Set[str] = set()
        for node in ast.walk(forward_method):
            if not isinstance(node, ast.Assign):
                continue
            if self._is_conceptual_prediction_value(node.value):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        conceptual_prediction_aliases.add(target.id)

        for node in ast.walk(forward_method):
            if not isinstance(node, ast.Dict):
                continue
            for key_node, value_node in zip(node.keys, node.values):
                if not (isinstance(key_node, ast.Constant) and key_node.value == "y_hat"):
                    continue
                if self._is_conceptual_prediction_value(value_node):
                    return True
                if isinstance(value_node, ast.Name) and value_node.id in conceptual_prediction_aliases:
                    return True
        return False

    def _is_conceptual_prediction_value(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name) and node.id == "conceptual_prediction":
            return True
        if isinstance(node, ast.Subscript) and self._subscript_key(node) == "conceptual_prediction":
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "record"
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "_mechanism_participation"
                and len(node.args) == 1
            ):
                # The participation tracker is observation-only and returns
                # the exact input tensor. Treat this narrow wrapper as direct
                # conceptual output, while continuing to reject neural heads.
                return self._is_conceptual_prediction_value(node.args[0])
            return self._is_conceptual_prediction_value(node.func.value)
        return False

    def _has_batch_first_true(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute) and func.attr in {"LSTM", "GRU"}
                or isinstance(func, ast.Name) and func.id in {"LSTM", "GRU"}
            ):
                continue
            for keyword in node.keywords:
                if keyword.arg == "batch_first" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True:
                    return True
        return False

    def _subscript_key(self, node: ast.Subscript) -> Optional[str]:
        slice_node = node.slice
        if isinstance(slice_node, ast.Constant) and isinstance(slice_node.value, str):
            return slice_node.value
        if isinstance(slice_node, ast.Index):  # pragma: no cover - py<3.9 compat shape
            value = slice_node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                return value.value
        return None

    def _has_head_output_merge_issue(self, tree: ast.AST) -> bool:
        """Detect obviously unsafe head usage while allowing dict-style consumption.

        NH heads return dictionaries, so code is valid when it either:
        - merges the returned dict into another output dict, or
        - stores `self.head(...)` in a variable and later accesses ['y_hat'] / ["y_hat"].
        """
        head_call_targets: Set[str] = set()
        saw_direct_head_return = False
        saw_head_dict_merge = False
        saw_head_y_hat_access = False
        saw_any_head_call = False
        saw_head_output_chaining = False

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and self._is_head_call(node):
                saw_any_head_call = True
                parent = getattr(node, "parent", None)
                if isinstance(parent, ast.Return):
                    saw_direct_head_return = True
                elif isinstance(parent, ast.Assign):
                    for target in parent.targets:
                        if isinstance(target, ast.Name):
                            head_call_targets.add(target.id)
                elif isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute) and parent.func.attr == "update":
                    saw_head_dict_merge = True
                elif isinstance(parent, ast.Attribute) and isinstance(getattr(parent, "parent", None), ast.Call):
                    saw_head_output_chaining = True

            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update":
                if any(self._is_head_call(arg) for arg in node.args):
                    saw_head_dict_merge = True

            if isinstance(node, ast.Subscript):
                key = self._subscript_key(node)
                if key != "y_hat":
                    continue
                if self._is_head_call(node.value):
                    saw_head_y_hat_access = True
                elif isinstance(node.value, ast.Name) and node.value.id in head_call_targets:
                    saw_head_y_hat_access = True

        if not (saw_any_head_call or saw_direct_head_return or head_call_targets or saw_head_dict_merge):
            return False
        if saw_head_dict_merge or saw_head_y_hat_access:
            return False
        if saw_head_output_chaining:
            return True
        return True

    def _has_x_d_tensor_slicing_issue(self, tree: ast.AST) -> bool:
        x_d_aliases: Set[str] = set()

        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            if isinstance(node.value, ast.Subscript):
                if isinstance(node.value.value, ast.Name) and node.value.value.id == "data" and self._subscript_key(node.value) == "x_d":
                    x_d_aliases.add(target.id)

        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript):
                continue

            value = node.value
            if isinstance(value, ast.Name) and value.id in x_d_aliases and not self._has_named_feature_subscript_key(node):
                return True

            if (
                isinstance(value, ast.Subscript)
                and isinstance(value.value, ast.Name)
                and value.value.id == "data"
                and self._subscript_key(value) == "x_d"
                and not self._has_named_feature_subscript_key(node)
            ):
                return True

        return False

    def _has_named_feature_subscript_key(self, node: ast.Subscript) -> bool:
        """Return true for x_d accesses keyed by feature name, including runtime string variables."""
        if self._has_string_subscript_key(node):
            return True
        slice_node = node.slice
        if isinstance(slice_node, ast.Index):  # pragma: no cover - Python <3.9 compatibility
            slice_node = slice_node.value
        return isinstance(slice_node, (ast.Name, ast.Attribute, ast.Subscript))

    def _has_x_d_feature_two_dim_shape_unpack_issue(self, tree: ast.AST) -> bool:
        """Detect code that assumes named x_d feature tensors are 2-D."""
        x_d_aliases: Set[str] = set()
        feature_aliases: Set[str] = set()
        squeezed_aliases: Set[str] = set()

        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue

            if self._is_data_x_d_subscript(node.value):
                x_d_aliases.add(target.id)
                continue

            if self._is_x_d_feature_subscript(node.value, x_d_aliases):
                feature_aliases.add(target.id)
                continue

            if self._is_squeeze_call_for_alias(node.value, target.id):
                squeezed_aliases.add(target.id)

        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Attribute):
                continue
            if node.value.attr != "shape":
                continue
            if not any(isinstance(target, ast.Tuple) and len(target.elts) == 2 for target in node.targets):
                continue

            value = node.value.value
            if isinstance(value, ast.Name) and value.id in feature_aliases and value.id not in squeezed_aliases:
                return True
            if self._is_x_d_feature_subscript(value, x_d_aliases):
                return True

        return False

    def _is_data_x_d_subscript(self, node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "data"
            and self._subscript_key(node) == "x_d"
        )

    def _is_x_d_feature_subscript(self, node: ast.AST, x_d_aliases: Set[str]) -> bool:
        if not isinstance(node, ast.Subscript):
            return False
        value = node.value
        if isinstance(value, ast.Name) and value.id in x_d_aliases:
            return self._has_named_feature_subscript_key(node)
        return self._is_data_x_d_subscript(value) and self._has_named_feature_subscript_key(node)

    def _is_squeeze_call_for_alias(self, node: ast.AST, alias: str) -> bool:
        if not isinstance(node, ast.Call):
            return False
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "squeeze"
            and isinstance(func.value, ast.Name)
            and func.value.id == alias
        ):
            return True
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "squeeze"
            and isinstance(func.value, ast.Name)
            and func.value.id == "torch"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == alias
        ):
            return True
        return False

    def _has_torch_softplus_call(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr == "softplus" and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                return True
        return False

    def _has_tensor_item_call(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "item":
                return True
        return False

    def _has_unclamped_fractional_power_in_torch_where(self, tree: ast.AST) -> bool:
        nonnegative_aliases = self._collect_nonnegative_aliases(tree)
        for node in ast.walk(tree):
            if not self._is_torch_where_call(node):
                continue
            for child in ast.walk(node):
                if not isinstance(child, ast.BinOp) or not isinstance(child.op, ast.Pow):
                    continue
                if self._is_fractional_numeric_constant(child.right) and not self._is_nonnegative_power_base(
                    child.left,
                    nonnegative_aliases,
                ):
                    return True
        return False

    def _collect_nonnegative_aliases(self, tree: ast.AST) -> Set[str]:
        aliases: Set[str] = set()
        changed = True
        while changed:
            changed = False
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                    continue
                target = node.targets[0]
                if not isinstance(target, ast.Name):
                    continue
                if self._is_nonnegative_power_base(node.value, aliases) and target.id not in aliases:
                    aliases.add(target.id)
                    changed = True
        return aliases

    def _is_torch_where_call(self, node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "where"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "torch"
        )

    def _is_fractional_numeric_constant(self, node: ast.AST) -> bool:
        if not isinstance(node, ast.Constant) or not isinstance(node.value, (int, float)):
            return False
        value = float(node.value)
        return not value.is_integer()

    def _is_nonnegative_transform(self, node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False
        func = node.func
        if isinstance(func, ast.Name):
            return func.id in {"abs"}
        if not isinstance(func, ast.Attribute):
            return False
        if func.attr in {"clamp", "relu", "abs"}:
            return True
        return False

    def _is_nonnegative_power_base(self, node: ast.AST, nonnegative_aliases: Set[str]) -> bool:
        if isinstance(node, ast.Name) and node.id in nonnegative_aliases:
            return True
        return self._is_nonnegative_transform(node)

    def _is_head_call(self, node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
            and node.func.attr == "head"
        )

    def _recurrent_contract_issues(self, tree: ast.AST, output_keys: Set[str]) -> List[str]:
        issues: List[str] = []
        uses_lstm = self._uses_rnn_type(tree, "LSTM")
        uses_gru = self._uses_rnn_type(tree, "GRU")
        if not uses_lstm and not uses_gru:
            return issues

        if not self._has_transpose_0_1(tree):
            issues.append("RNN-based NH models should usually transpose sequence outputs from [seq, batch, feat] to [batch, seq, feat]")

        if uses_lstm:
            if "h_n" not in output_keys:
                issues.append('LSTM-style NH models should usually expose "h_n"')
            if "c_n" not in output_keys:
                issues.append('LSTM-style NH models should usually expose "c_n"')
        elif uses_gru:
            if "h_n" not in output_keys:
                issues.append('GRU-style NH models should usually expose "h_n"')

        return issues

    def _has_inputlayer_output_indexing_issue(self, tree: ast.AST) -> bool:
        inputlayer_result_names: Set[str] = set()

        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            if self._is_inputlayer_call(node.value):
                inputlayer_result_names.add(target.id)

        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript):
                continue
            if not self._subscript_uses_string_key(node, {"x_d", "x_s"}):
                continue
            if isinstance(node.value, ast.Name) and node.value.id in inputlayer_result_names:
                return True
            if self._is_inputlayer_call(node.value):
                return True

        return False

    def _has_positional_evapotranspiration_inference_issue(
        self,
        tree: ast.AST,
        blueprint: ModelBlueprint,
    ) -> bool:
        conceptual_model = str(blueprint.conceptual_model_type or "").strip().lower()
        if conceptual_model not in {"gr4j", "hbv", "differentiable_gr4j", "differentiable_hbv", "dpl_hbv"}:
            return False

        required_dynamic = [
            str(value).strip().lower()
            for value in (blueprint.data_requirements or {}).get("required_dynamic_variables") or []
        ]
        if any("pet" in name or "evapotranspiration" in name for name in required_dynamic):
            return False

        for node in ast.walk(tree):
            if not self._is_self_dynamic_inputs_index(node, 1):
                continue
            assign_parent = self._nearest_assign_parent(node)
            if assign_parent is None:
                continue
            for target in assign_parent.targets:
                if isinstance(target, ast.Name) and self._looks_like_evap_alias(target.id):
                    return True
        return False

    def _nearest_assign_parent(self, node: ast.AST) -> ast.Assign | None:
        parent = getattr(node, "parent", None)
        while parent is not None:
            if isinstance(parent, ast.Assign):
                return parent
            parent = getattr(parent, "parent", None)
        return None

    def _is_self_dynamic_inputs_index(self, node: ast.AST, index: int) -> bool:
        if not isinstance(node, ast.Subscript):
            return False
        if not (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "dynamic_inputs"
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == "self"
        ):
            return False
        slice_node = node.slice
        return isinstance(slice_node, ast.Constant) and slice_node.value == index

    def _looks_like_evap_alias(self, name: str) -> bool:
        normalized = str(name or "").strip().lower()
        return "evap" in normalized or "pet" in normalized

    def _is_inputlayer_call(self, node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "embedding_net":
            return True
        if isinstance(func, ast.Name) and func.id == "embedding_net":
            return True
        return False

    def _subscript_uses_string_key(self, node: ast.Subscript, keys: Set[str]) -> bool:
        slice_node = node.slice
        if isinstance(slice_node, ast.Constant) and isinstance(slice_node.value, str):
            return slice_node.value in keys
        return False

    def _has_string_subscript_key(self, node: ast.Subscript) -> bool:
        slice_node = node.slice
        return isinstance(slice_node, ast.Constant) and isinstance(slice_node.value, str)

    def _uses_rnn_type(self, tree: ast.AST, rnn_name: str) -> bool:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == rnn_name:
                return True
            if isinstance(func, ast.Name) and func.id == rnn_name:
                return True
        return False

    def _has_transpose_0_1(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Attribute) or node.func.attr != "transpose":
                continue
            if len(node.args) >= 2:
                first, second = node.args[0], node.args[1]
                if (
                    isinstance(first, ast.Constant)
                    and isinstance(second, ast.Constant)
                    and first.value == 0
                    and second.value == 1
                ):
                    return True
        return False

    def _has_inputlayer_output_transposed_before_rnn(self, tree: ast.AST) -> bool:
        inputlayer_outputs: Set[str] = set()

        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            if not isinstance(node.value, ast.Call):
                continue
            func = node.value.func
            if not (
                isinstance(func, ast.Attribute)
                and func.attr == "embedding_net"
                and isinstance(func.value, ast.Name)
                and func.value.id == "self"
            ):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    inputlayer_outputs.add(target.id)

        if not inputlayer_outputs:
            return False

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not self._is_recurrent_module_call(node.func):
                continue
            for arg in node.args:
                if self._is_transposed_inputlayer_output(arg, inputlayer_outputs):
                    return True
            for keyword in node.keywords:
                if keyword.arg == "input" and self._is_transposed_inputlayer_output(keyword.value, inputlayer_outputs):
                    return True
        return False

    def _is_recurrent_module_call(self, func: ast.AST) -> bool:
        if isinstance(func, ast.Attribute):
            return func.attr.lower() in {"lstm", "gru", "rnn"}
        return False

    def _is_transposed_inputlayer_output(self, node: ast.AST, inputlayer_outputs: Set[str]) -> bool:
        if not isinstance(node, ast.Call):
            return False
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "transpose":
            return False
        if not isinstance(node.func.value, ast.Name) or node.func.value.id not in inputlayer_outputs:
            return False
        if len(node.args) < 2:
            return False
        first, second = node.args[0], node.args[1]
        return (
            isinstance(first, ast.Constant)
            and isinstance(second, ast.Constant)
            and first.value == 0
            and second.value == 1
        )

    def _build_preflight_config(
        self,
        config_dict: Dict[str, Any],
        blueprint: Optional[ModelBlueprint],
    ) -> Dict[str, Any]:
        config = deepcopy(config_dict or {})
        config.setdefault("head", "regression")
        config.setdefault("output_activation", "linear")
        config.setdefault("hidden_size", 16)
        config.setdefault("output_dropout", 0.0)
        config.setdefault("initial_forget_bias", 0)
        config.setdefault("target_variables", ["QObs(mm/d)"])
        config.setdefault("predict_last_n", 1)
        config.setdefault("seq_length", 30)
        config.setdefault("dynamic_inputs", ["prcp(mm/day)"])
        config.setdefault("static_attributes", [])
        config.setdefault("hydroatlas_attributes", [])
        config.setdefault("evolving_attributes", [])
        config.setdefault("use_basin_id_encoding", False)
        config.setdefault("number_of_basins", 1)
        config.setdefault("timestep_counter", False)
        config.setdefault("nan_handling_method", None)
        config.setdefault("nan_handling_pos_encoding_size", 0)
        config.setdefault("dynamics_embedding", None)
        config.setdefault("statics_embedding", None)
        config.setdefault("model", "custom_model")
        if not config.get("autoregressive_inputs"):
            config.pop("autoregressive_inputs", None)
        if blueprint and blueprint.data_driven_model_type:
            config["model"] = str(config.get("model") or blueprint.data_driven_model_type)
        return config

    def _flatten_dynamic_inputs(self, dynamic_inputs: Any) -> List[str]:
        if isinstance(dynamic_inputs, dict):
            flattened: List[str] = []
            for values in dynamic_inputs.values():
                flattened.extend(self._flatten_dynamic_inputs(values))
            return flattened
        if isinstance(dynamic_inputs, list):
            flattened: List[str] = []
            for item in dynamic_inputs:
                if isinstance(item, list):
                    flattened.extend(self._flatten_dynamic_inputs(item))
                else:
                    flattened.append(str(item))
            return flattened
        return [str(dynamic_inputs)]

    def _build_dummy_batch(self, cfg) -> Dict[str, Any]:
        import torch

        batch_size = self.DEFAULT_PREFLIGHT_BATCH_SIZE
        seq_length = int(cfg.seq_length)
        dynamic_inputs = self._flatten_dynamic_inputs(cfg.dynamic_inputs)

        x_d = {
            feature_name: torch.zeros(batch_size, seq_length, 1, dtype=torch.float32)
            for feature_name in dynamic_inputs
        }
        data: Dict[str, Any] = {"x_d": x_d}

        static_count = len(cfg.static_attributes + cfg.hydroatlas_attributes + cfg.evolving_attributes)
        if static_count:
            data["x_s"] = torch.zeros(batch_size, static_count, dtype=torch.float32)

        if getattr(cfg, "use_basin_id_encoding", False):
            data["x_one_hot"] = torch.zeros(batch_size, int(cfg.number_of_basins), dtype=torch.float32)

        return data

    def _validate_runtime_output(
        self,
        output: Any,
        input_summary: Dict[str, Any],
        blueprint: Optional[ModelBlueprint],
    ) -> List[str]:
        import torch

        issues: List[str] = []
        batch_size = int(input_summary["batch_size"])
        seq_length = int(input_summary["seq_length"])

        if not isinstance(output, dict):
            return [f"runtime_preflight_error: forward must return dict, got {type(output).__name__}"]

        if "y_hat" not in output:
            issues.append('runtime_preflight_error: forward output missing "y_hat"')
            return issues

        y_hat = output["y_hat"]
        if not isinstance(y_hat, torch.Tensor):
            issues.append('runtime_preflight_error: "y_hat" must be a tensor')
        else:
            if y_hat.ndim < 2:
                issues.append('runtime_preflight_error: "y_hat" should have at least 2 dimensions')
            else:
                if y_hat.shape[0] != batch_size and y_hat.ndim >= 2 and y_hat.shape[1] == batch_size:
                    issues.append('runtime_preflight_error: "y_hat" appears sequence-first; NH expects batch-first predictions [batch, seq, out]')
                elif y_hat.shape[0] != batch_size:
                    issues.append(
                        f'runtime_preflight_error: "y_hat" batch dimension mismatch (expected {batch_size}, got {y_hat.shape[0]})'
                    )
                if y_hat.ndim >= 3 and y_hat.shape[1] != seq_length:
                    issues.append(
                        f'runtime_preflight_error: "y_hat" sequence length mismatch (expected {seq_length}, got {y_hat.shape[1]})'
                    )

        if blueprint:
            for output_name in blueprint.conceptual_branch.get("expected_outputs") or []:
                if output_name not in output:
                    issues.append(f'runtime_preflight_error: conceptual branch missing expected output "{output_name}"')
            for output_name in blueprint.physics_branch.get("expected_outputs") or []:
                if output_name not in output:
                    issues.append(f'runtime_preflight_error: physics branch missing expected output "{output_name}"')
            for output_name in blueprint.output_contract.get("required_aux_outputs") or []:
                if output_name not in output:
                    issues.append(f'runtime_preflight_error: missing required auxiliary output "{output_name}"')
                else:
                    issues.extend(
                        self._validate_runtime_aux_tensor_layout(
                            output_name,
                            output[output_name],
                            batch_size,
                            seq_length,
                        )
                    )

            coupling_strategy = str((blueprint.coupling or {}).get("strategy") or "").strip().lower()
            architecture_type = str(blueprint.architecture_type or "").strip().lower()
            if architecture_type == "pure_conceptual":
                conceptual_prediction = output.get("conceptual_prediction")
                if isinstance(y_hat, torch.Tensor) and isinstance(conceptual_prediction, torch.Tensor):
                    if tuple(y_hat.shape) != tuple(conceptual_prediction.shape):
                        issues.append(
                            'runtime_preflight_error: pure_conceptual "y_hat" must match "conceptual_prediction" shape'
                        )
                    elif not torch.allclose(y_hat, conceptual_prediction, rtol=1e-5, atol=1e-6):
                        issues.append(
                            'runtime_preflight_error: pure_conceptual "y_hat" must be the conceptual_prediction, not a learned readout'
                        )
            if coupling_strategy in {"residual_correction", "parallel_fusion"}:
                conceptual_prediction = output.get("conceptual_prediction")
                if isinstance(y_hat, torch.Tensor) and isinstance(conceptual_prediction, torch.Tensor):
                    if y_hat.ndim >= 2 and conceptual_prediction.ndim >= 2 and tuple(y_hat.shape[:2]) != tuple(conceptual_prediction.shape[:2]):
                        issues.append(
                            'runtime_preflight_error: "conceptual_prediction" must share y_hat batch/sequence dimensions for prediction-level coupling'
                        )

        return issues

    def _validate_runtime_aux_tensor_layout(
        self,
        output_name: str,
        value: Any,
        batch_size: int,
        seq_length: int,
    ) -> List[str]:
        import torch

        if output_name not in {"conceptual_prediction", "base_flow", "conceptual_state"}:
            return []
        if not isinstance(value, torch.Tensor):
            return [f'runtime_preflight_error: "{output_name}" must be a tensor']
        if value.ndim < 2:
            return [f'runtime_preflight_error: "{output_name}" should have at least 2 dimensions']

        issues: List[str] = []
        if value.shape[0] != batch_size and value.ndim >= 2 and value.shape[1] == batch_size:
            issues.append(
                f'runtime_preflight_error: "{output_name}" appears sequence-first; expected batch-first [batch, seq, ...]'
            )
        elif value.shape[0] != batch_size:
            issues.append(
                f'runtime_preflight_error: "{output_name}" batch dimension mismatch (expected {batch_size}, got {value.shape[0]})'
            )

        if value.ndim >= 3 and value.shape[1] != seq_length:
            issues.append(
                f'runtime_preflight_error: "{output_name}" sequence length mismatch (expected {seq_length}, got {value.shape[1]})'
            )
        return issues

    def _summarize_output(self, output: Any) -> Dict[str, Any]:
        import torch

        if not isinstance(output, dict):
            return {"type": type(output).__name__}

        summary: Dict[str, Any] = {}
        for key, value in output.items():
            if isinstance(value, torch.Tensor):
                summary[key] = list(value.shape)
            else:
                summary[key] = type(value).__name__
        return summary
