"""Lineage-aware G0 gates for registered mechanism modules."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

from ruamel.yaml import YAML

from hydroautoscientist.experimentation.mechanism_graph.validator import GraphValidator
from hydroautoscientist.experimentation.module_library import ModuleRegistry


TRUSTED_M3_STATUSES = frozenset({"implemented_correctly", "assumption_backed"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MechanismM3Gate:
    """Require current asset hashes to match the frozen M3 correctness lineage."""

    def __init__(
        self,
        *,
        manifest_path: Path,
        contracts_path: Path,
        module_registry: Optional[ModuleRegistry] = None,
    ):
        self._modules = module_registry or ModuleRegistry()
        yaml = YAML(typ="safe")
        self._manifest = yaml.load(manifest_path.read_text(encoding="utf-8")) or {}
        self._contracts = yaml.load(contracts_path.read_text(encoding="utf-8")) or {}
        self._statuses = {
            str(item.get("module_id") or "").strip(): str(item.get("m3_status") or "").strip()
            for item in self._manifest.get("candidate_modules", []) or []
            if str(item.get("module_id") or "").strip()
        }
        self._chain_statuses = {
            str(item.get("module_id") or "").strip(): str(
                item.get("m3_status") or ""
            ).strip()
            for item in self._manifest.get("chain_only_components", []) or []
            if str(item.get("module_id") or "").strip()
        }
        self._chain_only = set(self._chain_statuses)
        self._contract_modules: dict[str, dict[str, Any]] = dict(
            self._contracts.get("modules") or {}
        )

    def __call__(self, module_id: str) -> tuple[bool, str]:
        module = self._modules.get_module(module_id)
        if module is None:
            return False, "module is not registered in the current module library"
        lifecycle_issue = self._modules.module_new_experiment_issue(module)
        if lifecycle_issue is not None:
            return False, lifecycle_issue
        if module.module_type == "data_driven":
            return True, "data-driven module is active and registered"
        if module.module_type not in {"conceptual", "physics"}:
            return True, "non-mechanism runtime component is registered"
        if str(self._manifest.get("training_smoke_status") or "") != "passed":
            return False, "frozen M3 manifest does not have passed training smoke"
        if module_id in self._chain_only:
            return False, "chain_only modules cannot be selected as independent graph nodes"
        status = self._statuses.get(module_id)
        if status not in TRUSTED_M3_STATUSES:
            return False, f"module has no trusted M3 status (found {status or 'missing'})"
        return self._validate_current_assets(module_id, status)

    def validate_graph_module(self, module_id: str, graph: Any) -> tuple[bool, str]:
        """Allow chain-only modules solely inside their exact registered chain."""

        if module_id not in self._chain_only:
            return self(module_id)
        module = self._modules.get_module(module_id)
        if module is None:
            return False, "chain member is not registered in the current module library"
        lifecycle_issue = self._modules.module_new_experiment_issue(module)
        if lifecycle_issue is not None and "chain_only" not in lifecycle_issue:
            return False, lifecycle_issue
        registrations = [
            item
            for item in getattr(graph, "process_chain_registrations", [])
            if module_id in item.ordered_module_ids
        ]
        if len(registrations) != 1:
            return False, "chain_only module lacks one exact process-chain registration"
        registration = registrations[0]
        composite_passed, composite_reason = self(registration.composite_module_id)
        if not composite_passed:
            return False, f"registered composite failed M3 gate: {composite_reason}"
        composite_contract = self._contract_modules.get(registration.composite_module_id)
        lineage = (
            dict(composite_contract.get("implementation_lineage") or {})
            if isinstance(composite_contract, dict)
            else {}
        )
        frozen_chain = tuple(str(item) for item in lineage.get("process_chain", []) or [])
        if tuple(registration.ordered_module_ids) != frozen_chain:
            return False, "registered process-chain order differs from frozen M3 lineage"
        graph_module_ids = [node.module_id for node in graph.nodes]
        if any(graph_module_ids.count(item) != 1 for item in frozen_chain):
            return False, "registered process-chain members must each appear exactly once"
        status = self._chain_statuses.get(module_id, "")
        if status not in TRUSTED_M3_STATUSES:
            return False, f"chain member has no trusted M3 status (found {status or 'missing'})"
        passed, reason = self._validate_current_assets(module_id, status)
        if not passed:
            return passed, reason
        return True, (
            f"registered chain={registration.chain_id}; composite M3 gate passed; {reason}"
        )

    def _validate_current_assets(self, module_id: str, status: str) -> tuple[bool, str]:
        contract = self._contract_modules.get(module_id)
        if not isinstance(contract, dict):
            return False, "module is missing from the frozen M3 contract manifest"
        asset_root = self._modules.get_module_asset_path(module_id)
        if asset_root is None:
            return False, "registered module asset directory is missing"
        for filename, hash_field in (
            ("branch.py", "branch_sha256"),
            ("spec.yaml", "asset_spec_sha256"),
        ):
            expected = str(contract.get(hash_field) or "").strip()
            if not expected:
                continue
            path = asset_root / filename
            if not path.is_file():
                return False, f"frozen asset {filename} is missing"
            actual = _sha256(path)
            if actual != expected:
                return False, (
                    f"current {filename} hash {actual} does not match frozen M3 hash {expected}"
                )
        return True, f"M3 status={status}; current asset hashes match"


def build_strict_graph_validator(
    *,
    manifest_path: Path,
    contracts_path: Path,
    module_registry: Optional[ModuleRegistry] = None,
) -> GraphValidator:
    gate = MechanismM3Gate(
        manifest_path=manifest_path,
        contracts_path=contracts_path,
        module_registry=module_registry,
    )
    return GraphValidator(module_gate=gate)
