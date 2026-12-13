"""Hash-bound engineering trainability attestations for mechanism graphs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from hydroautoscientist.domain.mechanism_graph import HydroGraph
from hydroautoscientist.experimentation.mechanism_graph.canonical import (
    canonicalize_graph,
)


DEFAULT_G6_ATTESTATION = Path(
    "config/mechanism_graph_training_attestations/g6_representative_panel_v1.json"
)

# These are the implementation and evidence inputs whose exact bytes supported
# the four G6 graphs.  Changing any entry invalidates the engineering cache and
# requires fresh G0-G6 evidence; it does not silently inherit the old result.
G6_FINGERPRINT_PATHS = (
    "config/module_library.yaml",
    "config/module_asset_seeds/data_driven/dd.cudalstm.reference/branch.py",
    "config/module_asset_seeds/conceptual/cm.gr4j_production.reference/branch.py",
    "config/module_asset_seeds/conceptual/cm.gr4j_production.reference/spec.yaml",
    "config/module_asset_seeds/conceptual/cm.differentiable_muskingum.reference/branch.py",
    "config/module_asset_seeds/conceptual/cm.differentiable_muskingum.reference/spec.yaml",
    "config/module_asset_seeds/conceptual/cm.gr4j_muskingum.reference/branch.py",
    "config/module_asset_seeds/conceptual/cm.gr4j_muskingum.reference/spec.yaml",
    "config/module_asset_seeds/physics/phy.water_balance.constraint/spec.yaml",
    "config/module_asset_seeds/physics/phy.baseflow_separation.constraint/spec.yaml",
    "workspace/analysis/mechanism_library/m3/stage_a_candidate_manifest.yaml",
    "workspace/analysis/mechanism_library/m3/mechanism_contracts.yaml",
    "src/hydroautoscientist/cli.py",
    "src/hydroautoscientist/config/model_registry.py",
    "src/hydroautoscientist/config/settings.py",
    "src/hydroautoscientist/domain/architecture_semantics.py",
    "src/hydroautoscientist/domain/experiment.py",
    "src/hydroautoscientist/domain/mechanism_graph.py",
    "src/hydroautoscientist/domain/task.py",
    "src/hydroautoscientist/experimentation/config_generator.py",
    "src/hydroautoscientist/experimentation/feature_aliases.py",
    "src/hydroautoscientist/experimentation/mechanism_processes.py",
    "src/hydroautoscientist/experimentation/model_generator.py",
    "src/hydroautoscientist/experimentation/model_registrar.py",
    "src/hydroautoscientist/experimentation/model_validator.py",
    "src/hydroautoscientist/experimentation/module_library.py",
    "src/hydroautoscientist/experimentation/nh_subprocess_runner.py",
    "src/hydroautoscientist/experimentation/physical_target_scaler.py",
    "src/hydroautoscientist/experimentation/training_runner.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/canonical.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/compiler.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/executor.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/formula_constraints.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/g6_smoke.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/gates.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/grammar.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/multi_constraints.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/physics_constraints.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/preflight.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/process_chains.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/runtime.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/trainable_cache.py",
    "src/hydroautoscientist/experimentation/mechanism_graph/validator.py",
    "scripts/analysis/goal_driven_experiments/run_controlled_architecture.py",
    "scripts/analysis/goal_driven_experiments/run_peak_weighted_smoke.py",
    "scripts/analysis/conditional_action_policy/prepare_g6_training_smoke.py",
    "scripts/analysis/conditional_action_policy/run_g6_graph_cell.py",
    "scripts/analysis/conditional_action_policy/run_g6_training_smoke.py",
)


def _stable_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def training_contract_sha256(contract: Mapping[str, Any]) -> str:
    """Return the stable identity of an NH data/training contract."""

    return _stable_json_sha256(dict(contract))


def environment_fingerprint(
    project_root: Path,
    paths: Sequence[str] = G6_FINGERPRINT_PATHS,
) -> tuple[str | None, tuple[str, ...]]:
    """Hash the exact source, assets, and M3 evidence behind a cache entry."""

    root = Path(project_root).resolve()
    missing: list[str] = []
    rows: list[dict[str, str]] = []
    for relative in paths:
        normalized = Path(relative).as_posix()
        path = root / relative
        if not path.is_file():
            missing.append(normalized)
            continue
        rows.append({"path": normalized, "sha256": _file_sha256(path)})
    if missing:
        return None, tuple(missing)
    return _stable_json_sha256(rows), ()


@dataclass(frozen=True)
class TrainableGraphDecision:
    """Cache decision with an explicit engineering/scientific boundary."""

    graph_hash: str
    engineering_trainable: bool
    scientific_recommendation: bool
    reason: str
    attestation_id: str | None = None


class TrainableGraphCache:
    """Read a frozen G6 attestation and fail closed on every mismatch."""

    def __init__(
        self,
        *,
        project_root: Path,
        attestation_path: Path | None = None,
        fingerprint_paths: Sequence[str] = G6_FINGERPRINT_PATHS,
    ):
        self.project_root = Path(project_root).resolve()
        candidate = attestation_path or DEFAULT_G6_ATTESTATION
        self.attestation_path = (
            candidate if candidate.is_absolute() else self.project_root / candidate
        )
        self.fingerprint_paths = tuple(fingerprint_paths)
        self._attestation = json.loads(
            self.attestation_path.read_text(encoding="utf-8")
        )

    def lookup(
        self,
        graph: HydroGraph,
        *,
        training_contract: Mapping[str, Any],
    ) -> TrainableGraphDecision:
        graph_hash = canonicalize_graph(graph).canonical_graph_hash
        attestation_id = str(self._attestation.get("attestation_id") or "") or None

        if self._attestation.get("status") != "passed":
            return self._reject(graph_hash, "G6 attestation is not passed", attestation_id)
        if self._attestation.get("engineering_trainable") is not True:
            return self._reject(
                graph_hash, "attestation does not grant engineering trainability", attestation_id
            )
        # G6 is an execution-contract smoke, never a module recommendation.
        if self._attestation.get("scientific_recommendation") is not False:
            return self._reject(
                graph_hash, "attestation has an invalid scientific boundary", attestation_id
            )

        expected_contract = str(
            self._attestation.get("training_contract_sha256") or ""
        )
        actual_contract = training_contract_sha256(training_contract)
        if actual_contract != expected_contract:
            return self._reject(
                graph_hash, "training/data contract differs from the G6 evidence", attestation_id
            )

        expected_environment = str(
            self._attestation.get("environment_fingerprint_sha256") or ""
        )
        actual_environment, missing = environment_fingerprint(
            self.project_root, self.fingerprint_paths
        )
        if missing:
            return self._reject(
                graph_hash,
                "fingerprinted dependency is missing: " + ", ".join(missing),
                attestation_id,
            )
        if actual_environment != expected_environment:
            return self._reject(
                graph_hash,
                "source, mechanism assets, or M3 evidence changed after G6",
                attestation_id,
            )

        rows = self._attestation.get("graphs") or []
        matches = [row for row in rows if row.get("canonical_graph_hash") == graph_hash]
        if len(matches) != 1 or matches[0].get("status") != "passed":
            return self._reject(
                graph_hash, "exact graph hash has no passed G6 record", attestation_id
            )
        return TrainableGraphDecision(
            graph_hash=graph_hash,
            engineering_trainable=True,
            scientific_recommendation=False,
            reason="exact graph, training contract, assets, source, and M3 lineage match G6",
            attestation_id=attestation_id,
        )

    @staticmethod
    def _reject(
        graph_hash: str,
        reason: str,
        attestation_id: str | None,
    ) -> TrainableGraphDecision:
        return TrainableGraphDecision(
            graph_hash=graph_hash,
            engineering_trainable=False,
            scientific_recommendation=False,
            reason=reason,
            attestation_id=attestation_id,
        )
