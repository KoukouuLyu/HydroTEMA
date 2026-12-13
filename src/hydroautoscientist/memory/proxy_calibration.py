"""Link a full continuation outcome to the short run that it actually extends."""

import math
from pathlib import PurePath
from typing import Any, Dict, Iterable, List


def matched_continuation_pairs(
    experiences: Iterable[Dict[str, Any]],
    *,
    evidence: Dict[str, Any],
    architecture_signature: str,
) -> List[Dict[str, Any]]:
    """Build pairs with run lineage, without treating retraining as continuation.

    The memory writer keeps the first full endpoint for each short run/stage.
    Missing lineage is not inferred from architecture equality. Existing legacy
    calibration rows remain readable, but new ambiguous pairs are not invented.
    """
    if evidence.get("budget_stage") != "full_run":
        return []
    if evidence.get("execution_mode") != "checkpoint_continuation":
        return []
    actual = (evidence.get("metric_snapshot") or {}).get("NSE")
    run = evidence.get("run_dir") or (evidence.get("artifacts") or {}).get("run_dir")
    if actual is None or not run or not math.isfinite(float(actual)):
        return []
    full_path = PurePath(str(run))
    pairs = []
    for proxy in experiences:
        state = proxy.get("state") or {}
        if state.get("path_id") != evidence.get("path_id"):
            continue
        if state.get("architecture_signature") not in (None, architecture_signature):
            continue
        if proxy.get("budget_stage") not in {"proxy_5", "extended_proxy_15"}:
            continue
        proxy_run = proxy.get("run_dir")
        if not proxy_run or PurePath(str(proxy_run)) not in full_path.parents:
            continue
        relative = full_path.relative_to(PurePath(str(proxy_run)))
        if not all(part.startswith("continue_training_from_epoch") for part in relative.parts):
            continue
        future = proxy.get("future_performance") or {}
        predicted = future.get("predicted_full_nse")
        if predicted is None or not math.isfinite(float(predicted)):
            continue
        pairs.append({
            "path_id": evidence.get("path_id"),
            "architecture_signature": architecture_signature,
            "proxy_stage": proxy["budget_stage"],
            "proxy_nse": (proxy.get("early_evidence") or {}).get("NSE"),
            "predicted_full_nse": predicted,
            "actual_full_nse": actual,
            "prediction_error": round(float(actual) - float(predicted), 6),
            "pairing_method": "actual_continuation_run_ancestry_v1",
            "proxy_run_dir": str(proxy_run),
            "full_run_dir": str(run),
            "proxy_evidence_id": proxy.get("evidence_id"),
            "full_evidence_id": evidence.get("evidence_id"),
            "proxy_effective_config_hash": proxy.get("effective_config_hash"),
            "full_effective_config_hash": evidence.get("effective_config_hash"),
            "proxy_training_context": proxy.get("training_context") or {},
            "full_target_epochs": evidence.get("target_full_epochs"),
            "full_observed_epochs": evidence.get("observed_epochs"),
            "forecast_method": future.get("estimation_method"),
            "data_conditions": proxy.get("data_conditions") or {},
        })
    return pairs
