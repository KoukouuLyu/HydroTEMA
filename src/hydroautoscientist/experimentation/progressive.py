"""Progressive experiment budget helpers."""

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

from ruamel.yaml import YAML


RUN_LEVELS = {"static_check", "proxy_run", "full_run"}
STATIC_STAGE = "static_check"
# proxy_5 is retained as a legacy stage name for old artifacts; the active
# ladder now evaluates candidates directly at extended_proxy_15 (15 epochs)
# before the first pruning decision, then continues to full_run (30 epochs).
PROXY_STAGE = "proxy_5"
EXTENDED_PROXY_STAGE = "extended_proxy_15"
FULL_STAGE = "full_run"
# EALSTM's NH forward contract requires ``x_s`` (static attributes) even for
# a one-basin proxy subset.  The progressive budget helper must not remove the
# fields that the model contract requires after config generation.
STATIC_INPUT_REQUIRED_MODELS = {"ealstm"}


def normalize_experiment_budget(raw_budget: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize Navigator/Evaluator experiment budget input."""
    if not isinstance(raw_budget, dict):
        return {"level": "full_run"}
    level = str(raw_budget.get("level") or "full_run").strip().lower()
    if level not in RUN_LEVELS:
        level = "full_run"
    budget = {"level": level}
    for key in (
        "budget_stage",
        "target_full_epochs",
        "min_epochs",
        "max_epochs",
        "resume_run_dir",
        # A checkpoint resume is used for two different operations: promoting
        # a proxy result to full-run, and fine-tuning an already full-run
        # candidate. Keep the intent in the normalized budget so the
        # Experimenter does not conflate them.
        "stage_promotion_continuation",
        "full_run_finetune_continuation",
        "early_stopping",
        "patience_early_stopping",
        "minimum_epochs_before_early_stopping",
        "early_stopping_mode",
        "early_stopping_floor_epochs",
        "early_stopping_metric",
        "basin_subset_size",
        "time_window",
        "early_stop",
        "max_minutes",
        "budget_source",
        "budget_rationale",
        "adaptive_scale_band",
        "estimated_train_windows",
        "evaluation_period",
        "evaluation_epoch",
    ):
        if raw_budget.get(key) not in (None, ""):
            budget[key] = raw_budget[key]
    return budget


def build_adaptive_budget_ladder(
    *,
    effective_basin_count: Optional[int],
    train_days: Optional[int] = None,
    seq_length: Optional[int] = None,
    run_profile: Optional[str] = None,
    difficulty_multiplier: float = 1.0,
) -> Dict[str, Any]:
    """Build a reproducible progressive budget ladder from task data scale.

    *difficulty_multiplier* is a regime-agnostic scalar (1.0 = baseline, up to
    2.5 = hardest) derived from continuous basin attributes (aridity, snow
    fraction, flashiness, etc.).  It is applied *after* the run-profile
    multiplier so the two compose: profile controls speed/throughput policy,
    difficulty controls convergence margin.
    """
    basin_count = max(1, int(effective_basin_count or 1))
    days = max(1, int(train_days or 0)) if train_days else None
    seq = max(1, int(seq_length or 365))
    train_windows = basin_count * max(1, (days - seq + 1) if days else 1)
    profile = str(run_profile or "auto").strip().lower()

    if basin_count <= 3 or train_windows < 4_000:
        extended_epochs, full_epochs, subset = 8, 20, min(basin_count, 3)
        scale_band = "tiny"
    elif basin_count <= 10 or train_windows < 20_000:
        extended_epochs, full_epochs, subset = 15, 30, min(basin_count, 10)
        scale_band = "small"
    elif basin_count <= 100 or train_windows < 200_000:
        extended_epochs, full_epochs, subset = 20, 45, min(basin_count, 20)
        scale_band = "medium"
    else:
        extended_epochs, full_epochs, subset = 30, 60, min(basin_count, 40)
        scale_band = "large"

    if profile in {"smoke", "fast"}:
        extended_epochs = max(1, round(extended_epochs * 0.6))
        full_epochs = max(extended_epochs + 1, round(full_epochs * 0.6))
    elif profile in {"full", "deep"}:
        extended_epochs = max(1, round(extended_epochs * 1.2))
        full_epochs = max(extended_epochs + 1, round(full_epochs * 1.2))

    # ---- difficulty multiplier (regime-agnostic, continuous-attribute-based) ----
    _dm = max(1.0, min(float(difficulty_multiplier), 2.5))
    if _dm != 1.0:
        extended_epochs = max(1, round(extended_epochs * _dm))
        full_epochs = max(extended_epochs + 1, round(full_epochs * _dm))

    rationale = (
        f"adaptive_data_scale: effective_basin_count={basin_count}, "
        f"train_days={days or 'unknown'}, seq_length={seq}, "
        f"estimated_train_windows={train_windows}, scale_band={scale_band}, "
        f"run_profile={profile}"
        + (f", difficulty_multiplier={difficulty_multiplier:.2f}" if _dm != 1.0 else "")
    )
    common = {
        "budget_source": "adaptive_data_scale",
        "budget_rationale": rationale,
        "adaptive_scale_band": scale_band,
        "estimated_train_windows": train_windows,
    }
    return {
        # The proxy_5 entry is kept for backward compatibility with legacy
        # artifacts; next_progressive_budget no longer routes new candidates
        # through it. The extended_proxy_15 entry is the first evaluation
        # stage for every candidate.
        "proxy_5": {
            "level": "proxy_run",
            "budget_stage": PROXY_STAGE,
            "max_epochs": extended_epochs,
            "basin_subset_size": subset,
            "time_window": "short",
            "early_stop": True,
            "max_minutes": 60,
            **common,
        },
        "extended_proxy_15": {
            "level": "proxy_run",
            "budget_stage": EXTENDED_PROXY_STAGE,
            "max_epochs": extended_epochs,
            "basin_subset_size": subset,
            "time_window": "short",
            "early_stop": True,
            "max_minutes": 60,
            **common,
        },
        "full_run": {
            "level": "full_run",
            "budget_stage": FULL_STAGE,
            "min_epochs": full_epochs,
            "max_epochs": max(full_epochs * 2, full_epochs + 1),
            "target_full_epochs": max(full_epochs * 2, full_epochs + 1),
            "early_stopping": True,
            # Production default: global-best early stopping with an absolute
            # 20-epoch floor and 10-epoch patience. The floor is an absolute
            # epoch (proxy 15 + at least 5 full-run epochs), matching the
            # validated configuration in the early-stopping experiments.
            "patience_early_stopping": 10,
            "early_stopping_mode": "global_best",
            "early_stopping_floor_epochs": 20,
            **common,
        },
        "rationale": rationale,
    }


def next_progressive_budget(
    current_stage: str,
    *,
    target_full_epochs: int,
    budget_ladder: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return the next meaningful progressive training budget."""
    epochs = max(1, int(target_full_epochs))
    stage = str(current_stage or STATIC_STAGE).strip().lower()
    if isinstance(budget_ladder, dict):
        extended_budget = dict(budget_ladder.get(EXTENDED_PROXY_STAGE) or {})
        full_budget = dict(budget_ladder.get(FULL_STAGE) or {})
        # New candidates and legacy proxy_5 checkpoints both continue at
        # extended_proxy_15, which is the first stage allowed to prune.
        if stage in {"", STATIC_STAGE, FULL_STAGE, PROXY_STAGE} and extended_budget:
            return extended_budget
        if full_budget:
            return full_budget
    if epochs <= 5:
        return {"level": "full_run", "budget_stage": FULL_STAGE}
    if stage in {"", STATIC_STAGE, FULL_STAGE, PROXY_STAGE} and epochs > 15:
        return _proxy_budget(EXTENDED_PROXY_STAGE, 15)
    return {"level": "full_run", "budget_stage": FULL_STAGE}


def _proxy_budget(stage: str, max_epochs: int) -> Dict[str, Any]:
    return {
        "level": "proxy_run",
        "budget_stage": stage,
        "max_epochs": max_epochs,
        "basin_subset_size": 20,
        "time_window": "short",
        "early_stop": True,
        "max_minutes": 30,
    }


def apply_proxy_budget_to_config(config_path: Path, budget: Dict[str, Any]) -> Dict[str, Any]:
    """Apply low-cost proxy run limits to an NH config file."""
    normalized = normalize_experiment_budget(budget)
    if normalized["level"] != "proxy_run":
        return {"level": normalized["level"], "applied": {}}

    yaml = YAML()
    path = Path(config_path)
    with path.open(encoding="utf-8") as f:
        config = yaml.load(f) or {}

    applied: Dict[str, Any] = {
        "budget_stage": normalized.get("budget_stage") or PROXY_STAGE,
        "target_full_epochs": int(normalized.get("target_full_epochs") or config.get("epochs", 1) or 1),
    }
    if normalized.get("max_epochs") is not None:
        max_epochs = max(1, int(normalized["max_epochs"]))
        config["epochs"] = max_epochs
        applied["epochs"] = max_epochs
        applied["max_epochs"] = max_epochs
        _cap_checkpoint_interval(config, "save_weights_every", max_epochs, applied)
        _cap_checkpoint_interval(config, "validate_every", max_epochs, applied)

    if normalized.get("basin_subset_size") is not None:
        subset_size = max(1, int(normalized["basin_subset_size"]))
        subset_path = _write_basin_subset(path, config, subset_size, applied)
        if subset_path is not None:
            for key in ("basin_file", "train_basin_file", "validation_basin_file", "test_basin_file"):
                if key in config:
                    config[key] = str(subset_path)
            applied["basin_subset_path"] = str(subset_path)

    if normalized.get("time_window"):
        applied["time_window"] = normalized["time_window"]
    if normalized.get("early_stop") is not None:
        applied["early_stop"] = bool(normalized["early_stop"])
    if normalized.get("max_minutes") is not None:
        applied["max_minutes"] = int(normalized["max_minutes"])

    with path.open("w", encoding="utf-8") as f:
        yaml.dump(config, f)
    metadata = {"level": "proxy_run", "applied": applied}
    if applied.get("max_epochs") is not None:
        metadata["budget_label"] = f"proxy_run_{applied['max_epochs']}"
    return metadata


def apply_full_run_budget_to_config(
    config_path: Path,
    budget: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply adaptive full-run training limits to an NH config file.

    The full-run stage trains between ``min_epochs`` and ``max_epochs`` with
    NH-native early stopping on validation loss.  Checkpoints are saved every
    epoch so the best validation checkpoint can be selected afterwards.

    Returns metadata describing the applied budget fields.
    """
    normalized = normalize_experiment_budget(budget)
    if normalized["level"] != "full_run":
        return {"level": normalized["level"], "applied": {}}

    yaml = YAML()
    path = Path(config_path)
    with path.open(encoding="utf-8") as f:
        config = yaml.load(f) or {}

    min_epochs = max(1, int(normalized.get("min_epochs") or config.get("epochs", 30) or 30))
    max_epochs = max(
        min_epochs,
        int(normalized.get("max_epochs") or normalized.get("target_full_epochs") or min_epochs),
    )
    patience = max(3, int(normalized.get("patience_early_stopping") or 8))
    early_stopping_mode = str(
        normalized.get("early_stopping_mode")
        or config.get("early_stopping_mode")
        or "global_best"
    ).strip().lower()
    early_stopping_metric = str(
        normalized.get("early_stopping_metric")
        or config.get("early_stopping_metric")
        or "loss"
    ).strip().lower()
    floor_epochs = max(
        1,
        int(
            normalized.get("early_stopping_floor_epochs")
            or config.get("early_stopping_floor_epochs")
            or 20
        ),
    )

    applied = {
        "budget_stage": normalized.get("budget_stage") or FULL_STAGE,
        "target_full_epochs": max_epochs,
        "min_epochs": min_epochs,
        "max_epochs": max_epochs,
        "early_stopping": True,
        "patience_early_stopping": patience,
        "early_stopping_mode": early_stopping_mode,
    }
    config["epochs"] = max_epochs
    config["early_stopping"] = True
    config["patience_early_stopping"] = patience
    if early_stopping_mode == "global_best":
        # The global-best stopper tracks the best from the first epoch and
        # enforces its own absolute floor. NH's gate (epoch > minimum_epochs)
        # is disabled by setting the minimum to 1, and the ReduceLROnPlateau
        # coupling is disabled so the stopper is the only controller.
        config["minimum_epochs_before_early_stopping"] = 1
        # NH's ``dynamic_learning_rate`` property mirrors ``early_stopping``,
        # so the dynamic-LR patience/factor are mandatory companions even in
        # global-best mode; the hook disables the scheduler at runtime.
        config["patience_dynamic_learning_rate"] = patience
        config["factor_dynamic_learning_rate"] = 0.5
        # Custom settings must not go into NH's config.yml (unknown keys are
        # rejected); they travel to the training subprocess through a sidecar
        # JSON file that TrainingRunner injects as environment variables.
        settings_path = Path(config_path).parent / "early_stopping_settings.json"
        settings_path.write_text(
            json.dumps(
                {
                    "mode": "global_best",
                    "floor_epochs": floor_epochs,
                    "patience": patience,
                    "metric": early_stopping_metric,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    else:
        config["minimum_epochs_before_early_stopping"] = min_epochs
        # NH's ``dynamic_learning_rate`` property mirrors ``early_stopping``,
        # so the dynamic-LR patience/factor are mandatory companions of the
        # early stopping fields; omitting them crashes BaseTrainer at startup.
        config["patience_dynamic_learning_rate"] = patience
        config["factor_dynamic_learning_rate"] = 0.5
    # NH requires per-epoch validation for early stopping, and we need every
    # checkpoint saved so the best validation checkpoint can be selected.
    config["validate_every"] = 1
    config["save_weights_every"] = 1

    with path.open("w", encoding="utf-8") as f:
        yaml.dump(config, f)
    return {"level": "full_run", "applied": applied}


def _cap_checkpoint_interval(
    config: Dict[str, Any],
    key: str,
    max_epochs: int,
    applied: Dict[str, Any],
) -> None:
    value = config.get(key)
    if value in (None, ""):
        return
    try:
        interval = int(value)
    except (TypeError, ValueError):
        return
    capped = max(1, min(interval, max_epochs))
    if capped != interval:
        config[key] = capped
        applied[key] = capped


def build_static_check_report(
    *,
    architecture: Dict[str, Any],
    config_path: Optional[Path],
    experiment_signature: Optional[Dict[str, Any]] = None,
    duplicate_entry: Optional[Dict[str, Any]] = None,
    validation_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a static check report without starting training."""
    source = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
    architecture_valid = bool(source.get("architecture_type") or source.get("type") or source.get("model_name"))
    config_generated = bool(config_path and Path(config_path).exists())
    config = _load_config_dict(config_path) if config_generated else {}
    data_requirements = _extract_data_requirements(source, validation_report)
    data_check = _build_data_requirement_check(data_requirements, config)
    semantic_check = _build_scientific_semantic_check(source, validation_report)
    validation_status = str((validation_report or {}).get("status") or "").strip().lower()
    interfaces_matched = validation_status not in {"failed", "error"}
    interface_check = {
        "status": validation_status or "not_run",
        "preflight_status": ((validation_report or {}).get("preflight") or {}).get("status"),
        "issues": list((validation_report or {}).get("issues") or []),
        "matched": interfaces_matched,
    }
    duplicate = duplicate_entry is not None
    duplicate_check = _summarize_duplicate_entry(duplicate_entry)
    checks = {
        "architecture_valid": architecture_valid,
        "data_requirements_satisfied": data_check["satisfied"],
        "module_interfaces_matched": interfaces_matched,
        "scientific_semantics_consistent": semantic_check["consistent"],
        "config_generated": config_generated,
        "duplicate": duplicate,
    }
    passed = all(value is True for key, value in checks.items() if key != "duplicate")
    failure = None
    if not passed:
        failed = [key for key, value in checks.items() if key != "duplicate" and value is not True]
        scientific_only = failed == ["scientific_semantics_consistent"]
        failure = {
            "failure_type": "invalid_scientific_assumption" if scientific_only else "static_check_failed",
            "failure_category": "scientific_failure" if scientific_only else "engineering_failure",
            "failed_checks": failed,
        }
    return {
        "run_level": "static_check",
        "passed": passed,
        "checks": checks,
        "failure": failure,
        "experiment_signature": experiment_signature or {},
        "architecture": {
            "valid": architecture_valid,
            "architecture_type": source.get("architecture_type") or source.get("type"),
            "model_name": source.get("model_name"),
        },
        "config": {
            "generated": config_generated,
            "path": str(config_path) if config_path else None,
        },
        "data_requirements": data_check,
        "module_interfaces": interface_check,
        "scientific_semantics": semantic_check,
        "duplicate_experiment": duplicate_check,
    }


def _write_basin_subset(
    config_path: Path,
    config: Dict[str, Any],
    subset_size: int,
    applied: Dict[str, Any],
) -> Optional[Path]:
    basin_path = None
    for key in ("train_basin_file", "basin_file", "validation_basin_file", "test_basin_file"):
        if config.get(key):
            basin_path = Path(str(config[key]))
            break
    if basin_path is None or not basin_path.exists():
        return None
    basins = [line.strip() for line in basin_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not basins:
        return None
    requested_size = max(1, int(subset_size))
    minimum_size = 2 if len(basins) > 1 else 1
    maximum_size = min(len(basins), max(requested_size, minimum_size))
    selected_size = maximum_size
    static_attributes = [str(item) for item in config.get("static_attributes") or []]
    attribute_rows = _load_proxy_attribute_rows(config)
    if static_attributes and attribute_rows and maximum_size > 1:
        selected_size = min(2, maximum_size)
        while selected_size < maximum_size:
            unresolved = _zero_variance_attributes(
                attribute_rows,
                basins[:selected_size],
                static_attributes,
            )
            if not unresolved:
                break
            selected_size += 1

    selected_basins = basins[:selected_size]
    subset_path = config_path.parent / f"proxy_basins_{selected_size}.txt"
    subset_path.write_text("\n".join(selected_basins) + "\n", encoding="utf-8")
    applied["basin_subset_size"] = selected_size
    applied["effective_basin_count"] = selected_size
    if selected_size != requested_size:
        applied["requested_basin_subset_size"] = requested_size

    model_name = str(config.get("model") or "").strip().lower()
    requires_static_attributes = model_name in STATIC_INPUT_REQUIRED_MODELS
    if len(selected_basins) <= 1 and requires_static_attributes:
        # NH rejects zero-variance static columns for a single-basin train
        # set, while EA-LSTM still requires x_s or x_one_hot.  Use the
        # one-hot basin contract as a constant, information-neutral fallback
        # rather than feeding a column that NH cannot normalize.
        config["static_attributes"] = []
        config.pop("statics_embedding", None)
        config["use_basin_id_encoding"] = True
        config["number_of_basins"] = 1
        applied["static_attribute_filter_skipped"] = True
        applied["static_attribute_filter_skip_reason"] = (
            f"{model_name}_single_basin_one_hot_fallback"
        )
    elif len(selected_basins) <= 1:
        _remove_proxy_static_attributes(
            config,
            static_attributes,
            applied,
            reason="single_basin_proxy_subset",
        )
    elif static_attributes and attribute_rows and not requires_static_attributes:
        unresolved = _zero_variance_attributes(attribute_rows, selected_basins, static_attributes)
        applied["static_variance_satisfied"] = not unresolved
        if unresolved:
            config["static_attributes"] = [
                item for item in static_attributes if item not in set(unresolved)
            ]
            applied["removed_zero_variance_attributes"] = unresolved
            applied["proxy_static_ineligible"] = True
            applied["static_attribute_filter_reason"] = "zero_variance_at_proxy_budget_limit"
            if not config["static_attributes"]:
                config.pop("statics_embedding", None)
    return subset_path


def _remove_proxy_static_attributes(
    config: Dict[str, Any],
    removed: list[str],
    applied: Dict[str, Any],
    *,
    reason: str,
) -> None:
    if not removed:
        return
    config["static_attributes"] = []
    config.pop("statics_embedding", None)
    applied["removed_static_attributes"] = removed
    applied["static_attribute_filter_reason"] = reason


def _load_proxy_attribute_rows(config: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    data_dir = config.get("data_dir")
    if not data_dir:
        return {}
    attributes_root = Path(str(data_dir)) / "attributes"
    if not attributes_root.exists():
        return {}
    rows: Dict[str, Dict[str, str]] = {}
    for csv_path in sorted(attributes_root.glob("**/*.csv")):
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    basin_id = str(row.get("gauge_id") or row.get("basin_id") or "").strip()
                    if not basin_id:
                        continue
                    merged = rows.setdefault(basin_id, {})
                    merged.update({str(key): str(value or "").strip() for key, value in row.items() if key})
        except OSError:
            continue
    return rows


def _zero_variance_attributes(
    attribute_rows: Dict[str, Dict[str, str]],
    basins: list[str],
    static_attributes: list[str],
) -> list[str]:
    unresolved: list[str] = []
    for attribute in static_attributes:
        values: list[float] = []
        for basin in basins:
            row = _proxy_attribute_row(attribute_rows, basin)
            raw = row.get(attribute) if row else None
            try:
                value = float(raw)
            except (TypeError, ValueError):
                values = []
                break
            if not math.isfinite(value):
                values = []
                break
            values.append(value)
        if len(values) < 2 or max(values) == min(values):
            unresolved.append(attribute)
    return unresolved


def _proxy_attribute_row(
    attribute_rows: Dict[str, Dict[str, str]],
    basin_id: str,
) -> Dict[str, str]:
    basin = str(basin_id or "").strip()
    variants = [basin]
    if basin.startswith("camels_"):
        variants.append(basin.removeprefix("camels_"))
    else:
        variants.append(f"camels_{basin}")
    for candidate in variants:
        if candidate in attribute_rows:
            return attribute_rows[candidate]
    return {}


def _load_config_dict(config_path: Optional[Path]) -> Dict[str, Any]:
    if config_path is None or not Path(config_path).exists():
        return {}
    yaml = YAML()
    with Path(config_path).open(encoding="utf-8") as f:
        loaded = yaml.load(f) or {}
    return loaded if isinstance(loaded, dict) else {}


def _extract_data_requirements(
    architecture: Dict[str, Any],
    validation_report: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    architecture_requirements = architecture.get("data_requirements")
    if isinstance(architecture_requirements, dict):
        return architecture_requirements
    report_requirements = (validation_report or {}).get("data_requirements")
    return report_requirements if isinstance(report_requirements, dict) else {}


def _build_data_requirement_check(requirements: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    required_dynamic = [str(item) for item in requirements.get("required_dynamic_variables") or []]
    available_dynamic = [str(item) for item in config.get("dynamic_inputs") or config.get("input_variables") or []]
    missing_dynamic = [
        item for item in required_dynamic
        if item not in available_dynamic
    ]
    return {
        "required_dynamic_variables": required_dynamic,
        "available_dynamic_variables": available_dynamic,
        "missing_dynamic_variables": missing_dynamic,
        "satisfied": not missing_dynamic,
    }


def _build_scientific_semantic_check(
    architecture: Dict[str, Any],
    validation_report: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    conflicts = []
    for source in (architecture, validation_report or {}):
        raw_conflicts = source.get("scientific_semantic_conflicts") or source.get("semantic_conflicts") or []
        if isinstance(raw_conflicts, str):
            raw_conflicts = [raw_conflicts]
        conflicts.extend(str(item) for item in raw_conflicts if str(item).strip())
    return {
        "consistent": not conflicts,
        "conflicts": conflicts,
    }


def _summarize_duplicate_entry(duplicate_entry: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not duplicate_entry:
        return {"duplicate": False}
    signature = duplicate_entry.get("experiment_signature") or {}
    path_info = duplicate_entry.get("path_info") or {}
    return {
        "duplicate": True,
        "path_id": path_info.get("path_id"),
        "fingerprint": signature.get("fingerprint") or duplicate_entry.get("fingerprint"),
    }
