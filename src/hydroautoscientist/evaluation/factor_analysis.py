"""Offline factor-analysis calibration for value-guided path scoring."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


VARIABLE_GROUPS = {
    "nse": "metrics",
    "kge": "metrics",
    "bias_score": "metrics",
    "nse_slope": "curve",
    "val_loss_improvement": "curve",
    "generalization_score": "curve",
    "water_balance_score": "physics",
    "peak_flow_score": "physics",
    "low_flow_score": "physics",
}

VARIABLE_ORDER = list(VARIABLE_GROUPS)

HEURISTIC_COMPONENT_WEIGHTS = {
    "metrics": 0.30,
    "future": 0.20,
    "curve": 0.18,
    "physics": 0.15,
    "memory": 0.07,
    "novelty": 0.05,
    "runtime_cost": 0.03,
    "risk": 0.03,
}


def build_factor_analysis_dataset(
    records_path: Path | str,
    *,
    min_coverage: float = 0.60,
) -> Dict[str, Any]:
    """Build a full-run observation matrix from structured meta-learner records."""
    records_path = Path(records_path)
    full_rows: List[Dict[str, Optional[float]]] = []
    full_record_count = 0
    eligible_full_record_count = 0
    proxy_record_count = 0
    skipped_record_count = 0
    excluded_record_reasons: Dict[str, int] = {}
    seen_evidence_ids = set()

    for record in _read_jsonl(records_path):
        evidence = record.get("evidence") if isinstance(record, dict) else {}
        if not isinstance(evidence, dict):
            skipped_record_count += 1
            continue
        budget_stage = str(evidence.get("budget_stage") or "").strip().lower()
        run_level = str(evidence.get("run_level") or "").strip().lower()
        if budget_stage == "full_run" or run_level == "full_run":
            full_record_count += 1
            exclusion_reason = _factor_record_exclusion_reason(record, seen_evidence_ids)
            if exclusion_reason:
                excluded_record_reasons[exclusion_reason] = excluded_record_reasons.get(exclusion_reason, 0) + 1
                skipped_record_count += 1
                continue
            seen_evidence_ids.add(str(record.get("evidence_id")))
            eligible_full_record_count += 1
            full_rows.append(_extract_observation_row(evidence))
        elif budget_stage in {"proxy_5", "extended_proxy_15"} or run_level in {"proxy_run", "extended_proxy"}:
            proxy_record_count += 1

    coverage: Dict[str, float] = {}
    included_variables: List[str] = []
    excluded_variables: Dict[str, Dict[str, Any]] = {
        "runtime_cost_score": {
            "reason": "runtime_cost_coverage_not_available_in_current_records",
            "coverage": 0.0,
        }
    }

    denominator = max(1, len(full_rows))
    for variable in VARIABLE_ORDER:
        present = sum(1 for row in full_rows if row.get(variable) is not None)
        variable_coverage = present / denominator
        coverage[variable] = round(variable_coverage, 6)
        if full_rows and variable_coverage >= min_coverage:
            included_variables.append(variable)
        else:
            excluded_variables[variable] = {
                "reason": "coverage_below_threshold",
                "coverage": round(variable_coverage, 6),
                "min_coverage": min_coverage,
            }

    rows = [
        {variable: float(row[variable]) for variable in included_variables}
        for row in full_rows
        if all(row.get(variable) is not None for variable in included_variables)
    ]
    matrix = [[row[variable] for variable in included_variables] for row in rows]

    return {
        "schema_version": 1,
        "records_path": str(records_path),
        "created_at": _utc_now(),
        "full_record_count": full_record_count,
        "eligible_full_record_count": eligible_full_record_count,
        "proxy_record_count": proxy_record_count,
        "skipped_record_count": skipped_record_count,
        "excluded_record_reasons": excluded_record_reasons,
        "sample_count": len(rows),
        "included_variables": included_variables,
        "excluded_variables": excluded_variables,
        "coverage": coverage,
        "rows": rows,
        "matrix": matrix,
    }


def run_factor_calibration(
    *,
    records_path: Path | str,
    output_dir: Path | str,
    publish: bool = False,
    min_full_run_samples: int = 50,
    min_coverage: float = 0.60,
    min_kmo: float = 0.60,
    min_cumulative_variance: float = 0.70,
) -> Dict[str, Any]:
    """Run offline factor-analysis calibration and write audit artifacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = build_factor_analysis_dataset(records_path, min_coverage=min_coverage)
    result = _analyze_dataset(
        dataset,
        min_full_run_samples=min_full_run_samples,
        min_kmo=min_kmo,
        min_cumulative_variance=min_cumulative_variance,
    )
    candidate = {
        "schema_version": 1,
        "created_at": _utc_now(),
        "source": "factor_analysis",
        "status": result["status"],
        "sample_count": dataset["sample_count"],
        "full_record_count": dataset["full_record_count"],
        "eligible_full_record_count": dataset["eligible_full_record_count"],
        "proxy_record_count": dataset["proxy_record_count"],
        "excluded_record_reasons": dataset["excluded_record_reasons"],
        "included_variables": dataset["included_variables"],
        "excluded_variables": dataset["excluded_variables"],
        "factor_count": result.get("factor_count", 0),
        "factor_labels": result.get("factor_labels", []),
        "factor_loadings": result.get("factor_loadings", {}),
        "explained_variance_ratio": result.get("explained_variance_ratio", []),
        "cumulative_variance": result.get("cumulative_variance", 0.0),
        "kmo": result.get("kmo"),
        "bartlett": result.get("bartlett"),
        "component_weights": result.get("candidate_component_weights", dict(HEURISTIC_COMPONENT_WEIGHTS)),
        "publish_blockers": result.get("publish_blockers", []),
    }
    dataset_manifest = {
        "schema_version": 1,
        "created_at": _utc_now(),
        "records_path": str(records_path),
        "sample_count": dataset["sample_count"],
        "full_record_count": dataset["full_record_count"],
        "proxy_record_count": dataset["proxy_record_count"],
        "included_variables": dataset["included_variables"],
        "excluded_variables": dataset["excluded_variables"],
        "coverage": dataset["coverage"],
        "min_full_run_samples": min_full_run_samples,
        "min_coverage": min_coverage,
    }
    _write_json(output_dir / "dataset_manifest.json", dataset_manifest)
    _write_json(output_dir / "path_value_weights_candidate.json", candidate)
    (output_dir / "factor_analysis_report.md").write_text(
        _render_report(candidate, dataset_manifest),
        encoding="utf-8",
    )

    published_path = output_dir / "path_value_weights_published.json"
    if publish and not candidate["publish_blockers"]:
        candidate["status"] = "published"
        _write_json(published_path, candidate)
    elif publish and published_path.exists():
        # Preserve the existing published artifact when the current analysis is blocked.
        pass

    return candidate


def _analyze_dataset(
    dataset: Dict[str, Any],
    *,
    min_full_run_samples: int,
    min_kmo: float,
    min_cumulative_variance: float,
) -> Dict[str, Any]:
    publish_blockers: List[str] = []
    sample_count = int(dataset.get("sample_count") or 0)
    variables = list(dataset.get("included_variables") or [])
    if sample_count < min_full_run_samples:
        publish_blockers.append("insufficient_full_run_samples")
    if len(variables) < 2:
        publish_blockers.append("insufficient_observed_variables")
    if sample_count < 2 or len(variables) < 2:
        return {
            "status": "insufficient_data",
            "publish_blockers": publish_blockers,
            "factor_count": 0,
            "factor_labels": [],
        }

    matrix = [[float(value) for value in row] for row in dataset.get("matrix") or []]
    matrix, variables, zero_variance = _drop_zero_variance_columns(matrix, variables)
    if zero_variance:
        publish_blockers.append("zero_variance_variables_excluded")
    if not matrix or len(matrix[0]) < 2:
        publish_blockers.append("insufficient_nonconstant_variables")
        return {
            "status": "insufficient_data",
            "publish_blockers": publish_blockers,
            "factor_count": 0,
            "factor_labels": [],
        }

    z = _standardize_matrix(matrix)
    corr = _correlation_matrix(z)
    kmo = _kmo(corr)
    bartlett = _bartlett_sphericity(corr, sample_count)
    eigenvalues, eigenvectors = _jacobi_eigen(corr)
    order = sorted(range(len(eigenvalues)), key=lambda index: eigenvalues[index], reverse=True)
    eigenvalues = [eigenvalues[index] for index in order]
    eigenvectors = [[row[index] for index in order] for row in eigenvectors]
    explained = [float(value / len(variables)) for value in eigenvalues]
    cumulative = []
    total = 0.0
    for ratio in explained:
        total += ratio
        cumulative.append(total)
    eigen_count = max(1, int(sum(1 for value in eigenvalues if value > 1.0)))
    cumulative_count = next((idx + 1 for idx, value in enumerate(cumulative) if value >= min_cumulative_variance), eigen_count)
    factor_count = max(1, min(len(variables), max(eigen_count, cumulative_count)))
    rotated = [
        [float(eigenvectors[row_index][factor_index]) * math.sqrt(max(float(eigenvalues[factor_index]), 0.0)) for factor_index in range(factor_count)]
        for row_index in range(len(variables))
    ]
    factor_loadings = _format_loadings(variables, rotated)
    labels = _factor_labels(variables, rotated)
    selected_explained = [round(float(value), 6) for value in explained[:factor_count]]
    selected_cumulative = round(float(sum(explained[:factor_count])), 6)
    if kmo is not None and kmo < min_kmo:
        publish_blockers.append("kmo_below_threshold")
    p_value = bartlett.get("p_value") if isinstance(bartlett, dict) else None
    if p_value is not None and p_value > 0.05:
        publish_blockers.append("bartlett_not_significant")
    if selected_cumulative < min_cumulative_variance:
        publish_blockers.append("cumulative_variance_below_threshold")
    component_weights = _candidate_component_weights(variables, rotated, explained[:factor_count])
    status = "insufficient_data" if "insufficient_full_run_samples" in publish_blockers else "publishable" if not publish_blockers else "candidate"
    return {
        "status": status,
        "publish_blockers": publish_blockers,
        "factor_count": factor_count,
        "factor_labels": labels,
        "factor_loadings": factor_loadings,
        "explained_variance_ratio": selected_explained,
        "cumulative_variance": selected_cumulative,
        "kmo": None if kmo is None else round(float(kmo), 6),
        "bartlett": bartlett,
        "candidate_component_weights": component_weights,
    }


def _extract_observation_row(evidence: Dict[str, Any]) -> Dict[str, Optional[float]]:
    metrics = evidence.get("metric_snapshot") if isinstance(evidence.get("metric_snapshot"), dict) else {}
    curve = evidence.get("curve_features") if isinstance(evidence.get("curve_features"), dict) else {}
    physics = evidence.get("physics_diagnostics") if isinstance(evidence.get("physics_diagnostics"), dict) else {}
    return {
        "nse": _optional_float(metrics.get("NSE", metrics.get("nse"))),
        "kge": _optional_float(metrics.get("KGE", metrics.get("kge"))),
        "bias_score": _bias_score(metrics),
        "nse_slope": _optional_float(curve.get("nse_slope")),
        "val_loss_improvement": _negated_optional_float(curve.get("val_loss_slope")),
        "generalization_score": _one_minus_abs(curve.get("generalization_gap")),
        "water_balance_score": _one_minus_abs(physics.get("water_balance_error")),
        "peak_flow_score": _one_minus_abs(physics.get("peak_flow_bias")),
        "low_flow_score": _one_minus_abs(physics.get("low_flow_bias")),
    }


def _factor_record_exclusion_reason(record: Dict[str, Any], seen_evidence_ids: set[str]) -> Optional[str]:
    if int(record.get("schema_version") or 1) < 2:
        return "legacy_unverifiable_record"
    evidence_id = str(record.get("evidence_id") or "").strip()
    if not evidence_id:
        return "missing_evidence_id"
    if evidence_id in seen_evidence_ids:
        return "duplicate_evidence_id"
    execution_mode = str(record.get("execution_mode") or "").strip().lower()
    if record.get("independent_sample") is not True or execution_mode in {
        "reused_evidence",
        "historical_duplicate",
    }:
        return "non_independent_evidence"
    source_refs = record.get("source_refs") if isinstance(record.get("source_refs"), dict) else {}
    if not str(source_refs.get("run_dir") or "").strip():
        return "missing_run_provenance"
    if not str(record.get("effective_config_hash") or "").strip():
        return "missing_effective_config_hash"
    return None


def _bias_score(metrics: Dict[str, Any]) -> Optional[float]:
    if metrics.get("Bias") is not None or metrics.get("bias") is not None:
        return _one_minus_abs(metrics.get("Bias", metrics.get("bias")))
    beta = _optional_float(metrics.get("Beta-NSE", metrics.get("beta_nse")))
    if beta is None:
        return None
    return _clamp01(1.0 - abs(beta))


def _candidate_component_weights(variables: Sequence[str], loadings: Any, explained: Sequence[float]) -> Dict[str, float]:
    totals = {"metrics": 0.0, "curve": 0.0, "physics": 0.0}
    for factor_index, ratio in enumerate(explained):
        abs_loadings = [abs(float(row[factor_index])) for row in loadings]
        loading_total = sum(abs_loadings) or 1.0
        for variable, loading in zip(variables, abs_loadings):
            group = VARIABLE_GROUPS.get(variable)
            if group in totals:
                totals[group] += float(ratio) * (loading / loading_total)
    block_total = sum(totals.values()) or 1.0
    target_total = HEURISTIC_COMPONENT_WEIGHTS["metrics"] + HEURISTIC_COMPONENT_WEIGHTS["curve"] + HEURISTIC_COMPONENT_WEIGHTS["physics"]
    weights = dict(HEURISTIC_COMPONENT_WEIGHTS)
    for group, value in totals.items():
        weights[group] = round(target_total * (value / block_total), 6)
    return weights


def _factor_labels(variables: Sequence[str], loadings: Any) -> List[str]:
    labels = []
    factor_total = len(loadings[0]) if loadings else 0
    for factor_index in range(factor_total):
        ranked = sorted(
            zip(variables, [abs(float(row[factor_index])) for row in loadings]),
            key=lambda item: item[1],
            reverse=True,
        )
        groups = []
        for variable, loading in ranked[:4]:
            if loading < 0.35 and groups:
                continue
            group = VARIABLE_GROUPS.get(variable, variable)
            if group not in groups:
                groups.append(group)
        suffix = "_".join(groups[:3]) if groups else "mixed"
        labels.append(f"factor_{factor_index + 1}_{suffix}")
    return labels


def _format_loadings(variables: Sequence[str], loadings: Any) -> Dict[str, Dict[str, float]]:
    formatted: Dict[str, Dict[str, float]] = {}
    factor_total = len(loadings[0]) if loadings else 0
    for factor_index in range(factor_total):
        key = f"factor_{factor_index + 1}"
        formatted[key] = {
            variable: round(float(loadings[var_index][factor_index]), 6)
            for var_index, variable in enumerate(variables)
        }
    return formatted


def _kmo(corr: List[List[float]]) -> Optional[float]:
    inverse = _invert_matrix(corr)
    if inverse is None:
        return None
    corr_sq = 0.0
    partial_sq = 0.0
    size = len(corr)
    for i in range(size):
        for j in range(size):
            if i == j:
                continue
            corr_sq += corr[i][j] ** 2
            denom = math.sqrt(max(inverse[i][i] * inverse[j][j], 1e-12))
            partial = -inverse[i][j] / denom
            partial_sq += partial ** 2
    denominator = corr_sq + partial_sq
    if denominator <= 0.0:
        return None
    return corr_sq / denominator


def _bartlett_sphericity(corr: List[List[float]], sample_count: int) -> Dict[str, Any]:
    det = max(abs(_determinant(corr)), 1e-12)
    p = len(corr)
    chi_square = -float(sample_count - 1 - (2 * p + 5) / 6) * math.log(det)
    degrees_of_freedom = int(p * (p - 1) / 2)
    return {
        "chi_square": round(chi_square, 6),
        "degrees_of_freedom": degrees_of_freedom,
        "p_value": None,
    }


def _drop_zero_variance_columns(matrix: List[List[float]], variables: Sequence[str]) -> Tuple[List[List[float]], List[str], List[str]]:
    if not matrix:
        return matrix, list(variables), []
    std = _column_stds(matrix)
    keep = [index for index, value in enumerate(std) if value > 1e-12]
    dropped = [variable for index, variable in enumerate(variables) if index not in keep]
    return [[row[index] for index in keep] for row in matrix], [variables[index] for index in keep], dropped


def _standardize_matrix(matrix: List[List[float]]) -> List[List[float]]:
    means = _column_means(matrix)
    stds = _column_stds(matrix)
    return [
        [(value - means[index]) / (stds[index] or 1.0) for index, value in enumerate(row)]
        for row in matrix
    ]


def _correlation_matrix(z: List[List[float]]) -> List[List[float]]:
    rows = len(z)
    cols = len(z[0]) if z else 0
    denominator = max(1, rows - 1)
    corr = [[0.0 for _ in range(cols)] for _ in range(cols)]
    for i in range(cols):
        for j in range(cols):
            value = sum(row[i] * row[j] for row in z) / denominator
            corr[i][j] = max(-1.0, min(1.0, value))
    for i in range(cols):
        corr[i][i] = 1.0
    return corr


def _jacobi_eigen(matrix: List[List[float]], *, max_iter: int = 100, tol: float = 1e-10) -> Tuple[List[float], List[List[float]]]:
    size = len(matrix)
    a = [list(row) for row in matrix]
    vectors = [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
    for _ in range(max_iter):
        p, q, max_value = 0, 1, 0.0
        for i in range(size):
            for j in range(i + 1, size):
                value = abs(a[i][j])
                if value > max_value:
                    p, q, max_value = i, j, value
        if max_value < tol:
            break
        angle = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p])
        c = math.cos(angle)
        s = math.sin(angle)
        app = c * c * a[p][p] - 2.0 * s * c * a[p][q] + s * s * a[q][q]
        aqq = s * s * a[p][p] + 2.0 * s * c * a[p][q] + c * c * a[q][q]
        a[p][q] = 0.0
        a[q][p] = 0.0
        a[p][p] = app
        a[q][q] = aqq
        for r in range(size):
            if r in {p, q}:
                continue
            arp = c * a[r][p] - s * a[r][q]
            arq = s * a[r][p] + c * a[r][q]
            a[r][p] = a[p][r] = arp
            a[r][q] = a[q][r] = arq
        for r in range(size):
            vrp = c * vectors[r][p] - s * vectors[r][q]
            vrq = s * vectors[r][p] + c * vectors[r][q]
            vectors[r][p] = vrp
            vectors[r][q] = vrq
    return [a[i][i] for i in range(size)], vectors


def _invert_matrix(matrix: List[List[float]]) -> Optional[List[List[float]]]:
    size = len(matrix)
    a = [[float(matrix[i][j]) + (1e-8 if i == j else 0.0) for j in range(size)] for i in range(size)]
    inv = [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(a[row][col]))
        if abs(a[pivot][col]) < 1e-12:
            return None
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            inv[col], inv[pivot] = inv[pivot], inv[col]
        scale = a[col][col]
        for j in range(size):
            a[col][j] /= scale
            inv[col][j] /= scale
        for row in range(size):
            if row == col:
                continue
            factor = a[row][col]
            for j in range(size):
                a[row][j] -= factor * a[col][j]
                inv[row][j] -= factor * inv[col][j]
    return inv


def _determinant(matrix: List[List[float]]) -> float:
    size = len(matrix)
    a = [list(row) for row in matrix]
    det = 1.0
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(a[row][col]))
        if abs(a[pivot][col]) < 1e-12:
            return 0.0
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            det *= -1.0
        pivot_value = a[col][col]
        det *= pivot_value
        for row in range(col + 1, size):
            factor = a[row][col] / pivot_value
            for j in range(col, size):
                a[row][j] -= factor * a[col][j]
    return det


def _column_means(matrix: List[List[float]]) -> List[float]:
    rows = len(matrix)
    cols = len(matrix[0]) if matrix else 0
    return [sum(row[col] for row in matrix) / rows for col in range(cols)]


def _column_stds(matrix: List[List[float]]) -> List[float]:
    rows = len(matrix)
    means = _column_means(matrix)
    if rows <= 1:
        return [0.0 for _ in means]
    stds = []
    for col, mean in enumerate(means):
        variance = sum((row[col] - mean) ** 2 for row in matrix) / (rows - 1)
        stds.append(math.sqrt(max(variance, 0.0)))
    return stds


def _render_report(candidate: Dict[str, Any], manifest: Dict[str, Any]) -> str:
    lines = [
        "# Factor Analysis Calibration Report",
        "",
        "## Dataset",
        "",
        f"- records: `{manifest.get('records_path')}`",
        f"- full_run_samples: `{manifest.get('sample_count')}`",
        f"- proxy_records: `{manifest.get('proxy_record_count')}`",
        f"- included_variables: `{candidate.get('included_variables')}`",
        f"- excluded_variables: `{list((candidate.get('excluded_variables') or {}).keys())}`",
        "",
        "## Factor Structure",
        "",
        f"- status: `{candidate.get('status')}`",
        f"- factor_count: `{candidate.get('factor_count')}`",
        f"- factor_labels: `{candidate.get('factor_labels')}`",
        f"- explained_variance_ratio: `{candidate.get('explained_variance_ratio')}`",
        f"- cumulative_variance: `{candidate.get('cumulative_variance')}`",
        f"- kmo: `{candidate.get('kmo')}`",
        f"- bartlett: `{candidate.get('bartlett')}`",
        "",
        "## Publish Decision",
        "",
        f"- publish_blockers: `{candidate.get('publish_blockers')}`",
        "",
        "## Candidate Weights",
        "",
        f"`{candidate.get('component_weights')}`",
        "",
    ]
    return "\n".join(lines)


def _read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            loaded = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            records.append(loaded)
    return records


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def _one_minus_abs(value: Any) -> Optional[float]:
    parsed = _optional_float(value)
    if parsed is None:
        return None
    return _clamp01(1.0 - abs(parsed))


def _negated_optional_float(value: Any) -> Optional[float]:
    parsed = _optional_float(value)
    if parsed is None:
        return None
    return -parsed


def _optional_float(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _utc_now() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
