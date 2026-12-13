"""Bind graph tuning evidence to the experiment that actually produced it."""

from __future__ import annotations

from typing import Any

from hydroautoscientist.domain.mechanism_graph import architecture_graph_hash


# Use the existing experiment signature's normalized dates and basin contents.
# Training hyperparameters may differ: they are reported alongside each result.
DATA_FIELDS = (
    "dataset", "basin_file", "validation_basin_file", "train_start_date",
    "train_end_date", "validation_start_date", "validation_end_date",
    "dynamic_inputs", "static_attributes", "target_variables", "predict_last_n",
)
TRAINING_FIELDS = (
    "seed", "epochs", "learning_rate", "hidden_size", "batch_size", "seq_length",
    "output_dropout", "initial_forget_bias", "optimizer", "loss", "training_origin",
)


def evaluation_feedback(evaluation: dict[str, Any]) -> str:
    suggestions = evaluation.get("suggestions") or []
    if isinstance(suggestions, str):
        suggestions = [suggestions]
    return " | ".join(str(v) for v in [evaluation.get("reasoning"), *suggestions] if v)


def build_graph_tuning_context(
    *,
    task_id: str,
    architecture: dict[str, Any],
    current_signature: dict[str, Any],
    entries: list[dict[str, Any]],
    history_limit: int = 5,
) -> dict[str, Any]:
    """Return current-graph evidence and labelled cross-graph/task analogies.

    A previous training result is never an observation of the proposed config.
    Missing signatures stay unverified. Metrics and curves always come from the
    same trial; a newer trial without a curve must not borrow an older curve.
    """
    graph_hash = architecture_graph_hash(architecture)
    current = current_signature.get("payload") or {}
    body = architecture.get("architecture") or architecture
    graph = body.get("canonical_graph_ir") or (
        body.get("hydrograph_execution") or {}
    ).get("canonical_graph_ir") or {}
    records = []
    latest_entry = None
    latest_record = None
    for index, entry in enumerate(entries):
        source_graph = architecture_graph_hash(entry.get("architecture") or {})
        signature = entry.get("experiment_signature") or {}
        source = signature.get("payload") or {}
        # Comparing absent fields symmetrically preserves legacy optional fields;
        # a missing whole signature cannot establish compatible observations.
        differences = [key for key in DATA_FIELDS if current.get(key) != source.get(key)]
        if not task_id or str(entry.get("task_id") or "") != task_id:
            relation = "other_task_analogy"
        elif not source_graph or not source:
            relation = "unverified_identity_or_data"
        elif source_graph != graph_hash:
            relation = "other_graph_analogy"
        elif differences:
            relation = "same_graph_different_data"
        else:
            relation = "same_graph_same_task_data"
        tuning = entry.get("tuning_metadata") or {}
        evaluation = entry.get("evaluation") or {}
        settings = entry.get("experiment_settings") or {}
        record = {
            "entry_index": index,
            "imported_observation": bool(entry.get('imported_observation')),
            "source_task_id": entry.get('source_task_id'),
            "source_evidence_id": entry.get('source_evidence_id'),
            "task_id": entry.get("task_id"),
            "experiment_id": evaluation.get("experiment_id"),
            "graph_hash": source_graph,
            "fingerprint": signature.get("fingerprint"),
            "relation": relation,
            "data_differences": differences,
            "training_config": {k: source.get(k, settings.get(k)) for k in TRAINING_FIELDS},
            "metrics": evaluation.get("metrics") or {},
            "curve_diagnosis": (tuning.get("training_curve_summary") or {}).get("diagnosis"),
            "updates": tuning.get("sanitized_parameter_updates") or {},
            "reported_tuning_outcome": tuning.get("tuning_outcome") or {},
        }
        records.append(record)
        if relation == "same_graph_same_task_data" and (
            evaluation.get("metrics") or tuning.get("training_curve_summary")
        ):
            latest_entry, latest_record = entry, record

    latest_evaluation = (latest_entry or {}).get("evaluation") or {}
    latest_curve = ((latest_entry or {}).get("tuning_metadata") or {}).get("training_curve_summary") or {}
    return {
        "schema_version": "graph_tuning_context_v1",
        "graph_hash": graph_hash,
        "graph": {
            "nodes": [{k: node.get(k) for k in ("node_id", "module_id", "node_type", "config")}
                      for node in graph.get("nodes", [])],
            "edges": graph.get("edges") or [],
            "outputs": graph.get("outputs") or {},
        },
        "proposed_training_config": {k: current.get(k) for k in TRAINING_FIELDS},
        "data_context": {k: current.get(k) for k in DATA_FIELDS},
        "evidence_status": "comparable_trial_available" if latest_entry else "no_comparable_trial",
        "reference_trial": latest_record,
        "current_metrics": latest_evaluation.get("metrics") or {},
        "training_curve_summary": latest_curve,
        "evaluator_feedback": evaluation_feedback(latest_evaluation),
        "history": records[-history_limit:],
    }


GRAPH_TUNING_INSTRUCTIONS = """## Evidence scope for the proposed graph
The graph and proposed training configuration below identify the candidate.
Reference metrics, curve and evaluator feedback describe ONE recorded trial of
this graph on the same task/data, at that trial's own configuration and training
state. They are not measurements of the proposed configuration. An empty
reference means no comparable trial is available; choose an initial training
configuration without claiming this graph is undertrained or overfitting.
Other-graph/task history remains available as analogy, not this graph's observed
behavior. A reported historical tuning delta is not a controlled causal effect
of one parameter. In particular, joint parameter or structure changes cannot
establish that one learning rate is harmful. Explain any transfer assumption.
"""
