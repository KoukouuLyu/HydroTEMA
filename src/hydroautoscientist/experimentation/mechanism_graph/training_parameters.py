"""Known inactive configuration fields in the ordinary registered graph runtime."""
from __future__ import annotations

from typing import Any, Mapping


_CONFIG_ONLY_OPERATORS = {
    'op.tensor_concat', 'op.tensor_transpose', 'op.state_projection',
    'op.learnable_convex_fusion', 'op.residual_merge',
    'op.conceptual_parameter_head', 'op.multi_constraint_aggregator',
    'op.nh_data_feature_injector',
    'op.conservative_flux_partition', 'op.physical_flux_merge',
}


def inactive_graph_tuning_parameters(architecture: Mapping[str, Any] | None) -> dict[str, str]:
    """Exclude only proven no-ops; unknown runtimes retain all tuning fields.

    HydroGraphRuntimeFactory passes no training config to conceptual branches
    or fixed operators. Its registered LSTM/GRU branches receive input size,
    hidden size and forget bias, but no output dropout. Only NH prediction
    heads consume output_dropout. This is a runtime contract, not an inference
    from a coupling-family name, validation score or small measured gradient.
    Physics constraints and custom branches are outside this checked scope.
    """
    architecture = architecture or {}
    execution = architecture.get('hydrograph_execution') or {}
    if execution.get('training_policy') != 'architecture_adaptive':
        return {}
    nodes = (architecture.get('canonical_graph_ir') or {}).get('nodes') or []
    if not nodes:
        return {}
    heads = []
    for node in nodes:
        module_id = node.get('module_id', '')
        node_type = node.get('node_type')
        if module_id == 'runtime.nh_prediction_head':
            heads.append(node)
        elif module_id in _CONFIG_ONLY_OPERATORS or module_id in {
            'builtin.graph_input', 'runtime.nh_input_layer',
            'dd.gru.reference', 'dd.cudalstm.reference',
        }:
            continue
        elif node_type in {'conceptual', 'process'} and module_id.startswith('cm.'):
            continue
        else:
            return {}
    if any((head.get('config') or {}).get('apply_dropout', True) for head in heads):
        return {}
    return {'output_dropout': 'Registered graph has no dropout-enabled NH prediction head; '
            'its other checked nodes do not consume output_dropout.'}
