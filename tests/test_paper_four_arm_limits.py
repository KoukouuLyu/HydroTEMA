from hydroautoscientist.experimentation.comparison_limits import normalize_parameters, graph_within_limits, minimum_retry_required


def test_common_parameter_projection_respects_family_and_records_changes():
    cfg = {'learning_rate': {0: .1}, 'hidden_size': 31, 'seq_length': 730, 'batch_size': 512, 'output_dropout': .8}
    changes = normalize_parameters(cfg, 'hybrid')
    assert (cfg['learning_rate'], cfg['hidden_size'], cfg['seq_length'], cfg['batch_size'], cfg['output_dropout']) == (.001, 32, 365, 128, .5)
    assert changes['seq_length'] == {'proposed': 730, 'effective': 365}
    normalize_parameters(cfg, 'pure_data_driven')
    assert cfg['seq_length'] in [180, 365, 730]


def test_graph_limits_count_process_nodes_and_registered_edit_depth():
    limits = {'neural_backbones': 1, 'process_nodes': 3, 'constraint_nodes': 2, 'edit_depth': 2}
    graph = {'canonical_graph_ir': {'nodes': [{'role': 'data_driven', 'node_type': 'data_driven'}] +
                                             [{'node_type': 'process'}] * 3}}
    assert graph_within_limits(graph, limits)
    graph['canonical_graph_ir']['nodes'].append({'node_type': 'process'})
    assert not graph_within_limits(graph, limits)


def test_minimum_retry_never_overrides_failure_or_hard_budget(monkeypatch):
    monkeypatch.setattr('hydroautoscientist.domain.mechanism_graph.architecture_graph_hash', lambda _: 'graph')
    constraints = {'comparison_limits': {'enabled': True, 'minimum_configurations': 2},
                   'comparison_graph_opportunities': {'graph': 1}, 'max_training_runs': 18}
    assert minimum_retry_required(constraints, {}, {'model_path': 'model.pt'}, 1)
    assert not minimum_retry_required(constraints, {}, {}, 1)
    assert not minimum_retry_required(constraints, {}, {'model_path': 'model.pt'}, 18)
    constraints['comparison_graph_opportunities']['graph'] = 2
    assert not minimum_retry_required(constraints, {}, {'model_path': 'model.pt'}, 2)
