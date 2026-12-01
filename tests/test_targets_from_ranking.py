"""A patching report is a valid target document: it ranks `site`, not `name`."""


def test_patching_ranking_is_accepted():
    from jdewitt.rdo_per_target import targets_from_document
    report = {'ranking': [{'rank': 1, 'site': 'model.layers.9.mlp.down_proj'},
                          {'rank': 2, 'site': 'model.layers.10.mlp.down_proj'}]}
    assert targets_from_document(report) == ['model.layers.9.mlp.down_proj',
                                            'model.layers.10.mlp.down_proj']
