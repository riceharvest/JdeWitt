"""A unified config nests the stack; the artifact still calls it blk.N.

The 12B gemma fit wrote per-target keys under ``model.language_model.layers.N``
while its GGUF names them ``blk.N.ffn_down``; every entry was reported unmatched.
The match must be made on the ``layers.`` tail, not on the literal prefix.
"""


def canonical(name):
    from jdewitt.rdo_per_target import canonical_hf_name
    return canonical_hf_name(name)


def test_nested_and_flat_names_share_one_tail():
    assert canonical('model.language_model.layers.16.mlp.down_proj.weight') == \
        'layers.16.mlp.down_proj.weight'
    assert canonical('model.layers.16.mlp.down_proj.weight') == \
        'layers.16.mlp.down_proj.weight'


def test_a_name_without_a_stack_is_unchanged():
    assert canonical('some.other.tensor.weight') == 'some.other.tensor.weight'
