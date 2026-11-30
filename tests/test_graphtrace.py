"""discover-graph: residual writers found by tracing the computation graph, not by name.

Proof by planting: a random 2-block model is built with a known set of residual writers
(and look-alike non-writers), traced on CPU, and the writer set must equal the planted
set exactly. The same trace is then run through tiny random models of real transformers
classes (config only, no download) and reconciled against the real name registry.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
from torch import nn  # noqa: E402

from jdewitt import errors, graphtrace  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
H, FF, E, T, V = 16, 24, 4, 8, 32     # E and FF differ from H on purpose: width is part of the evidence


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(H))

    def forward(self, x):
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)) * self.weight


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.o_proj = (nn.Linear(H, H) for _ in range(4))

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (f(x).view(b, t, 2, H // 2).transpose(1, 2) for f in (self.q, self.k, self.v))
        w = torch.softmax(q @ k.transpose(-1, -2) / 2.0, dim=-1)
        return self.o_proj((w @ v).transpose(1, 2).reshape(b, t, H))


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.up, self.down = nn.Linear(H, FF), nn.Linear(FF, H)

    def forward(self, x):
        return self.down(torch.nn.functional.gelu(self.up(x)))


class Moe(nn.Module):
    """Dense-computed top-2 of 4 experts plus a sigmoid-gated shared expert."""
    def __init__(self):
        super().__init__()
        self.router, self.shared_gate = nn.Linear(H, E), nn.Linear(H, 1)
        self.experts = nn.ModuleList(nn.Linear(H, H) for _ in range(E))
        self.shared = nn.Linear(H, H)

    def forward(self, x):
        probs = torch.softmax(self.router(x), dim=-1)
        keep = probs >= probs.topk(2, dim=-1).values[..., -1:]
        weights = probs * keep
        routed = sum(weights[..., i:i + 1] * self.experts[i](x) for i in range(E))
        return routed + torch.sigmoid(self.shared_gate(x)) * self.shared(x)


class LearnedBias(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(H))

    def forward(self, x):
        return self.bias


class Block(nn.Module):
    def __init__(self, index, add_aux):
        super().__init__()
        self.index, self.add_aux = index, add_aux
        self.ln1, self.ln2 = Norm(), Norm()
        self.pre = nn.Linear(H, H)        # added into a NORMED COPY of the stream, not the stream
        self.attn = Attn()
        self.aux = nn.Linear(H, H)        # computed on the stream, output discarded
        if index == 0:
            self.mlp = Mlp()
            self.adapter = nn.Linear(H, H)  # scaled write: x + 0.5 * adapter(x)
        else:
            self.moe = Moe()
            self.pos_bias = LearnedBias()   # a parameter-only write

    def forward(self, x):
        h = self.ln1(x)
        h = h + self.pre(h)
        x = x + self.attn(h)
        dead = self.aux(x)
        if self.add_aux:
            x = x + dead
        h = self.ln2(x)
        if self.index == 0:
            x = x + self.mlp(h)
            x = x + 0.5 * self.adapter(x)
        else:
            x = x + self.moe(h)
            x = x + self.pos_bias(x)
        return x


class Planted(nn.Module):
    def __init__(self, add_aux=False):
        super().__init__()
        self.embed = nn.Embedding(V, H)
        self.blocks = nn.ModuleList(Block(i, add_aux) for i in range(2))
        self.final_norm = Norm()
        self.side = nn.Linear(H, H)       # added to the final-norm output, which is not the stream
        self.lm_head = nn.Linear(H, V)

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        y = self.final_norm(x)
        return self.lm_head(y + self.side(x))


PLANTED = {
    'blocks.0.attn.o_proj': 'attn', 'blocks.0.mlp.down': 'mlp', 'blocks.0.adapter': 'mlp',
    'blocks.1.attn.o_proj': 'attn', 'blocks.1.moe.experts.0': 'mlp', 'blocks.1.moe.experts.1': 'mlp',
    'blocks.1.moe.experts.2': 'mlp', 'blocks.1.moe.experts.3': 'mlp', 'blocks.1.moe.shared': 'shared-expert',
    'blocks.1.pos_bias': 'other',
}
NOT_WRITERS = ['blocks.0.pre', 'blocks.1.pre', 'blocks.0.aux', 'blocks.1.aux', 'side', 'lm_head', 'embed',
               'blocks.1.moe.router', 'blocks.1.moe.shared_gate', 'blocks.0.attn.q', 'blocks.0.attn.k',
               'blocks.0.attn.v', 'blocks.0.mlp.up', 'blocks.0.ln1', 'final_norm']


def probe(model, **extra):
    torch.manual_seed(0)
    return graphtrace.trace_model(model, args=(torch.randint(0, V, (1, T)),), **extra)


@pytest.fixture(scope='module')
def planted_report():
    torch.manual_seed(1)
    return probe(Planted())


def test_trace_finds_exactly_the_planted_writers(planted_report):
    found = {w['name']: w['kind'] for w in planted_report['writers']}
    assert found == PLANTED
    assert planted_report['counts']['unresolved'] == 0


def test_trace_ignores_look_alike_non_writers(planted_report):
    names = {w['name'] for w in planted_report['writers']}
    for name in NOT_WRITERS:
        assert name not in names, name
    # hidden-wide modules that ran but were not writers are accounted for, with a reason
    skipped = {row['name']: row['reason'] for row in planted_report['hidden_wide_non_writers']}
    assert skipped['blocks.0.aux'] == 'output never added to the stream'
    assert skipped['blocks.1.pre'] == 'output never added to the stream'
    assert skipped['blocks.0.attn'] == 'wrapper of a writer'
    assert skipped['blocks.0'] == skipped['blocks.1'] == 'carries the residual stream'
    assert skipped['embed'] == 'stream origin'
    assert 'blocks.1.moe.router' not in skipped      # E-wide, not stream-wide: not a candidate at all


def test_gates_are_reported_and_are_not_writers(planted_report):
    gates = {g['module']: g for g in planted_report['gates']}
    assert gates['blocks.1.moe.router']['kind'] == 'router' and gates['blocks.1.moe.router']['topk'] is True
    assert gates['blocks.1.moe.router']['width'] == E
    assert gates['blocks.1.moe.shared_gate']['kind'] == 'gate' and gates['blocks.1.moe.shared_gate']['width'] == 1
    writers = {w['name'] for w in planted_report['writers']}
    assert not writers & set(gates)


def test_writer_facts_shape_scale_and_wrappers(planted_report):
    by = {w['name']: w for w in planted_report['writers']}
    assert by['blocks.0.attn.o_proj']['shape'] == [[1, T, H]]
    assert by['blocks.0.attn.o_proj']['via'] == ['blocks.0.attn']
    assert by['blocks.0.attn.o_proj']['tensors'] == {'weight': [H, H], 'bias': [H]}
    assert by['blocks.0.adapter']['scaled'] is True and by['blocks.0.mlp.down']['scaled'] is False
    assert by['blocks.1.pos_bias']['shape'] == [[H]] and by['blocks.1.pos_bias']['terminal_op'] == 'leaf'
    assert by['blocks.1.moe.experts.0']['scaled'] is True
    assert [g['module'] for g in by['blocks.1.moe.experts.0']['gates']] == ['blocks.1.moe.router']
    assert [g['module'] for g in by['blocks.1.moe.shared']['gates']] == ['blocks.1.moe.shared_gate']
    assert by['blocks.1.moe.shared']['kind_basis'][0].startswith('same MoE group as a routed writer')
    assert [by[n]['layer'] for n in ('blocks.0.mlp.down', 'blocks.1.pos_bias')] == [0, 1]
    assert planted_report['stream']['origins'][0]['module'] == 'embed'


def test_trace_is_not_vacuous_a_planted_extra_write_is_found():
    """Falsification: the same non-writer, now added to the stream, must appear."""
    torch.manual_seed(1)
    report = probe(Planted(add_aux=True))
    found = {w['name'] for w in report['writers']}
    assert {'blocks.0.aux', 'blocks.1.aux'} <= found
    assert found - {'blocks.0.aux', 'blocks.1.aux'} == set(PLANTED)


def test_post_norm_write_is_flagged_not_linear():
    class PostNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed, self.proj, self.post = nn.Embedding(V, H), nn.Linear(H, H), Norm()

        def forward(self, ids):
            x = self.embed(ids)
            return x + self.post(self.proj(x))

    report = probe(PostNorm())
    (writer,) = report['writers']
    assert writer['name'] == 'proj' and writer['via'] == ['post']
    assert writer['renormalized'] is True and writer['linear_write'] is False


def test_no_stream_origin_is_a_typed_refusal():
    class NoEmbedding(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(3, 5)

        def forward(self, x):
            return self.fc(x)

    with pytest.raises(errors.GraphTraceRefused) as caught:
        graphtrace.trace_model(NoEmbedding(), args=(torch.randn(2, 3),))
    assert caught.value.code == 'GRAPH_TRACE_NO_STREAM' == errors.error_code(caught.value)


def test_model_state_is_restored():
    model = Planted().train()
    probe(model)
    assert model.training is True
    assert all(not m._forward_hooks for m in model.modules())


def test_residual_idioms_in_place_alpha_addcmul_sub():
    class Idioms(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(V, H)
            self.a, self.b, self.c, self.d, self.e = (nn.Linear(H, H) for _ in range(5))
            self.scale = nn.Parameter(torch.ones(H))

        def forward(self, ids):
            x = self.embed(ids) * 4.0                      # scalar multiply keeps the stream
            x.add_(self.a(x))                              # in-place add
            x = torch.add(x, self.b(x), alpha=0.5)
            x = torch.addcmul(x, self.c(x), self.scale)    # x + c(x) * scale
            x = x - self.d(x)
            _ = self.e(x)                                  # read, never written back
            return x

    report = probe(Idioms())
    assert {w['name'] for w in report['writers']} == {'a', 'b', 'c', 'd'}
    assert next(w for w in report['writers'] if w['name'] == 'c')['scaled'] is True
    assert report['stream']['write_events'] == 4 and report['unresolved'] == []


def test_write_assembled_through_in_place_slice_assignment_is_followed():
    """core[:, i] = f(x) bumps the base's version; the base must still lead back to the writes."""
    class Sliced(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed, self.mix, self.out = nn.Embedding(V, H), nn.Linear(H, H), nn.Linear(H, H)

        def forward(self, ids):
            x = self.embed(ids)
            core = torch.zeros_like(x)
            for i in range(x.shape[1]):
                core[:, i] = torch.cumsum(self.mix(x[:, i]), -1) + core[:, max(i - 1, 0)]   # a mixing op, only reachable through the base
            return x + self.out(core)

    report = probe(Sliced())
    (writer,) = report['writers']
    assert writer['name'] == 'out' and writer['linear_write'] is True and report['unresolved'] == []
    assert writer['kind'] == 'attn' and writer['kind_basis'] == ['cumsum in cone']


def test_no_op_view_does_not_cut_the_data_flow():
    """x.view(x.shape) has the key of x; the producer of x must survive it (parallel-residual GPT-NeoX)."""
    class Same(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed, self.proj = nn.Embedding(V, H), nn.Linear(H, H)

        def forward(self, ids):
            x = self.embed(ids)
            y = self.proj(x)
            return x + y.view(y.shape).contiguous()

    (writer,) = probe(Same())['writers']
    assert writer['name'] == 'proj' and writer['terminal_op'] == 'addmm'


def test_unexecuted_expert_is_reported_not_executed_not_as_a_non_writer():
    class Sparse(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed, self.router = nn.Embedding(V, H), nn.Linear(H, E)
            self.experts = nn.ModuleList(nn.Linear(H, H) for _ in range(E))

        def forward(self, ids):
            x = self.embed(ids)
            pick = self.router(x).argmax(-1)                    # top-1: one token reaches one expert
            out = torch.zeros_like(x)
            for i in pick.unique().tolist():
                mask = pick == i
                out[mask] = self.experts[i](x[mask])
            return x + out

    torch.manual_seed(0)
    model = Sparse()
    ids = torch.tensor([[3]])
    report = graphtrace.trace_model(model, args=(ids,))
    ran = {w['name'] for w in report['writers']}
    assert len(ran) == 1 and next(iter(ran)).startswith('experts.')
    declared = {f'experts.{i}': {'group': 'mlp', 'pattern': 'experts.*', 'param': None} for i in range(E)}
    out = graphtrace.reconcile(report['writers'], declared, set(report['executed_modules']))
    assert out['counts']['matched'] == 1 and out['counts']['registry_only'] == E - 1
    assert {r['reason'] for r in out['registry_only']} == {'not executed by the probe'}


# --- reconciliation ---------------------------------------------------------------

def test_reconcile_buckets_matched_registry_only_graph_only(planted_report):
    declared = {'blocks.0.attn.o_proj': {'group': 'attn', 'pattern': 'attn.o_proj', 'param': None},
                'blocks.0.mlp.down': {'group': 'attn', 'pattern': 'x', 'param': None},      # wrong group
                'blocks.0.mlp.up': {'group': 'mlp', 'pattern': 'mlp.up', 'param': None},    # ran, not a writer
                'blocks.9.ghost': {'group': 'mlp', 'pattern': 'ghost', 'param': None}}      # never ran
    executed = set(planted_report['executed_modules'])
    out = graphtrace.reconcile(planted_report['writers'], declared, executed, {'model_type': 'fixture'})
    assert [m['module'] for m in out['matched']] == ['blocks.0.attn.o_proj', 'blocks.0.mlp.down']
    reasons = {r['module']: r['reason'] for r in out['registry_only']}
    assert reasons == {'blocks.0.mlp.up': 'executed, output never added to the stream',
                       'blocks.9.ghost': 'not executed by the probe'}
    assert {g['module'] for g in out['graph_only']} == set(PLANTED) - {'blocks.0.attn.o_proj', 'blocks.0.mlp.down'}
    assert out['kind_disagreements'] == [{'module': 'blocks.0.mlp.down', 'registry_group': 'attn', 'graph_kind': 'mlp'}]
    assert out['counts'] == {'matched': 2, 'registry_only': 2, 'graph_only': 8, 'declared': 4, 'graph_writers': 10}


def tiny(model_type, **extra):
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.for_model(model_type, vocab_size=V * 4, hidden_size=32, intermediate_size=48,
                                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                  max_position_embeddings=64, moe_intermediate_size=24, num_experts=6,
                                  num_local_experts=6, num_experts_per_tok=2, shared_expert_intermediate_size=40,
                                  **extra)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config)


def hf_probe(model):
    ids = torch.randint(0, 128, (1, 64))
    return graphtrace.discover_graph(model, kwargs={'input_ids': ids, 'use_cache': False})


@pytest.mark.parametrize('model_type', ['qwen2', 'llama', 'gemma2'])
def test_real_dense_architectures_match_the_registry_exactly(model_type):
    pytest.importorskip('transformers')
    report = hf_probe(tiny(model_type))
    rec = report['reconciliation']
    assert rec['registry']['adapter'] and rec['registry']['strict'] == 'ok'
    assert rec['counts']['matched'] == 4 and not rec['registry_only'] and not rec['graph_only']
    assert {w['kind'] for w in report['writers']} == {'attn', 'mlp'}
    assert report['gates'] == []


def test_gemma_post_norm_writers_are_flagged_renormalized():
    pytest.importorskip('transformers')
    report = hf_probe(tiny('gemma2'))
    assert all(w['renormalized'] and not w['linear_write'] for w in report['writers'])
    assert all(len(w['via']) == 2 and 'layernorm' in w['via'][0] for w in report['writers'])


@pytest.mark.parametrize('implementation', ['eager', 'grouped_mm', 'batched_mm'])
def test_qwen2_moe_result_does_not_depend_on_the_experts_kernel(implementation):
    """Per-expert loop, grouped matmul and batched matmul are different graphs for the same writers."""
    pytest.importorskip('transformers')
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.for_model('qwen2_moe', vocab_size=128, hidden_size=32, intermediate_size=48,
                                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                  moe_intermediate_size=24, num_experts=6, num_experts_per_tok=2,
                                  shared_expert_intermediate_size=40)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config, experts_implementation=implementation)
    report = graphtrace.discover_graph(model, kwargs={'input_ids': torch.randint(0, 128, (1, 3)), 'use_cache': False})
    assert {w['kind'] for w in report['writers']} == {'attn', 'mlp', 'shared-expert'}
    assert report['reconciliation']['counts']['matched'] == 6
    assert not report['reconciliation']['registry_only'] and not report['reconciliation']['graph_only']


@pytest.mark.parametrize('model_type,names', [
    ('gpt_neox', {'attention.dense': 'attn', 'mlp.dense_4h_to_h': 'mlp'}),     # parallel residual, unregistered
    ('gpt2', {'attn.c_proj': 'attn', 'mlp.c_proj': 'mlp'}),                     # wte + wpe merge, Conv1D, unregistered
    ('qwen3_next', {'linear_attn.out_proj': 'attn', 'mlp.experts': 'mlp',         # hybrid linear attention + MoE
                    'mlp.shared_expert.down_proj': 'shared-expert'}),
    ('gpt_oss', {'self_attn.o_proj': 'attn', 'mlp.experts': 'mlp'})])
def test_other_real_architectures_by_structure(model_type, names):
    pytest.importorskip('transformers')
    report = hf_probe(tiny(model_type))
    found = {w['name'].split('.', 3)[-1]: w['kind'] for w in report['writers']}
    assert found == names
    assert report['unresolved'] == []
    assert len(report['stream']['origins']) in (1, 2)


def test_qwen2_moe_router_and_shared_expert_tensors():
    """The question this command exists for: do router / shared-expert tensors write the stream?"""
    pytest.importorskip('transformers')
    report = hf_probe(tiny('qwen2_moe'))
    rec = report['reconciliation']
    by = {w['name']: w for w in report['writers']}
    for layer in (0, 1):
        prefix = f'model.layers.{layer}.mlp'
        assert by[f'{prefix}.shared_expert.down_proj']['kind'] == 'shared-expert'
        assert by[f'{prefix}.experts']['kind'] == 'mlp' and by[f'{prefix}.experts']['gates'][0]['kind'] == 'router'
        assert f'{prefix}.gate' not in by and f'{prefix}.shared_expert_gate' not in by
        assert f'{prefix}.shared_expert.gate_proj' not in by
    assert {g['module'] for g in report['gates']} >= {'model.layers.1.mlp.gate', 'model.layers.1.mlp.shared_expert_gate'}
    assert rec['counts']['matched'] == 6 and not rec['registry_only'] and not rec['graph_only']
    assert not any(w['kind'] == 'router' for w in report['writers'])


def test_unregistered_architecture_is_all_graph_only():
    """mixtral has no registered layout: the registry sees nothing, the trace sees every writer."""
    pytest.importorskip('transformers')
    report = hf_probe(tiny('mixtral'))
    rec = report['reconciliation']
    assert rec['registry']['adapter'] is False and rec['counts']['declared'] == 0
    assert rec['counts']['graph_only'] == len(report['writers']) == 4
    assert {w['kind'] for w in report['writers']} == {'attn', 'mlp'}
    assert [g['kind'] for g in report['gates']] == ['router', 'router']


def test_registry_only_names_a_declared_projection_that_ran_but_never_wrote():
    """A registry entry for a projection that runs but never writes the stream is registry-only, executed."""
    pytest.importorskip('transformers')
    model = tiny('qwen2_moe')
    model.config.model_type = 'qwen2_moe'
    from jdewitt import architectures
    spec = dict(architectures.ARCHITECTURES['qwen2_moe'])
    spec['mlp'] = list(spec['mlp']) + ['mlp.shared_expert.up_proj']       # planted registry error
    old = architectures.ARCHITECTURES['qwen2_moe']
    architectures.ARCHITECTURES['qwen2_moe'] = spec
    try:
        from jdewitt import editor
        editor.ARCHITECTURES['qwen2_moe'] = spec
        report = graphtrace.discover_graph(model, kwargs={'input_ids': torch.randint(0, 128, (1, 64)), 'use_cache': False})
    finally:
        architectures.ARCHITECTURES['qwen2_moe'] = old
        editor.ARCHITECTURES['qwen2_moe'] = old
    only = {r['module']: r['reason'] for r in report['reconciliation']['registry_only']}
    assert only == {f'model.layers.{i}.mlp.shared_expert.up_proj': 'executed, output never added to the stream'
                    for i in (0, 1)}


# --- the extra is named when torch is missing -------------------------------------

def test_refuses_naming_the_extra_when_torch_is_missing(monkeypatch):
    real = graphtrace._spec
    monkeypatch.setattr(graphtrace, '_spec', lambda name: None if name == 'torch' else real(name))
    with pytest.raises(errors.GraphTraceRefused) as caught:
        graphtrace.require_runtime()
    assert caught.value.code == 'GRAPH_TRACE_EXTRA_MISSING' == errors.error_code(caught.value)
    assert "'fit' extra" in str(caught.value) and 'jdewitt[fit]' in str(caught.value) and 'torch' in str(caught.value)
    with pytest.raises(errors.GraphTraceRefused):
        graphtrace.trace_model(Planted(), args=(torch.randint(0, V, (1, T)),))
    with pytest.raises(errors.GraphTraceRefused):
        graphtrace.run_discover_graph('nowhere/none')


def run_cli(argv, hide=()):
    """The real CLI in a fresh interpreter; ``hide`` makes those imports fail like an uninstalled package."""
    code = ('import sys\n'
            + ''.join(f'sys.modules[{name!r}] = None\n' for name in hide)
            + f'sys.argv = {["jdewitt"] + list(argv)!r}\n'
              'from jdewitt.cli import main\nmain()\n')
    return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=ROOT,
                          env={'PATH': '/usr/bin'}, timeout=120)


def test_cli_without_torch_refuses_before_loading_anything():
    done = run_cli(['discover-graph', 'does/not-exist'], hide=('torch',))
    assert done.returncode == 1 and done.stdout == ''
    error = json.loads(done.stderr.strip().splitlines()[-1])['error']
    assert error['code'] == 'GRAPH_TRACE_EXTRA_MISSING' and error['command'] == 'discover-graph'
    assert "'fit' extra" in error['message'] and 'jdewitt[fit]' in error['message'] and 'torch' in error['message']


def test_an_empty_namespace_directory_named_torch_is_not_torch(tmp_path):
    """Seen on this host: ~/.local/.../torch survived as an empty directory. find_spec finds it, the
    import succeeds, torch.float32 raises AttributeError: a spec is not proof of a runtime."""
    (tmp_path / 'torch').mkdir()
    code = ('import sys\nsys.path.insert(0, %r)\nsys.argv = ["jdewitt", "discover-graph", "x/y"]\n'
            'from jdewitt.cli import main\nmain()\n' % str(tmp_path))
    # -S: no site-packages, so the only 'torch' on the path is the empty directory
    done = subprocess.run([sys.executable, '-S', '-c', code], capture_output=True, text=True, cwd=ROOT,
                          env={'PATH': '/usr/bin'}, timeout=120)
    assert done.returncode == 1 and 'AttributeError' not in done.stderr, done.stderr
    error = json.loads(done.stderr.strip().splitlines()[-1])['error']
    assert error['code'] == 'GRAPH_TRACE_EXTRA_MISSING' and 'empty namespace directory' in error['message']


def test_a_torch_that_cannot_be_imported_is_named_not_swallowed(monkeypatch):
    def broken(name):
        raise OSError('libtorch_cpu.so: cannot open shared object file')

    monkeypatch.setattr(graphtrace, '_import', broken)
    with pytest.raises(errors.GraphTraceRefused) as caught:
        graphtrace.require_runtime()
    assert 'installed but not importable (OSError: libtorch_cpu.so' in str(caught.value)
    assert 'jdewitt[fit]' in str(caught.value)


def test_help_and_commands_stay_torch_free():
    done = run_cli(['commands'], hide=('torch', 'transformers'))
    assert done.returncode == 0, done.stderr
    assert 'discover-graph' in [row['command'] for row in json.loads(done.stdout)['commands']]


def test_cli_end_to_end_on_a_saved_tiny_checkpoint(tmp_path):
    """discover-graph loads a model directory, traces it on CPU and writes the same report as --out."""
    pytest.importorskip('transformers')
    model = tiny('qwen2_moe')
    model.save_pretrained(tmp_path / 'ckpt')
    out = tmp_path / 'report.json'
    done = subprocess.run([sys.executable, '-c',
                           'import sys; from jdewitt.cli import main; main()', 'discover-graph',
                           str(tmp_path / 'ckpt'), '--tokens', '64', '--out', str(out)],
                          capture_output=True, text=True, timeout=300, cwd=ROOT,
                          env={'PATH': '/usr/bin', 'HF_HUB_OFFLINE': '1'})
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert json.loads(out.read_text()) == report
    assert report['schema'] == graphtrace.SCHEMA and report['model']['model_type'] == 'qwen2_moe'
    assert report['reconciliation']['counts']['matched'] == 6
    assert report['model']['probe_tokens'] == 64 and report['heuristic']['no_names']
