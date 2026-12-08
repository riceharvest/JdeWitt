# SPDX-License-Identifier: AGPL-3.0-or-later
"""Computation-graph discovery of residual-stream writers.

The layout registry (``registry/layouts/*.yaml``) names the projections that write
the residual stream per architecture. A name list cannot see an architecture it
has not been taught. This module asks the model instead: it runs ONE probe forward
pass with a forward hook on every module and a dispatch-level tape of every tensor
op, rebuilds the data flow, and reports which modules' outputs are added into the
residual stream. :func:`reconcile` then lines that set up against what the registry
declares for the same model.

Nothing here loads a model on its own account: :func:`trace_model` takes a module
and its probe inputs, :func:`run_discover_graph` is the CLI entry that loads one.
``torch`` / ``transformers`` are imported inside the functions that need them, so
building the CLI parser, ``commands`` and every GGUF path stay torch-free, and a
missing runtime is a typed refusal that names the ``fit`` extra
(:func:`require_runtime`).

THE HEURISTIC (stated exactly; ``HEURISTIC`` below is the same text and is copied
into every report)

Tape.   While the probe forward runs under a ``TorchDispatchMode`` every aten op is
        recorded with its input/output tensors. A tensor value is the vertex
        ``(data_ptr, shape, strides, dtype, _version)``, so an in-place op (``add_``, ``index_add_``) makes a new
        vertex. A forward hook on every module maps each tensor the module returns
        to the module's dotted name; when a wrapper returns its child's tensor
        unchanged both names map to that vertex and the innermost is the producer.
        A vertex is *param-derived* when every tensor input of the op that made it is
        a parameter, a buffer or itself param-derived (``W.t()``, ``1 + norm.weight``).

Stream. Seeds are the outputs of every ``nn.Embedding`` call (a model with none
        needs ``seeds=``). The stream is the set S of values reachable from a seed
        through shape-preserving unary ops (view/reshape/clone/dtype cast) and
        multiplication by a scalar. Walking the tape in execution order, an op
        ``add/add_/sub/sub_(x, b)`` or ``addcmul(x, t1, t2)`` with ``x`` in S, ``b``
        not in S and ``b.shape[-1] == x.shape[-1]`` is a *residual write event*; its
        result joins S. ``b`` is the *write operand*. An add of two seeds (GPT-2
        ``wte + wpe``) merges streams and is not a write.

Writer. The write operand is decomposed backwards:
          * additive ops (add, sub, sum, cat, stack, index_add, scatter_add, index_put)
            -> follow every float input of the stream width;
          * unary pass-through (views, casts, index/gather/slice, dropout, clone)
            -> follow input 0;
          * norm ops (layer_norm, rms_norm) -> follow input 0, flag ``renormalized``;
          * mul/div -> the inputs of stream width that are not param-derived are the
            *value* branches. One value branch -> follow it (``scaled``); the others
            are gate branches. A gate branch that reaches back to the value vertex
            is a normalisation (RMSNorm) -> ``renormalized``. Two value branches ->
            a nonlinear mix: stop, ``linear_write=false``;
          * a matmul-class op (mm, addmm, bmm, baddbmm, convolution, SDPA kernels),
            any other op (a nonlinearity), or a leaf -> BARRIER: stop.
        The *terminal writer* is the innermost hooked module whose output vertex was
        crossed on the path to the barrier; the modules crossed before it
        (``mlp``, ``experts``, a post-norm) are listed as ``via``. A writer is
        therefore a module whose own output is the (scaled / summed) thing added to
        the stream; a router logits tensor, a gate scalar or a read-only projection
        is not reached by this walk.

Kind.   Structural, in this order, each with its evidence in ``kind_basis``:
          router        its output is consumed by ``topk`` AND it is added to the stream;
          mlp (routed)  a gate branch of its path holds a ``topk``-fed module (the router);
          shared-expert it sits in the same MoE group (same outermost add operand) as a
                        routed writer and has no router on its path;
          attn          the cone behind its barrier (back to the stream read) holds a
                        token-mixing op: an SDPA kernel, a matmul whose operands are both
                        activations, a convolution or a cumulative scan;
          mlp           the cone holds a matmul with a parameter and no mixing op;
          other         no matmul at all (a learned bias, a constant, an unknown module).
        No module name is consulted. Gate modules (router logits, shared-expert gate)
        are reported in ``gates`` with their width and whether a ``topk`` follows them.

Limits. A module that the probe never executes cannot be seen (an unrouted expert);
        ``reconcile`` says ``not_executed`` for those, not ``not_a_writer``. Several
        parallel streams (hyper-connections) and a write arriving through an op not
        listed above surface as ``unresolved`` writes, never as silent matches.
"""
from __future__ import annotations

import importlib.util
from collections import OrderedDict, defaultdict, deque

SCHEMA = 'jdewitt-graph-trace-v1'
FIT_EXTRA = 'fit'
INSTALL_HINT = 'pip install "jdewitt[fit]"'
KINDS = ('attn', 'mlp', 'router', 'shared-expert', 'other')
CONE_LIMIT = 6000
STEP_LIMIT = 50000

HEURISTIC = {
    'version': 1,
    'tape': 'forward hook on every module + TorchDispatchMode tape of every aten op; a value is (data_ptr, shape, strides, dtype, _version)',
    'stream': ('seeds = nn.Embedding outputs; S = values reachable from a seed through shape-preserving views/casts '
               'and scalar multiplies; a residual write event is add/add_/sub/sub_(x, b) or addcmul(x, t1, t2) '
               'with x in S, b not in S and b.shape[-1] == x.shape[-1]'),
    'writer': ('walk the write operand backwards through additive ops, unary pass-throughs, norms and mul/div '
               '(one value branch) until a barrier (matmul-class op, other op, leaf); the terminal writer is the '
               'innermost hooked module whose output vertex was crossed on the way'),
    'kind': ('router: output feeds topk and is added; routed mlp: a topk-fed gate module sits on a gate branch; '
             'shared-expert: same MoE group as a routed writer, no router on its path; attn: token-mixing op '
             '(SDPA, activation x activation matmul, convolution, cumsum) in the cone back to the stream read; '
             'mlp: parameter matmul, no mixing op; other: no matmul'),
    'no_names': 'no module or parameter name is consulted by the trace',
}

# aten base names (overload stripped)
_VIEWS = {'view', '_unsafe_view', 'reshape', '_reshape_alias', 'clone', 'contiguous', 'detach', 'alias',
          '_to_copy', 'to', 'type_as', 'lift_fresh_copy', 'copy', 'expand', 'as_strided'}
_STREAM_PRESERVING = {'view', '_unsafe_view', 'reshape', '_reshape_alias', 'clone', 'contiguous', 'detach',
                      'alias', '_to_copy', 'to', 'type_as', 'lift_fresh_copy', 'copy'}
_PASS = _VIEWS | {'t', 'transpose', 'permute', 'squeeze', 'unsqueeze', 'flatten', 'unflatten', 'slice',
                  'select', 'narrow', 'index', 'index_select', 'gather', 'take', 'take_along_dim', 'neg',
                  'native_dropout', 'dropout', 'split', 'split_with_sizes', 'chunk', 'unbind', 'repeat',
                  'repeat_interleave', 'masked_fill', 'convert_element_type', 'select_scatter', 'slice_scatter',
                  'where'}
_PASS_FROM_INPUT = {'copy_': 1, 'where': 1}
_ADDITIVE = {'add', 'add_', 'sub', 'sub_', 'sum', 'cat', 'stack', 'index_add', 'index_add_', 'scatter_add',
             'scatter_add_', 'index_put', 'index_put_', 'mean', 'inplace_merge'}
_CONSTANT = {'zeros', 'zeros_like', 'new_zeros', 'empty', 'empty_like', 'new_empty', 'full', 'full_like', 'fill_',
             'zero_', 'ones_like', 'new_ones', 'arange'}
_NORMS = {'native_layer_norm', 'layer_norm', 'rms_norm', '_fused_rms_norm', 'native_group_norm'}
_MUL = {'mul', 'mul_', 'div', 'div_', 'true_divide'}
_MATMUL = {'mm', 'addmm', 'bmm', 'baddbmm', 'matmul', 'linear', 'einsum', '_grouped_mm', 'grouped_mm',
           'convolution', 'conv1d', 'conv2d', 'addbmm', 'mv', 'dot', 'outer', '_int_mm'}
_SDPA_PREFIXES = ('_scaled_dot_product', 'scaled_dot_product', '_flash_attention', '_efficient_attention',
                  '_fused_sdp', '_scaled_mm')
_MIXING = {'convolution', 'conv1d', 'conv2d', 'cumsum', 'cumprod', 'logcumsumexp'}
_ADD_EVENT = {'add', 'add_', 'sub', 'sub_'}


def _spec(name):
    """``importlib.util.find_spec`` behind one seam, so an absent runtime is testable."""
    try:
        return importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None


def _import(name):
    """``importlib.import_module`` behind one seam, so a broken install is testable."""
    return importlib.import_module(name)


def _problem(name):
    """Why ``name`` is unusable, or None. A bare directory named ``torch`` on sys.path is a
    namespace package: ``find_spec`` finds it, ``import torch`` succeeds, and ``torch.float32``
    is missing. Seen on this host (an emptied ~/.local site-packages), so a spec is not enough."""
    spec = _spec(name)
    if spec is None:
        return 'not installed'
    if spec.loader is None or spec.origin in (None, 'namespace'):
        where = list(spec.submodule_search_locations or [])
        return f'found only as an empty namespace directory {where}, not a package'
    try:
        module = _import(name)
    except Exception as error:   # a broken wheel can fail with anything
        return f'installed but not importable ({type(error).__name__}: {error})'
    marker = {'torch': 'Tensor', 'transformers': 'AutoConfig'}[name]
    if not hasattr(module, marker):
        return f'imported but has no {marker!r}: not the real package'
    return None


def require_runtime(need_transformers=False):
    """Refuse, naming the extra, when torch (or transformers for the CLI path) is not usable.

    Runs before any model is touched, on the first line of the command."""
    needed = ['torch'] + (['transformers'] if need_transformers else [])
    problems = {name: _problem(name) for name in needed}
    problems = {name: why for name, why in problems.items() if why}
    if problems:
        from .errors import GraphTraceRefused
        listing = '; '.join(f'{name}: {why}' for name, why in problems.items())
        raise GraphTraceRefused(
            'GRAPH_TRACE_EXTRA_MISSING',
            f'discover-graph needs the {FIT_EXTRA!r} extra and it is not usable here ({listing}). '
            f'Nothing was loaded. Install it with {INSTALL_HINT} in the interpreter that runs this command; '
            f'the GGUF edit/route/bank paths do not need it.')


# --------------------------------------------------------------------------- tape

def _base(func):
    packet = getattr(func, 'overloadpacket', None)
    return getattr(packet, '__name__', None) or str(func).split('.')[1]


class _Op:
    __slots__ = ('index', 'name', 'ins', 'outs', 'scalar_ins')

    def __init__(self, index, name, ins, outs, scalar_ins):
        self.index, self.name, self.ins, self.outs, self.scalar_ins = index, name, ins, outs, scalar_ins


class _Vertex:
    __slots__ = ('shape', 'dtype', 'producer', 'param_derived')

    def __init__(self, shape, dtype, producer, param_derived):
        self.shape, self.dtype, self.producer, self.param_derived = shape, dtype, producer, param_derived


class Tape:
    """Ops, vertices and module-output ownership of one probe forward pass."""

    def __init__(self):
        self.ops = []
        self.vertices = {}
        self.producers = defaultdict(list)    # vertex key -> module names, innermost first
        self.calls = defaultdict(int)         # module name -> call count
        self.out_shapes = defaultdict(list)   # module name -> distinct output shapes
        self.keep = []                        # strong refs: ids must not be recycled during the pass
        self.param_ids = set()
        self.param_ptrs = set()
        self.writes = defaultdict(dict)       # storage address -> {version after an in-place op: vertex key written}
        self.consumers = defaultdict(list)

    def vertex(self, tensor):
        key = tensor_key(tensor)
        if key not in self.vertices:
            leaf = (id(tensor) in self.param_ids or isinstance(tensor, _param_class())
                    or (tensor.numel() > 0 and tensor.data_ptr() in self.param_ptrs))
            self.vertices[key] = _Vertex(tuple(tensor.shape), str(tensor.dtype), None, leaf)
            self.keep.append(tensor)
            if not leaf and tensor.numel() > 0:
                self._link_inplace(key, tensor)
        return key

    def _link_inplace(self, key, tensor):
        """A tensor first seen at a version produced by in-place writes through *other* views.

        ``core[:, i] = x`` bumps the base's version but the base tensor is never an op output. The
        base at version v is rebuilt as ``inplace_merge(write_v, base_{v-1})`` down to the first
        version that has a recorded producer, so the data flow through the slices is not lost."""
        writes = self.writes.get(tensor.untyped_storage().data_ptr())
        if not writes:
            return
        pending = [key]
        while pending:
            k = pending.pop()
            written = writes.get(k[-1])
            if written is None or written == k:
                continue
            prev = k[:-1] + (k[-1] - 1,)
            ins = [written, prev]
            if prev not in self.vertices:
                shape = self.vertices[k]
                self.vertices[prev] = _Vertex(shape.shape, shape.dtype, None, False)
                pending.append(prev)
            self.vertices[k].producer = _Op(-1, 'inplace_merge', ins, [k], [])


def tensor_key(tensor, bump=0):
    """Identity of a tensor *value*: storage address, view geometry, dtype and in-place version.

    ``id(tensor)`` is not usable: a dispatch hook can hand back a re-wrapped Python object for the
    same TensorImpl (seen on ``t()``). Two tensors with this same key are the same values."""
    version = tensor._version + bump
    if tensor.numel() == 0:
        return (id(tensor), tuple(tensor.shape), str(tensor.dtype), version)
    return (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype), version)


_PARAM_CLASS = None


def _param_class():
    global _PARAM_CLASS
    if _PARAM_CLASS is None:
        import torch
        _PARAM_CLASS = torch.nn.Parameter
    return _PARAM_CLASS


def _flatten_tensors(value, out=None, depth=0):
    import torch
    out = [] if out is None else out
    if isinstance(value, torch.Tensor):
        out.append(value)
    elif depth < 4 and isinstance(value, (list, tuple)):
        for item in value:
            _flatten_tensors(item, out, depth + 1)
    elif depth < 4 and isinstance(value, dict):
        for item in value.values():
            _flatten_tensors(item, out, depth + 1)
    return out


def _make_mode(tape):
    from torch.utils._python_dispatch import TorchDispatchMode

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            flat_in = _flatten_tensors(list(args) + list(kwargs.values()))
            ins = [tape.vertex(t) for t in flat_in]
            scalar_ins = [a for a in list(args) + list(kwargs.values())
                          if isinstance(a, (int, float)) and not isinstance(a, bool)]
            result = func(*args, **kwargs)
            flat_out = _flatten_tensors(result)
            derived = bool(ins) and all(tape.vertices[k].param_derived for k in ins)
            op = _Op(len(tape.ops), _base(func), ins, [], scalar_ins)
            inplace = op.name.endswith('_') and not op.name.startswith('_')
            for tensor in flat_out:
                key = tensor_key(tensor, int(inplace))
                if key not in tape.vertices:      # a no-op view/alias has the key of its input: same value
                    tape.vertices[key] = _Vertex(tuple(tensor.shape), str(tensor.dtype), op, derived)
                    tape.keep.append(tensor)
                op.outs.append(key)
                if inplace and tensor.numel() > 0:
                    tape.writes[tensor.untyped_storage().data_ptr()][key[-1]] = key
            for key in ins:
                tape.consumers[key].append(op.index)
            tape.ops.append(op)
            return result

    return Recorder()


# --------------------------------------------------------------------------- stream + writers

class _Event:
    __slots__ = ('op', 'stream', 'write_keys', 'mul_pair', 'x', 'result')

    def __init__(self, op, stream, write_keys, mul_pair, x, result):
        self.op, self.stream, self.write_keys, self.mul_pair, self.x, self.result = (
            op, stream, write_keys, mul_pair, x, result)


def _is_float(dtype):
    return 'float' in dtype or 'bfloat' in dtype


def _stream_events(tape, seeds):
    """The residual write events, in execution order, plus the stream membership map."""
    member = {}
    for sid, key in enumerate(seeds):
        member[key] = sid
    merges, events = [], []
    for op in tape.ops:
        name = op.name
        tin = op.ins
        if name in _STREAM_PRESERVING and tin and tin[0] in member and op.outs:
            for out in op.outs:
                member[out] = member[tin[0]]
            continue
        if name in ('mul', 'mul_', 'div', 'div_') and tin and tin[0] in member and op.outs:
            others = [k for k in tin[1:]]
            if not others or all(_numel(tape.vertices[k].shape) == 1 for k in others):
                member[op.outs[0]] = member[tin[0]]
                continue
        if name in _ADD_EVENT and len(tin) == 2 and op.outs:
            x, b = tin
            for a, c in ((x, b), (b, x)) if name in ('add', 'add_') else ((x, b),):
                if a in member and c not in member:
                    va, vc = tape.vertices[a], tape.vertices[c]
                    if va.shape and vc.shape and va.shape[-1] == vc.shape[-1] and _is_float(vc.dtype):
                        member[op.outs[0]] = member[a]
                        events.append(_Event(op, member[a], [c], None, a, op.outs[0]))
                        break
                elif a in member and c in member and member[a] != member[c]:
                    member[op.outs[0]] = member[a]
                    merges.append({'op': op.index, 'streams': sorted({member[a], member[c]})})
                    break
            continue
        if name == 'addcmul' and len(tin) == 3 and tin[0] in member and op.outs:
            member[op.outs[0]] = member[tin[0]]
            events.append(_Event(op, member[tin[0]], [], (tin[1], tin[2]), tin[0], op.outs[0]))
    return events, member, merges


def _numel(shape):
    n = 1
    for dim in shape:
        n *= dim
    return n


class _Terminal:
    __slots__ = ('module', 'via', 'op', 'key', 'scaled', 'renormalized', 'linear', 'gates', 'mix', 'event')

    def __init__(self, module, via, op, key, scaled, renormalized, linear, gates, mix, event):
        self.module, self.via, self.op, self.key = module, via, op, key
        self.scaled, self.renormalized, self.linear, self.gates, self.mix = scaled, renormalized, linear, gates, mix
        self.event = event


def _decompose(tape, start_keys, width, event_index, member):
    """Terminal writers behind one write operand (or mul pair); see the module docstring."""
    terminals, unresolved = [], []
    steps = 0
    stack = [(key, (), False, False, ()) for key in start_keys]
    seen = set()
    while stack:
        key, path, scaled, renorm, gates = stack.pop()
        steps += 1
        if steps > STEP_LIMIT:
            unresolved.append({'reason': 'step limit', 'event': event_index})
            break
        vertex = tape.vertices[key]
        mods = list(reversed(tape.producers.get(key, [])))
        for name in mods:
            if not path or path[-1] != name:
                path = path + (name,)
        op = vertex.producer

        def finish(op_name, linear, mix=False, g=gates, sc=scaled, rn=renorm):
            terminals.append(_Terminal(path[-1] if path else None, path[:-1], op_name, key, sc, rn, linear,
                                       g, mix, event_index))

        if op is None:
            finish('leaf', False)
            continue
        name = op.name
        if name in _CONSTANT:
            continue                      # an accumulator's zeros: contributes nothing
        if name in _MATMUL or name.startswith(_SDPA_PREFIXES):
            finish(name, True)
        elif name in _PASS:
            index = _PASS_FROM_INPUT.get(name, 0)
            if len(op.ins) > index:
                stack.append((op.ins[index], path, scaled, renorm, gates))
            else:
                finish(name, False)
        elif name in _NORMS:
            stack.append((op.ins[0], path, scaled, True, gates))
        elif name in _ADDITIVE:
            follow = [k for k in op.ins if _is_float(tape.vertices[k].dtype) and tape.vertices[k].shape
                      and tape.vertices[k].shape[-1] == width and not tape.vertices[k].param_derived]
            if not follow:
                follow = [k for k in op.ins if _is_float(tape.vertices[k].dtype) and tape.vertices[k].shape
                          and tape.vertices[k].shape[-1] == width]
            if not follow:
                finish(name, False)
            for k in follow:
                if (k, path) not in seen:
                    seen.add((k, path))
                    stack.append((k, path, scaled, renorm, gates))
        elif name in _MUL:
            _walk_mul(tape, op.ins[:2], width, path, scaled, renorm, gates, stack, finish, member)
        else:
            finish(name, False)
    return terminals, unresolved


def _walk_mul(tape, ins, width, path, scaled, renorm, gates, stack, finish, member):
    value, gate_side = [], []
    for k in ins:
        v = tape.vertices[k]
        if v.param_derived:
            continue
        if v.shape and v.shape[-1] == width and _is_float(v.dtype) and _numel(v.shape) > 1:
            value.append(k)
        else:
            gate_side.append(k)
    if not value:
        finish('mul', False)
        return
    if len(value) > 1:
        finish('mul(act*act)', False, mix=True)
        return
    new_gates, new_renorm = list(gates), renorm
    for g in gate_side:
        info = _probe_gate(tape, g, value[0], width, member)
        new_renorm = new_renorm or info['self_gated']
        new_gates.extend(info['gates'])
    stack.append((value[0], path, True, new_renorm, tuple(new_gates)))


def _probe_gate(tape, start, value_key, width, member, limit=400):
    """Unrestricted backward BFS from a gate-side operand.

    Returns the first non-stream-width hooked-module outputs it meets (router logits, a
    shared-expert gate), whether a ``topk`` lies behind the gate, and whether the branch
    leads back to the value operand (a normalisation scale)."""
    gates, ops_seen = [], set()
    self_gated = False
    queue, visited = deque([start]), {start}
    while queue and len(visited) < limit:
        key = queue.popleft()
        if key == value_key:
            self_gated = True
            continue
        if key in member:
            continue
        mods = tape.producers.get(key)
        vertex = tape.vertices[key]
        if mods and vertex.shape and vertex.shape[-1] != width:
            gates.append({'module': mods[0], 'width': int(vertex.shape[-1]), 'key': key})
        op = vertex.producer
        if op is None:
            continue
        ops_seen.add(op.name)
        for k in op.ins:
            if k not in visited:
                visited.add(k)
                queue.append(k)
    has_topk = 'topk' in ops_seen
    unique = OrderedDict()
    for g in gates:
        unique.setdefault(g['module'], g)
    out = [{'module': g['module'], 'width': g['width'], 'topk': has_topk,
            'kind': 'router' if has_topk and g['width'] > 1 else 'gate'} for g in unique.values()]
    return {'gates': out, 'self_gated': self_gated}


def _cone(tape, key, member, limit=CONE_LIMIT):
    """Ops behind a vertex back to the stream read: (op names, has act*act matmul, has param matmul)."""
    names, act_act, param_mm = set(), False, False
    queue, visited = deque([key]), {key}
    while queue and len(visited) < limit:
        k = queue.popleft()
        if k in member and k != key:
            continue
        op = tape.vertices[k].producer
        if op is None:
            continue
        names.add(op.name)
        if op.name in _MATMUL and op.name not in ('convolution', 'conv1d', 'conv2d') and len(op.ins) >= 2:
            derived = [tape.vertices[i].param_derived for i in op.ins[:3] if _numel(tape.vertices[i].shape) > 1]
            if derived and all(not d for d in derived[-2:]) and len(derived) >= 2:
                act_act = True
            if any(derived):
                param_mm = True
        elif op.name in _MATMUL:
            param_mm = True
        for i in op.ins:
            if i not in visited:
                visited.add(i)
                queue.append(i)
    return names, act_act, param_mm


def _feeds_topk(tape, key, hops=4):
    frontier = {key}
    for _ in range(hops):
        nxt = set()
        for k in frontier:
            for index in tape.consumers.get(k, ()):
                op = tape.ops[index]
                if op.name == 'topk':
                    return True
                if op.name in _PASS or op.name in ('softmax', '_softmax', 'sigmoid', '_to_copy'):
                    nxt.update(op.outs)
        frontier = nxt
        if not frontier:
            break
    return False


# --------------------------------------------------------------------------- the trace

def _layer_index(model):
    """Dotted prefix -> block index: the shortest prefix whose parent is an ``nn.ModuleList``."""
    import torch
    layers = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList):
            for index in range(len(module)):
                layers[f'{name}.{index}' if name else str(index)] = (name, index)
    return layers


def _layer_of(name, layers):
    parts = name.split('.')
    for i in range(1, len(parts) + 1):
        prefix = '.'.join(parts[:i])
        if prefix in layers:
            return prefix, layers[prefix][1]
    return None, None


def trace_model(model, args=(), kwargs=None, seeds=None, hidden=None, max_writers=100000):
    """Run one probe forward and return the writer report (a JSON-safe dict).

    ``seeds`` is a list of module names whose outputs start the stream (default: every
    ``nn.Embedding`` that ran). ``hidden`` only names the width when no seed ran.
    """
    require_runtime()
    import torch
    kwargs = kwargs or {}
    tape = Tape()
    tensors = list(model.parameters()) + list(model.buffers())
    tape.param_ids = {id(p) for p in tensors}
    tape.param_ptrs = {p.data_ptr() for p in tensors if p.numel() > 0}
    names = {}
    handles = []
    for name, module in model.named_modules():
        label = name or '<root>'
        names[id(module)] = label

        def hook(mod, inputs, output, label=label):
            tape.calls[label] += 1
            for tensor in _flatten_tensors(output):
                key = tape.vertex(tensor)
                if label not in tape.producers[key]:
                    tape.producers[key].append(label)
                shape = list(tensor.shape)
                if shape not in tape.out_shapes[label]:
                    tape.out_shapes[label].append(shape)
        handles.append(module.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), _make_mode(tape):
            model(*args, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    modules = dict(model.named_modules())
    modules['<root>'] = model

    if seeds is None:
        seed_names = [n for n, m in modules.items() if isinstance(m, torch.nn.Embedding) and tape.calls.get(n or '<root>')]
    else:
        seed_names = list(seeds)
    seed_keys, seed_info = [], []
    for key, owners in tape.producers.items():
        if any(o in seed_names for o in owners):
            v = tape.vertices[key]
            if _is_float(v.dtype) and len(v.shape) >= 2:
                seed_keys.append(key)
                seed_info.append({'module': next(o for o in owners if o in seed_names), 'shape': list(v.shape)})
    if not seed_keys and hidden:
        for key, owners in tape.producers.items():
            v = tape.vertices[key]
            if v.shape and v.shape[-1] == hidden and _is_float(v.dtype):
                seed_keys.append(key)
                seed_info.append({'module': owners[0], 'shape': list(v.shape), 'fallback': 'first hidden-wide output'})
                break
    if not seed_keys:
        from .errors import GraphTraceRefused
        raise GraphTraceRefused('GRAPH_TRACE_NO_STREAM',
                                'no residual stream origin: no nn.Embedding ran and no hidden-wide module output '
                                'was found; pass seeds=[module names] (or --hidden) to name where the stream starts')
    events, member, merges = _stream_events(tape, seed_keys)
    layers = _layer_index(model)

    records = OrderedDict()
    unresolved = []
    for number, event in enumerate(events):
        width = tape.vertices[event.result].shape[-1]
        if event.mul_pair:                       # addcmul(x, t1, t2): the write is t1 * t2
            terms, unres = _decompose_mul(tape, event.mul_pair, width, number, member)
        else:
            terms, unres = _decompose(tape, event.write_keys, width, number, member)
        unresolved.extend(unres)
        for t in terms:
            if t.module is None:
                unresolved.append({'event': number, 'op': event.op.name, 'reason': f'write ends at {t.op} with no hooked module'})
                continue
            rec = records.setdefault(t.module, {'terms': [], 'events': set()})
            rec['terms'].append(t)
            rec['events'].add(number)

    # groups: outermost add operand module of each event path
    group_of = {}
    for name, rec in records.items():
        t = rec['terms'][0]
        outer = (t.via[0] if t.via else name)
        group_of[name] = outer
    routed = {}
    for name, rec in records.items():
        gates = [g for t in rec['terms'] for g in t.gates]
        routed[name] = any(g['kind'] == 'router' for g in gates)
    group_routed = defaultdict(bool)
    for name in records:
        group_routed[group_of[name]] = group_routed[group_of[name]] or routed[name]

    writers, gate_table = [], OrderedDict()
    for name, rec in records.items():
        every = rec['terms']
        terms = [tt for tt in every if tt.op != 'leaf'] or every
        t = terms[0]
        module = modules.get(name)
        basis = []
        names_cone, act_act, param_mm = _cone(tape, t.key, member)
        sdpa = any(n.startswith(_SDPA_PREFIXES) for n in names_cone)
        mixing = sorted(n for n in names_cone if n in _MIXING)
        gates = []
        for term in every:
            for g in term.gates:
                if g not in gates:
                    gates.append(g)
        for g in gates:
            row = gate_table.setdefault(g['module'], {'module': g['module'], 'width': g['width'], 'topk': g['topk'],
                                                      'kind': g['kind'], 'gates': []})
            if name not in row['gates']:
                row['gates'].append(name)
        is_router_out = any(_feeds_topk(tape, tt.key) for tt in terms)
        if is_router_out:
            kind, basis = 'router', ['output feeds topk and is added to the stream']
        elif routed[name]:
            kind, basis = 'mlp', ['a topk-fed router gates this path (routed expert)']
        elif group_routed[group_of[name]]:
            kind, basis = 'shared-expert', [f'same MoE group as a routed writer ({group_of[name]}); no router on its path']
        elif sdpa or act_act or mixing:
            kind = 'attn'
            basis = (['SDPA kernel in cone'] if sdpa else []) + (['activation x activation matmul in cone'] if act_act else []) \
                + [f'{m} in cone' for m in mixing]
        elif param_mm:
            kind, basis = 'mlp', ['parameter matmul, no token-mixing op in cone']
        else:
            kind, basis = 'other', ['no matmul behind the write']
        prefix, index = _layer_of(name, layers)
        params = OrderedDict((p, list(w.shape)) for p, w in (module.named_parameters(recurse=False) if module is not None else []))
        writers.append(OrderedDict([
            ('name', name), ('class', type(module).__name__ if module is not None else None), ('kind', kind),
            ('kind_basis', basis), ('layer', index), ('block', prefix),
            ('shape', tape.out_shapes.get(name, [])), ('tensors', params),
            ('terminal_op', t.op), ('linear_write', all(tt.linear and not tt.renormalized and not tt.mix for tt in terms)),
            ('scaled', any(tt.scaled for tt in terms)), ('renormalized', any(tt.renormalized for tt in terms)),
            ('via', list(t.via)), ('gates', [{k: v for k, v in g.items()} for g in gates]),
            ('stream', None), ('write_events', len(rec['events'])), ('first_event', min(rec['events'])),
            ('calls', tape.calls.get(name, 0))]))
    for w in writers:
        w['stream'] = None
    stream_of = {}
    for number, event in enumerate(events):
        stream_of[number] = event.stream
    for w in writers:
        rec = records[w['name']]
        w['stream'] = stream_of[min(rec['events'])]
    writers.sort(key=lambda w: (w['first_event'], w['name']))
    writer_names = {w['name'] for w in writers}
    via_names = {v for w in writers for v in w['via']}
    gate_names = set(gate_table)

    hidden_widths = {int(tape.vertices[events[0].result].shape[-1])} if events else set()
    carriers = {owner for key, owners in tape.producers.items() if key in member for owner in owners}
    origin_names = {row['module'] for row in seed_info}
    non_writers = []
    for name in sorted(tape.calls):
        if name in writer_names:
            continue
        shapes = tape.out_shapes.get(name, [])
        if not any(s and s[-1] in hidden_widths for s in shapes):
            continue
        reason = ('wrapper of a writer' if name in via_names else
                  'gate module' if name in gate_names else
                  'stream origin' if name in origin_names else
                  'carries the residual stream' if name in carriers else 'output never added to the stream')
        non_writers.append({'name': name, 'class': type(modules.get(name)).__name__, 'reason': reason})
    return OrderedDict([
        ('schema', SCHEMA), ('heuristic', HEURISTIC),
        ('stream', OrderedDict([('origins', seed_info), ('hidden', sorted(hidden_widths)), ('write_events', len(events)),
                                ('merges', merges), ('ops_traced', len(tape.ops))])),
        ('writers', writers), ('gates', list(gate_table.values())),
        ('hidden_wide_non_writers', non_writers), ('unresolved', unresolved),
        ('counts', OrderedDict([('writers', len(writers)),
                                ('by_kind', {k: sum(1 for w in writers if w['kind'] == k) for k in KINDS}),
                                ('gates', len(gate_table)), ('unresolved', len(unresolved)),
                                ('modules_executed', len(tape.calls))])),
        ('executed_modules', sorted(tape.calls))])


def _decompose_mul(tape, pair, width, number, member):
    """Terminal writers behind ``t1 * t2`` (the write of an ``addcmul``): the mul rule, then the walk."""
    stack, finished = [], []

    def finish(op_name, linear, mix=False):
        finished.append(_Terminal(None, (), op_name, pair[0], True, False, linear, (), mix, number))

    _walk_mul(tape, list(pair), width, (), False, False, (), stack, finish, member)
    terminals, unresolved = list(finished), []
    for key, _path, _scaled, renorm, gates in stack:
        sub, unres = _decompose(tape, [key], width, number, member)
        unresolved.extend(unres)
        for t in sub:
            t.gates = tuple(t.gates) + tuple(gates)
            t.scaled, t.renormalized = True, t.renormalized or renorm
            terminals.append(t)
    return terminals, unresolved


# --------------------------------------------------------------------------- registry reconciliation

def declared_writers(model):
    """Writers the name registry declares for ``model``: ``{module path: {...}}``.

    Tolerant expansion of ``ARCHITECTURES[model_type]``: where :func:`editor.discover_targets`
    raises on a layer with no match, this records what matched and which patterns matched
    nothing anywhere. A parameter target (fused experts) is reported under its owning module."""
    import torch
    from .editor import ARCHITECTURES, expand_path, get_path, target_groups
    model_type = getattr(getattr(model, 'config', None), 'model_type', None)
    status = OrderedDict([('model_type', model_type)])
    if model_type not in ARCHITECTURES:
        status.update(adapter=False, strict='no adapter')
        return {}, status
    spec = ARCHITECTURES[model_type]
    layers, layers_path = None, None
    for candidate in spec['layers']:
        try:
            layers, layers_path = get_path(model, candidate), candidate
            break
        except (AttributeError, IndexError, TypeError):
            continue
    status.update(adapter=True, layers_path=layers_path)
    if layers is None:
        status['strict'] = 'layer path does not resolve'
        return {}, status
    declared, matched_patterns = OrderedDict(), set()
    for index, layer in enumerate(layers):
        for group, component, side, patterns in target_groups(spec, 'writeback'):
            for pattern in patterns:
                try:
                    found = expand_path(layer, pattern.split('.'))
                except ValueError:
                    continue
                for path, module in found:
                    if not isinstance(module, torch.nn.Module) and not isinstance(module, torch.nn.Parameter):
                        continue
                    if (isinstance(module, torch.nn.Module) and not isinstance(module, torch.nn.Linear)
                            and isinstance(getattr(module, 'linear', None), torch.nn.Linear)):
                        path += '.linear'
                    full = f'{layers_path}.{index}.{path}'
                    owner, param = full, None
                    if isinstance(module, torch.nn.Parameter):
                        owner, param = full.rsplit('.', 1)[0], full.rsplit('.', 1)[1]
                    declared.setdefault(owner, {'group': group, 'pattern': pattern, 'param': param})
                    matched_patterns.add((group, pattern))
    unmatched = [pattern for group, _c, _s, patterns in target_groups(spec, 'writeback')
                 for pattern in patterns if (group, pattern) not in matched_patterns]
    status['unmatched_patterns'] = unmatched
    try:
        from .editor import discover_targets
        discover_targets(model, 'writeback')
        status['strict'] = 'ok'
    except (ValueError, AttributeError) as error:
        status['strict'] = f'refuses: {error}'
    return declared, status


_COMPATIBLE = {'attn': {'attn'}, 'mlp': {'mlp', 'shared-expert', 'router'}}


def reconcile(writers, declared, executed, status=None):
    """matched / registry-only / graph-only between the graph's writers and the registry's."""
    graph = {w['name']: w for w in writers}
    matched, registry_only, graph_only, disagreements = [], [], [], []
    for name, row in declared.items():
        if name in graph:
            w = graph[name]
            matched.append(OrderedDict([('module', name), ('registry_group', row['group']), ('graph_kind', w['kind']),
                                        ('shape', w['shape'])]))
            if w['kind'] not in _COMPATIBLE.get(row['group'], set()):
                disagreements.append({'module': name, 'registry_group': row['group'], 'graph_kind': w['kind']})
        else:
            registry_only.append(OrderedDict([
                ('module', name), ('registry_group', row['group']), ('pattern', row['pattern']),
                ('reason', 'executed, output never added to the stream' if name in executed else 'not executed by the probe')]))
    for name, w in graph.items():
        if name not in declared:
            graph_only.append(OrderedDict([('module', name), ('graph_kind', w['kind']), ('shape', w['shape']),
                                           ('terminal_op', w['terminal_op']), ('linear_write', w['linear_write'])]))
    return OrderedDict([('registry', status or {}), ('matched', matched), ('registry_only', registry_only),
                        ('graph_only', graph_only), ('kind_disagreements', disagreements),
                        ('counts', OrderedDict([('matched', len(matched)), ('registry_only', len(registry_only)),
                                                ('graph_only', len(graph_only)), ('declared', len(declared)),
                                                ('graph_writers', len(graph))]))])


def injection_sites(report):
    """Which operator each traced residual writer needs, and where a hook would go.

    A name list cannot tell an ablation target from a post-norm wall; the trace can.
    ``linear_write`` is the trace's own flag for "the residual add receives ``W x``
    directly". When it is false the add receives ``norm(W x)``, and
    ``W <- W - A(A^T W)`` removes the direction from the wrong quantity — the norm that
    follows decides what the write actually carries. Those writers need
    :func:`jdewitt.residual_inject.gain_corrected_delta` (direction exact, magnitude
    scaled by a per-token factor) or a runtime hook after the norm (exact), and this
    function reports which, with the norm module names the trace already recorded.

    Pure function over a trace report: no torch, no model, so it runs on a committed
    ``graph-*.json``.
    """
    from .residual_inject import SITE_LINEAR, SITE_POST_NORM, classify_site
    writers = report.get('writers') or []
    sites = [classify_site(writer) for writer in writers]
    post = [site for site in sites if site['site'] == SITE_POST_NORM]
    linear = [site for site in sites if site['site'] == SITE_LINEAR]
    hook_points = OrderedDict()
    for site in post:
        for module in site['via']:
            if 'norm' in module or 'layernorm' in module or 'rmsnorm' in module:
                hook_points.setdefault(module, []).append(site['writer'])
    return OrderedDict([
        ('writers', len(sites)),
        ('linear_write', len(linear)),
        ('post_norm', len(post)),
        ('sites', sites),
        ('hook_points', hook_points),
        ('ablation_targets', [site['writer'] for site in linear]),
        ('needs_post_norm_operator', [site['writer'] for site in post]),
        ('note', ('a post-norm writer is not a projection target: the operator that removes a '
                  'direction from it lives in jdewitt/residual_inject.py and its behavioural '
                  'gates are unmeasured')),
    ])


def discover_graph(model, args=(), kwargs=None, seeds=None, hidden=None, registry=True):
    """:func:`trace_model` plus :func:`reconcile` against the registry (when ``registry``)."""
    report = trace_model(model, args, kwargs, seeds=seeds, hidden=hidden)
    if registry:
        declared, status = declared_writers(model)
        report['reconciliation'] = reconcile(report['writers'], declared, set(report['executed_modules']), status)
    return report


def run_discover_graph(model_id, revision=None, trust_remote_code=False, dtype='float32', tokens=64, seed=0,
                       prompt=None, device='cpu', out=None, registry=True, hidden=None):
    """CLI entry: load ``model_id`` once, trace one probe forward, return the report."""
    require_runtime(need_transformers=True)
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    torch_dtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
    last = None
    for factory in (AutoModelForCausalLM, AutoModelForImageTextToText):
        try:
            model = factory.from_pretrained(model_id, revision=revision, dtype=torch_dtype,
                                            trust_remote_code=trust_remote_code)
            break
        except (ValueError, KeyError, OSError) as error:
            last = error
    else:
        raise ValueError(f'could not load {model_id!r} for tracing: {last}')
    model.to(device)
    if prompt:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
        ids = tokenizer(prompt, return_tensors='pt')['input_ids']
    else:
        vocab = getattr(getattr(config, 'text_config', config), 'vocab_size')
        generator = torch.Generator().manual_seed(seed)
        ids = torch.randint(0, vocab, (1, tokens), generator=generator)
    ids = ids.to(device)
    report = discover_graph(model, kwargs={'input_ids': ids, 'attention_mask': torch.ones_like(ids), 'use_cache': False},
                            hidden=hidden or getattr(getattr(config, 'text_config', config), 'hidden_size', None),
                            registry=registry)
    report['model'] = OrderedDict([('id', model_id), ('revision', revision or getattr(model.config, '_commit_hash', None) or getattr(config, '_commit_hash', None)),
                                   ('model_type', config.model_type), ('dtype', dtype), ('device', device),
                                   ('probe_tokens', int(ids.shape[-1])), ('probe_seed', seed if not prompt else None),
                                   ('torch', torch.__version__)])
    if out is not None:
        from .answers import atomic_json
        atomic_json(out, report)
    return report


def render_table(report):
    """Markdown tables of the writers and the reconciliation, for TRACE.md."""
    lines = ['| module | kind | shape | terminal op | linear | via |', '|---|---|---|---|---|---|']
    for w in report['writers']:
        lines.append(f"| `{w['name']}` | {w['kind']} | {w['shape'][0] if w['shape'] else ''} | {w['terminal_op']} | "
                     f"{'yes' if w['linear_write'] else 'no'} | {', '.join(w['via']) or '-'} |")
    return '\n'.join(lines)


__all__ = ['SCHEMA', 'HEURISTIC', 'KINDS', 'require_runtime', 'trace_model', 'declared_writers', 'reconcile',
           'discover_graph', 'run_discover_graph', 'render_table']
