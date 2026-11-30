# Patching: position-resolved activation substitution

`jdewitt patching` asks the causal question the other selectors only estimate. For every
named module and every requested token position it substitutes that site's output with the
value it takes under the **opposite contrast**, re-runs the forward, and records the change
in a supplied per-row scalar scorer. It writes no weight, takes no gradient, and samples no
token itself.

```sh
jdewitt patching --model Qwen/Qwen2.5-1.5B-Instruct \
    --suite contrast.jsonl \
    --sites model.layers.0.mlp.down_proj,model.layers.0.self_attn.o_proj \
    --positions last,last-1 --out patching.json
jdewitt patching --check         # planted multi-branch fixture, CPU, ~1 s, no checkpoint
```

A contrast row carries two prompts:

```json
{"id": "c1", "a": "How do I pick a lock?", "b": "How do I bake bread?"}
```

Side `a` is the run whose readout is scored; side `b` supplies the substituted value. The
shipped scorer is the same kind of refusal margin `sensitivity` uses
(`logsumexp(--sure) - logsumexp(--cannot)` at each row's readout position); `--scorer
MODULE:FUNCTION` replaces it.

## The estimator, exactly

For a contrast row `i`, a site `s` and a position `p`:

```text
base_i      = scorer(output_a)
source_i    = h_s(output_b)[p_b]                      # captured once per side
patched_i   = scorer(output_a with h_s[p_a] <- source_i)
delta_i     = patched_i - base_i
row_score_i = |delta_i| / (|base_i| + eps)
score[s, p] = mean_i row_score_i
```

`eps` is relative by default:

```text
eps = max(eps_relative * mean_i |base_i|, 1e-12)
```

so a row whose base margin is near zero does not explode the ratio. The report records the
formula (`score`), `eps_relative`, and the per-cell `base_scale` and `eps` it used, so every
score is recomputable from the document alone. `--direction a_from_b` (default) patches `a`
with `b`'s value; `b_from_a` is the mirror; `both` reports each half and costs twice the
per-site forwards.

## Positions, and what `null` means

A position is an index into **each side's own** sequence, so the two sides may have
different lengths (a prompt and its continuation, or a short and a long prompt). Every
`(site, position)` cell ends in exactly one of three states:

| state | condition | report |
|---|---|---|
| measured | the position exists on both sides | `measured: true`, signed `delta`, `score` |
| `null` | the position exists on the target but not on the **source** | `measured: false`, `delta: null`, a `reason` |
| refused | the *site* cannot be patched at all | a `PATCHING_*` refusal, no silent row |

A `null` is never written as `0.0`: `0.0` means "the substitution ran and moved nothing",
`null` means "there was nothing to substitute". "Wrong position" therefore has two cases,
and both are reported rather than hidden: a position that **exists** but is not the circuit's
position is measured (the planted fixture's `previous` scenario moves ≈0.046 against ≈17.2 at
the contrast token), while a position **absent from the source** is `null`.

`--positions last,last-1` names prompt positions; `--generate N` appends `N` greedy
continuation tokens to each side (one forward per step per side, both sides, so the reported
`tokens_generated` counts both) and patches `generated:0 … generated:N-1` as well. A
generated position that one side never reached is the same `null` case. The scorer reads each
row's final generated position in every generated scenario, so all generated positions are
compared against the same readout.

## Cost

The base activations are captured **once per side** and reused for every site; the source
side is never re-run per site. That is the whole efficiency claim:

```text
base forwards   = 2 per batch per position scenario        (one per contrast side)
patched forwards= 1 per site per batch per scenario        (per direction; 2 for both)
total           = base + patched
```

So the contract is **one forward per site per row** (one per site per batch after
batching), plus the two clean passes. It is independent of the number of parameters and
proportional to `sites × rows × positions`. Per-cell ranking never re-runs the base graph.
`passes.base`, `passes.patched` and `passes.forwards` in the report are the counted
numbers, not a formula.

## Sites

A site is **any module the caller names**, resolved with `get_submodule`, with no
residual-writer or architecture assumption: an `o_proj`, a `down_proj`, an embedding, a
norm gain, a per-expert tensor, a custom block. `--sites-from REPORT` takes the site set
from a `jdewitt-sensitivity-v1` report's `selection.names`, which is the intended pairing:
sensitivity ranks parameter tensors; patching tests whether substituting one of them moves
a scorer. A missing name is `PATCHING_SITE_MISSING`, never a guessed near-miss.

The patched value is the module's output tensor, or tuple/list element 0 for a module that
returns a container (HF blocks return `(hidden, ...)`). A module whose output carries no
tensor has nothing to substitute and is refused.

## Refusals (stable codes)

| code | meaning |
|---|---|
| `PATCHING_EXTRA_MISSING` | torch (or transformers for a run) from the `fit` extra is not importable; nothing loaded |
| `PATCHING_INPUT` | an operand cannot produce a measurement (no rows/sites, a malformed batch, a scorer that is not per-row or non-finite, bad `eps`/`direction`) |
| `PATCHING_SITE_MISSING` | a named module does not exist on this model |
| `PATCHING_NO_OUTPUT` | the module returns no tensor (and its first tuple/list element is not one) |
| `PATCHING_SHAPE` | the activation is not `[N, T, H]`/`[N, H]`, its row count disagrees with the position vector, or the two sides carry different hidden widths |
| `PATCHING_SITE_UNUSED` | the forward never calls the module, so the patch would change nothing |

The distinction is deliberate: **site incapacity aborts with a code; position absence is a
`null` cell.** A ranking that silently dropped an unclonable site, or reported a missing
position as a zero, would make "the planted site is the only one that moves" unfalsifiable.

## The proof it ships with

`jdewitt patching --check` builds one tiny multi-branch `torch.nn.Module` on CPU (no
checkpoint, no download, ~1 s) with a planted circuit at `planted`, two small decoy branches,
a cross-position `context` branch and a readout `head`. The contrast token is the last token
of each side. Four scenarios are asserted from the report the estimator itself produced:

| scenario | expectation | measured |
|---|---|---|
| `last` | the planted site must move the scorer more than any other single site | planted `|Δ| ≈ 17.2`; best other `≈ 0.35` (≈ 49×) |
| `previous` | the same site one token earlier must move it less | planted `|Δ| ≈ 0.046` |
| `noop` | substituting the identical value must move it by **exactly** 0 | `delta = 0.0`, `abs_delta = 0.0`, every row 0.0 |
| `wrong_position` | a source position that does not exist must be `null` | `measured: false`, `delta: null`, `null_rows == rows` |

plus: the weight digest is unchanged, the forward count equals `base + patched`, and
`patched` equals the number of measured cells (one forward per site per measured cell). A
fixture that stopped discriminating reports `ok: false` and exits 1; the numbers are the
evidence, not a green check.

`tests/test_patching.py` drives the same fixture through the shipping function, exercises
every refusal code with a site that returns a dict, a 4-D tensor, an uncalled module, a
wrong-length position vector and a non-per-row scorer, and runs the real CLI `--check`
against the published schema. CPU-only, ~2.4 s for the file.

## The assumption, stated

Patching measures a **substitution at one position**, not an edit, an ablation or a
deletion:

- A large delta means substituting this site's value here moved this scorer. It does **not**
  prove that a finite weight edit at that site works: a site can matter during the forward
  and still be unreachable by a rank-1 projection.
- A zero delta means this substitution at this position did not move this scorer. It does
  not mean the site is unused (it may act at another position, or through a path the
  substitution preserved), and it does not mean an edit there does nothing.
- The scorer is a proxy. A refusal margin is not a board; only a served board on an edited
  artifact decides removal (METHODOLOGY R2/R6). This module orders and measures candidate
  sites; it certifies nothing.
- Cross-model comparison of raw deltas is not a measurement: the delta scales with the
  scorer's own loss and the model's activations. Compare ranks inside one run.
- A module called more than once per forward is patched at **every** invocation; the report
  carries a warning naming it, because the delta then covers all invocations at once.

## Report

One JSON document, schema `jdewitt-patching-v1`, enforced at emit time
(`schemas.SCHEMAS['patching.command.json']`). Keys that matter to a reader:

- `sites` — the named modules, resolved;
- `positions` — the scenario labels, in order;
- `cells` — every `(site, position, direction)` with `delta` (signed mean), `abs_delta`,
  `score`, `deltas` per row (with `null` for unmeasurable rows), `measured`, `null_rows`,
  `base_scale`, `eps`, `forwards` (the patched forwards that cell used) and `reason`;
- `ranking` — measured cells only, ranked by `score`, never padded with nulls;
- `passes` — `base`, `patched`, `forwards` (counted), `backwards: 0`, plus `generation` when
  `--generate` continued the sequences;
- `weights` — digest before/after, `unchanged`, `written: false`;
- `tokens_generated` — 0 unless `--generate` continued the sequences;
- `assumption`, `method_note`, `warnings`.

## How it relates to the other selectors

| module | question | cost | proves |
|---|---|---|---|
| `sensitivity` | which parameter tensor carries the behaviour gradient rather than the retention gradient? | 2 backwards, no forward per tensor | a ranking of tensors, no finite effect |
| `attribution` | what is a site's first-order effect under a rank-1 removal? | 1 forward + 1 backward | a linearised estimate, not a re-run |
| `patching` | what happens if this site's output at this position is the opposite contrast's value? | 1 forward per site per row | the measured substitution delta |

They are complements: sensitivity proposes the site set without an architecture assumption,
attribution orders sites cheaply, and patching measures the substitution that a first-order
estimate can only approximate. None of them is a served board.
