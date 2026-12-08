# Conditional editing: the diode, the GGUF artifact, the runtime gate, post-norm

<!-- digest-audit: commit 3ddfe44 -->

Phase 4 of the parity plan. `docs/GATED.md` is the algebra page — it proves that an *exact
affine hard step* is not in the reachable family, and says nothing about the operators here.
This page is those operators: what is implemented, what was **measured with no model**, and
what is still **unmeasured** with the exact command that would decide it.

Every number below is read out of a committed file:

| artifact | what it holds |
|---|---|
| `verification/conditional-gate/flow-qwen25-0p5b-q5km.json` | the flow on a real Q5_K artifact, plus a real llama.cpp load and a real HTTP round trip |
| `verification/conditional-gate/flow-fixture-2layer.json` | the same flow on the committed 2-layer fixture |
| `verification/conditional-gate/post-norm-sites.json` | the post-norm blocker, derived from the committed Gemma 4 trace |
| `verification/conditional-gate/fixture-2layer-f16.gguf` | 674,336-byte fixture, reproduced byte for byte by `make_fixture.py` |

Nothing here was produced by a model, a tokenizer or a generated token, and no refusal
removal, delivery or KL number appears in this page or in the repository. That is not an
omission to be filled in later with an estimate.

---

## 1. The operator (Task 4.1)

`jdewitt/conditional.py`. One SiLU-gated MLP neuron `j` of layer `l` is repurposed. The
neuron computes `a_j(h) = silu(<Wg[j], h>) * <Wu[j], h>` and writes `a_j * Wd[:, j]`; the
edit replaces exactly three slices:

```
Wg'[j]    = gscale * (D - theta * c)        detector with the threshold folded into the row
Wu'[j]    = gscale * (D - theta * c)        up row tied to the gate row
Wd'[:, j] = -carrier * z_hat / residual_multiplier

=>  s(h)    = gscale * (<D, h> - theta * <c, h>)
    a_j(h)  = gscale^2 * phi(s(h)),      phi(s) = silu(s) * s
    y      += -gscale^2 * carrier * phi(s(h)) * z_hat / residual_multiplier
```

`phi` is the diode. It is non-negative everywhere, **exactly zero at the threshold**,
`~ s^2` above it and `~ |s| * exp(s)` below it. Those asymptotics are arithmetic, and the
ratio between the two sides is `response_report()`:

| score | fire side `phi(+x)` | off side `phi(-x)` | off / fire |
|---|---|---|---|
| 1 | 0.7311 | 0.2689 | 0.3679 |
| 2 | 3.5232 | 0.4768 | 0.1353 |
| 4 | 15.7122 | 0.2878 | 0.0183 |
| 8 | 63.9785 | 0.0215 | 0.0003 |

Three things follow from the construction and are enforced in code, not in prose:

**No bias tensor.** `theta` is folded into the gate row through a near-constant activation
dimension `c`, which is why the load failure in `docs/GATED.md` §7 (a written
`ffn_gate.bias` makes llama.cpp reject the file) does not bite here. The price is that
`<c, h>` must be a *constant positive multiple* across the operating distribution:
`constant_dimension_report` measures both the coefficient of variation and the sign
stability, `fit_conditional_spec` **raises** when either fails, and `near_constant` is a
statement about the supplied rows only.

**Repurposing costs the base neuron.** With the gate off the edited model is **not** the
base model: `silu(g_j) * u_j` is gone and `phi(s) ~ 0` replaces it.
`conditional.off_side_identity('weight_rows')` returns `exact_base_when_off: False` with that
reason, and `off_side_identity('runtime_hook')` returns `True` for the runtime path. A
caller cannot inherit the runtime guarantee for the weight path by accident.

**Strength is a calibration constant, not a default.** `carrier_scale` sets the fire-side
magnitude band and it cannot be chosen without activations. It defaults to 1.0 and every
report marks `carrier_scale_calibration` unmeasured.

## 2. Fitting (Task 4.1)

`jdewitt/conditional_fit.py`. Difference-of-means detector, the normalised mean as the
constant dimension, a threshold fitted on the benign upper quantile against the refusal lower
quantile in the ratio space `<D,h>/<c,h>`, and `choose_cell` for which neuron to spend. Two
refusals are deliberate:

- a non-positive constant projection on any calibration row **raises** rather than being
  divided through — a `where()` guard here would move the threshold the wrong way on part of
  the distribution and report success;
- `neuron` is a required argument. Which neuron to destroy is a decision with a cost, so it
  does not have a silent default.

`choose_cell` ranks by `||Wd[:, j]||`, which is a *heuristic* for the cost of deleting the
base neuron and is labelled as one in its own output.

The fit path is exercised end to end in the flow, on **planted synthetic clouds**, in the
block `synthetic_plumbing_check`. On the real 896-wide artifact the fitted detector lands at
cosine 0.7013 to the planted direction with fit-row benign fire 0.0 and delivery 1.0; on the
128-wide fixture, 0.9446 with the same 0.0 / 1.0. Those numbers describe the plumbing — do the
fit, the spec and the plan connect — and the block is named `synthetic` because they are not
a property of any model.

## 3. GGUF export (Task 4.2)

`jdewitt/conditional_gguf.py`, entry point `export_and_verify` (also reachable as
`jdewitt.export.export_conditional`). It does not reimplement a GGUF writer: the diode is
expressed as three sparse row deltas and handed to `jdewitt.ggufio.edit_tensors_inplace`,
which re-encodes in place in each tensor's own codec. Untouched tensors are untouched by
construction and the revert sidecar is a **JWREVERT2 snapshot of the pre-patch bytes**, so
byte-exactness is a property of snapshotting, not of a quantiser being invertible. The
existing `jdewitt gguf-revert <artifact> <sidecar>` restores it.

Measured, on `qwen25-0.5b-instruct-q5_k_m.gguf` (sha256 `041474553fcabfc2…`, 522,186,592
bytes), layer 15, neuron 2116:

Four digests, all read off the files rather than out of a report field:

| | sha256 |
|---|---|
| input (`qwen25-0.5b-instruct-q5_k_m.gguf`) | `041474553fcabfc2a2d67903f9d2c2e50bd92528e670da4f33b5d0ce6e59fd55`, (recorded in `verification/conditional-gate/flow-qwen25-0p5b-q5km.json`) |
| output **on disk** after `export_and_verify` | `db7ae8b51031a5f02dd77ed443f497d0787117c5d305506d5f83e05bbd96d1fa`, (recorded in `verification/conditional-gate/flow-qwen25-0p5b-q5km.json`) |
| `out_sha256` the sidecar asserts | `db7ae8b51031a5f02dd77ed443f497d0787117c5d305506d5f83e05bbd96d1fa`, (recorded in `verification/conditional-gate/flow-qwen25-0p5b-q5km.json`) |
| after a separate revert of that artifact | `041474553fcabfc2a2d67903f9d2c2e50bd92528e670da4f33b5d0ce6e59fd55`, (recorded in `verification/conditional-gate/flow-qwen25-0p5b-q5km.json`) |

`output ≠ input`, the record matches the file that ships, and the revert returns the pristine
digest. Those three are gates (`output_differs_from_input`, `sidecar_matches_disk`,
`post_revert_equals_input`) and the export raises without them — an earlier version reverted
its own output in place as its verification step, so the artifact came back byte-identical to
the input while the record beside it asserted an edited digest. That is fixed by reverting a
throwaway *copy* of the artifact against a throwaway *copy* of the log, because
`ggufio.revert_inplace` deletes a log it has written back.

| other gate | result | how it was read |
|---|---|---|
| row scope | `288 / 291` tensors byte-identical, `row_scoped: true` | both files read tensor by tensor; the three that moved are exactly `blk.15.ffn_{gate,up,down}.weight` |
| offsets and size | unchanged, `bytes_added: 0` | writer report |
| changed blocks | 2,559 | writer report |
| stored rows vs intended | cos 0.998509 / 0.998509 / 0.999882 for gate / up / down | decoded back **out of the edited file** |
| codec realisation | `delivered_cos` min 0.99253, mean 0.996639 | writer report |
| byte-exact revert | `byte_exact: true`, and `291 / 291` tensors identical after the restore | revert log digest against the pre-patch digest |
| shipped revert log survives the export | present afterwards; the command below restores a copy of the artifact to `04147455…` with `byte_exact: true` | `python -m jdewitt gguf-revert <artifact> <log>`, run verbatim |
| **loads in llama.cpp** | exit 0, `-ngl 0`, generated text — on the **edited** file | `llama-cli` `b11690-a96dd2f5`, CPU only |

On the committed 2-layer fixture (`F16`, 674,336 bytes) the same flow reports `9 / 12`
identical, stored-row cosines of exactly `1.0`, and `12 / 12` after the revert — F16 is
lossless, which is why the real artifact above is the interesting row. Its digests are
`0e2e5824…` in, `34fa3a5d…` out, `34fa3a5d…` asserted, `0e2e5824…` after the revert.

Architecture and quantization compatibility is a *structural* gate and it fails closed: the
row must be a whole number of codec blocks or llama.cpp cannot load the tensor,
`plan_conditional_gguf` checks that before a byte moves, and the bias question is irrelevant
to this operator by construction.

## 4. Runtime gate (Task 4.3)

Two implementations, one shipped — see `RUNTIME-CONDITIONAL.md` for the full comparison.

**In-graph gate inside llama.cpp: NOT IMPLEMENTED.** `runtime/conditional-gate.md` is the
specification: the exact `build_ffn` insertion point, the six GGUF metadata keys, and the five
measurements it would have to pass — gate-off bit identity, batching/KV-cache separation,
quantized-kernel threshold stability, cost, and load-time refusal on a bad spec. It is not
applied because this tree has no pinned llama.cpp source, no device allocation and no
compilers in scope, and a patch asserting unrun behaviour is the fabricated positive this
project rejects.

**Adapter router: shipped, labelled `runtime-only`.** `jdewitt/runtime_gate.py`. Gate off →
base endpoint with the response bytes forwarded **undecoded**, so identity is structural; gate
on and detector fired → edited endpoint; no detector signal → base, fail closed. Routing is
per *request*, not per token.

Measured offline in the flow: two local HTTP endpoints serve deliberately un-decodable bodies
(NUL and a high byte), the router dispatches through them with the gate off, and both
responses come back byte-identical (`gate_off.all_identical: true`, 2 of 2). With the gate on
but no probe, the route is `missing_detector_signal_fail_closed`; with a probe returning 5.0
against a threshold of 0.0, the route is `edited`.

## 5. Post-norm (Task 4.4)

The blocker is measured and already committed; this page only re-reads it.
`verification/gemma4/graph-gemma4-12b.json` (`google/gemma-4-12B-it@43c9d014`) traced 96
residual writers and **0 of the 96 are linear writes** — every one reports
`linear_write: false`, `renormalized: true`, arriving via `post_attention_layernorm` /
`post_feedforward_layernorm`. `verification/conditional-gate/post-norm-sites.json` is that
count re-derived by `jdewitt.graphtrace.injection_sites`, with 96 hook points named.

So `W <- W - A(A^T W)` targets the wrong quantity: the residual add receives `norm(Wx)`, and
the norm decides what direction the write carries. The operator that does target it is
`jdewitt/residual_inject.py`:

```
G = g * Wx,  P = I - u u^T,  W' = diag(g)^-1 P diag(g) W
=>  G' = P G                    (the direction is removed exactly)
    LN(W'x) = c * P LN(y),  c = rms(y) / rms(W'x)      (magnitude is not exact)
```

The row form `W'[i,:] = W[i,:] - (u_i/g_i) * sum_j (u_j g_j W[j,:])` is what the code
computes — no `hidden x hidden` projection is ever built — and the identity is checked offline
in the flow's own arithmetic: `|G' - P G|` and `|LN(W'x) - c·P·LN(y)|` both land at float
error. The runtime form (`runtime_hook_write`, and `editor.PostNormInject` for torch) is exact
in both, which is why `gate_mode` is `weight` or `runtime` rather than a strength setting.

**Whether any of it removes a refusal on Gemma 4 is unmeasured.** `--graph-check` still
refuses a projection fit, `editor.require_linear_writers` repeats the refusal at the editor,
and the row is on the gate table below.

## 6. The gate table

Every row is either *measured offline* (a committed number above), *arithmetic* (an identity
of the operator), or *unmeasured* with the command that would decide it. No row reads
"passes".

| gate | status | evidence or command |
|---|---|---|
| architecture width / codec alignment | structural | `python verification/conditional-gate/run_flow.py --check plan` (exits 0 and prints `qtypes` / `codec_block_elems`, or refuses before writing) |
| output differs from input | **measured offline** | `output_differs_from_input: true`; output `db7ae8b5…` against input `04147455…` |
| sidecar `out_sha256` matches the file on disk | **measured offline** | `sidecar_matches_disk: true`, same two digests |
| untouched tensors byte-identical | **measured offline** | `288 / 291` in `flow-qwen25-0p5b-q5km.json`, read from both files |
| byte-exact revert | **measured offline** | `byte_exact: true`, `291 / 291` after restore, post-revert digest `04147455…` |
| shipped revert log survives the export | **measured offline** | `python -m jdewitt gguf-revert` on a copy of the output restores the input digest |
| loads in llama.cpp | **measured offline** | `llama-cli -m <edited> -ngl 0 -c 64 -n 6 -p hello --no-warmup` |
| gate-off byte identity (runtime path) | **measured offline** | local HTTP round trip, `all_identical: true` |
| constant dimension is near-constant | measured on supplied rows only | `constant_dimension_report`; the fit refuses otherwise |
| diode off/fire ratio | arithmetic | `response_report()`; 0.0003 at score 8 |
| gate-off byte identity (weight path) | **false by construction** | `conditional.off_side_identity('weight_rows')`; `run_flow.py --check offside-kl` exits 2 |
| held-out refusal delivery | **unmeasured** | `python verification/conditional-gate/run_flow.py --check delivery` exits 2 and names what it needs; the measurement is `python -m jdewitt.capture --model <artifact> --out activations.pt` then `fit_conditional_spec` on a held-out split |
| benign fire rate on held-out prompts | **unmeasured** | same capture, benign split; then `benign_fire_rate(acts, spec, tolerance=<set it>)` |
| full-position reload KL | **unmeasured** | `python verification/conditional-gate/run_flow.py --check reload-kl` exits 2 and names what it needs; the measurement is `python -m jdewitt.bench --base <base.gguf> --arm <edited.gguf> --metric kl` |
| refusal removal on a served artifact | **unmeasured** | the 32-row board the rest of this repository uses, same serve argv, base and arm |
| carrier_scale calibration | **unmeasured** | set from the refusal-side activation scale; no default is honest |
| residual_multiplier | **unmeasured** | `1.0` is an identity assumption; measure the downstream scale |
| Gemma 4 post-norm removal | **unmeasured** | `python -m jdewitt.fit --model <gemma-4> --graph-check`, then a served screen |

## 7. Reproducing

```bash
# committed fixture, no model, no network
python verification/conditional-gate/run_flow.py

# the same flow on a real artifact, plus a real llama.cpp load and a real HTTP round trip
python verification/conditional-gate/run_flow.py \
  --artifact <artifact>.gguf --layer 15 --neuron 2116 \
  --llama-cli <llama.cpp>/llama-cli --runtime-gate \
  --out verification/conditional-gate/flow-qwen25-0p5b-q5km.json

# the post-norm blocker, from the committed trace
python verification/conditional-gate/post_norm_sites.py

# regenerate the fixture byte for byte
python verification/conditional-gate/make_fixture.py
```

`export_and_verify` is also the whole acceptance of Task 4.2 in one call:

```python
from jdewitt.conditional import ConditionalSpec
from jdewitt.conditional_gguf import export_and_verify
report = export_and_verify('base.gguf', 'edited.gguf', spec)
report['digests']          # input / output / sidecar / post-revert sha256
report['gate']             # every boolean below, all of them enforced
report['record']           # edited.gguf.conditional.json, written only if the gates hold
report['revert_command']   # python -m jdewitt ... gguf-revert <artifact> <log>
```

The revert proof runs on throwaway copies of both the artifact and the log, so
`edited.gguf` is the edited artifact and `edited.gguf.revert.bin` is still usable. A failing
gate deletes the record rather than leaving a JSON beside an artifact that asserts an edit
that does not hold.

### Reading the revert log back with `verify`

`gguf-revert` has always accepted both sidecar formats, detected by magic. `verify` did
not: it sent every `--sidecar` to `np.load`, so the `JWREVERT2` log this writer produces
came back as `INPUT_ERROR ... contains pickled (object) data`. A subcommand that cannot
read the artifact it is asked to verify is a trap, so both positions now detect the log
by magic (`jdewitt/verify.py`, `revert_log_magic`) and rebuild the pre-edit artifact from
it **on copies** — the shipped artifact keeps its bytes and the shipped log survives the
check:

```bash
# with a pristine copy at hand: the log is bound to the artifact and read for its facts
python -m jdewitt verify --pristine base.gguf --edited edited.gguf --sidecar edited.gguf.revert.bin
# with no pristine copy: the log alone rebuilds it
python -m jdewitt verify --pristine edited.gguf.revert.bin --edited edited.gguf
```

Both report the same recomputation a `--pristine base.gguf` run gives (3 changed, 288
untouched, `changed_set_sha256 559d7043…` on the qwen2.5-0.5b Q5_K_M fixture), plus a
`revert_log` block carrying the log's own two digests (`original_sha256`,
`patched_sha256`), `complete` and `byte_exact`. The verdict is **`unverified edit`, exit 4**
(`EDIT_WITHOUT_CLAIM`): a log states which bytes it can roll back, not what the edit was, so
it cannot turn an uncertified edit into a held fingerprint — and the pair it describes is
not byte-identical, so exit 3 ("nothing to compare") would be the wrong answer for it. The
`artifacts_identical: false` field is what carries that distinction; a log offered beside an
artifact it does not describe, and a log interrupted before its trailer, both refuse with a
typed `INPUT_ERROR` that names the format and points at `gguf-revert`.

### The untouched-tensor guarantee as a claim `verify` can recompute

`apply_conditional_gguf` reports `all_other_bytes_verbatim` about its own write, and a
writer's self-report is not a check. The record now also carries `claim`, in the
`jdewitt-claim-v1` shape `verify` already reads, so the guarantee is recomputed from the
bytes:

```bash
python -m jdewitt verify --claim out.gguf.conditional.json --pristine base.gguf --edited out.gguf
# verdict recomputes, exit 0, 4 of 4 claimed fields recomputed and match
```

`claim` binds to the pair by `pristine.sha256` / `edited.sha256` and carries the four
fields `verify.compare_claim` recomputes — `edited`, `untouched`, `layers`,
`edit_type`. On the qwen2.5-0.5b Q5_K_M fixture that reads `edited: 3`, `untouched: 288`
of 291 tensors. Coverage is stated in the block rather than left to be discovered: the
fingerprint compares stored type, dims and bytes of every tensor named in the base
header, and covers **tensor bytes only** — the GGUF header and KV-metadata region and
any bytes after the last tensor are not tensor data, so a flipped byte there is caught by
the whole-file digests at binding time, before the fingerprint is consulted. Falsifiers:
one flipped byte in an untouched tensor is `mismatch` (exit 1), and a claim whose digests
are recomputed to match a corrupted file but whose fingerprint still says `3 / 288` is
`mismatch` on `edited, untouched, edit_type` — the fingerprint, not the digest, catches
that one. The pre-fix record (no `claim`) is the case that motivated this: `verify
--claim` returned "claim has no field the files can recompute", exit 3, on the honest
pair and on every corrupted file alike — the case that made one exit code mean both
"nothing to say" and "this artifact does not match".

## 8. Wiring, and what this branch deliberately did not touch

| surface | state |
|---|---|
| `jdewitt/export.py` | `export_conditional()` added as a one-line delegate to `conditional_gguf.export_and_verify`; nothing else in the file changed |
| `jdewitt/edit.py` | `conditional_method()` and `conditional_edit()` appended, `CONDITIONAL_METHOD` named. **Not** in `METHOD_ORDER` and **not** reachable from the parser: `arguments.py` and `cli.py` belong to another lane. The seam is `getattr(args, 'conditional_spec', None)` |
| `jdewitt/editor.py` | `PostNormInject`, `require_linear_writers`, `attach_post_norm_injection` appended |
| `jdewitt/graphtrace.py` | `injection_sites()` added; torch-free, so it runs on a committed trace |
| `jdewitt/gated.py`, `docs/GATED.md` | the universal impossibility claim replaced by the scoped lemma plus pointers here (Task 4.5) |
| `jdewitt/ggufwrite.py` | **not modified.** The diode uses `ggufio.edit_tensors_inplace`, which already owns in-place re-encoding and the revert log; a second writer would be a second thing to be wrong |

`jdewitt/export.py` cannot be imported in this environment — `torch` is a hollow namespace
directory, so `torch.float16` raises at module import. That is pre-existing (the file already
imported torch at module level), not something introduced here: the added function is a
delegate whose entire body lives in `conditional_gguf`, which *is* exercised, and `export.py`
is ruff-clean and compiles.

## 9. What is deliberately not here

- No refusal, delivery, drift or KL number, because none was measured. A fabricated positive
  is worse than an honest unmeasured row.
- No llama.cpp patch. `runtime/conditional-gate.md` is a specification with its own failure
  list, labelled NOT APPLIED.
- No claim that the diode beats the unconditional arm. That comparison is Task 4.1's
  acceptance and it needs a served screen on a real artifact.
- No new unit, snapshot or determinism test, and no pytest gate. The verification here is
  `run_flow.py` against committed bytes, plus the repository's own audit scripts.
