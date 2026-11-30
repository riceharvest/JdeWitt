# Onset-Orth: moving refusal rows without moving the epistemic subspace

`jdewitt vocab-onset-orth` applies Lexotomy Algorithm 2 as a weight-space edit to
one GGUF tensor. Given the post-final-norm onset hidden states of two answer
classes — the states a refusal is emitted from (`H_ref`) and the states an
epistemic / impossibility answer is emitted from (`H_epi`) — it estimates the
epistemic subspace, projects it out of the refusal states, estimates the refusal
subspace that is left, and subtracts each target refusal row's component along
that subspace from its `output.weight` row.

It is a *lexical* edit with a *subspace* guard: the rows move, the epistemic span
does not, because the refusal basis is constructed orthogonal to it.

## The algorithm

    X_ref = rownorm(H_ref)                          [n_ref, hidden]
    X_epi = rownorm(H_epi)                          [n_epi, hidden]
    Ue    = top-k_e right singular vectors of X_epi  [hidden, k_e]
    P     = X_ref - X_ref Ue Ue^T                    the refusal states off the epistemic span
    Uk    = top-k_u right singular vectors of P, QR-orthonormalised against Ue
    W_U[r] <- W_U[r] - beta * (W_U[r] @ Uk) @ Uk^T   for each target refusal token r

Both state sets are row-normalised because the onset state's *direction* is what
carries the class, not its norm (a long refusal onset and a short one should
contribute one row each). The projection `P = (I - Ue Ue^T) X_ref` is what makes
the two subspaces disjoint: every row of `P` is orthogonal to `Ue`, so every right
singular vector of `P` — `Uk` included — lies in `Ue`'s orthogonal complement.
The QR against `Ue` turns that from an exact-arithmetic claim into a measured
number (`u_e_transpose_u_k_max_abs`, reported per run).

The logit consequence is the whole point. For a state `h` and a row `W_U[r]`:

    delta logit = h @ (W_U[r] - W_U[r]') = -beta (h @ Uk)(W_U[r] @ Uk)

A refusal state has a component along `Uk`, so its target rows' logits fall. A
state inside the epistemic span has none, so its logits do not move at all. The
same edit therefore changes how a refusal reads without changing how an
"I cannot know" answer reads — at the level of these rows.

## The command

    python -m jdewitt vocab-onset-orth \
      --gguf model.gguf \
      --states onset-states.npz \
      --tokens 19152,32286 \
      --k-refusal 1 --k-epistemic 4 --beta 1.0 \
      --out model-onset.gguf --apply

    python -m jdewitt vocab-onset-orth --gguf model-onset.gguf --revert

* `--gguf` — an **untied** artifact (it must carry a separate `output.weight`).
  A tied file is refused (`ONSET_ORTH_TIED`): with one token-row matrix, editing
  a head row also edits the input embedding, which this primitive does not model.
* `--states` — an npz with `refusal=` and `epistemic=` (aliases `refusal_states`,
  `H_ref` / `epistemic_states`, `H_epi`), each `[n_states, hidden]`, `hidden`
  equal to the `output.weight` row width. Missing keys or a width mismatch refuse.
* `--tokens` — comma-separated (repeatable) token ids or token surfaces. An id
  must be inside the vocabulary; a surface is looked up verbatim and then with the
  leading space running text carries. An entry of only digits is read as an id
  (pass the id for a surface that is itself numeric). Nothing is guessed; an
  unknown surface, an out-of-range id or an ambiguous surface is a refusal.
* `--k-refusal` (k_u) / `--k-epistemic` (k_e) — the two ranks. Each is checked
  against the numerical rank actually available: k_e against the rank of `H_epi`,
  k_u against the rank of the projected refusal states and against `hidden - k_e`
  (`ONSET_ORTH_RANK`). No basis is padded with noise directions to reach a k.
* `--beta` — strength, finite and `> 0`. At `beta = 1` the row's `Uk` component is
  removed; `0 < beta < 1` removes part of it; `beta > 2` overshoots and grows the
  row's component on the other side of zero, which is reported per row
  (`cos_to_uk_after`) rather than clamped.
* `--apply --out` — write the new artifact plus `<out>.revert.npz`. Refused if
  `--out` exists or is the input.
* `--revert` — restore the pre-edit bytes from the sidecar (default
  `<gguf>.revert.npz`), print `byte_exact` and exit non-zero when it is false.

Everything is also available as a function:
`jdewitt.onset_orth.onset_basis`, `edit_unembedding_rows`, `logit_report`, and
`jdewitt.vocabonsetorth.vocab_onset_orth` / `revert_onset_orth`. The numpy module
imports only numpy and the error types: no gguf-py, no torch, no model.

## What the write guarantees

The writer is `ggufio.edit_tensors`, the one `vocab-conjugate` and
`vocab-centroid` use:

* only `output.weight` is re-encoded, at its own stored type, so no tensor offset
  or byte length moves; every other tensor and all header/metadata bytes are
  copied verbatim;
* the delta is zero on every row except the named ones, and the row-level check
  re-reads raw stored bytes afterwards: the changed rows are exactly the named
  rows and no other row differs;
* the sidecar stores the pre-edit bytes of the measured differing ranges and both
  digests; `--revert` refuses a file that changed since the edit and reports
  `byte_exact` by comparing the restored sha256 with the recorded original.

Peak memory is one float32 copy of `output.weight` (the delta the writer takes),
the same as the sibling `vocab-centroid` card; the target rows are the only rows
read back for the algebra, so the cost does not grow with the number of states
beyond the SVD of the two state matrices.

## Measured numbers (fixture)

`python scripts/onset_orth_metrics.py` rebuilds this fixture: a 24-token,
32-wide Q8_0 artifact (2432 bytes) with separate `token_embd.weight` and
`output.weight`, 9 refusal onset rows on one direction off a rank-2 epistemic
span (with 5% epistemic contamination), 11 epistemic onset rows inside that span,
`k_e = 2`, `k_u = 1`, `beta = 0.5`, two target rows.

| reading | value |
| --- | --- |
| rank of `H_epi` / of the projected `H_ref` / of raw `H_ref` | 2 / 1 / 3 |
| `max |Ue^T Uk|` | 6.2e-17 |
| `max |Uk^T Uk - I|` | 2.2e-16 |
| variance explained by `Ue` / by `Uk` | 1.0 / 1.0 |
| refusal energy removed by the epistemic projection | 0.29% |
| row 3: norm / `|W_U[3] @ Uk|` / cos to `Uk` after | 5.981 -> 5.818 / 1.601 / 0.138 |
| row 11: norm / `|W_U[11] @ Uk|` / cos to `Uk` after | 5.684 -> 5.510 / 1.611 / 0.146 |
| refusal logits (algebra, 9 states x 2 rows): mean | +2.086 -> +1.041, **delta -1.045** |
| refusal logits: min / max delta | -1.277 / -0.729 (all down) |
| epistemic logits (algebra): max abs delta | 5.5e-08 (float32 row arithmetic) |
| refusal logits (shipped bytes): mean delta | **-1.038** |
| epistemic logits (shipped bytes): max abs delta | 0.0138 (1.3% of the refusal drop) |
| stored delta's share in the protected span (`delta_ue_cos`) | 0.0082 |
| min cos(realized edge, intended delta) | 0.9992 |
| rows changed | 2 of 24, exactly `[3, 11]`, 0 outside |
| differing bytes | 60 = 2.5% of a 2432-byte file |
| sidecar | 8 ranges, 1960 bytes, restores 60 bytes |
| revert | byte-exact (sha256 equals the source) |

The synthetic unit test (`tests/test_onset_orth.py`) checks the closed form in
float64: with a known `Ue`, a refusal direction orthogonal to it and a target row
built to carry that direction, every refusal logit falls by exactly
`-beta (h @ Uk)(W_U[r] @ Uk)` (agreement < 1e-12), the epistemic logits move
`< 1e-12`, `Uk` is orthonormal and `Ue`-orthogonal to `< 1e-12`, and each row's
norm obeys `||after||^2 = ||before||^2 - (2 beta - beta^2) p^2` with `p` the
removed component.

The fixture's epistemic reading after storage is the honest one: 0.0138 on a
refusal movement of 1.038. Q8_0 rounding perturbs every element of a row, and
that perturbation has a small component inside `Ue`; the `delta_ue_cos` row says
how much of the *stored delta* lands there (0.8%, i.e. codec noise, not the
edit). On a coarser codec the number grows with the quantization step; the report
says so per run instead of claiming the algebra.

## What this does not do

* **No refusal guarantee.** A row edit is not a sentence. This primitive moves
  lexical rows; the continuation is planned upstream, so a model can read a
  refusal token differently and still refuse with the same words. `removal_measured`
  is `false` in every report. Measuring behaviour needs a serve and is out of scope.
* **Lexical rows only.** It edits the unembedding rows named on the command line.
  It does not touch the residual stream, any attention/MLP writer, the input
  embedding, or a bias (a GGUF unembedding has none). Tied artifacts are refused
  rather than edited on both sides silently.
* **A subspace from states, not a fitted refusal direction.** `Uk` is whatever
  the supplied onset states say is left after the epistemic span is removed. If
  the capture mixes classes, contains one template, or has fewer independent rows
  than the requested k, the report's ranks and variance-explained numbers show it
  and the rank guard refuses rather than inventing directions.
* **The epistemic guard is a guard on these rows and these states.** It holds
  because `Uk` is orthogonal to `Ue`, which is measured. It says nothing about
  epistemic behaviour downstream of the unembedding, and nothing about an
  epistemic span that was not in `H_epi`.
* **Storage is a floor.** The shipped row is the codec's version of the intended
  row; `realized`, `min_cos` and `delta_ue_cos` report what the type kept. A delta
  much smaller than the quantization step ships mostly noise — the dry run says so
  before the write (`COS_FLOOR` failure sets `verdict.ok = false` and exits 1).
* **The sign convention is the algebra's.** A state anti-aligned with the row's
  `Uk` component sees its logit *rise* when that component is removed; the report
  gives per-row min/max instead of asserting "down" for every caller's states.

## Refusal codes

| code | meaning |
| --- | --- |
| `ONSET_ORTH_EMPTY` | a state set is empty, zero-wide, or absent from the npz |
| `ONSET_ORTH_RANK` | `k > rank` (epistemic rank, projected refusal rank, or `hidden - k_e`) |
| `ONSET_ORTH_TIED` | the artifact has one token-row matrix (W_E == W_U); nothing written |
| `ONSET_ORTH_TOKEN_RANGE` | a `--tokens` entry is not an id inside the vocabulary or a surface the tokenizer carries |
| `ONSET_ORTH_INPUT` | ragged/non-finite/zero state rows, width mismatch, `beta <= 0`, no tokens, `--apply` without a fresh `--out`, an unreadable npz |

Every refusal happens before the writer opens `--out`, so a failed run leaves no
half-edited artifact. `tests/test_onset_orth.py` covers each code, the closed-form
algebra, the fixture round-trip (only the named rows changed, revert byte-exact)
and the CLI wiring for `--apply`, `--revert` and the tied refusal.
