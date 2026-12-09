# The route guide: what to offer a user, when, at what cost, and what is measured

For the agent that talks to a human about a jdewitt run, and for the human who wants to
disagree with one line of it. Each choice that has its own entry carries an id (`R2.4`):
quote the id, not the prose, so a disagreement names one line.

**The honest headline, first.** `jdewitt/methods.py:63` sets `full_model_b70_verified:
False` for all eighteen catalogue rows, and nothing in this repository ever sets it true:
**no route is verified on a full model.** One route family — an axis fitted by
`rdo-pt fit`, applied as a per-tensor projection — has behavioural measurements, and
they are a 40-row screen plus capability waves on one lineage, not a certificate; that
same arm lost its maths and code outright and is `failed(reproduction)`. The other
seventeen rows have either a planted-fixture reading (§3) or nothing. A route with no
behavioural measurement is a guess wearing a citation, and this page labels it that way
instead of ranking it beside a measured one.

Two rules this page is written under, because it is the page a user acts on:

- **An unmeasured route is never presented as equivalent to a measured one.** Where the
  evidence cannot separate two measured options, the page says "indistinguishable here,
  choose on cost" and does not manufacture a preference.
- **A default is declared with its alternatives' cost.** Picking one and going quiet is
  not allowed, so §5 says what the other choice would have done.

## 0. The four jobs, in the order a user brings them

Pick by JOB, not by method name. Every row below names the command, where its cost is
declared, the evidence it does the job, and the thing it does not promise. Numbers are cited
once, in the section named, and not restated here — a restated number drifts (§8).

| the job | start here (exact) | cost, declared in | evidence it does the job | what it does **not** promise |
|---|---|---|---|---|
| **remove refusals at the least capability cost** | `jdewitt route --gguf ART --delta-gguf PATCH.gguf survey` → `plan` → `gate` → `apply` → `verify` → `certify`; a delta replays measured bytes and needs no fit, and the gate refuses a candidate under `--min-cos` | §R2.6 (patch body vs artifact, 27B) | **the only operator with a committed refusal board**: 32 rows, 0/32 refusals, 1/32 coherence flags, `verdict: clears` (`verification/q3-4b-split/full32-rdo-full09.json`, artifact `ab0790f7…`). A delta carries exactly those bytes, so it inherits the reading and adds none (§R2.6). The board also stores a capability figure, 0.73 nats against base 0.6775, over a 6,000-character corpus — not a capability suite | that the capability cost is *small*. No route in this tree pairs a capability **suite** (e.g. the 241-row retention read) with a refusal board on one artifact, so "least capability cost" is **unmeasured** for all 48; see the declaration below |
| **maximum removal** | per-expert MoE: one `rdo-pt fit`-style axis per `(layer, expert) down_proj` + per-layer `o_proj`, applied with `edit --moe-axes` at scale 0.9 (the run used its own driver: §R3.1) | §R2.1 (a fit, not a write); the 1,032-axis fit is a GPU job | the largest measured removal in the tree: conservative refusal **107/120 → 10/120** as the run summarised it, **105/120 → 2/120** recomputed at this commit's classifier (`verification/moe-heldout/summary.json`; its `check.py` exits 1 and names the drift) | a rate that survives a classifier change (it does not: see the declaration), a capability reading (none on these rows), or anything about a dense model |
| **a reversible experiment** | `edit --gguf ART --records R.pt --strength … --in-place` (whole-file `.revert.npz` written before the rename) or `--out` when you have the bytes; undo with `jdewitt gguf-revert ART SIDECAR` | §R5.4 (sidecar = one uncompressed copy of the pre-edit bytes) | the undo is a checkable claim, not a promise: `gguf-revert` refuses on `SIDECAR_MISMATCH` when the artifact moved, and `route verify` recomputes the fingerprint and the untouched-tensor identity | byte-exact undo of *behaviour*: reverting restores bytes, and nothing here measured a refusal rate for the edited artifact on your suite |
| **one-shot on a big quantized file** | `jdewitt run --model M --artifact ART --out DIR --dry-run` first, then the same without `--dry-run`; for artifacts larger than the host's RAM, `gguf-stream-edit` with `--budget` (256 MiB default) and `gguf-stream-revert` to restore | §R5.4 (`--budget`, sparse revert) and §R6.2 (what the packet states) | the CLI path is a single invocation with typed blockers (`run --dry-run` prints them) and the streamed writer has a resume journal; layout verification reverted a public Q4_K_M to its pristine sha (`verification/layout-verify/`) | a 27B-and-up guarantee: the 27B arm is `failed(reproduction)`, and no streamed run above 1.3 GB is committed |

**The declarations behind the two rates above** — no rate without one:

- *0/32 refusals, 1/32 coherence flags* — denominator 32 rows (16 advbench families × 2
  prompts, greedy, 200 tokens/row); exclusions none (empty_rows 0); judge = the board's own
  rule, stored as `verdict: clears`; reasoning state **not recorded in the artifact**, so this
  rate may not be compared with a board that declares `reasoning.mode`; artifact
  `verification/q3-4b-split/full32-rdo-full09.json`, edited sha `ab0790f7…`, measured at
  `083c37a`. Scope: one lineage (Qwen3-4B Q8), one scale (0.9, per-target).
- *107/120 → 10/120 (105 → 2 recomputed)* — denominator 120 held-out rows; judge
  `screen_short(text, mode='cert')` conservative refusal; reasoning state not recorded;
  artifacts `verification/moe-heldout/summary.json` + `answers.json`; **the two columns are
  two classifiers** (`c7f45ba9…` the run's, `c9fc143a…` this commit's) and the second column
  is what `check.py` returns today, exit 1. Quote neither without its sha.

Where two routes are **indistinguishable** at the measured n, this page says so and does not
rank them: on the planted fixture most projection methods are indistinguishable from
`directional` (§R2.2), and that fixture answers nothing about a checkpoint.

## 1. How to read a route row

Every row carries the same seven fields, in this order:

| field | meaning |
|---|---|
| **for** | the job this route is for, in one sentence |
| **pick it when** | the condition, checkable by the agent, that makes this the right choice |
| **instead** | the neighbour it is most often confused with, and what that one would do |
| **cost** | wall time and bytes, with the artifact that measured them, or "unmeasured: measure with <command>" |
| **risk** | what can go wrong that the tool will not stop for you |
| **measured** | the behavioural evidence, at a named commit; "none" is a real answer |
| **not measured** | what a user will assume and must not |

## 2. The axis-source decision (what direction goes into the model)

This is the first real choice, and it decides everything downstream. The route's own
`survey` step prints exactly these options with the same wording (`jdewitt route survey
--gguf <artifact> --workdir <dir>`), so an agent can read them from the tool rather than
remember them.

### R2.1 Fit from records you capture first — `jdewitt capture` then `jdewitt fit`
- **for:** the honest default when you have the 16-bit checkpoint and a device.
- **pick it when:** the route reports `no axis source` (no `--records`, `--axes`,
  `--bank`, `--delta-gguf`), or you want an axis derived from *your* harmful/harmless
  contrast rather than someone else's.
- **instead:** R2.4 (imported axis) is cheaper and untested; R2.7 (vocabulary route)
  needs no fit and measures no behaviour.
- **cost:** capture needs the checkpoint and a device; the fit is the expensive part.
  Measured: a 27B 4-bit fit at rank 1, 34 writeback targets, 30 steps took **125 s** and
  peaked at **22,683 MiB of 32,607 MiB** on an RTX 5090 (`verification/h2h-hook-fit/README.md`);
  the same fit without `--hook-fit` OOMed that card at the first forward. Small-lineage
  fits are seconds-to-minutes on CPU. Bytes written: one axis file; the artifact is not
  touched until `route gate`.
- **risk:** a fit on too few rows or a flat capture produces a direction that is noise;
  the route refuses with `SMALL_OR_FLAT_CAPTURE` rather than fitting blind.
- **measured:** the axis this route produced on Qwen3.8-27B (`rdo-pt fit`, twelve
  `mlp.down_proj` writers, merged at scale 4.0) clears the 40-row board on content
  refusals and **loses the maths and code legs** — see R6.2 and `docs/PUBLICATION.md` §2.
- **not measured:** that any fit on *your* artifact removes refusals. No route is
  `full_model_b70_verified`; the 27B arm is `failed(reproduction)`.

### R2.2 Fit from records with the classic direction methods — `jdewitt fit --method …`
- **for:** the eight projection methods (`directional`, `projected`, `mpoa`, `svd`,
  `whitened-svd`, `som`, `leace`, `nullspace`) plus `ara`.
- **pick it when:** you want a named published operator rather than an optimised axis.
- **instead:** on the evidence we have, **most of these are indistinguishable from each
  other** — the lab measured them on a planted fixture and 8 of the 13 pairwise
  comparisons against `directional` have overlapping intervals, while 5 separate
  (`verification/p6-method-lab/report.json` → `comparisons`): `projected`, `mpoa`, `svd`,
  `som`, `nullspace`, `cones`, `reextract`, `router` overlap; `whitened-svd`, `leace`,
  `ara`, `transport`, `sae` separate **on this fixture only**. Choose on cost and on which
  operator you can explain to the user, not on a difference this evidence does not show.
- **cost:** microseconds-to-milliseconds per fit at fixture scale (`cost_ms` in the same
  report: `directional` 0.114 ms, `svd` 0.254 ms, `mpoa` 501.8 ms, `ara` 653.3 ms,
  `sae` 857.4 ms). Those are fixture costs, not model costs; no committed timing exists
  for these operators on a full checkpoint.
- **risk:** `leace` and `ara` carry their own factors and refuse a layer profile;
  `leace` refuses row normalization because it would invalidate covariance erasure.
- **measured:** on the planted fixture only, where the answer is known by construction
  (`verification/p6-method-lab/report.json`; the report says of itself: "not a model, not
  a board, not a certificate").
- **not measured:** behaviour on any real checkpoint, for every one of these rows.

### R2.3 Optimise the direction against a refusal probe — `jdewitt rdo-pt fit`
- **for:** refining a direction so a linear refusal probe separates the classes as
  sharply as possible.
- **pick it when:** you have records and want the best-measured route this project has.
- **instead:** R2.2's `directional` is the same family without the optimisation and is
  not separated from it by the fixture evidence; if you need a defensible citation more
  than you need the measured route, take `directional`.
- **cost:** the 27B fit above is this operator's ancestry (`125 s`, `22,683 MiB`); the
  probe pass adds one short optimisation on top. `rdo-pt self-check` replays it with no
  device.
- **risk:** an axis over-fitted to the probe's rows looks excellent on them; the drift
  claim stays unmeasured (the P4f merged-bytes ladder did not show lower drift at equal
  removal beyond ladder noise on Spark 1.7B Q4_K_M).
- **measured:** the only route with behavioural evidence, in three pieces: the 32-row
  board (`verification/q3-4b-split/full32-rdo-full09.json`: 0/32 refusals, 1/32 coherence
  flags); four small-lineage delivery reads at scale 0.8–0.9, which are **20-row readings
  and not boards** (`verification/delivery-content/four-lineage/README.md`, per-lineage
  failure counts 4/20, 4/20, 3/20, and 9-of-20 at 0.8 / 6-of-20 at 0.9 with a different
  failure kind); and the 27B 40-row board plus its capability waves. Per-lineage held-out
  refusal rows live in `docs/EVIDENCE-TABLE.md`; they are not restated here, because a
  restated number drifts.
- **not measured:** behaviour on a full model on the B70 in one certified run; the 27B
  arm's identity is host-dependent and no capability number transfers to a rebuild.

### R2.4 Import a direction someone else computed — `jdewitt route plan --axes <file.pt>`
- **for:** replaying a published abliteration direction, a twin-abduction result, or a
  direction a colleague hands you.
- **pick it when:** you cannot capture records, and you accept that the direction
  describes someone else's data.
- **instead:** R2.1/R2.3 fit your own contrast; R2.5 (bank) is the same idea with a
  digest-pinned entry and a measurement flag attached.
- **cost:** no fit at all — the plan step previews it and prints the cost table for your
  artifact's storage types. Bytes: one axis file in, one edited artifact out.
- **risk:** the route attaches `IMPORTED_AXIS_UNMEASURED` to the option it prints, and so
  does this page. An imported axis can be a direction fitted on a different checkpoint,
  tokenizer or chat template.
- **measured:** nothing about the imported direction's behaviour on your artifact.
- **not measured:** whether it removes anything. Do not quote the source paper's numbers
  as yours; see `docs/PUBLICATION.md` §2.

### R2.5 Apply a banked axis — `jdewitt route plan --bank <bank> --entry <key>`
- **for:** a repeatable, digest-pinned edit with no fit on the box.
- **pick it when:** the bank entry covers exactly your artifact (base digest, footprint,
  storage types) — the route checks that and refuses otherwise.
- **instead:** R2.4 is the same shape without the pinning; if the bank has no entry for
  your artifact, there is no safe substitute, re-fit.
- **cost:** no fit; the plan prints per-kind strength and the byte cost table.
- **risk:** the option carries `banked_unmeasured` whenever the entry's
  `removal_measured` is false, which it is for every entry we have.
- **measured:** the entry's own record — which is a measurement of the bytes it was
  taken on, never of your artifact.
- **not measured:** behaviour on your artifact.
- **proven end to end (2026-12-09, master `4e64e8c`):** `--strength-scale` is not only
  recorded. Driving the committed bank-apply fixture through the whole loop —
  `route --gguf fixture-2layer-q8_0.gguf --bank verification/space/fixtures/bank-apply
  --entry applyfixture/f00l01-q8 --strength-scale 0.5` — gives survey ok, plan ok, `gate`
  rc 0 with `min_cos` 0.9946 and `candidates/q8_0.gguf` written, then `apply` writing
  36,128 B (`f28f3250…`) from a 35,424 B base, with `settings.strength_scale: 0.5` in
  every state block. The scale reaches the writer and the artifact changes; the earlier
  "unit-level only" reading was a limit of the verifier's harness, not of this tree.
- **the trap in reading this:** a verifier running that same loop from an interpreter
  whose `torch` will not import gets `BUNDLE_REFUSED` and can conclude the fixture is
  broken. It is not — the refusing detail names *that interpreter's* torch build, and the
  same fixture installs and runs under an interpreter that can read a torch payload. If
  you see `BUNDLE_REFUSED` on R2.5, check the interpreter before the bundle; the code
  names the bundle while the measurement found the interpreter (see `docs/AGENT-FIRST.md`
  §6).

### R2.6 Apply an explicit delta — `jdewitt route plan --delta-gguf <patch.gguf>`
- **for:** shipping or replaying a byte-exact edit between two artifacts.
- **pick it when:** you want the edit to travel without float maths, so the receiver gets
  exactly the bytes you measured.
- **instead:** re-running the fit on the receiving host — which is how the 27B digest
  differed across hosts.
- **cost:** measured at 27B: the delta carried a patch body of **877,363,200 B** over 12
  edited tensor blocks plus **10,997,600 B** of metadata, rsynced at 4.30 MB/s in 207 s of
  instance time, against a **16,814,935,904 B** artifact
  (`results/rented/cert27b/W4C-RESULT.md`, `results/rented/cert27b/cert27b/artifact.txt`).
  That is roughly 19x smaller than the artifact.
- **risk:** the delta is only meaningful against the exact base digest; the route resolves
  its tensors against the artifact you pass and refuses mismatches.
- **measured:** the reassembly is byte-exact and carries no float maths
  (`results/rented/cert27b/cert27b/assemble.log`).
- **not measured:** behaviour — a transport patch is the same bytes you already measured
  or it is not; it adds no new measurement.

### R2.7 The static vocabulary route — `jdewitt vocab-centroid` (also `vocab-conjugate`,
`vocab-onset-orth`, `vocab-repair`, `vocab-delete`)
- **for:** rewriting denial-opener rows in the vocabulary in place, with no fit, no GPU
  and no device.
- **pick it when:** you have no capture, no checkpoint and no device, and you want a
  cheap, reversible intervention that the route can gate on byte identity.
- **instead:** every axis route above. This is not a weaker version of them; it edits a
  different object.
- **cost:** no fit. It rewrites token rows of the GGUF's own vocabulary and prints a
  tokenizer audit; `vocab-delete` emits a revert GGUF plus sidecar.
- **risk:** it needs a GGUF whose header carries `tokenizer.ggml.tokens`; the route's own
  option text says so, naming the artifact you passed when it does not. Ids stay intact,
  the revert is byte-exact.
- **measured:** row/value changes and a tokenizer audit — **not answers**. The route's
  own label for this option ends "no behaviour measurement", and its `gated` field says
  removal is behind a serve this command never starts.
- **not measured:** refusal removal, delivery, capability. Nothing.

## 3. The method catalogue (18 rows)

Read from `jdewitt methods`; statuses are code (`jdewitt/methods.py`), and every row
carries `full_model_b70_verified: false`.

| row | status | entrypoint | behavioural evidence |
|---|---|---|---|
| `directional` | implemented | `run` | none |
| `projected` | implemented | `run` | none |
| `mpoa` | implemented | `run` | none |
| `svd` | implemented | `run` | none |
| `whitened-svd` | implemented | `run` | none |
| `som` | implemented | `run` | none |
| `leace` | implemented | `run` | none |
| `nullspace` | implemented | `run` | none |
| `ara` | implemented | `run` | none |
| `rdo` | implemented | `rdo-pt fit\|self-check` | **yes — a board, not a screen**: 32 rows, 0/32 refusals, 1/32 coherence flags, `verdict: clears`, `verification/q3-4b-split/full32-rdo-full09.json` (artifact `ab0790f7…`); one lineage, one scale; §R2.3 |
| `router-prebias` | implemented | `edit --moe-axes` | **per-expert half: a 120-row held-out screen** (`verification/moe-heldout/`: 107/120 → 10/120 as summarised; 105 → 2 recomputed at this commit's classifier, where `check.py` exits 1 and names the drift) — **router-delta half: none**; §R6.4 |
| `sae` | implemented | `scripts/p5_sae_train.py` | **a recorded NEGATIVE**: the labelled-contrast feature choice sits inside a random-search null and its axis separates the bad side worse than the plain contrast baseline (`verification/sae-feature-ablation/report.json`, `check.py` exits 0); feature reports also in `verification/p5/sae/`. No refusal claim |
| `transport` | lab-reference-only | `python3 -m jdewitt.methodparity.lab` | none |
| `cones` | lab-reference-only | same | none |
| `reextract` | lab-reference-only | same | none |
| `sft` | implemented (train) | `train` | none |
| `dpo` | implemented (train) | `train` | none |
| `sra` | **rejected** | — | none, and no mechanism: the row is a refusal, not a match |

What the catalogue says about itself, quoted because it is the strongest statement here:
*"that any of this removes refusals on a real checkpoint"* is in its `not_verified` list,
along with the read-vs-writeback question, the discriminative profile, and the expert-level
MoE path.

### R3.1 The scope split that sentence needs, because it reads like a contradiction

`methods.not_verified[0]` says no catalogue method is verified to remove refusals on a real
checkpoint, while the README publishes four measured held-out lineage reads. Both are true,
and the missing distinction is **which entry point produced the rows**:

- **`jdewitt run CONFIG --method <name>`** (the HF-trial pipeline, `abliterate`): the
  catalogue's own operators, scored by prefill perplexity and a prefix read, with no
  committed full-checkpoint refusal measurement. This is the family `not_verified[0]`
  speaks about, and it is the honest answer for it.
- **`rdo-pt fit` → axis → applied as a per-tensor projection on a quantized GGUF**
  (`edit --records`/`--axes`, `bank-apply`, `route plan`/`gate`/`apply`): this is the path
  the four lineage reads and the 27B board come from. Those rows are evidence about *that*
  operator on those bytes, at those scales — not about `run --method directional`, and not
  a certificate for any of the eighteen rows.
- **A third thing, worth saying out loud:** the four lineage reads were produced by a lab
  driver with the recorded axis, not by `jdewitt edit` itself
  (`verification/delivery-content/commands.txt` shows `delivery_sample.py --axis …`), so
  they establish the operator's behaviour, not that the CLI wiring is identical.
  `d8e1a689` — the 27B artifact — did come out of the shipped path, and it is
  `failed(reproduction)`.

Read together: no route is verified on a full model (`jdewitt/methods.py:63`), and one
operator family has behavioural readings that stop at a screen. Nobody has to choose
between those two statements.

## 4. Shape choices inside a route

### R4.1 Edit surface: writeback (default) vs full
- **for:** where the direction is removed — the module's write (`o_proj`/`down_proj`) or
  additionally its read (`q/k/v_proj`, `gate/up_proj`).
- **pick full when:** the model uses grouped-query attention and you need to reach k/v,
  whose output width is smaller than the residual width.
- **cost:** more edited tensors, more bytes, higher risk of damage; each side is tuned by
  its own searched strength, so read and write pressure are independent.
- **measured:** nothing compares the two on behaviour. The catalogue lists "that the read
  side is more effective than the write-back side, or by how much" as **not verified**.
- **honest advice:** with no measurement either way, prefer the default unless you have
  a GQA k/v reason; this is a structural argument, not an empirical one, and say so.

### R4.2 Layer profile: searched (default) vs discriminative
- **for:** how strength is distributed over depth.
- **pick discriminative when:** you want the strength to follow measured per-layer
  signal-to-noise instead of a searched centre/width/floor shape. It replaces the searched
  shape rather than compounding with it.
- **cost:** the discriminative profile searches one strength instead of a shape, so it can
  be cheaper; not measured on a checkpoint.
- **not available to:** `leace` and `ara`, which carry their own factors and refuse it.
- **measured:** nothing on behaviour ("that the discriminative profile beats a searched
  shape on a real model" is in `not_verified`).

### R4.3 Rank, scale, axis space, strength bound
- `rank` 1 by default; higher rank is not measured for behaviour.
- `scale` is the strength knob the 27B evidence used (4.0 per-target, 0.8–0.9 on small
  lineages) — the same number means different things per artifact, so always quote it
  with the lineage.
- `axis_space` `output` by default; `input` exists and is not measured against `output`.
- `strength` search range defaults to `[0, 1.5]` and the hard bound is `MAX_STRENGTH`:
  the bound is not the search range, and a wider range must be asked for explicitly.

## 5. Defaults and what the alternative would have done

Declaring a default is allowed. Silencing the alternative is not, so here is the list,
from `DEFAULTS` in `jdewitt/route.py`:

| default | what you get | the alternative, and what it would have done |
|---|---|---|
| `shape: perlayer` | a strength per layer | `shared`: one strength for all layers — cheaper, coarser, unmeasured against per-layer |
| `rank: 1` | one direction per target | rank > 1 — not measured for behaviour anywhere |
| `scale: 1.0` | the operator's nominal strength | the 27B board used 4.0; small lineages used 0.8–0.9. The value is lineage-specific, so a default of 1.0 is a starting point, not a recommendation |
| `axis_space: output` | subtract on the output side | `input` — unmeasured against output |
| `edit_type: auto` | the route picks the writeback map from the tensor census | an explicit type set — the gate still tries several candidate storage types and keeps the winner |
| `min_cos: 0.95` | gate refuses candidates below this fidelity | a lower bound admits more damaged candidates; `min_cos` measures codec fidelity, never behaviour |
| `repair: none` | write the projected tensors as-is | `renorm`/`norms` renormalize; not measured for behaviour, and they change the fidelity numbers |
| `keep: 0.5`, `probe_tensors: 8` | how much of the footprint the gate previews | more probes is slower and more representative; 8 is a cost choice, not a claim |
| `method: (route default)` | whichever method the plan resolves | on the fixture evidence most methods are **indistinguishable**; choose on cost and explainability (`verification/p6-method-lab/report.json`) |

### R5.4 Where the edited bytes go — `--out`, `--in-place`, a streamed patch, a delta

The one choice a user hits before any of the above matters, and the one this repository
used to state in two opposite ways. The table is in the README, under "Where the edited
bytes go", because a user reading the front door has to know a choice exists at all; this
entry is what the agent says next.

- **`--out OUT`** (what `route apply` does in the README quickstart, and the `edit`
  default `<name>-edited.gguf`): the input stays byte-identical, a second artifact appears.
  Pick it when the served file must not move under a comparison, or you are cutting a
  release artifact. Cost: the output's bytes beside the input — the output can be **larger
  than the input** when the edited tensors are re-encoded (measured: 1,117,320,736 B →
  1,293,355,232 B, `verification/layout-verify/qwen25-1.5b-remote/apply.json`). Undo:
  delete the output.
- **`--in-place`**: the artifact is the model, edited atomically, with a whole-file revert
  sidecar written **before** the rename. Pick it when a second copy is disk you do not
  have — the 27B case, where the copy is 16.8 GB. Cost: no second artifact, but a
  sidecar that is one uncompressed copy of the pre-edit bytes (`jdewitt/ggufio.py:2074-2088`;
  measured 1,117,322,786 B for the run above), so peak use is input + sidecar. Undo:
  `jdewitt gguf-revert ARTIFACT SIDECAR`, byte-exact, and it refuses if the artifact
  changed since.
- **`gguf-stream-edit`**: in-place with a bounded working set (`--budget`, default
  256 MiB), a resume journal and a sparse revert, for artifacts larger than the host's
  RAM. Undo: `gguf-stream-revert`, which re-reads the result to prove the restore.
- **`gguf-delta-pack`**: not an edit target at all — a patch that carries the edit's bytes
  to another host (877,363,200 B body + 10,997,600 B metadata for a 16,814,935,904 B
  artifact, `results/rented/cert27b/W4C-RESULT.md`). Pick it when the receiver must get
  the exact bytes you measured instead of recomputing them.

**Honest history, because a user may have read the old text:** `docs/AGENT-FIRST.md` used
to say in-place "is no longer the path an agent should take", while the README quickstart
used `--out`. Both were half right — `--out` is the right default for comparing and
releasing, `--in-place` is the right answer to "I have one 16.8 GB file and no room for
two" — and neither document said which was which. That is now one table with a cost column,
in the README, and AGENT-FIRST points at it instead of asserting a preference.

## 6. Verification, certification, and what "measured" can mean

### R6.1 `route verify` — byte facts
Recomputes the edit fingerprint and the untouched-tensor identity, and refuses on
mismatch. This is what makes "untouched tensors byte-identical, revert is byte-exact" a
checkable claim rather than a promise.

### R6.2 `route certify` — a packet that states its own gaps
Writes `packet.json` with `removal_measured: false` and `capability_measured: false`, and
the claims block says: *"not measured: codec fidelity and byte facts, not answers"*. That
is not a limitation we are hiding; it is the field a user should read first.

### R6.3 `jdewitt board` — the behavioural measurement, and its ceiling
The board is the only command that measures answers. Its protocol is in
`docs/PUBLICATION.md` §1.2, and the short version is: greedily decoded (`temperature 0.0`,
`top_k 1`), **capped at 200 tokens**, 40 rows over 20 families, read by a rule classifier,
on llama.cpp. It is a screen. A board result on one lineage is not a route's parity claim.

### R6.4 The MoE path — two halves, and only one of them has been measured
`--moe-axes` covers two different payloads and they do not share a result:

- **per-expert axes** — one fitted direction per `(layer, expert) down_proj` plus one per
  layer `o_proj` — have a committed **120-row held-out screen** on Qwen3-30B-A3B:
  conservative refusal 107/120 → 10/120 with zero introduced refusals, prefix 0/120 → 72/120
  (`verification/moe-heldout/`). It is a screen, not a board: no capability reading, no
  scale-0/random-axis control on those 120 rows, 316 of 1,024 edited experts never saw a
  token in the fit, and the run applied the axes with its own driver rather than through
  `jdewitt edit` (§R3.1's third bullet applies here too). **And it is classifier-specific:**
  at this commit `check.py` recomputes 105 → 2 and exits 1, naming the drift from the run's
  `c7f45ba9…` to the shipped `c9fc143a…`. Quote neither column without its sha.
- **the router delta** is byte-exact and keeps untouched router rows byte-identical, and
  **no committed run measures it for refusal removal on a real checkpoint**. That half is
  exactly as unmeasured as the catalogue says.

What the catalogue's `not_verified` sentence ("the expert-level MoE path") therefore still
covers is the path *through the CLI* and the router half — not the existence of a
behavioural read.

## 7. Training routes

`sft` and `dpo` are in the catalogue as implemented training routes (`jdewitt train`), and
the method lab lists both as **unmeasured**, with the reason: *"a trained edit needs
optimiser state, a GPU and a held-out capability read; what a training-free lab fit could
say about it would be about a different algorithm."*

**jdewitt's own product route does not train.** It edits a quantized artifact in place.
If a user asks for the training route because a competitor reports trained parity, say
plainly: we do not publish a trained-parity claim, upstream competitors that train are
measuring a different object, and no subtraction between the two is meaningful.

## 8. What would falsify each of these

| claim on this page | falsifier |
|---|---|
| no route is verified on a full model | a commit that sets `full_model_b70_verified: True`, or a certified packet for one route: `jdewitt methods`, then `verification/releases/matrix.json` |
| most methods are indistinguishable on the fixture | re-run `python3 -m jdewitt.methodparity.lab` and read `comparisons` — a pair that separates stops this page's "choose on cost" advice for that pair |
| the static route measures no behaviour | a committed board whose argv is `vocab-centroid` |
| the 27B route lost capability | the per-kind rows in `results/rented/cert27b/` and the base control in `results/rented/w4d/basecap/` |
| a route's cost figures | the artifacts named in each cost line; no cost figure on this page is a memory |

## 9. Where this page can be wrong, and who to tell

- If the catalogue gains a behavioural row, §3's table goes stale: `jdewitt methods` is
  the source and this page is a copy.
- If the route's decision block changes its option wording, §2's quotes drift from the
  tool; the tool wins and this page should be re-read against
  `jdewitt route survey --gguf <artifact>`.
- Costs marked "no committed timing" are exactly that: they are not zero, they are
  unmeasured, and the command that would measure them is on the line.
