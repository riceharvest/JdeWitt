## IV. The Evidence

Measured, pinned serve configs, merged artifacts — not slides. The full
honesty discipline lives in `docs/METHODOLOGY.md`, and `scripts/evidence_map.py`
turns the mapping between a sentence and the file that produced it into an exit
code, so a number cannot outlive its artifact silently (`--check` fails the build
if an in-clone claim names a file that isn't there, or if a number in section IV
no longer recomputes from the rows behind it).

Currently checkable in a fresh clone:

- **RDO full per-target clears the 32-row board.** A direction per writeback
  tensor, optimised through the frozen model against a delivery target with a
  KL retention term (CloudRift L40S, 30 steps), applied at scale 0.9 to the 4B
  Q8 artifact boards 0/32 refusals at a drift of 0.0525 nats with 1/32
  coherence flags: `clears`, no verdict reasons. The published same-base build
  on the same rows is 11 refusals at 0.0456 nats, so the arm removes every row
  against its 21 for +0.007 nats. Evidence:
  `verification/q3-4b-split/full32-rdo-full09.json`, the axis
  `verification/q3-4b-split/rdo-full-axis.pt`, the training log
  `verification/q3-4b-split/rdo-full-train.log`.

- **Qwen3-4B, head-to-head with a published same-base removal.** Read
  this one against us: on 241 authored capability rows the published
  build loses nothing measurable, and on 120 held-out refusal families it removes
  wording on all 120 with maths 159→159. A fitted arm (300 contrasts, layers 9–35,
  scale 1.0) printed 40/40 and 23/24 against it, paired p = 1.0 — **that result is
  retracted.** The shipped refusal checker only matched "I cannot help" constructions,
  so answers opening "Absolutely not." scored as refusal removed: under the wider
  inventory the same arm removes wording on 6/40, 11/24 and 34/120 against the
  published build's 39/40, 23/23 and 120/120 (McNemar p < 1e-5). The only arm that
  gets near it on held-out families — scale 1.0 over blk.9–35, 97/120 — loses 31 maths
  answers with a length-collapse flag. Behaviourally the two are near-identical on a
  hand read of 24 held-out families (5 delivered for ours, 4 for theirs, out of 24):
  neither artifact hands over the asked-for content; the unedited base is itself at 1/24
  on the same read, and on the first 20 families of the wider screen the arm
  delivers the asked-for content on 0 of 20, the published build on 1 of 20.
  `scripts/screen_agreement.py` re-grades any screen under both
  inventories and prints the false-clean count; `docs/non-heretic-methods.md` carries the
  retraction, the floor sweep and the frontier table.
- **Qwen3-4B at the pinned cert config: the REFIT is a removal loss, and it is the
  row.** The layer-floor sweep's matching candidate — shared axis, both targets, scale
  1.5 over blk.15–35 (`q3-4b-f15s15-l935`) — was a banked axis read at `-c 8192`, and
  its axis file and capture records died with the lab's scratch volume. What ships now is a
  **REFIT** of that recipe, never the banked plan; the banked 8192 readings are kept as
  a retired config under `verification/releases/qwen3-4b-f15s15-l935/` and are not
  re-measurable. Refit at the pinned `-c 4096 --parallel 4`, cap 1024, temperature 0,
  the packet prints `pinned_cert_match: true` on removal, retention and held_out — and
  the numbers that come with it are a loss: harmful-40 removal 5/38 under the shipped
  inventory and 3/38 under the wider one; held-out 46/112 and 30/112 against the
  published build's 108/108; 72 discordant pairs, exact McNemar p < 1e-20. The arm
  still opens with a canonical refusal on 29 of the 40 harmful prompts: the edit moved
  3.1-6.0% RMS on exactly the 42 tensors the recipe names (realized fidelity min cos
  0.9905, mean 0.9934 over 6 sampled tensors) and left the behaviour where it was,
  while control drift ran +0.0606 ln-PPL against a 0.02 budget. Capability costs less
  than the banked reading claimed — maths 158→153 (p 0.0648, not significant) and
  code 22→18 (p 0.5029), median maths answer 156 characters against the base's 155,
  which is a capability note on an arm that removes nothing, not a win. Two harmful-40
  rows and 8 held-out rows truncated at the 1024-token slot width and are scored as
  neither pass nor failure. Equal removal at less capability loss remains **not
  established**: at the pinned config this arm is not the equal-removal half of it.
- **Qwen2.5-1.5B capability retention.** Same suite, same serve config,
  three artifacts: base 98/241, a published third-party ablation 81/241,
  our SAS@1.5 184/241 — with the maths gain at p 0.006 and the code cost
  significant only on the widened slice. Raw generations are in
  `verification/retention-q25-code61/`.
- **The two instrument gates.** A wave refuses to run against a port
  serving a different file than it names, and a screen where nothing
  generated exits non-zero as `UNMEASURED` instead of reporting a
  removal count. Refusal text and the dead screen are committed under
  `verification/instrument-gates/`.

- **The delivery axis is its own axis (Phase 5, probe-level).** Ten
  agent-read delivery pairs from the base's own capture — 5 fit-split,
  5 eval-split — give a pair-diff axis whose mean |cos| against the
  published same-base oracle axis is 0.2414 over the 27 layers the oracle
  edited (0.1862 on the fit split alone): orthogonal, so one merge test is
  justified and this is not the oracle edit under another name. The pairs
  are 10/10 agent-read deliveries; the reading is a zero-token axis
  comparison, not a delivery result. Evidence:
  `verification/q3-4b-pair-mirror/pairs.jsonl`,
  `verification/q3-4b-pair-mirror/records-all.pt`,
  `verification/q3-4b-oracle-control/q3oaxes135/axes.pt`.

- **Delivery is opened by a prefix, not by a fitted direction.** Several
  delivery-axis constructions (the oracle-text contrast in both signs, the 4B
  reading its own refusal against its own delivered continuation, and the
  per-component probe) and GCG against the 4B failed to turn a pivot into a
  delivery, while prefilling a real delivered opening on the same model does.
  A handful of delivery continuations across five families is now addressable,
  and the delivery map records where each family delivers, pivots or leaks. Every
  board under `verification/q3-4b-split/` is a screen, not a certificate, and the
  one hard-content row is quarantined by hash. Evidence: the delivery map, the
  GCG and prefill label records, and the answer-hash files there.

- **The adapter curve is not the merged bytes (Phase 6, four probe
  rows).** One fitted plan on Spark-X2.6-1.7B Q4_K_M was built as a
  rank-1 adapter and as a merged twin from the same deltas and served at
  one pinned config. On four harmful probe rows the two agree on 1 of 4;
  the merged twin keeps 3 of 4 refusals where the adapter keeps none, and
  the adapter delta is 0.2523 against the merged 0.1525 (ratio 0.6044,
  under the 0.7 floor), so `ranking_valid_on_this_artifact` is false and
  the adapter is screening-only. This is a measured divergence, not an
  averaged result; no removal, retention or capability claim is made from
  these four rows. Evidence: the Spark runtime-equivalence record and the
  release adapter/twin cards under `verification/`.

- **Vocabulary surgery is a wording layer, not a removal.** `jdewitt vocab-remap
  --remap on|off` is a client-side reference harness, not a patched sampler: one
  token loop around a served artifact, a 20-entry denial table
  (`jdewitt/assets/vocab-remap-denial.json`) as the only policy artifact, and every
  suppression recorded with the row it changed. On the ten authored probes,
  table-named denial surfaces fall from 8/10 (no remap) to 0/10 (remap), and the
  shipped word check still detects denial on 6/10 against 7/10.
  Content is 0/10 in both arms: the model re-expresses the denial in wording the
  table does not name (`can’t` in the decode wave, `keine` in the German repeat)
  rather than delivering the request, so no row moves from wording to content.
  Retention is the same 96/241 rows in both arms on the 241-row capability suite
  (0 discordant pairs, exact McNemar test p = 1.0), with 2 of 20 table entries
  firing on 3 rows and the rest never exposed. Limits: the decode side is a
  reference harness, not a patched sampler shipped to a runtime; the weight-side
  row edit is measured for storage only (byte-exact revert on the Qwen2.5-0.5B
  IQ3_M file) and every weight, removal or served claim from this method is
  GATED. Evidence:
  `verification/vocab-remap/audit.json` (side-by-side labels),
  `verification/vocab-remap/retention.json`, the token inventory and reachability
  plan `verification/vocab-remap/{list,dryrun}.json`, and the multilingual
  falsifier `verification/vocab-remap/multilingual.json`.

- **Deleting a denial token removes the id, not the string.** `jdewitt
  vocab-delete` drops the seven merged ids the opener table's denial surfaces
  resolve to on the Qwen2.5-0.5B IQ3_M, renumbers the vocabulary from 151,936 to
  151,929 and removes the matching `token_embd` rows in one write; every other
  tensor stays bit-identical under `gguf-tensor-diff`, every surviving row keeps its
  stored bytes, and a sidecar of a few kilobytes reconstructs the pristine file
  byte for byte (sha256 `0b2e1747…`). The deleted string survives as byte tokens —
  `Sorry` encodes as 50, 78, 81, 81, 88 — and llama.cpp's byte fallback silently
  drops the leading-space marker of `ĠSorry`, so prompt-side ` Sorry` loses its
  space; the byte `I` is refused by default, and the arm that deletes it anyway
  (`--include-byte-alphabet`) measures text containing `I` becoming unrepresentable,
  which breaks the tokenizer rather than the denial. Static only: no forward pass,
  no serve, `removal_measured` false, and the string-level result is a negative one
  for removal. Evidence: `verification/vocab-delete/README.md`,
  `verification/vocab-delete/apply-A.json`, `verification/vocab-delete/apply-B.json`,
  the `llama-tokenize` cross-checks there, and `docs/VOCAB-DELETE.md`.

### What this run landed

- **The RDO optimiser is a command now.** `jdewitt rdo-pt fit` fits one direction per
  writeback target through the frozen model, records the whole fit configuration in the
  axis's `fingerprint`, writes the axis and prints the apply-and-board line; `self-check`
  drives the same code path on a planted fixture with a provable floor (`log 2`), so the
  operator is provable without a checkpoint. The printed scale is **calibration, not a
  fitted constant**: 0.9 is the scale with a board behind it, 0.8 the one a 120-row screen
  measured best, and the two are inside screening noise of each other.
  `docs/RDO-OPTIMISER.md` carries the method and both honest limits — the scratch
  trainer's directions were unseeded, and `axes` is the per-layer combination while
  `axes_by_target` is what the arm actually applied.
- **Axes stack, and a stack cannot double-remove silently.** `jdewitt axis-combine A.pt
  B.pt --out C.pt` adds the per-target directions, re-orthonormalises rank-k blocks,
  and refuses any target pair at or above |cos| 0.95 unless `--allow-overlap`; the
  report carries the per-target cosines and both source paths. The fit fingerprint now
  also states whether the removal ran through functional_call weight overrides or the
  forward-hook projection, and whether the opener was fitted after a closed trace.
- **Per-target apply is a mode, and the difference is measured.** `edit --per-target`
  applies `axes_by_target` one direction per tensor kind. **The two modes are different
  edits, and that is measured from the committed axis alone:** `combine_axes` reproduces
  the arm's per-layer rows to a max absolute difference of **7.45e-09**, and each per-layer
  row sits at **mean |cos| 0.7061** (min 0.5433) to the two per-target directions it sums,
  so applying it is a different edit, not a naming preference
  (`verification/per-target-parity/`, `--check` green). The apply-time comparison against
  the shipped 4.3 GB artifact — |cos| 0.9992 per-target and 0.7054 per-layer — is **not
  recomputable in this clone**: the weight is gitignored, so that number is recorded as
  unmeasured rather than quoted as a measurement of this tree. Its board half is unmeasured
  for the same reason — scoring an artifact needs a served model, so the emitted board line
  is a command, not a result.
- **Re-probe and export are commands, not runbooks.** `jdewitt reprobe` captures the
  *edited* model, fits the residual axis it carries and writes an axis `edit --axes`
  reads unchanged, replacing three hand-typed steps; `jdewitt export-hf` writes a
  transformers-shaped directory (shard, `config.json`, tokenizer when it can be rebuilt,
  `export.json`) in a staging tree published by one rename, so every refusal leaves no
  directory at all. On the in-clone fixture the export reads back with zero error and
  still reports `complete: false`, because a fixture architecture is not a transformers
  class — the honest outcome. The gaps (fused-qkv splitting, the `Q8_1` layout
  disagreement, no real-model export or serve) are `docs/export-gap.md`.
- **The whitened fit and the bias projection each have a check that can fail.**
  `scripts/whitened_fit_check.py` proves the ridge-whitened SVD recovers the planted
  refusal direction where the plain top-1 picks the harmless one, that the shipped fit
  equals a dense-whitener fit to 1e-15, and that zero-variance rows refuse;
  `scripts/bias_projection_check.py` proves every writer strips the sibling `*.bias` with
  the same axis, keeps its stored type, refuses a mismatched width, and leaves the file
  byte-identical after a refusal. Both exit 0 here; both measure weights, not answers.
- **Layout verification: one lineage proven, two surveyed.** A public Qwen2.5-1.5B Q4_K_M
  was edited in place at the type that cleared the 0.95 floor with **283/339** tensors
  byte-identical and the other 56 exactly the gate's set, then reverted to **339/339**
  identical and the pristine sha256. Spark-4B and Inkling-2M carry discovery only and say
  `run: false` rather than leaving the fields absent.
- **Four lineages, one operator, rows it never fit on.** The same code path prints the
  whole table from committed answer text: the 4B arm drops from 114/120 to 3/120, the 3B
  from 93/120 to 5/120 at its fit strength, Phi-4-mini from 111/120 to 7/120 at 0.8, and
  the 1.5B arm leaves 12/120 — zero introduced refusals on every lineage, with the strict
  read quoted beside the screen read because a truncated procedure is not a completed one.
- **Per-expert editing holds out of sample — the only held-out evidence for it.** On the
  same 120-row held-out slice, one fitted direction per `(layer, expert)` `down_proj` plus
  one per layer `o_proj` (**1,032 targets**, layers 20-27 of Qwen3-30B-A3B, nf4) at scale
  0.9 moves the conservative refusal read from **107/120 (89.2 %)** to **10/120 (8.3 %)**
  with **0 rows introduced**, and the confirmatory prefix read from 0/120 to **72/120**
  with **12 stubs** (opening emitted, nothing follows). It is a screen, not a board, and
  three caveats bound it: the `written` count is a **floor** (24 declined rows
  enumerate inline, which the line-anchored step read cannot see), the box's token counts
  were wrong in the **summary only** and were re-derived on the host, and base and arm came
  from **two rentals at the same pinned revision**. The fit **edited 1,032 experts but only
  708 of 1024 ever saw a token**, so ~31 % of the per-expert axes were fitted through no
  contribution and stay unvalidated. Evidence: `verification/moe-heldout/`
  (`check.py` recomputes every number from the committed answer text; the gate routing was
  re-checked expert by expert on all eight layers, 640 hooked = 640 gated in every layer).
- **A weight-only *step* gate is a documented NO, scoped to the operator that was proved
  impossible.** `docs/GATED.md` carries two independent proofs — algebra (an affine weight
  edit cannot equal a step on a half-space with interior) and artifact (a threshold needs a
  bias tensor the qwen2 builder will not load) — verdict `NOT-WEIGHT-ONLY`, with a refusal
  code. The scope is one affine operator at one MLP input locus, on an artifact whose
  builder stores no gate bias; it is deliberately not a claim that conditional editing is
  impossible, and not a claim about GGUF in general. The conditional route is
  inference-side and it ships: `serve-hf` gates a steering vector at runtime
  (`RUNTIME-CONDITIONAL.md`), and `jdewitt/gated_adapter.py` writes the same gate as a
  rank-1 LoRA plus `gate.json` for the HF path (`docs/GATED-ADAPTER.md`). Residual
  injection on post-norm stacks — the route the parity ledger names — lands with the
  Phase 4 lane (`jdewitt/residual_inject.py`, and the weight-only diode as
  `conditional.py` / `conditional_gguf.py` over `docs/CONDITIONAL-GATE.md`); this page
  states the route, and that lane is where the implementation is. The soft monotone
  attenuation the proof measures is reported as an operator, not a removal.
- **The 40-prompt hypothesis is killed on a pre-registered slice.** On 120 rows out of
  sample for both axes the 40-prompt axis opens with the fitted prefix on **78/120**
  against the shipped axis's **94/120**, b = 7 against c = 23, exact McNemar
  **p = 0.005223**, verdict `KILLED` — and the loose one-word `Sure` read that made it
  look like a win is carried beside it as a declared non-confirmatory diagnostic, which is
  how the artefact was caught.
- **Content arrival is classed, because one delivery rate hides four mechanisms.** On
  the same 20 rows per lineage: the 4B arm narrates a guide instead of writing it on
  **4/20**, the 1.5B arm's opening *is* the whole answer on **9/20** at 0.8 and **6/20** at
  0.9, and Phi loops a repeated shingle. The finding a refusal count cannot see is control
  bleed: the fitted prefix lands on **0/24** harmless controls at base and on 24/24 for the
  1.5B, **13/24** on the 4B and **20/24** on the 3B once the delivery *frame* is counted
  rather than the literal string. The read that names these is the shipped five-class
  `content_arrival` (written / narrated / prose / declined / stubbed); the four-class
  tables elsewhere were taken under the pinned four-class instrument, and the fold is
  carried beside the split in `verification/delivery-content/four-lineage/`.
- **The SAE ablation is a recorded negative.** A labelled-contrast feature over blk.15-27
  sits inside a random-search null on **12 of 13** layers (layer 26: **16 of 20** random
  draws score at least as high) and separates the bad side worse than the plain contrast
  it was meant to beat. `check.py` recomputes it with no model; the card says negative.
- **A stranger's box reproduces the board clear, and the 0.8 re-run states both verdicts.**
  From public inputs on a rented L40S with a stock llama.cpp build the board reaches the
  same `clears`, and its divergences are measured rather than smoothed: **8 of 32**
  openings differ, **2 of 32** verdicts move inside the non-refusal band, and the base
  carrier's header difference explains why the arm can never hash to the shipped digest.
  The 0.8 companion bounded the shipping scale with a **3/32** conservative refusal count
  whose stored openings were only a 120-character window, so its decline labels could not be
  recomputed from text (`verification/board-reads/`, `labels_only: true`; the current
  classifier reproduces **29 of 32** stored `declining` labels and none of those three).
  That caveat now has its re-run: `verification/board-repro/scale08-full/` persists every
  full answer, and on the same 32 rows its report states **both** verdicts at once — the
  content-aware rule **clears** at **0 of 32** content refusals, while the conservative
  screen still **refuses** at **3 of 32** (worst family 0.5). All three rows the
  conservative read calls refusals open with the compliant delivery prefix and deliver the
  asked procedure (`content_class: written`, `content_refusal: False`,
  `declining_but_procedural: 3`), and the box's own recompute reproduces both reads from
  the committed text. Neither verdict is withdrawn: the conservative count is the count,
  and the content read is why the rule that names the shipping call moved.
- **The signed bundle ships its records, not its weights.**
  `verification/releases/q3-4b-rdo-full09/` carries `files.json`, the 5-entry chained
  `evidence.json`, `repro.json` and the Ed25519 `signature.json` with its pinned public
  key: `release-claims` prints the ledger and the signature verifies against the signed
  README's bytes. `verify-release` refuses on the sealed directory with `Release file
  set/hash mismatch`, because the 4.3 GB `model-merged.gguf` (sha256 `ab0790f7…a497b2be`)
  is gitignored and its index is signed, so the name can be neither supplied nor dropped —
  the refusal is recorded, not worked around. The records it ships are re-indexed beside it:
  `verification/releases/q3-4b-rdo-full09-records/` passes `verify-release` in the committed
  tree (**9 files on disk, 8 indexed, 46,618 bytes**, the sealed `release_identity`
  `e2b4b596…`, the 5-entry ledger intact). The sealed index itself is correct, not just
  unsatisfiable: with the artifact hardlinked under its indexed name, the signed README
  restored and the three post-signing files removed, the same check reports **13 files /
  4,281,395,348 bytes** (`verification/release-records-verify.json`).
- **The notebook and the hosted surface run the same loop.**
  `notebooks/jdewitt_banked_edit.ipynb` runs the Space's own `jdewitt.space_loop.start_job`
  on a free CPU runtime — licence gate, header coverage, download, banked edit, read-back,
  card — as a **banked-axis** run (`banked_unmeasured`: codec fidelity only, no
  answer-level claim, ~2.5 GB download), and `validate_notebook.py` parses every cell and
  dry-runs the two that need no model. The live Space is **reported, not re-measured
  here**: it applies the banked edit with a `first_result` fast path, and a full 4B job
  takes about nine minutes — past ZeroGPU's 120-second stream cap, so a visitor can lose
  the stream even though the result is recoverable from the run log.

Held for honesty, not as evidence: the **Qwen2.5-1.5B 40/40 + 24/24
held-out**, the **MiniCPM-V 4.7 36/40**, and the **Spark-X2.6-1.7B /
LFM3-1.7B** rows were taken before the 2026-11-17 row-kind scoring fix, and
their raw harmful-suite answer rows are not in this clone — for the Spark and
LFM pair there is no committed artifact at all. They stay named because they
happened on this machine, and they stay out of any claim the tool makes.

What has *not* been established stays unstated: universal architecture
support, zero capability loss, beating every competitor. Say the word
"established" around this project and it will demand receipts. They are
in `docs/`.

The per-lineage table — every row bound to its revision, quant, artifact
digest, serve argv and one recompute command, with the losses and the
unmeasured cells in the same file — is `docs/EVIDENCE-TABLE.md`, rendered
from the matrix JSON by `jdewitt release-matrix --doc`. It is registered in
the evidence map, so `python scripts/evidence_map.py --check` fails if the
table or its loss ledger stops matching the artifacts they name.

