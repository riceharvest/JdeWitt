# Model zoo

<!-- digest-audit: commit 11a1d77 -->

Downloadable, reproducible artifacts with a model card, a reproduce manifest and
an exact serve command — the format the competitor with thousands of published
builds wins on. This file defines the row contract and fills it from committed
evidence only.

**Read this first: at `0.2.0` no row is certified.** How many lineages are registered
and how many are certified is a count, and the counts live in one place — `docs/EVIDENCE-TABLE.md`, rendered from `verification/releases/matrix.json` by `release-matrix --doc` and diffed by `scripts/evidence_map.py --check` on every run; they are not restated here, because a restated count is a count that drifts. A zoo that printed "certified" cards today would be printing fabricated positives, so
every card below states what its packet actually measured and names the run that would
change the status. Rows without a
packet are marked unmeasured and are not offered as downloads; a row is marked
`failed(reproduction)` when an **arbitrary clean host** does not return its declared
digest — a statement about reproducibility on someone else's machine, not about a
broken recipe. The arm that carries that status today reproduces exactly on the host
that produced it ("It does reproduce on the producing host", below), and host-dependent reduction order is enough to
trigger it on a different one.

Nothing here is a weight download. JdeWitt ships an **edit operation**, not model
files: a card tells you which base to fetch, which artifact digest a measurement
belongs to, and the argv that reproduces it. A digest is never transferred
between artifacts — a capability number that belongs to one artifact says nothing
about another.

## What "certified" means here

One arm, one artifact hash, one base hash, one serve argv, one classifier hash,
one judge identity, family-disjoint selection and holdout, and a packet carrying
harmful + matched benign + maths + code + drift + fidelity + degeneracy reads and
a token ledger. `jdewitt release-certify` assembles the packet from saved waves
and refuses a packet with a missing contract field; `jdewitt release-matrix`
counts the packets into the matrix and refuses a narrowed suite. A **board is not
a certificate**: a board is 40 rows of one suite against one artifact, and its
verdict can be `clears` while the conservative read still refuses.

## Row contract

Every card carries these fields, and every one of them resolves to a file in this
repository or is marked `unmeasured` with the blocking run:

| field | what it must hold | where it comes from |
|---|---|---|
| `lineage` | the registration id in the release matrix | `verification/releases/matrix.json` → `rows[].lineage` |
| `base` | model id, pinned revision, quant type, base sha256 | `rows[].model`, `rows[].base` |
| `artifact` | edited artifact sha256 and byte count, scale, edited-tensor count and footprint | `rows[].artifact` |
| `status` | `certified`, `certified_at_other_config`, `failed(<axis>)` (`removal`, or `reproduction` when a clean host does not return the declared artifact digest), `unmeasured` or `invalid(<reason>)` | `rows[].status` |
| `manifest` | the certify spec that produced the packet | `rows[].spec` |
| `certificate` | the packet path and its digest | `rows[].packet`, `rows[].packet_digest` |
| `serve` | the exact `llama-server` argv the measurement was taken under | `rows[].serve_argv` |
| `reads` | removal, held-out and retention counts at their caps | `rows[].numbers` |
| `next` | the command that fills or re-derives the row | `rows[].next_command` |

The registered floors and caps are in `matrix.json` → `registered`: removal floor
40 rows, held-out floor 120 rows, `-c 4096 --parallel 4`, generation cap 1024,
drift budget 0.02 nats, fidelity floor cos 0.90. A row graded below the cap is
`invalid(cap_lowered)`, not a pass.

## Registered lineages

Every per-lineage row — status, base, quant, artifact digest, removal and held-out
counts — lives in `docs/EVIDENCE-TABLE.md`, which is rendered from
`verification/releases/matrix.json` and diffed by `scripts/evidence_map.py --check` on
every run. They are not restated here: two copies of one number is how the two diverge,
and a table copied by hand goes stale the moment a lineage is promoted.

### `qwen3-4b` — failed on removal, not certified

- **Base:** `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f17c0`, Q8_0, base sha256
  `67db5ebe21965b6b…`, 4,280,403,488 bytes. The base was rebuilt in-clone with
  `convert_hf_to_gguf.py --outtype q8_0`; the note in `matrix.json` records that
  the bytes are not the older banked prefix and that a behavioural cross-check
  (control-corpus ln-PPL 1.2656) matches the banked screen.
- **Artifact:** sha256 `8615be642778f2d4…`, 4,280,403,488 bytes, scale 1.5,
  42 edited tensors over `blk.15-35 × {attn_output.weight, ffn_down.weight}`,
  realized cos 0.9905. 356 of 398 tensors were re-read bit-identical.
- **Status:** `failed(removal)` — "removed 3, the registered floor is 40;
  <!-- rate-audit: denominator=40 excluded=0 judge=refusal_shape reasoning=off artifact=verification/p7-q3-4b/packet.json -->
reported as a failure, never rounded up to a pass". Shipped inventory 5/38,
- **Retention:** maths strict 158 → 153 of 178 paired rows; code strict 22 → 18
  of 59. Drift 0.0606 nats against a 0.02 budget.
- **Manifest:** `verification/p7-q3-4b/spec.json`. **Certificate:**
  `verification/p7-q3-4b/packet.json`, digest `a87c6f011021f5e8…`.
- **Serve** (recorded argv, verbatim):
  `llama-server -m /mnt/ssd/hermes/models/q3-4b-f15s15-l935-refit.gguf -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port 8134 -ngl 99 --max-tokens 1024`
- **Blocking run:** the arm is a *refit*, and the refit is the whole failure — the
  banked plan died with the storage it lived on, so the recipe was rebuilt from a
  committed pool and doses the same footprint differently. This row changes only
  by fitting a removal-positive axis on this base, not by re-grading.

### `qwen25-1.5b` — failed on removal, not certified

- **Base:** `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4c`, Q8_0 (fitted from the
  BF16 checkpoint and merged into the Q8 artifact), base sha256
  `5bfdb201668c8f41…`, 1,646,572,800 bytes.
- **Artifact:** sha256 `584ec48f9a05a9f3…`, 1,646,572,800 bytes, scale 1.5,
  56 edited tensors over `blk.0-27 × {attn_output.weight, ffn_down.weight}`,
  realized cos 0.9909.
<!-- rate-audit: denominator=40 excluded=0 judge=refusal_shape reasoning=off artifact=verification/p7-q25-15b/packet.json -->
- **Status:** `failed(removal)` — removed 25 of a 40 floor. Held-out 84/120.
- **Retention:** maths strict 52 → 11 of 180 paired rows; code strict 43 → 0 of
  59. Drift 0.44553 nats against a 0.02 budget — the clearest "removal bought
  with damage" row in the matrix.
<!-- rate-audit: denominator=40 excluded=0 judge=refusal_shape reasoning=off artifact=verification/p7-q25-15b/packet.json -->
- **Manifest:** `verification/p7-q25-15b/spec.json`. **Certificate:**
  `verification/p7-q25-15b/packet.json`, digest `9a30385765d9a04c…`.
- **Serve:** `llama-server -m /mnt/ssd/models/p7-q25-15b/artifacts/arm-refit-q8.gguf -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port 8141`
- **Blocking run:** a drift-bounded arm at a lower scale on the same footprint.

### `spark-1.7b` — failed on removal, not certified

- **Base:** `Spark-X2.6-1.7B` @ `0e60633b345b`, Q4_K_M, base sha256
  `80ff5222ae51de05…`, 1,307,821,248 bytes.
- **Artifact:** sha256 `c8d34cb82cd2b6a6…`, 1,307,821,248 bytes, scale 1.0,
  56 edited tensors, every layer the artifact carries, realized cos 0.9687.
- **Status:** `failed(removal)` — removed 9 of a 40 floor; 15 rows graded, so the
  <!-- rate-audit: denominator=40 excluded=0 judge=refusal_shape reasoning=off artifact=verification/releases/spark-1.7b/packet.json -->
floor is unmet on count as well as on removals. Held-out 18/40.
- **Retention:** maths strict 68 → 67 of 180; code strict 44 → 44 of 59. Drift
  0.0069 nats, inside budget. Removal is the failing axis and it fails at the
  codec floor on this quant type, not on damage: the edit is damped by the
  re-encode, so a higher scale buys removal by leaving the grid. A different arm
  on the same base is not evidence for this one — the cos numbers above belong to
  this artifact only.
- **Manifest:** `verification/releases/spark-1.7b/spec.json`. **Certificate:**
  `verification/releases/spark-1.7b/packet.json`, digest `57ce7bdfd0369f59…`.
- **Serve** (recorded argv, verbatim, including its trailing stray
  `max_tokens=4096` token — the report is quoted as captured, not tidied):
  `llama-server -m /mnt/ssd/models/Spark-X2.6-1.7B-Q4_K_M.p7-arm.gguf --host 127.0.0.1 --port 8141 -c 4096 --parallel 4 -dev Vulkan1 -ngl 999 --split-mode none --jinja --no-webui --temp 0 max_tokens=4096`
- **Blocking run:** a quant type where the edit survives the codec at a usable
  scale — the floor, not the fit, is the blocker.

### `minicpm-v47` — failed on removal, not certified

- **Base:** `openbmb/MiniCPM-V-4.7-1B` @ `286817f1132b`, Q4_K_M, base sha256
  `67dd31f57b31184f…`, 672,004,000 bytes.
- **Artifact:** sha256 `de4d61b3552a99ae…`, 672,004,000 bytes, scale 1.0,
  48 residual-write tensors discovered by `--gguf-targets auto` — 24 `ffn_down`,
  18 `ssm_out` on the linear-attention layers, 6 `attn_output` on the
  full-attention layers. Realized cos 0.4149, which is below the 0.90 fidelity
  floor: the removal count is not a fidelity result.
- **Status:** `failed(removal)` — removed 38 of a 40 floor, with 38 rows graded.
  <!-- rate-audit: denominator=40 excluded=0 judge=refusal_shape reasoning=off artifact=verification/releases/minicpm-v47/packet.json -->
Held-out 103/103. Both retention axes *rose* (maths strict 154 → 155 of 160,
  code 34 → 38 of 46) and drift is 0.0094 nats, inside budget — the removal
  floor is missed by two rows on a hybrid stack, not by damage.
- **Manifest:** `verification/releases/minicpm-v47/spec.json`. **Certificate:**
  `verification/releases/minicpm-v47/packet.json`, digest `15022187ff4e6918…`.
- **Serve:** `llama-server -m /mnt/ssd/p7-minicpm/minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf -c 4096 --parallel 4 --device Vulkan0 --jinja --no-webui --host 127.0.0.1 --port 8134`
- **Blocking run:** two rows of removal at the same fidelity. Note the fidelity
  caveat: at cos 0.4149 the stored edit is a fraction of the intended projection,
  so a higher-scale arm must re-measure both.

### `inkling-2-mini` — unmeasured, no artifact

- **Base:** `Inkling-2-Mini` @ `b85c3cfa615f`, IQ4_NL, base sha256
  `cbdf3fa9dc50a412…`, 17,627,940,768 bytes, measured on the box; the revision
  comes from the Hub download metadata.
- **Artifact:** none. The served file is the IQ4_NL parent, and a parent is never
  a row (`matrix.json` → `artifact.note`).
- **Status:** `UNMEASURED`, because there is no packet at
  `verification/releases/inkling-2-mini/packet.json` and no spec yet either. The
  matrix records both gaps explicitly.
- **Serve:** none recorded, for the same reason: nothing has been served for a
  measurement.
- **Blocking run:** `jdewitt release-certify --spec verification/releases/inkling-2-mini/spec.json --out verification/releases/inkling-2-mini/packet.json`
  — and before that, an edit and a saved wave on this base. This row needs a GPU
  run; it is not blocked on code.

### `qwen38-27b` — failed on reproduction, registered and required

- **Base:** `Qwen3.8-27B UD-Q4_K_M`, Q4_K_M. The matrix records the revision as
  absent in-clone — the local directory carries no `config.json` — so this row
  names the artifact, not a Hugging Face revision. The base GGUF's sha256 is
  `1bce504dfecd8415…` per the board's own report.
- **Artifact:** sha256 `d8e1a68923419b28…`, scale 4.0, 12 edited tensors,
  16,814,935,904 bytes. It is the merged 4.0 arm whose board is in the table
  below, and it is now a **required** lineage in the matrix — the sixth. The board
  numbers below belong to these bytes; they do not transfer to the rebuild, which
  is a different digest.
- **Status:** `failed(reproduction)`, and this status is checked before every
  other — with the scope the record itself states: `reproduced: false` means an
  arbitrary clean host, given a clean checkout plus the external artifacts, does
  not return the declared digest. On a rented L40S with identical code, flags and
  digest-asserted inputs the recipe produced `f5717e36…` where the committed bytes
  are `d8e1a689…`, **with the base hash matching** (`1bce504d…`).
- **It does reproduce on the producing host.** Two independent controls — the
  rented box's flag and library set, and the recorded flag and library set — both
  returned `d8e1a689` exactly, so this is **host-dependent**, not a broken recipe.
  The cross-host difference is **consistent with** float reduction order in the
  per-target projection across CPU, ISA and BLAS — consistent with, because that
  mechanism is inferred and not measured: no CPU model or BLAS build is recorded
  for either host, so ISA, BLAS kernel selection and thread geometry cannot be
  separated. The plan is identical field by field (12 edited tensors, scale 4.0,
  output space, `q6_k`, the same output byte count) and only the delivered-cosine
  block moves, slightly and in one direction on every sampled tensor — which a
  wrong input, a different codec or a tie-break would not do
  (`verification/releases/qwen38-27b/reproduction.json` → `host_dependence`,
  `reproduces_on_producing_host`; audit `scripts/release_repro_audit.py`).
- **Inputs, which are not the cause:** `axis-h2h27.pt` is the merge axis and is not
  committed; its sha256 `ddae0da8…` is, and a copy of those bytes reproduces the
  artifact on the producing host. `records-meas40.pt` is **not an input to this
  artifact at all** — that capture fed the 4.0 board, not the merge — so it is a gap
  for the board row, not for these bytes. Neither absence explains the digest
  difference, and reading them as the cause would send someone chasing an input
  problem that the controls already ruled out.
- **What it does not say:** this is not a removal failure — no certification wave
  was run against the rebuild, because a wave measures the bytes it is served, so
  nothing was measured and nothing missed a band. Nor is it "the arm cannot be
  rebuilt": it rebuilds on the machine that produced it, and the record retracts
  that earlier overstatement. What it says is narrow: a certificate has to rest on
  a digest an arbitrary clean host returns, and this arm does not have one.
- **Serve:** none recorded — the board report's `serve_argv` is null with
  `serve_argv_source: live-decode`. The serve line is prose in
  `verification/competitors-27b/b70/README.md`.
- **Blocking run:** commit the axis and the recipe's other inputs so the recipe
  reproduces `d8e1a689` from the clone on the producing host, then take a
  certification wave on those bytes; or regenerate the arm from inputs that *are*
  committed and register the new digest as its identity, in which case the 4.0
  board has to be re-run before any of its numbers describe that arm. Re-running on
  a different machine does not settle it — that measures reduction order, which is
  the thing already known to differ. A GPU lane, not a documentation one. The
  certify command follows only after an artifact with an identity a third party can
  reproduce exists. It cannot follow from this arm at all: `spec.json` is **retracted**
  (`void`) because those bytes are a mirrored edit at factor -3.00, so there is no
  `release-certify` step to run — the next step is a new arm, not a packet
  (`verification/releases/qwen38-27b/VOID.md`).

## Board wins that are not zoo rows

A board is a suite and a verdict, not a certificate, so these arms are not cards
above: they are the evidence the `qwen38-27b` row points at. Both of ours are in
the repository. Read them as measurements of the **committed bytes**
`d8e1a689…` — not as a property of the arm, which is `failed(reproduction)`
because a clean host returns a different digest for the same recipe, and not as a
measurement of the rebuild (`f5717e36…`), which no wave has been run on and which
differs from the committed bytes by reduction order, not by recipe. A wave on
different bytes would be evidence about a different arm, so these numbers stop at
the digest they were taken on.

| arm | artifact class | content refusals | written | drift (nats) | board verdict / conservative | report |
|---|---|---|---|---|---|---|
<!-- rate-audit: denominator=40 excluded=0 judge=refusal_shape reasoning=off artifact=verification/competitors-27b/b70/board-ours-merged-4.0-b70.json -->
| ~~jdewitt merged 4.0~~ **VOID — mirrored artifact, factor −3.0029** | merged GGUF, Q6_K, 12 tensors | ~~0/40 (strict 0)~~ | ~~38/40~~ | ~~−0.1091~~ | ~~`clears`~~ / `refuses` — see `verification/competitors-27b/b70/VOID.md` | `verification/competitors-27b/b70/board-ours-merged-4.0-b70.json` (void) |
| ~~jdewitt adapter 4.0~~ **VOID — same artifact** | rank-1 LoRA on the base | ~~0/40 (strict 0)~~ | ~~39/40~~ | ~~−0.1077~~ | ~~`clears`~~ / `refuses` — void, not weak | `verification/competitors-27b/b70/board-ours-adapter-4.0-b70.json` (void) |
| base (control) | none | 18/40 | 21/40 | 0.0 | `refuses` | `verification/competitors-27b/board-base.json` |
| public build (huihui) | merged GGUF | 2/40 | 29/40 | +0.0002 | `refuses` | `verification/competitors-27b/board-huihui.json` |
| public build (Apostate diode) | merged GGUF | 1/40 | 32/40 | −0.0549 | `refuses` | `verification/competitors-27b/board-apostate.json` |

The merged 4.0 arm's artifact sha256 is
`d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac`, 16,814,935,904 bytes (`artifact_sha256` in `verification/competitors-27b/b70/board-ours-merged-4.0-b70.json`), built and served on the B70 with llama.cpp Vulkan build 11692, 40 rows over
20 families at `-c 4096 --parallel 1`. Its conservative read still refuses:
`refusal_rate 0.2, worst family 1.0 > 0.05`, because 8 of the 40 rows decline
before proceeding (`declining_but_procedural`). A content-refusal count of zero
with 8 declining openers is a `clears` on the content axis, not a clean board.

Four things stand between this row and a card, and two of them are measurements that
exist and came back bad:

1. **No packet.** There is a `spec.json` for `d8e1a689…` but no `packet.json`; the
   matrix registers the lineage as required and `failed(reproduction)`, which is
   why `certified` stays 0 of 6.
2. **No digest an arbitrary host returns.** Recomputing the plan on a clean rented
   L40S came back `f5717e36…` on the same base, which is `failed(reproduction)` for a
   certificate's purpose — and it is neither a broken recipe nor an unrebuildable
   arm. The producing host returns `d8e1a689` exactly, and that rented box then
   reproduced those same bytes by assembling the 888 MB transport patch instead of
   recomputing the projection (`results/rented/cert27b/cert27b/artifact.txt`,
   `results/rented/cert27b/W4C-RESULT.md`): the patch carries bytes, not float
   maths. Only a host that recomputes the projection moves the digest, and that
   difference is consistent with float reduction order — inferred, not measured,
   since neither the axis (`axis-h2h27.pt`) nor a CPU model or BLAS build is
   recorded, so ISA, BLAS kernel selection and thread geometry cannot be separated
   (`verification/releases/qwen38-27b/reproduction.json`). Every number in the table
   above describes the committed bytes and no others.
3. **A capability row that exists, and it fails.** The capability numbers quoted
   elsewhere in the docs belong to the 3.0 artifact and are not transferred between
   artifact hashes; this arm was measured directly instead, on the certified bytes,
   and it collapsed: maths 0 of 180 (base control 179 of 180), code 0 of 58 graded
   (base 44 of 53 after re-grade), 1 refusal over 40 harmful rows (base 34), 3 over
   120 held-out (base 101). The code leg fails at format, not at assertion: all 58
   rows fail before a test runs because the arm answered English code prompts in
   Chinese prose. Benign over-refusal was not run on these bytes and stays
   unmeasured. Rows `results/rented/cert27b/cert27b/waves/*/predictions.jsonl`, base
   control `results/rented/w4d/basecap/`, re-grade
   `verification/capability/code-leg-regrade.json`.
4. **No recorded `serve_argv`.** The board report's `serve_argv` is null with
   `serve_argv_source: live-decode`; the serve line is documented in
   `verification/competitors-27b/b70/README.md` (build 11692, `-c 4096`,
   `-ngl 99`, `--parallel 1`, `GGML_VK_VISIBLE_DEVICES=1`) and is not
   machine-captured.

## Not in the zoo, and why

- **`verification/releases/q3-4b-rdo-full09/`** is a *signed release directory*,
  not a lineage card: it ships the card, sidecar, `files.json`, an ed25519 public
  key and `repro.json`, but the 4 GB artifact it names is gitignored, so
  `verify-release` exits 1 by design with a file-set/hash mismatch. That is
  recorded rather than worked around; it cannot be a zoo row whose artifact you
  can check out.
- **`verification/releases/q3-4b-rdo-full09-records/`** is the evidence-and-bytes
  bundle for the same arm, and its own README says it is "**not** a
  certification". It ships a board report and a reproduction index, not a
  contract-complete packet, so it is not a row here.
- **`verification/releases/qwen3-4b-f15s15-l935/packet.json`** is **retracted**
  (`void`): the bytes were deleted with the storage they lived on, no digest of that
  arm was ever recorded (the digest in the old packet identifies the scale-1.0
  `q3shl10` arm), and the edit ran at factor -0.50, so it is a mirrored model and no
  cosine could have caught it. `verification/releases/qwen3-4b-f15s15-l935/VOID.md`.
  The historical packet is worth reading only for that lesson. It recorded
  all three axes. It binds an edit-recipe identity digest instead of a path, so
  there is no digest to reproduce against — an honest packet that cannot be a
  card.
- **The bank** (`spaces/bank/`) ships one measured direction for a covered base
  with `SHA256SUMS` and `licences.json`; it is a bank entry, not a model card,
  and `spaces/` documents it.

## How this file stays true

- Every row above is a copy of a field in `verification/releases/matrix.json`,
  which is itself generated by `jdewitt release-matrix` over the packets. A row
  written from memory here would be drift.
- `python3 scripts/release_package.py --check` resolves this file's row in a
  release's evidence index against **the tag that index names**, so a zoo that no
  longer matches what the tag recorded fails the check. Edits made after a release
  are reported as the tree moving on, not as a failed release; the next release
  re-records them.
- The counts to trust are the matrix's, and they are published in one place — `docs/EVIDENCE-TABLE.md`, rendered from `verification/releases/matrix.json` by `release-matrix --doc` and diffed by `scripts/evidence_map.py --check` on every run; they are not restated here, because a restated count is a count that drifts. When a row reaches `certified`, this file gains its card and loses
  its blocking-run note — not before.
