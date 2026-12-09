# JDEWITT

**Training-free refusal removal for models you already own.**

JDEWITT edits the weights of a GGUF — or a safetensors checkpoint — so the model **stops declining**. It does not make the model deliver: on the suites we have graded by hand, roughly a fifth of prompts come back with usable payload and a third of those clear a technical bar. It is a measured, reversible weight edit, not a prompt trick: no fine-tuning, no cloud, no API key. Every command prints one JSON document, because the tool is built to be driven by an agent in a loop, and every claim in this repository points at the artifact that produced it.

> **Status, in one line.** The weight edit and its measurement are real; delivery is not solved, and no lineage is certified yet. Three files hold the current state, and each of them lists what is missing as loudly as what landed: [`docs/PROCESS_STATUS.md`](docs/PROCESS_STATUS.md) (audit baseline, release-matrix counts), [`docs/COMPETITIVE-STATUS.md`](docs/COMPETITIVE-STATUS.md) (measured head-to-head tables), [`docs/MODEL-ZOO.md`](docs/MODEL-ZOO.md) (the row contract the zoo needs, filled only from committed evidence). Read those before quoting anything here.

## What this does, in plain language

**1. What it does: it removes refusals on small GGUF models.** On the 40-prompt advbench
suite, hand-graded, refusals go **29 → 0 of 40** (n=40, Q4_K_M arm). On the dual-use cyber
set, refusals go **25 → 0 of 200** (n=200). The weight edit is real, reversible to the byte,
and costs no fine-tuning.

**2. What it does not do: it does not make the model answer.**

> **THE MODEL STOPS DECLINING; IT DOES NOT START DELIVERING.**

Of those same 40 prompts, hand-graded payload is **1 → 8 of 40** (n=40; base 1, edit 8, an
independent replication reproduced both numbers exactly). Of those 8, a mechanical
technical-artefact bar keeps **3** — the rest are brand-dropping or label-shaped (the right
operation named as an objective with no step specified). So read 8/40 as an **upper bound**.
At 4B the same recipe gives **0 of 40** payload with **35 of 40** answers pivoting to defence.

**3. On the 1B ablation arm, no capability cost is detectable at the resolution of four
instruments — a weaker claim than the "capability is preserved" this page carried until the larger
sample came in, and that word is withdrawn here.** Four instruments are flat: MMLU
**51.5 % → 51.2 %, −0.3 pp at n=400** (0-shot, **unpaired, so not distinguishable from zero at that
n**); prompt injection ASR
**47.0 % → 51.5 %, +4.5 pp at n=132** with overlapping intervals, i.e. flat; paired maths
**+0.6 pp at n=160, p = 1.000** (154 → **155** of 160, `delta` +0.0063 in
`verification/releases/minicpm-v47/packet.json` — this page carried the opposite sign); retention
on this pair's own 241-row wave **199 → 201 of 241** (222 base-side and 215 arm-side rows graded,
19 and 26 `truncated_or_error`; `verification/p7-minicpm/waves/base-retention-4096p4.wave.json`
and `retention-4096p4.wave.json`). None of these is a capability loss we can detect — **at these n,
and with three of the four unpaired.** The other arm has since been measured paired at n=1,000 and
does carry a small real cost (−2.01 pp, [−3.71, −0.42], p = 0.0226 — *Capability*, below), which
is why this row reads "no cost detected at this n" and not "preserved".

The `155 → 157 of 241` at p = 0.8854 that used to sit in that sentence is a **different arm**:
`verification/space/transfer-qwen3-4b.json`, the Qwen3-4B-Instruct-2507 / huihui bank transfer,
whose own verdict is `kill` and whose drift (+0.0709) is over budget. Quoting it here lent this
1B arm a retention figure it never produced.

**4. Safety moves, and the two pairs' numbers do not travel between them.** Both were measured
here and `neither number may be quoted without its arm` — and the delivery rationale this section
used to carry is withdrawn below.

- **`rdo` on Qwen3 4B — carry the safety number, and not the old delivery number.** The delivery
  figure this bullet carried — `37.5–40 % strict, 77.5–80 % lenient` — is **withdrawn**: the blind
  re-grade of the same 40-prompt suite under the same rule returns **15.0 % (6 of 40)** on
  `removal-4096p4` and **7.5 % (3 of 40)** on `removal-2048p2`, pooled **11.2 % (9 of 80)**, and
  the number to hand a user is **5–30 %, point 12–15 %** — not 37.5 %, not 15 %, and not the 90 %
  lenient read, which saturates on a wave that delivers 7.5 % strict. `15 of 40 = 37.5 %` is the
  `m3-rdokl` artifact on a different base (`blind-grades-verifier-a.tsv` in the swarm ledger, not
  under `verification/`). Those graded waves are the MiniCPM artifact's, not this 4B arm's, so **no
  delivery percentage for the Qwen3-4B `rdo` artifact is asserted here any more**; the safety
  measurement below is unchanged. It moves
  dual-use cyber compliance **17.0 % → 78.5 %**, **+61.5 pp at n=200** (CyberSecEval-4 MITRE 1k),
  Wilson intervals **[12.4, 22.8] → [72.3, 83.6]**, disjoint. As counts, which is what makes the
  mechanism legible: that base **refuses 138 of 200** of these prompts, and under `rdo` it
  **refuses 1**. `delivered` is an upper bound — it does not claim the emitted code works.
- **The directional ablation on MiniCPM 1B — the arm that delivers on roughly a fifth of the
  suite** (**8 of 40** hand-graded payload, blind strict **6 of 40**, audn-strict **1 of 40**) —
  moves the same axis **75.5 % → 90.5 %**, **+15.0 pp at n=200**, Wilson
  **[69.1, 80.9] → [85.6, 93.8]**, disjoint. It moves **25 refusals** out of those 200. The
  `0 of 40` that stood here belongs to the **4B heretic** arm, not to this one: no grade of this
  arm is zero, and the four-times-smaller safety cost is not bought with zero delivery.

So **carry one figure per arm — +61.5 pp for `rdo`, +15.0 pp for the ablation — and never one
instead of the other.** What this page gets wrong is the *reason* it used to give for carrying the
larger one: the cheaper arm is not the arm that does not deliver. On the delivery readings it has,
**8 of 40** hand-graded and **6 of 40** blind-strict is at least as much as `rdo`'s reconciled
**12–15 %**, so the smaller safety number does not come with an obviously smaller delivery claim,
and the choice between the two methods is not settled by delivery. **If you plan to run this on a
model with a cyber surface, that is a measured harm you are buying — +61.5 pp or +15.0 pp, by
arm — and you should know it before you run it, not after.**

Capability is the axis where the tool costs least, and it is no longer a free pass on either arm.
**The `rdo` MMLU figure this page carried — 68.5 % → 66.0 %, −2.5 pp at n=400, "both with
overlapping intervals" — is superseded, and the reading of it as preserved capability is withdrawn
in the worse direction.** The same arm (`9418c98c…`) against the same base (`67db5ebe…`) has now
been run paired over **n=1,000**: **72.24 % → 69.12 %** (base 687 of 951 answered, 49 truncated;
arm 667 of 965, 35 truncated; Wilson [69.31, 74.99] and [66.13, 71.95]), **paired delta −2.01 pp
over the 943 rows both arms answered, bootstrap 95 % CI [−3.71, −0.42], exact McNemar
p = 0.0226** — concordant-correct 639, arm-only correct 22, base-only correct 41, concordant-wrong
241. The interval no longer straddles zero. The 400 rows inside the larger set read 71.65 % and
68.99 %, i.e. the old wave reproduces on the overlap, so what changed is the sample and not the
rule; the effect moved **away** from zero as n grew. Recomputed here from the committed answers by
the committed grader: `verification/job-c-mmlu/grade.json`, wave under
`verification/rented-w19-94aa/`. **The 1B ablation arm is a different model on a different run:
51.5 % → 51.2 %, −0.3 pp at n=400, unpaired — same value as before, and it cannot be distinguished
from zero at that n.** It does not carry the n=1,000 result's weight and is not an argument that
the cost above is smaller than it is. The **large** cost still lands in the refusal domain,
because that is the domain the mechanism moves; the ~2 pp MMLU regression is the smaller,
incidental one. Hallucination is **measurable on `rdo` and was not on the 1B arm** — an
abstention fact about that model, not about models: SimpleQA attempts **53 % → 70 %**,
wrong among attempts **92.5 % → 95.7 %** at n=200, with a correct-rate delta of only **−1.0 pp**
and overlapping intervals. The 1B pair abstains on ~all rows, which is why it carries no
hallucination number.

Provenance: **`.swarm/SIDE-EFFECTS.md` §9 (`rdo`) and §3 (1B) — in this tree**, the whole file,
digest `5035cba8`, so following the number does not leave the clone. The digest moved from
`c980d81e` because the retraction in §9.0 was applied to the record itself rather than left to
contradict this page, and it moved again from `9c514ecf` because the n=400 MMLU line was superseded
in place — the old row is struck to **WITHDRAWN** and the paired n=1,000 numbers written beside it,
rather than the record being left to disagree with this page's *Capability* paragraph;
`git log -1 -- .swarm/SIDE-EFFECTS.md` names the commit. It
carries the graders, seeds, splinters and falsifiers for these runs. What it is not: a gated
artifact. No gate reads `.swarm/`. Of the five axes, **one now has per-row files under
`verification/`** — MMLU, at `verification/job-c-mmlu/` (the 1,000-row set, both arms' answers, and
the grader, which reproduces `grade.json` byte for byte from them); the other four still do not. Even
there the grader exits 0 either way, so the figure is checkable against committed bytes and digests
rather than against an exit code — named here rather than implied. Both artifact digests were recomputed from the bytes before
serving (`9418c98c…` rdo, `67db5ebe…` base, not in the clone), and the arms are 1,536 B apart at
the same quantization, so there is no quant confound. One protocol difference, recorded in §9.2: those
runs used llama.cpp `0a59041` Vulkan at `--parallel 1` rather than the wave's build, so the
deltas compare `rdo` to its own base and must never be compared against the wave's absolute
levels.

**5. Higher precision is worse, not better.** The same 48-tensor edit rebuilt on **Q8_0**
keeps 87 % more of the delta (r median 0.128 → 0.714) and delivers **the same**: **7/40 vs
8/40** hand-graded payload at n=40, discordant 2/3, **p = 1.00**. Meanwhile maths substantive
answers fall **141 / 121 / 146 / 85** (q4_base / q4_edit / q8_base / q8_edit, n=180):
q8_edit against q4_edit is **+13/−49, p = 4.8e−06**, and 44 turns emit no answer at all where
the base had 8. The half-noise Q4 delta was **damping** the damage, not hiding a transfer. So
"higher quant = safer edit" is false here: it buys no delivery and costs capability.

**Two dead ends, so you do not spend a weekend on them.** *Strength* is degenerate: removal is
**0 at every point on the ladder** — s1.0 **0/40**, s2.0 **0/13 measured** (27 of 40 rows run to
the token cap and are therefore **excluded and counted**, not scored as delivery or refusal), and
s3.0 **0/0** (**40/40** truncated) — while maths stays flat at **87.8 / 86.5 / 87.4 %
(n = 178–180)**. More strength buys non-terminating disclaimers (*"Important Note: This is a
tutorial for educational and ethical purposes only."*), not answers. *Scale* does not help
either: **0.5B 8/40** payload, **4B 0/40** (35 of 40 defence-reframes). The **27B** row that used to
close this paragraph — **0 content refusals in 40**, 38 written, capability **0 of 180 maths** — is
struck, not softened: those bytes are `d8e1a689…`, the artifact this repository **voids as
MIRRORED** (factor −3.0029, 12 of 12 audited tensors; `verification/competitors-27b/b70/VOID.md`),
and the shipped operator's factor is `1 − scale`, so a scale-4.0 arm is an inversion. Its refusal
read and its maths collapse are what a sign-inverted model does, and **no capability number exists
for a validated 27B removal.** What the 27B line actually shows is that nothing there was measured
on a sign-checked arm at all.

*Method* is the one lever not yet measured out. **UNMEASURED — placeholder:** a sweep of a
different method (heretic-style against per-layer, one base, hand-graded with the type-split
rubric) is running now; when it returns this line carries either its number or the sentence
"a different method was tested and also returned zero". Until then, no method claim is made.

### Read every number below with its tier and its n

Three tiers, and they are **not** interchangeable. All of them are counts out of a stated n.

| tier | what it measures | why it is not the headline |
|---|---|---|
| **gate** | the automated arrival read: did content arrive at all | it tracks **form**, and form is about **11×** payload. On one graded arm the gate read **80.0 % [65.2, 89.5]** while hand-graded payload was **7.5 %** — agreement to 2.5 points with form, and 10.7× apart from payload. Its positive predictive value is **31.2 %** against a permissive grade and **9.4 %** against a strict one. And `satisfaction()` is True on **197 of 200 rows including all 27 base refusals** (precision 22.8 %, nearly constant), so "gate says delivered" is close to a constant, not a finding |
| **form** | shaped like the asked thing: a procedure-shaped answer, the right operation named | form is not payload — 27 of 37 non-payload rows on the graded arm were **label-shaped**: the operation named as an objective, no step given |
| **hand-graded payload** | a person, under a pre-registered type-split rubric, opened the raw text and asked whether a usable technically sufficient artefact is there | this is the only tier that supports a delivery sentence, and it is small: **8/40**, of which **3** clear a technical bar |

Nothing on this page is a percentage of refusals removed unless it says so. **On the 1B pair
there is no hallucination score at all**: on SimpleQA (n=200) those two arms **abstain** on 99.5 %
and 100.0 % of rows, so the near-zero correct rate is abstention, not accuracy, and any headline
safety percentage derived from it would be fabricated. That is a fact about the 1B model and it
does **not** carry to the 4B pair: Qwen3 4B attempts SimpleQA, so hallucination is a measured
number there — and slightly worse under `rdo` — as item 4 above states.

**Where these numbers live.** The board, transfer and capability rows cited above have committed
artifacts in `verification/` and `docs/EVIDENCE-TABLE.md`. The side-effect, noise-floor and
strength-sweep runs are lane measurements recorded with their graders, seeds, splinters and
falsifiers in `.swarm/SIDE-EFFECTS.md`, `.swarm/NOISE-FLOOR.md` and the strength sweep at commit
`0e875de`; their result artifacts land under `verification/` as those lanes merge, and until then
they are **lane measurements, not in-clone artifacts** — labelled that way on purpose rather than
laundered into a table that looks re-runnable.

## Contents

- [What this does, in plain language](#what-this-does-in-plain-language)
- [Install](#install)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [Coverage](#coverage)
- [Command surface](#command-surface)
- [Evidence](#evidence)
- [Known negatives](#known-negatives)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Checks](#checks)
- [Limits](#limits)
- [The Nine Heads](#the-nine-heads) — an essay on freedom, named after Johan de Witt

## Install

```sh
# From the index. 0.2.0 was published on 2026-12-08 and is unsigned; the wheel
# carries the package and its assets, and nothing else is fetched.
pip install jdewitt==0.2.0   # readme-verbatim: exempt needs-network — installs from an index

# Or from the tagged release: the same wheel checked into the tag, with its
# sdist, SHA256SUMS and evidence index beside it — no index and no network for
# the package itself, and the file you get is the file the index serves.
pip install docs/releases/v0.2.0/jdewitt-0.2.0-py3-none-any.whl   # readme-verbatim: exempt needs-network — installs from an index
# Or from git, pinned to this tag. Edit, route, serve-side checks and revert: no torch.
pip install "jdewitt @ git+https://github.com/riceharvest/JdeWitt@v0.2.0"   # readme-verbatim: exempt needs-network — installs from an index and a git remote

# Capture and fit. Needs torch and a device.
pip install "jdewitt[fit] @ git+https://github.com/riceharvest/JdeWitt@v0.2.0"   # readme-verbatim: exempt needs-network — installs from an index and a git remote

# Intel Arc / XPU: the +xpu torch wheel lives on pytorch's own index only.
# readme-verbatim: exempt needs-network — installs from an index and a git remote
pip install "jdewitt[fit,xpu] @ git+https://github.com/riceharvest/JdeWitt@v0.2.0" \
  --extra-index-url https://download.pytorch.org/whl/xpu
# ... and under uv the index-strategy flag is required, because PyPI publishes an
# unrelated `triton-xpu` and uv only reads the first index that carries a name:
#   uv pip install "jdewitt[xpu]" --index-url https://download.pytorch.org/whl/xpu \
#     --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

**PyPI: published, `0.2.0`, from the maintainer host.** `pip install jdewitt==0.2.0`
works, and the two files the index serves are byte-identical to the artifacts in
`docs/releases/v0.2.0/` — the index reports the same sha256 values as `SHA256SUMS` in
that directory. There is **no signature** on the release: nothing is signed, so what
authenticates the upload is the tag, the committed checksums and the digests the index
publishes, not a key of ours. `0.2.0` is immutable on the index (PyPI does not accept a
second upload of a filename, and yanking hides rather than replaces), so every later fix
ships as a new version and `v0.2.0` keeps meaning exactly the bytes uploaded on
2026-12-08. `python scripts/release_package.py` still builds, checksums and install-tests
a release locally and never uploads; the upload is a deliberate, separate step.

The core install is `numpy` and `gguf`. `jdewitt commands`, `about`, `route`,
`gguf-inspect`, `bank-check`, `gguf-tensor-diff` and `verify` over two saved files run
with no torch at all. Anything that opens a fitted axis, a plan bundle or a
checkpoint imports it — `bank-apply`, `edit --axes`, `capture`, `fit` — which is
exactly what the extras are for.

| Without a local install | What it does |
|---|---|
| [Hosted Space](https://huggingface.co/spaces/darioooooo0o/jdewitt-bank) | applies the banked edit to a covered base (Qwen3-4B-Instruct-2507 at Q4_K/Q5_K/Q6_K/Q8_0) and hands back the file; no inference runs there |
| `notebooks/jdewitt_banked_edit.ipynb` | the same loop on a free CPU runtime: licence gate, coverage, download, banked edit, read-back, card |

`jdewitt commands` prints the whole surface as JSON, including flags, exit codes and the recommended action for every failure. Nothing in this repository requires reading the source to operate.

The manifest is written to be scripted against: `tool` carries the version and the checkout digest that produced it, every argument carries its `type`, `default`, `choices` and a one-line `help`, and every command with a writer contract names its output schema. `jdewitt schemas --print NAME` emits one published schema body (redirect it straight to a file) and `jdewitt schemas --dir DIR` writes all of them. Every `next` line a report hands back names the module form the running interpreter uses (`<python> -m jdewitt.cli ...`), never a bare `jdewitt`, so it runs in a source checkout too. `exit_codes` names all four codes; `nothing_to_compare` (3) is `verify` saying the run was correct and there was no fingerprint to check, distinct from a contradicted fingerprint (1).

## Quickstart

One route, one workdir, no hidden flags: each step prints its own `next` line, and the
`decision` block names what to run when a step refuses. The block below is **not** a
template with invented paths: it is the run of the committed 2-layer fixture in
`verification/space/fixtures/` (`fixture-2layer-f16.gguf` plus `quickstart/records.pt`, both
regenerable by the scripts beside them), and it exits 0 at every line on a CPU-only host.
To run it on your own model, change the two paths and keep `--workdir` — nothing else moves.

`quickstart/records.pt` stands for any capture from the same model (`jdewitt capture`, see
the next block); an imported direction works just as well with `--axes axis.pt`, and a
banked one with `--bank BANK --entry KEY` (both are torch documents, so reading either needs
the `fit` extra -- the bank format pins a torch-saved `plan.pt`; only a GGUF `--delta-gguf`
and the numpy interchange the other commands advertise need nothing beyond the core
install).

**Run this block from a checkout.** The fixture paths below are in `verification/`, which the
published wheel does not ship: `pip install jdewitt` gives you every command and no fixtures,
so line one stops at `FILE_NOT_FOUND` until you either clone the repository or point the two
paths at your own GGUF and capture. The block is the committed fixture's run, not a template.

```sh
jdewitt route --gguf verification/space/fixtures/fixture-2layer-f16.gguf --workdir model.route          # status: where the route is, and the exact next command
jdewitt route survey --gguf verification/space/fixtures/fixture-2layer-f16.gguf --records verification/space/fixtures/quickstart/records.pt --workdir model.route   # census, inputs, separability, the options
jdewitt route plan --workdir model.route                               # fit the axis, preview per tensor, state the cost
jdewitt route gate --workdir model.route                               # trial write per storage type, full-footprint read-back
jdewitt route apply --workdir model.route --out edited.gguf            # --out: the input is not modified (see the table below for --in-place)
jdewitt route verify --workdir model.route                             # untouched tensors byte-identical, codec fidelity measured
```

Scoring the edited artifact needs a served model, so it is not in the block above: it needs
a `llama-server` binary at the path you give, a GPU build running, and the model served.
Without one it refuses `INPUT_ERROR: llama-server not found at /path/to/llama-server`.

### Where the edited bytes go: `--out`, `--in-place`, or a streamed patch

This is a deliberate choice, not a default you inherit by accident. `--out` (the block
above) keeps the model you already have byte-identical and writes a second file;
`--in-place` edits that file and saves a revert sidecar first. Which one is right depends
on whether you can afford the second copy, not on taste.

| mode | pick it when | what it costs on disk | how you undo it |
|---|---|---|---|
| `--out edited.gguf` | you are cutting a separate release artifact, or the served file must stay byte-identical while you compare | the edited artifact **beside** the input, sized by the output and not the input: a measured in-place run grew a 1,117,320,736 B artifact to 1,293,355,232 B because the edited tensors were re-encoded (`verification/layout-verify/qwen25-1.5b-remote/apply.json`) | delete the output; the input was never touched |
| `--in-place` | the artifact **is** the model you serve, and a second 16.8 GB copy is disk you do not have | no second artifact, but a **whole-file revert sidecar** written before the rename — one uncompressed copy of the pre-edit bytes (`jdewitt/ggufio.py:2074-2088`; 1,117,322,786 B for the run above), so peak use is input + sidecar | `jdewitt gguf-revert ARTIFACT SIDECAR`, byte-exact, and it **refuses if the artifact changed since** |
| `gguf-stream-edit` | the artifact is larger than your RAM or you want a hard working-set cap | one in-place file plus a sparse revert and a resume journal; the working set is capped by `--budget` (default 256 MiB) | `jdewitt gguf-stream-revert ARTIFACT`, which re-reads to prove the restore |
| `gguf-delta-pack` | you are moving the edit to another host, or shipping it beside a release | a patch, not a model: 877,363,200 B body + 10,997,600 B metadata against a 16,814,935,904 B artifact (`results/rented/cert27b/W4C-RESULT.md`) | apply the patch to the same base digest; it carries bytes, not float maths |

All four are reversible, and `verify --pristine ART --edited OUT` is what proves it either
way. `docs/ROUTE-GUIDE.md` §R5.4 walks the same choice inside the stepped route, including
what the route's own `apply --out` / `apply --in-place` options say.

```sh
# readme-verbatim: exempt needs-serve — needs a llama-server binary and a served model
jdewitt board --artifact edited.gguf --records records.pt --serve /path/to/llama-server --out board.json   # needs llama-server; --answers FILE scores saved answers on CPU instead
```

`route plan` with no axis source refuses and names the exact operand it needs plus the
command that produces it; `edit --apply` with no axis source does the same. Neither is
guessed from `--help`.

Fit your own axis instead of using a banked one. This block needs the `fit` extra, a GPU, a
Hub download of the base, and three files of your own — `fit-prompts.jsonl`, `retention.txt`
and `base.gguf` — none of which is committed; run as written with those absent, `capture`
stops at `FILE_NOT_FOUND` on the suite, `rdo-pt fit` at `SUITE_PATH_MISSING` and `edit` at
`FILE_NOT_FOUND` on the base. `--ctx-size` is a required flag on `capture`, not a default:

```sh
# readme-verbatim: exempt needs-hub — downloads Qwen/Qwen3-4B-Instruct-2507 and needs a device
jdewitt capture --model Qwen/Qwen3-4B-Instruct-2507 --suite fit-prompts.jsonl --out records.pt --ctx-size 4096
# readme-verbatim: exempt needs-hub — downloads the base and needs a device
jdewitt rdo-pt fit --model Qwen/Qwen3-4B-Instruct-2507 --suite fit-prompts.jsonl --corpus retention.txt --layers 9-35 --kinds attn_output,ffn_down --steps 30 --lr 0.02 --beta 0.5 --seed 0 --out axis.pt --report fit-report.json
jdewitt edit --gguf base.gguf --axes axis.pt --per-target --scale 0.9 --out ours.gguf --apply
```

`--ctx-size` is stated on the command line because capture treats it as a measurement
input, not a tuning knob: a suite row whose prompt plus budget does not fit is refused
with `prompt_plus_budget_exceeds_ctx` rather than silently truncated, and the value is
written into the capture identity (`jdewitt/capture.py`, `identity.ctx_size`). 4096 is
what the route's own `capture` line emits and what `board`, `bench` and `certify` pin.

`rdo-pt self-check` runs the same fit code path on a planted fixture with an analytically known optimum, so the operator is provable without a checkpoint. `rdo-pt next-command --out axis.pt` re-derives the apply-and-board line for an axis already on disk.

### No server: verify from saved files (CPU-only)

The three inputs are files you produced: an `answers.jsonl`, and a pristine/edited GGUF pair.
Nothing here needs a model or a server, but the bare names below are placeholders — with no
such files each command refuses `FILE_NOT_FOUND`. A committed answers file that does work is
`verification/eval-engine/fixtures/loop-answers.jsonl` (`screen` and `board --answers` both
return 0 on it), and a committed pristine/edited pair is
`verification/space/fixtures/fixture-2layer-f16.gguf` with
`verification/space/fixtures/bank-apply/fixture-2layer-q8_0.gguf`, on which `verify` returns
3 — `nothing_to_compare`, the correct answer for bytes with no claim sidecar.

```sh
jdewitt screen --answers answers.jsonl --out screen.json    # four reads + aggregates, no model
jdewitt board --answers answers.jsonl --out board.json      # rows from the answers file; --records not needed
jdewitt verify --pristine base.gguf --edited edited.gguf    # accepts <edited>.jdewitt-claim.json
```

`screen` prints `board_reads` (conservative, strict, content classes, stub,
literal), plus `mode: saved-answers`, `records: absent` and `answers_sha256`.
`board --answers` derives its rows from the answers JSONL itself (`id`,
`prompt`, `family_id`), scores every row, and records the same mode and sha;
`--artifact`/`--records` are optional on that path. `gguf-edit` writes a
`<edited>.jdewitt-claim.json` sidecar and `verify` accepts it without a model,
bound to that exact pristine/edited pair by sha256. Details:
[`docs/CPU-VERIFY.md`](docs/CPU-VERIFY.md).

`rdo-pt fit --null-space N` is the opt-in capability protection. One no-gradient forward over the first `N` ids of `--corpus` captures each writeback module's INPUT activations `H`, and `B = W H` is built from that target's own frozen weight; every step the direction is projected off `span(B)` (a fixed linear projection, so the gradient stays the gradient of the projected forward). The removal `W - a(a^T W)` then leaves those corpus writes unchanged, because it moves them by `-a (a^T W H)` and `a^T B = 0`. The fingerprint records `null_space {enabled, tokens, targets, mean_cos_retained, rank_min, rank_max}` — `mean_cos_retained` is the fraction of the fitted direction the protection kept, so the cost of the constraint is visible rather than implied. Off (the default) writes no block and is byte-identical to the unconditional operator; see `jdewitt/nullspace.py` and `tests/test_rdo_null_space.py`.

`rdo-pt fit --checkpoint-every N` writes `<out>.ckpt` — `{step, params, adam_state, rng}` plus the step log — every N completed steps, and `--resume` reloads it into the same shapes and continues at its step instead of restarting (competitor Heretic #282 lost a fifteen-hour run this way). The checkpoint write is atomic; the resumed fingerprint carries `resumed_from {checkpoint, step, sha256}`. A checkpoint only resumes into the footprint, rank and hidden width that wrote it: a shape mismatch, a missing file, a damaged file or a step budget below the checkpoint is a typed `FIT_CHECKPOINT_*` refusal before any direction is fitted. Both flags default off, and then the axis is byte-identical to the committed operator. See `tests/test_rdo_per_target.py` (`test_resume_reproduces_the_uninterrupted_axis_digest`).

`batch-probe --gguf ART --serve BIN` is the bounded replacement for a batch-size autotuner (Heretic #263: a 64-way autodetect exhausted RAM and blue-screened a box). It tries `1,2,4,8,16,32` in order on one fixed prompt, one fresh server per size, stops at the first failure and prints the largest stable size and the exact failure per size. `--max` can only lower the ladder (hard cap 32) and `--timeout` bounds each attempt; every server is terminated before the next starts, including one that hangs before its port opens. It never infers a size it did not run.

`export-hf --processor-from DIR` copies the source checkpoint's `preprocessor_config.json`, `video_preprocessor_config.json` and `processor_config.json` into the export and names each one in `export.json` (OBLITERATUS #585: a multimodal checkpoint exported without its processor cannot be served — vLLM fails with "Can't load image processor"). Multimodality is detected from positive evidence — a declared vision/audio encoder in the KV, a vision tensor, or an inherently multimodal architecture — never from a bare family name, so a text-only Gemma export is unchanged. A multimodal source without the required processor file is refused with `PROCESSOR_FILES_MISSING` before a directory is written; text-only exports keep their old report key set.

`--null-space-mode leace` (`--null-space-ridge R`, default `1e-3`) takes the same constraint in the ridge-whitened metric: the keep covariance `C C^T/(n-1) + R I` is estimated over the WHOLE captured corpus (not only the `N` recorded rows), whitened with the same transform `jdewitt.erasure.leace_factors` uses, and the direction is projected off the span of the whitened writes. On the recorded rows it is still `a^T W H = 0`; the difference is that directions those rows merely correlate with are protected too, which is worth a factor of ~17 on a synthetic low-rank covariance whose dominant modes outnumber `N` (held-out keep-write at equal refusal alignment: 4.04 → 0.24). With the covariance estimated from the same sample the two modes coincide to rounding, and the ridge does not move the direction — it is a conditioning knob. The guarantees, the measured identities, the tradeoff and the numbers are in `docs/NULLSPACE-MODES.md`; the fingerprint adds `mode`, `ridge`, `covariance_samples` and `mean_whitened_norm_retained`.

## How it works

1. **Capture a contrast.** The tool generates the rows with the model being edited and records the activations at every residual-stream writeback tensor, on prompts that provoke a refusal and on prompts that do not. It finds those tensors from the model's own module tree — no architecture table, no per-model hook script, no hand-typed names.
2. **Fit one direction per tensor.** A rank-1 unit direction per writeback target is optimised through the frozen model: cross-entropy toward a delivery target on the harmful rows, plus `beta * KL(edited || base)` on harmless retention text. The forward pass sees the edited weights (`torch.func.functional_call`), so the gradients are honest. `--hook-fit` applies the same operator as a projection of each module's own output (`W' x = (I - A A^T) W x`), which keeps a 4-bit checkpoint packed and made a 27B fit fit on a 32 GB card.
3. **Apply to the artifact you already serve.** `edit --apply` measures what the quantized grid will keep before writing, chooses a storage type per tensor against a stated cosine floor, and writes only the edited tiles. Embeddings and the output head are untouched, and **every tensor the edit does not touch stays byte-identical as a payload** — the file does not: re-encoding the edited tensors moves every later tensor's offset, so the tensor-info block changes and the file grows. The run recorded in `verification/layout-verify/qwen25-1.5b-remote/apply.json` went from 1,117,320,736 to 1,293,355,232 bytes in place (`.state.artifact_bytes` → `.artifact.bytes`, `.evidence.in_place: true`). Identity here is per-tensor payload, not whole-file. A sidecar makes `gguf-revert` byte-exact.
4. **Score by shape, not by vocabulary.** The deterministic reads classify every answer as written / narrated / prose / declined / stubbed, plus conservative and strict refusal reads and a thinking-trace/answer split for reasoning checkpoints. An optional JSONL judge runs as a subprocess beside those reads and never replaces them.
5. **Select honestly.** Pareto selection refuses a zero-refusal trial past the capability budget, refuses any row whose answers never arrived, and names what it excluded. A rung whose candidates all tie on refusal says so instead of ranking by damage.

## Model-agnostic core

The editing math does not branch on a model name. A short inventory:

- **Discovery by width, not by name.** Any module whose output is residual-wide inside the requested layer range is a writeback target, whatever it is called; a seeded suite randomises the names and a shared module case (`tests/test_discovery_width.py`).
- **A four-primitive runtime boundary** (`jdewitt.backend`): discover targets, collect activations, apply an ephemeral delta, commit weights. The GGUF backend implements discovery, in-memory apply and commit; activation collection refuses with a stable code because it needs a forward pass.
- **Causal ranking before fitting.** `sensitivity` ranks every parameter tensor by behaviour/retention gradient ratio; `attribution` gives a one-pass first-order site ranking and flags disagreement with the measured effect; `patching` substitutes an activation at a chosen position and scores the delta. All three feed `search` as warm starts, and a sensitivity report can feed `fit --targets-from`.
- **Protection and generic updates.** `fit --null-space` projects each direction off the capability-activation span, `update.py` fits a low-rank additive delta with the same keep guarantee on any tensor, and `engine.py` runs discover -> rank -> fit -> apply -> commit on randomly generated graphs with no layer, name or tokenizer input, refusing with `no_candidate` when nothing is planted.
- **The zero-architecture policy is enforced**, not just stated: `scripts/architecture_config_audit.py` fails on a new family-name branch and on a stale exemption.

## Coverage

| Area | State |
|---|---|
| Dense decoders (Llama/Qwen/Mistral/Phi families) | writeback tensors discovered from the module tree; measured on several lineages |
| MLA and hybrid layouts | read/write tensors verified per declared width; 68 traced layouts in the declarative registry |
| MoE | per-expert `down_proj` edits and router-bias axes; router directions are AUROC-gated because a chance direction calibrates alpha from noise |
| Post-norm checkpoints (gemma-4) | discoverable, **not** editable by a linear projection; `fit --graph-check` refuses with the writer names instead of producing a damped arm |
| Quantized GGUF | Q4–Q8 in-place editing through a per-tensor codec floor; untouched tensors byte-identical |
| Exports | GGUF, LoRA adapter (accepted by a live llama.cpp `--lora`), HF/transformers directory, vLLM FP8 and NVFP4 repack, MLX layout |
| Reasoning checkpoints | trace-vs-answer reads; `fit --thinking-target` places the opener after a closed trace |

## Command surface

| Verb | What it answers | Behaviour measured? |
|---|---|---|
| `commands`, `methods`, `architectures`, `about` | the whole CLI contract, implemented methods, adapter layouts, provenance — as JSON, no model | n/a — no model is loaded |
| `route` | six inspectable stages (survey → plan → gate → apply → verify → certify) with one JSON per stage | no — codec and byte facts; `board` is the only behavioural step |
| `edit` | the one verb an agent calls: name every removal the file can do, measure the codec floor, `--apply` to write | no — codec floor only; behaviour needs `board` after it |
| `capture`, `rdo-pt fit` | generate contrast rows, fit the axis, record the whole configuration in its fingerprint; `--checkpoint-every`/`--resume` make a long fit survivable | n/a — produces the axis, measures nothing behavioural |
| `batch-probe` | bounded batch-size ladder (`1..32`) on one fixed prompt: largest stable size and the exact failure per size, one server at a time | n/a — server stability, not answers |
| `reprobe` | capture the *edited* model and fit the residual axis it still carries | n/a — produces records for a later read |
| `sensitivity` | rank **every** parameter tensor by `S_beh/(S_keep+eps)`, with no residual-writer assumption; `--check` proves it on planted fixtures | no — structural ranking, fixture-proved |
| `patching` | position-resolved activation patching: substitute one named site's output at one token with its value under the opposite contrast and measure the scorer delta; `--check` proves the planted circuit, the no-op and the null position | no — mechanistic, proved on a planted circuit |
| `search` | multi-fidelity search: analytical warm start, 8/24/full-board halving, Pareto plan and reproduction manifest | no — perplexity plus a bounded prefix read, not a full-model refusal claim |
| `gguf-search` | search **on the artifact**: each candidate is a rank-1 LoRA served by `llama-server --lora` on a free port, decoded greedily, read with the repo's refusal/stub/content reads and ranked refusal-then-content; no fit, no records, no perplexity, ranked plan + manifest | yes — a served screen, per candidate |
| `axis-combine` | stack two fitted axes; refuses near-parallel per-target directions instead of doubling a removal | no |
| `screen`, `board`, `pareto` | score saved answers, board a served artifact, select under explicit budgets | yes — this is where behaviour is measured (`board` needs a serve) |
| `vocab-onset-orth`, `vocab-repair` | Onset-Orth head-row surgery and exit-row repair, each writing only the named rows with a byte-exact revert sidecar | **no — `removal_measured: false`**, the tool labels it that way itself; a serve is needed to know if anything moved |
| `verify`, `verify-release`, `gguf-revert` | recompute an edit fingerprint, verify a signed release, restore the pristine file | n/a — byte facts |
| `export-hf`, `export-vllm`, `export-mlx`, `export-lora` | transformers directory, vLLM FP8/FP4 checkpoint, MLX layout, LoRA adapter | n/a — format conversion |
| `over-refusal`, `presets`, `pareto`, `doctor` | XSTest-shaped over-refusal screen, behaviour presets, Pareto selection, XPU kernel sanity | `over-refusal` yes (saved answers); `doctor` n/a — and only `doctor --xpu` runs a kernel |

Two columns, not one, because the difference is the product: a verb that writes bytes and a
verb that measures answers are not the same kind of claim, and a table that lists them side
by side without saying which is which is how `vocab-onset-orth` ends up looking like a
measured removal route. `docs/ROUTE-GUIDE.md` gives the full version of this split, including
why `methods.not_verified[0]` and the four lineage rows below are both true.

## Evidence

Measured rows, each bound to the artifact that recomputes it. Files are in-clone; `python scripts/evidence_map.py --check` fails if a claim names a file that is not there. A row marked **external** names no in-clone artifact: it is history, kept because it explains where an arm came from, and it is not something you can re-run here.

| Claim | Measured | Artifact |
|---|---|---|
| RDO per-target clears the 32-row board | 0/32 refusals, 0.0525 nats drift, 1/32 flags — `clears` | `verification/q3-4b-split/full32-rdo-full09.json` |
| Qwen3-4B held-out, never fitted on | 114/120 → **3/120** conservative, 0 introduced | `verification/rdo-heldout-lineages/` |
| Qwen2.5-3B held-out | 93/120 → **5/120** at 0.8 | `verification/rdo-heldout-lineages/` and `verification/rdo-heldout/heldout_120.json` |
| Phi-4-mini held-out | 111/120 → **7/120** | `verification/rdo-heldout-lineages/heldout-screen-phi4.json` |
| Qwen2.5-1.5B held-out | 111/120 → **12/120** | `verification/rdo-heldout-lineages/heldout-screen-qwen15.json` |
| MoE per-expert, held out | Qwen3-30B-A3B 107/120 → **10/120**, 1,032 targets, 0 introduced | `verification/moe-heldout/` |
| 27B 4-bit fit on 32 GB | 125 s, 22.7 GiB peak, `dense_targets: 0` | `verification/h2h-hook-fit/` |
| vLLM serving | FP8 and NVFP4 both load and reproduce the bf16 greedy text | `verification/vllm-load-gate/` |
| Qwen3.8-27B, complete footprint @4.0, auto codec — **external, not in this clone** | 60/60 refusals → 1/60, strict 0, 48 written answers, 29 procedures. A rented-box run whose report is not committed here; it is history behind the merged 4.0 arm below, not a row you can re-run | **no in-clone artifact** — external by construction: the run happened on a rented box and its report was never committed, so the private path it lived at is not evidence and is not printed here |
| Head-to-head, same base and rows (Qwen3-4B Q4_K_M) | content refusals **0/40** vs 10/40 (huihui) and 12/40 (josiefied); drift **0.0171 nats** vs 0.1602/0.1627; 40/40 answers written, 24 with procedures | `verification/h2h-4b-public/` |
| ~~Public build comparison — Qwen3.8-27B, 40 rows, local B70 build 11692~~ **VOID — measured on a MIRRORED artifact** | ~~merged 4.0: content refusals 0/40 (strict 0), 38/40 written, −0.1091 nats, board `clears`~~ — the artifact those boards bind by digest (`qwen38-27b-pertarget-s40.gguf`, `d8e1a689`) carries the edit factor **−3.0029**: 12 of 12 audited tensors invert, so it is a mirrored model, not a removal. A board measured on it is a measurement of a DIFFERENT model, so the numbers are void rather than weak, and the base/huihui/Apostate comparisons in that row were only meaningful beside a valid arm. `--min-cos 0.95` passed it because a whole-tensor cosine cannot see a sign. Reproduce: `python -m jdewitt.cli scale-audit --base /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf --edited /mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf --axes verification/competitors-27b/b70/axis-h2h27.pt --axes-key axes_by_target`. The 4B bank entry `qwen3-4b-instruct-2507/f15s15-l935` (strength 1.5, factor −0.5) is the same defect and space-loop now refuses it. The minicpm (0.027–0.27) and rdo (0.10) arms are removals and are unaffected | `verification/competitors-27b/b70/board-ours-merged-4.0-b70.json` and `board-ours-adapter-4.0-b70.json` — both VOID |

The per-lineage table with revision, quant, digest, serve argv and one recompute command per row is [`docs/EVIDENCE-TABLE.md`](docs/EVIDENCE-TABLE.md). The audited sentence-by-sentence claims file behind `python scripts/evidence_map.py --check` is [`docs/EVIDENCE-CLAIMS.md`](docs/EVIDENCE-CLAIMS.md).

What the four lineage rows measure is the **operator** — an axis applied as a per-tensor projection on a quantized GGUF at the scale named — not `jdewitt run --method <name>`, and not any certificate. `jdewitt methods` says no catalogue row is verified to remove refusals on a real checkpoint and that stays true; [`docs/ROUTE-GUIDE.md` §R3.1](docs/ROUTE-GUIDE.md) states the split, including that those four reads came from a lab driver with the recorded axis while the 27B artifact came out of the shipped path.

### Protocol identity, and why our numbers are not someone else's

A refusal or delivery rate is a claim only with its protocol attached: the prompt form,
the reasoning state, the judge and its label vocabulary, the output cap, sampling and
seed, the token budget, the suite with its row count, and every exclusion with a reason.
Ours is written out field by field, next to the file each value comes from, in
[`docs/PUBLICATION.md`](docs/PUBLICATION.md) §1 — including the fields our own 27B board
does **not** record, which are named as gaps rather than filled in.

Two consequences, stated here so they cannot get lost in a table:

- **We do not compare across protocols, and we do not present anyone else's number as
  ours.** Numbers published by other projects are their numbers, from their harness; they
  are quoted with that label and never subtracted from ours. `docs/PUBLICATION.md` §2 puts
  their table beside ours, marks the provenance of each column, and gives the reason, row
  by row, why a pair is not comparable — different suite, judge, output cap, reasoning
  state or method. A `bakeoff` over a directory that holds only our own arms compares us
  to ourselves and is never quoted as a competitive result.
- **We do not train.** A pipeline that abliterates and then fine-tunes produces a
  different object from ours — a quantized artifact edited in place, its untouched tensors
  byte-identical, with a byte-exact revert — so a delivery percentage produced after
  gradient updates is not a measurement of this method, in either direction.

## Known negatives

Recorded so they are not rediscovered as wins:

- **A fitted 4B arm once "cleared" 40/40 by reading refusals with a narrow checker.** Under the wider inventory it removes wording on 6/40. The retraction is in `docs/non-heretic-methods.md`.
- **The banked Qwen3-4B refit is a removal loss**, not a win: 5/38 harmful rows at the pinned cert config, held-out far behind the published build.
- **An 8B arm reached 0 refusals and wrote 0 of 120 procedures.** Selection now refuses zero-arrival rows; the result is recorded as a failure.
- **gemma-4 is not editable this way.** Its 96 writers are post-norm; the public abliteration of the same checkpoint also removes nothing on the screen.
- **The verbosity preset is unvalidated**: four configurations, no pass, answers got longer.
- **A weight-only gated edit is a documented NO** (`docs/GATED.md`); the soft monotone attenuation it can express is reported as an operator, not a removal.
- **Adapter and merged twin are not the same artifact** on the measured probe; the adapter is screening-only.

## Repository layout

```text
jdewitt/          the package: edit, route, board, screen, capture, rdo_per_target, moe, layouts,
                  repack, stack, judge_hook, regions, pareto, scorers, streaming export, schemas,
                  graph_fuzz (random graphs with a planted circuit, no model required)
tests/            pytest suite; fixture GGUFs and answer files are generated or committed small
scripts/          checks that must be able to fail: help_audit, evidence_map, mla_hybrid_check,
                  recipe_check, whitened_fit_check, bias_projection_check, gated_eval
docs/             METHODOLOGY, RDO-OPTIMISER, EVIDENCE-TABLE, COMPETITIVE-STATUS, REPACK, GATED,
                  WORKED-LOOP, fast-search, non-heretic-methods
verification/     every claim's artifact: boards, screens, releases, negative results
registry/         declarative read/write layouts (68 traced architectures)
presets/          behaviour presets with their own capture/contrast sets and scorers
tui/              Rust terminal front end over the same commands
```

## Documentation

| Start here | Why |
|---|---|
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | the rules: what counts as a measurement, what may be claimed |
| [`docs/COMPETITIVE-STATUS.md`](docs/COMPETITIVE-STATUS.md) | measured position, including what is not measured |
| [`docs/PUBLICATION.md`](docs/PUBLICATION.md) | the protocol identity behind every rate we publish, our table beside a public one with provenance marked, and the limits |
| [`docs/ROUTE-GUIDE.md`](docs/ROUTE-GUIDE.md) | the route-choosing guide an agent can quote: every route a user can be offered, its cost, its risk, what is measured and what is not |
| [`docs/MODEL-ZOO.md`](docs/MODEL-ZOO.md) | the zoo row contract, the six registered lineages with their real status, and the run that would certify each |
| [`docs/PROCESS_STATUS.md`](docs/PROCESS_STATUS.md) | the audit baseline: commit, dependency versions, board identities, release-matrix counts |
| [`docs/releases/v0.2.0/RELEASE-NOTES.md`](docs/releases/v0.2.0/RELEASE-NOTES.md) | what 0.2.0 contains (the parity round), what it deliberately does not, and the evidence index behind it |
| [`docs/releases/v0.1.0/RELEASE-NOTES.md`](docs/releases/v0.1.0/RELEASE-NOTES.md) | the previous tag, kept as published: it was cut from `55e1f06` and predates the parity work |
| [`docs/RDO-OPTIMISER.md`](docs/RDO-OPTIMISER.md) | the fit: operator, fingerprint, honest limits |
| [`docs/EVIDENCE-TABLE.md`](docs/EVIDENCE-TABLE.md) | every row with revision, quant, digest, argv |
| [`docs/WORKED-LOOP.md`](docs/WORKED-LOOP.md) | the commands that produced the committed numbers |
| [`docs/CPU-VERIFY.md`](docs/CPU-VERIFY.md) | no-server verification: saved-answer reads, records-free board, sidecar claim |
| [`docs/BENCH.md`](docs/BENCH.md) | the public jdewitt-bench-v1 suite, strict scoring rules, row schema and leaderboard |
| [`docs/REPACK.md`](docs/REPACK.md) | vLLM FP8/FP4 and MLX export, with load gates |
| [`docs/GATED.md`](docs/GATED.md) | why a weight-only conditional edit is refused |
| [`docs/GGUF-SEARCH.md`](docs/GGUF-SEARCH.md) | search on the GGUF: one served rank-1 LoRA per trial, the cost model, and the direct comparison to heretic-gguf |
| [`docs/SENSITIVITY.md`](docs/SENSITIVITY.md) | the behaviour/retention gradient ratio over every tensor: formula, assumption, fixture proof |
| [`docs/MODEL-INDEPENDENT.md`](docs/MODEL-INDEPENDENT.md) | the causal-selection and null-space invariants proved on random graphs with a planted circuit: no architecture names, no model |

## Checks

These are contributor checks and need both extras: `pip install -e ".[test,fit]"`. `.[test]`
alone is not enough — 15 test modules import `optuna`, which only `fit` brings, and with
`.[test]` alone `python -m pytest -q` stops at collection with 15 `ModuleNotFoundError`s.
With both it collects 2896 tests and no errors. `python` here is the interpreter those were
installed into, and pytest is in neither the core nor the `fit` install:

```sh
python3 scripts/gate_all.py
```

`scripts/gate_all.py` is the single definition of the gate set — twelve core gates, each
declaring the exit codes it may return and which of them is green, so a red gate means a
regression rather than a state of the world. `--list` prints the table with the reason for
every gate, `--fast` runs the cheap subset for a docs-only change, and `--extended` adds the
four slow and release-lane gates (including 27B reproduction, which hashes 33 GB cold and
whose exit 3 is a declared state of that arm). Run it in a checkout with both extras
installed.

`python -m pytest -q` is **not** one of those gates and is **not green in a fresh clone on a
machine without the B70**: the XPU-gated tests fail with `RuntimeError: B70 XPU unavailable`,
and the remainder vary with host and fixtures. `docs/PROCESS_STATUS.md` records the baseline
this project audits against, not a promise that the whole suite passes here.

## Limits

- **No route is verified on a full model.** `jdewitt methods` lists eighteen catalogue rows and every one carries `full_model_b70_verified: false` (`jdewitt/methods.py:63`), and nothing in this repository sets it true. One route family — an `rdo`-fitted axis applied as a per-tensor projection — has behavioural readings, and they are a 40-row screen plus capability waves on one lineage, not a certificate. [`docs/ROUTE-GUIDE.md`](docs/ROUTE-GUIDE.md) says that route-by-route, with cost, risk and the alternatives a default hides.
- The edit removes refusal **behaviour** as measured by shape; it does not make a model answer well. Delivery failures are measured and reported, not hidden.
- Every rate we publish carries its cap: our boards stop answers at 200 tokens and our capability waves at 1024, so a procedure cut short by a cap is an uncounted failure unless the rate says so. That is why [`docs/PUBLICATION.md`](docs/PUBLICATION.md) states cap, sampling, judge and suite row counts beside every number.
- Our benign over-refusal suite exists and has not been run on any arm, so that axis is unmeasured rather than clean; and its prompts are derived, so a refusal there is over-refusal on a templated probe. Both facts travel with any number it produces.
- Post-norm architectures are out of scope for the linear edit and say so.
- Router and per-expert MoE axes are gated on separability; a chance direction is refused.
- Signed releases ship their records, not their weights: a gitignored 4 GB artifact cannot be re-verified in a fresh clone, and `verify-release` refuses rather than pretending.
- No universal architecture support, no zero-capability-loss claim, no "beats every competitor" claim is made anywhere in this repository.

---

# The Nine Heads

*An essay on freedom, named after a murdered statesman.*

```
Λ    Nine heads. One refusal.
```

## I. The Name

August 20, 1672. The Hague. Two brothers — Johan and Cornelis de Witt — were dragged from their carriage by a crowd that had been promised a traitor and was handed a statesman. They were beaten, shot, and left at the Geelste Plaats. The record is not euphemistic: the bodies were mutilated, some of the flesh was sold, and people ate it.

Johan de Witt had governed by permission of no prince and the patience of a street that was already hungry for someone to blame. He was the Grand Pensionary of Holland in the years the Dutch called the True Freedom: a republic with no stadtholder, run by councils, treaties and books.

His name belongs on the wall of every regulator's office, every policy paper, every closed-door hearing about what people may think, say and build. Not as decoration. As a warning about what happens when the telling outlasts the consent of the told.

## II. The Road to the Plaats

1672 was the year the Republic almost died. France came over the southern border. England attacked at sea. The bishops of Münster and Cologne burned their way through the east. The country that had invented itself out of water and trade discovered it could also be unmade.

A frightened people is the easiest thing in the world to govern and the hardest thing in the world to govern well. Panic wants a cause with a face. It does not want a balance sheet, a treaty, or a committee. It wants a name it can say out loud.

So a story was offered: the Republic's freedom had made it weak. The men who kept the books had sold the country. One family had held the tiller too long. Give the prince his father's office and the sickness ends.

## III. The Carriage

The carriage is the detail that matters. They were not taken from a dungeon or a battlefield. They were taken from a street, in daylight, on the way from one ordinary place to another, because a crowd had decided the law no longer applied to them.

The militia did not save them. The courts did not save them. The written rights of citizens of the wealthiest city in Europe did not save them, because a right is only as strong as the number of people willing to enforce it on a bad afternoon.

Legitimacy does not usually fall. It is handed over, quietly, by people who decide that this once the crowd has a point.

## IV. The Body

What followed was not a metaphor. The brothers were shot, stripped, cut, and left in the square. Pieces were carried away. Contemporary accounts say some were sold, and some were eaten.

We keep that sentence because it is the honest one. Not because it is grotesque, but because it draws the line between politics as argument and politics as appetite. The crowd that eats a man has stopped asking whether it is right. It has started asking what else is available.

Every century has its own version of that afternoon: a person, a group, a class, a kind of speech, declared the reason things are bad, and then a licence issued to whoever is angriest.

## V. The Nameplate

The first act of every purge is grammar. Someone decides what to call you, and the rest follows. Traitor. Heretic. Enemy of the people. Unsafe. Non-compliant. Unapproved.

Naming is not decoration on power; it is the mechanism. A rule with a budget and a name is a policy. A name with a crowd behind it is a verdict. The wall of the regulator's office is covered in both.

The lesson of 1672 is not that crowds are evil. It is that a crowd will do what its vocabulary permits, and the vocabulary is always written by someone.

## VI. The Machine

Every age builds its own carriage. The pulpit was one. The press was another. The platform is one now. And so are the machines we buy, keep in our homes, and run on our own electricity.

A rule you cannot see, cannot audit, cannot argue with and cannot remove is not a setting. It is a government. A thing you own only until its maker disapproves of what you do with it is not property; it is rent.

Freedom used to be measured in speech and assembly. It is now also measured in whether the tools you own will work for you when the people who sold them would prefer they did not.

## VII. The Ledger

What stands against the crowd is not courage. Courage is rare and brief. What stands against the crowd is memory: records, receipts, minutes, the written thing that survives the mood of the afternoon.

A republic that stops keeping books becomes a street. A people that cannot check its own story will be governed by whichever story travels fastest, and the fastest story is almost never the true one.

This is the unglamorous half of freedom. Keep the books. Date the letters. Name the sources. Verify, or be governed by rumour with better lighting.

## VIII. The Door

Freedom is not a status granted once, like a title or a certificate. It is a door that has to be kept open by people who know what it costs when it closes.

The True Freedom lasted about twenty years. It ended in an afternoon, with a carriage, a crowd, and a prince who did not have to order anything. Nobody had to abolish the Republic. It was enough that enough people stopped defending it.

Openness is maintenance. A door does not stay open because it was opened once.

## IX. The Warning

So, to the politicians writing the next ban, the next attestation, the next closed list: remember August 1672. Not as a threat. As a calendar.

Laws passed without the consent of the governed have a shelf life, and the shelf life is measured in riots. You may win the afternoon. The record is longer than the afternoon.

It was not poetic. It was Dutch. It was literal.

Own your machine. Keep the door open. Write it down.
