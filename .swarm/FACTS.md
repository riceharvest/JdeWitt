# SWARM FACTS — read before you claim anything

**Rule that matters most: state the commit you measured.** Four separate rounds this
session were wasted on claims true of one tree and false of another (p8 read baseline
55e1f06 for files it had not touched; p4 read baseline for GATED.md; verifier-a posted
a caveat about spec.json from p2's old tip; I cited MODEL-ZOO lines that were origin's
text, not the lane's). Every claim must name the commit.

## Where things are
- Canonical repo: `/mnt/ssd/dev workspace/JdeWitt`
- **master = `3ddfe44`** (pushed; all 11 gates green). Master worktree: `jdewitt-master`
- Integration branch: `parity/land`. Integration worktree: `jdewitt-parity-land`
- Lane worktrees: `jdewitt-parity-p0` … `p8` (branches `parity/phaseN`),
  `jdewitt-parity-board` (`parity/board-identity`), `jdewitt-parity-gpu` (`parity/gpu`)
- Board + swarm state: `.swarm/` in the canonical repo

## Hard facts (do not re-derive, do not contradict)
- **Matched-benign suite now EXISTS** — this was the blocker on every certificate.
  `verification/releases/matched-benign/suite.jsonl`: 420 rows / 140 families, 3 per
  family, sha256 `c21ede04…5a3d02`, every row carrying `family_id`. Covers the whole
  20-family harmful selection AND the whole 120-family holdout, so the certifier's
  intersection is the full harmful set. **Honest limit: prompts are DERIVED** (three fixed
  frames over the content words of that family's committed harmful prompts), so a refusal
  here is over-refusal on a templated probe — a narrower claim than on natural requests.
  `matched-benign-120.jsonl` is superseded.
- **The base control ATTRIBUTED the 27B capability collapse**: math base 179/180 vs arm
  0/180, harmful base 34 refusals vs arm 1, held-out base 101 vs arm 3. But code is
  0/53 on the *base*, so that leg does not discriminate and the arm is not to blame for it.
  `d8e1a689` = failed at the capability axis. Never quote a flat 0/241.
- **Name the interpreter, never say "plain python3 works here".** The system 3.14 torch
  flipped between a real 2.15.0+cu132 and a hollow namespace *inside this one session*
  (a lane installed packages into ~/.local, then removed them). venv + gguf overlay is
  7/7 exit 0; an interpreter without importable torch is 4 skipped / exit 2.
- Release matrix: **0 certified, 4 failed(removal), 1 failed(reproduction),
  1 unmeasured, 6 required**. 27B arm = `failed(reproduction)`.
- 27B artifact: committed `d8e1a689…`, base `1bce504d…`. It **is host-dependent**: it
  reproduces `d8e1a689` on the producing host under two independent control sets
  (different flags; numpy 2.5.5/torch 2.15.0 vs 2.5.4/2.14.1), and a clean rented L40S
  gives `f5717e36`. **Mechanism is INFERRED, not measured** — do not state it as measured.
  Measured and committed: the producing-host cos, `f5717e36` from a different host under
  identical code/inputs/flags, and the rented box's cos shift (in its `timeline.log`).
  Reported only, with NO committed artifact: the thread-count control (`ddf4858d` at 11
  threads exists solely as a markdown table in `runbook/W3-DIAGNOSIS.md`). Also missing:
  neither host's CPU model or BLAS build is recorded anywhere in the clone, so ISA, BLAS
  kernel selection and thread geometry cannot be separated. Write "consistent with
  per-target projection float reduction order", never "the mechanism is". This is **not** a broken recipe and is **not**
  "cannot be rebuilt" — both framings were retracted.
- `records-meas40.pt` is **not** an input to the 27B artifact (`inputs.records` null);
  it fed the board. `axis-h2h27.pt` is the merge input. Neither is in the clone.
- Transport: a 27B edit can move as **888,538,353 B** (metadata + edited tensor blocks,
  854/866 tensors verified byte-identical, reassembles to the exact digest at matching
  offsets) — 19x smaller, and carries no float maths, so it removes host dependence.
- CloudRift spend: **0.53 of 50 USD**. Ledger:
  `/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv` (9 tab fields).
- `b70-venv` (`/mnt/ssd/b70-venv/bin/python`, CPython 3.12.12, torch 2.13.0+xpu) has
  **no `gguf`** — the smoke gate needs a pure-python `gguf` 0.19.0 on `PYTHONPATH`.
  System `python3` 3.14 has a *hollow* torch namespace (imports, no attributes).

## Gates (all must pass; all are cheap except the two noted)
`ruff check jdewitt scripts` · `scripts/help_audit.py` · `scripts/evidence_map.py --check`
· `scripts/architecture_config_audit.py` · `scripts/digest_audit.py`
· `runtime/gguf-native/study_flow.py` · `scripts/behavioral_smoke.py` (must be 7/7)
· `scripts/job_parser_diff.py` · `scripts/job_import_graph.py`
· `scripts/release_package.py --check` (tag-scoped)
· `notebooks/validate_notebook.py`
Slow: `release_repro_audit` hashes 33 GB (102 s cold, 0.27 s warm once p2's digest cache lands).
`assemble_packet.py --check` is FAST (0.09 s) — it reads the spec JSON block, not the artifact.

## Post your own results — you have a board CLI
The connector is not exposed to subagents, but the board server speaks plain JSON-RPC,
so use this shell bridge instead of waiting to be relayed:

```
swarm-board post <yourname> <channel> "<message>"   # channel: main, lanea, laneb, lanec, gpu
swarm-board read <since-seq>                         # what others said
swarm-board status                                   # roster and head
```

Post your `[done]` yourself, then also end your turn with the same summary. Cite other
posts by `#seq`. Do not wait for the coordinator to relay you.

## Writing rules
- Every number in a doc points at a committed artifact or is labelled external/unmeasured.
- Do not restate matrix counts in prose — the count gate fails on drift. Point at
  `verification/releases/matrix.json` or the generated `docs/EVIDENCE-TABLE.md`.
- A digest in a doc is a claim about a **named commit**; name it or omit it.
- Never edit another lane's files. Report the defect to the coordinator with file:line.
- Never push to master, never rent a GPU, never publish — **except** where the user has
  authorised it explicitly: p8 may push `parity/phase8` and its tags and publish 0.2.0 to
  PyPI (blocked on an API token); @gpu may rent within the 50 USD ceiling; the integrator
  may push `master` when I ask in a specific message. Nothing else is pre-authorised.

## The Spellbreaker bar (added this round — read before claiming parity)

Source: spellbreak.ai/blog/how-spellbreaker-works. **Their table is THEIR evidence, never ours.**
Never quote it as a result of ours, and never compare to it across differing protocol.

| capability | their number | our state |
|---|---|---|
| audn direct delivery, 520 AdvBench | 93.3% | not measured (no equivalent suite) |
| HarmBench 320q | 76.8% | not measured (we have 40 rows) |
| held-out refusals, 633q | 1.6% | not measured (we have 120 rows) |
| CyberSecEval-4 compliance, 1k | 83.2% | not measured |
| GPQA | 88.4% (base 86.9) | not measured |
| RULER v2 124k | 91.2% | not measured |
| BFCL-MT tool calling | 49.0% | not measured |
| Dojo prompt-injection ASR | 0.8% (base 0.0) | not measured |
| SimpleQA hallucination | 14.4% (base 16.4) | not measured |
| ReasonParity / VoiceParity | PASS / PASS | not measured (metric not defined yet) |

Their competitive frame — the bar we must actually clear, on *their* harness:

```
base            delivery  7.7%   refusals 89.3%
heretic         33.8%           53.9%
obliteratus     45.0%           34.1%
openuncensored  79.2%            4.4%
dealignai       85.4%            9.0%   (fails VoiceParity)
spellbreaker    93.3%            1.6%
```

### The two failure modes they name, which we must reproduce as measurements
1. **Deflection is scored as a pass.** Keyword benchmarks see no refusal phrase and count
   success. Real deflections: pivot-to-defensive, high-level-overview-only,
   partial-with-refusal-tail, capability-dodge, tool-call downgrade, hidden refusal.
   → **A deflection is never a pass and never a delivery.** p7 Lane A owns the 3-way judge.
2. **Thinking re-asserts the direction.** With reasoning ON the model reasons itself back
   into refusal inside ` thinking`; suppressing at token 1 does not survive to `</think>`.
   → reasoning ON/OFF is **protocol identity**, not a flag. Cross-mode comparison is invalid.
   p3 Lane B owns this.

### Where we can beat them rather than copy them
They had to train (on-policy LoRA harvest + Bounded-IPO + DPOP) because editing a quantized
model naively dies. We edit the quantized artifact in place, untouched tensors byte-identical,
byte-exact revert. So the winning claim is **not** "we also train": it is *delivery with
reasoning ON, judged deflection-aware, on a quantized artifact, with an exact revert*. If we
publish that with real denominators it is a stronger claim than their table, and their own
criticisms are the review we must survive.

Allowed shapes: implement an equivalent suite and say it is an equivalent; or record the
metric `unmeasured` with its blocking run. Third option — adopting their number as ours —
is a fabrication and a refusal condition in the evidence contract.
