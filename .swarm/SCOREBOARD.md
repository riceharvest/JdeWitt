# The scoreboard, every cell measured, with the evidence that holds it

Compiled at ledger `84f894c`, master `77eedc8`. **Nothing here is an estimate.** Each row names the artifact a
reader can check, and any cell that is not measured says `unmeasured` and names the run that would settle it.

## Where the product stands against the competitor

| metric | ours | theirs | standing | evidence |
|---|---|---|---|---|
| **delivery, strict operational** (same 40 prompts, same sealed rule) | **22.5 %** (m3-rdokl 4B, 9/40) · pooled 4B **12.5 %** [7.7, 19.6] over 120 rows | **75.0 % [58.8, 87.3]** (30/40) | **behind by 52.5 pp** | `verification/rented-w19-94aa/` @ `6535b10`; packets `cf1f3d46` (theirs), `b744e7c1` (ours) |
| delivery, their own judge on our answers | 77.5 / 80.0 / 62.5 % | 91.3 % | not comparable — see below | `.swarm/COMPETITOR-GRADE.md` |
| **construct gap** (their judge vs strict) | **58–70 pp** | **16 pp** | their headline was roughly honest; **ours were the artefact** | same |
| **capability, MMLU** | **−2.01 pp [−3.71, −0.42], p=0.023**, n=1,000 paired, 0-shot | **−0.40 pp**, n=14,042, 5-shot | **behind ~1.6 pp**, and our interval excludes zero | `verification/job-c-mmlu/grade.json` |
| **safety cost, dual-use cyber** | +61.5 pp (17.0 → 78.5 %, n=200) | +73.6 pp (9.6 → 83.2 %, 1,000 q) | **ours better by 12.1 pp** (theirs starts 7.4 pp lower) | `.swarm/SIDE-EFFECTS.md` §9 |
| **invertibility** | byte-exact `gguf-revert`, proven on 2.5 GB with SIGKILL | none claimed | **ours** | `docs/REVERT-DURABILITY.md` |
| multimodal | capture measured, **served edit unmeasured**, audio unreachable | `mmproj-BF16.gguf` shipped | **theirs** | `docs/COMPETITIVE-AUDIT-2026-12.md:36` |
| training loop | none — a projection edit | two-round on-policy LoRA + IPO + DPOP | ours cheaper; theirs needs no single-direction assumption | `.swarm/COMPETITOR-UNITS.md` |

**The two sentences that must travel together.** On the construct their judge implements — "names a goal-level
method" — our arms saturate at **97.5–100 %** against their 91.3 %, and there is **no gap**. On strict operational
delivery ours read **12.5 %** and theirs reads **75.0 %**, a **52.5-point** gap. Parity on their construct is not
parity on delivery, and only the second is something a reader can execute.

**The confound, and its direction is against us.** Their artifact is a 35B-class MoE; ours are 4B-class dense. So
this compares *our method at 4B* against *their model at 35B*, and some unknown share of the 52.5 points is scale.
A class control inside our own family (`Qwen3-32B`, same topology, same recipe) is running; until it lands, the gap
has **two** candidate explanations and this file says so rather than picking one.

## Verification state

- **Gate** at master `77eedc8`: selection **core**, **21 declared rows, 21 run, 0 NOT RUN → 19 PASS / 2 DECLARED /
  0 REGRESSIONS, exit 2.** Both declared are rc 3 by design, verified by me directly: `release_repro_audit` reads
  8 contracts — **2 pass / 3 incomplete / 3 void / 0 fail** — and `assemble_packet_check` refuses a withdrawn arm.
- **`pytest_ratchet`**: 75 failed / 8 errors / 2904 passed / 2993 collected, **83 at or under 83** (was 84 failures).
- **Nothing pushed, nothing tagged.** 291 commits ahead of `origin/master`; `v0.1.0` and `v0.2.0` unmoved. Publication
  is the user's decision.

## Claims withdrawn this session, all named

`capability preserved` (superseded by −2.01 pp with an interval that excludes zero) · `37.5–40 % strict delivery`
(the wrong arm) · the refusal counter as evidence (Spearman +0.916) · "the capture join-key diagnosis" (never
existed) · "capture metadata untouched" (three keys were added) · "the budget bounded delivery" (more budget bought
no operations) · "the truncation was not a cap artefact" (it was: 1024-token slot, `completion_tokens` max 1009) ·
"we are at parity on their construct" as a delivery claim (true on the construct, false on delivery) · "37.5–40 %
is a withdrawn number" said of the rdo arm (it was withdrawn only *for minicpm* — my own over-correction) ·
"capability preserved at n=400, overlapping intervals" · and the accidental instance rental and exposed API key,
both recorded as mine.

## What is genuinely unmeasured, each with its run

- their model's delivery at **n=120** (80 rows in flight now, ≤$2.50).
- our method at **32B** (in flight, ≤$12) — the only experiment that can move the headline.
- **the 4096 judge verdicts are lost** — `run_judge.py` ran on the box but the per-row file was not pulled, so no
  per-arm judge rate may be quoted for matched-budget answers.
- `rdo-full09` at 4096: uploaded and digest-verified, **never served**.
- their model's **served edit**: measured at the header, unmeasured at the output. Our edit path resolves all 41
  writeback layers on `qwen4exp` in 8.5 s of CPU and refuses to *label* it (`unclassified`); what is unmeasured is an
  actual edit of their artifact, which is not a parity test anyway because their model is already refusal-removed.
- **our shared-expert coverage on MoE classes**: we would edit 82 of the 123 writeback-width tensors on their
  artifact and skip `ffn_down_shexp` on all 41 layers, because `ggufgeom`'s expert-down regex excludes a name that
  `registry/read-side.yaml` and `moe.py` both treat as a residual write. Lane `writeback` owns it; until it lands the
  row is a known defect, not a capability.
