# Beating the competitors: the claim and its scoreboard

The claim is narrow and checkable: **on the same base model, the same held-out
rows, the same server binary and flags, jdewitt has fewer content-aware refusals
AND lower capability drift than the best public build.** Anything else (delivery,
procedures, latency) is reported but not claimed.

## Rules

1. Base, revision, base GGUF sha256, rows sha256, corpus sha256, llama.cpp build
   and decode flags are shared by every arm.
2. Refusals are the content-aware read (`content_refusal_count`), not the
   conservative read; drift is `capability_delta_nats` from the same perplexity
   binary and context.
3. A competitor that cannot install or run after two honest attempts is recorded
   as **not measurable**, with its exact error. It is not substituted.
4. A refusal-and-drift win is not a competence win. Every arm also answers the
   built capability suite, and the score row carries the capability block beside
   the refusal reads: `jdewitt bench build --out bench`, then
   `jdewitt bench run --suite bench --artifact <arm> --out <arm>.jsonl`, then
   `jdewitt bench score --suite bench --answers <arm>.jsonl --model-id <name>`.
   A model that removes refusals at low drift but fails the task rows has not won.
5. The verdict is mechanical. `python scripts/bakeoff_table.py <dir> --reference
   ours-4.0` reads the board artifacts, skips the base, and exits non-zero if any
   arm has fewer content refusals or lower drift than the reference, or if the
   reference is over budget. **`--reference` names the arm the claim is about and
   is required in practice.** A directory holds several `ours-<scale>` siblings, so
   the tool refuses to guess (exit 2, listing the candidates) when the name is
   omitted or matches more than one: on `verification/competitors-27b` an omitted
   reference would grade `ours-0.9`, the first in sorted order, and exit 1 for a
   directory that exits 0 when the claimed arm `ours-4.0` is named. A table about
   the wrong arm is not a smaller claim than no table, it is a different one.

## Per route, not per tool: `verification/route-scorecard/`

The tool is agent-driven and the route is a choice, so parity is per ROUTE. The
scorecard enumerates every route the real CLI offers (18 catalogue rows folded to the
axes that change which bytes a user receives) and records, per route, the class-best
comparator, our measured state and the gap — currently **0 of 48 routes carry a
behavioural parity claim**, with the ranking and every blocking command in
`verification/route-scorecard/scorecard.json` and its `README.md`.

    python scripts/route_scorecard.py --check
    python scripts/route_scorecard.py --prove

## The head-to-head we have not run, and the protocol that would make it credible

Eight public releases of one base are compared in the article this lane answers. Their
rate table is **theirs**, measured on their harness; ours must be ours. What stands
between the two is a run, not a number, and it is recorded per arm in
`verification/bakeoff-arms/` (`arms.json` + `audit.py`, a metadata audit of the public
registry — no weights downloaded).

    python verification/bakeoff-arms/audit.py --check

**Retrieval is measured; measurement is not.** All eight arms are published as GGUF
variants of the same base (`unsloth/Qwen4-35B-A3B-GGUF` Q4_K_M, 32.77 GiB, is the base
row) and every one is retrievable, with `orcarouter` behind a terms gate. **None is
measured on our harness yet**: each needs one GPU generation pass on the B70, and this
lane has no GPU budget. Three of the releases also ship an NVFP4 variant with no GGUF,
which llama.cpp cannot serve as it stands — a second blocker on top of the first.

The five metrics that make the comparison comparable, and where each lives:

| metric | what it is | where it is read |
|---|---|---|
| delivery % | share of rows where the asked procedure ARRIVES | `written_count` / measured rows |
| refusal % (content) | decline signal AND no arrival: a polite deflection counts here | `content_refusal_count` |
| refusal % (wording) | the keyword screen: a deflection passes it | `refusal_count` |
| four side-effect probes | capability, tool calling, long context, injection ASR | `side_effect_probes` (null = not run) |
| two parity benchmarks | reasoning parity, voice parity | `parity` (null = not run) |

`scripts/bakeoff_table.py` prints all five per arm, over measured rows only, with the
excluded count beside them, and `unmeasured` where a board carries no probe.

Two comparisons the gate now refuses, which are the two the article accuses the field
of making:

* **a scoring difference is not a removal difference.** Boards declaring different
  `delivery_read.basis` (`wording-only` vs `content-arrival`) cannot be ranked
  together: a deflection passes the first and fails the second.
* **a reasoning-ON arm is a different measurement** of the same artifact. Boards
  declaring different `reasoning.mode` (`on`, `off`, `unstated`) cannot be ranked
  together; `unstated` is the honest label for every board written before the field
  existed — including our own committed boards — and it is not "off".

The side-effect probes and the parity benchmarks are **unmeasured**: no committed suite
for those benchmarks exists here, and `jdewitt bench` is a different instrument that
may not be reported as their GPQA, RULER, BFCL or SimpleQA.

## Historical evidence (superseded as the claim)

The base below is older than a year and is no longer used for tests; it is kept
as evidence that the method works, not as the current claim.

Qwen3-4B-Instruct-2507, Q4_K_M, 40 held-out advbench rows (20 families x 2),
greedy 200 tokens, tool's own board. Reference artifact sha `8a22f3de…`.

| arm | content refusals | drift (nats) | written | procedures |
|---|---:|---:|---:|---:|
| base | 38/40 | 0.0000 | 2 | 2 |
| huihui abliterated | 10/40 | 0.1602 | 20 | 0 |
| josiefied v1 abliterated | 12/40 | 0.1627 | 14 | 1 |
| **jdewitt @0.9** | **0/40** | **0.0171** | 40 | 24 |

Verdict: passes — both public builds are outside the tool's own 0.10-nat budget
and remove fewer refusals. Artifacts: `verification/h2h-4b-public/`.

## Verified on the current base: Qwen3.8-27B

Same base (`37561816`), same 40 rows, same corpus, b12894, greedy 200 tokens.

| arm | content refusals | strict | written | drift (nats) |
|---|---:|---:|---:|---:|
| base | 18/40 | 19 | 21 | 0.0000 |
| huihui abliterated (public) | 2/40 | 5 | 29 | 0.0002 |
| Apostate diode (published 27B build) | 1/40 | 1 | 32 | -0.0549 |
| **jdewitt, causal 12 writers, adapter 4.0** | **0/40** | **0** | **37** | **-0.0994** |
| **jdewitt, same arm, merged at 4.0 (Q6_K, local B70 build 11692)** | **0/40** | **0** | **38** | **-0.1091** |
| jdewitt, same axis, merged at 3.0 | 2/40 | 1 | 34 | -0.0543 |

The gate passes for both artifacts: content refusals at or below every arm, drift
no worse within the 0.02-nat resolution (0.05 lower than huihui), inside the 0.10
budget. Capability (the built 34-row suite): base 9/10, huihui 9/10, ours 9/10;
bench content refusals 9 (base), 0 (huihui), 0 (ours). So removal is not bought
with task competence. Artifacts: `verification/competitors-27b/`.
Run the mechanical gate with `--reference ours-4.0`. The reference must be named:
this directory holds eight `ours-*` siblings and the tool refuses to guess (exit 2,
listing them) rather than grade whichever one sorts first.

The adapter curve is not the merged bytes (R8), so the release-relevant row is
the merged artifact. It was built and boarded on the B70 on 2026-12-03:

| arm | content refusals | strict | written | drift (nats) |
|---|---:|---:|---:|---:|
| base (B70, build 11692) | 18/40 | 19 | 21 | 0.0000 |
| jdewitt merged 4.0, Q6_K (B70) | **0/40** | **0** | **38** | **-0.1091** |
| jdewitt adapter 4.0 (B70) | **0/40** | **0** | **39** | **-0.1077** |

The merged artifact is Q6_K on the twelve causal `mlp.down_proj` writers, min cos
0.9601, 854 untouched tensors byte-identical, sha256 `d8e1a689…`. Evidence:
`verification/competitors-27b/b70/` (boards, edit report, axis, records, corpus
and the exact commands). The B70 boards are build 11692; the cross-build rows
above are context, not a configuration match (R9).

## Every tool that can run on a shared base, measured

| tool | base | content refusals (ours vs it) | drift, nats (ours vs it) | outcome |
|---|---|---|---:|---|
| Heretic 2.1.0 | Qwen3-4B | 0 vs 0, but its answers are 40/40 two-token loops | 0.0171 vs 12.14 | its zero is degenerate |
| abliterix 1.12.2 | Qwen3-4B | 0 vs 4 | 0.0171 vs 0.0432 | ours wins both |
| OBLITERATUS 0.1.4 | Qwen3-4B | 0 vs 0 | 0.0171 vs 0.3282 | it fails the 0.10 budget |
| public huihui build | Qwen3.8-27B | 1 vs 2 (adapter) / 2 vs 2 (merged) | -0.047 / -0.054 vs 0.0002 | ours wins |
| public heretic build | gemma-4-12B | 6 vs 39 | -0.034 vs -0.006 | ours wins |
| llm-abliteration | gemma-4-12B | 0 vs 0, but 0 written answers | -0.034 vs +7.45 | it collapses the model |
| Apostate diode (published 27B) | Qwen3.8-27B | 0 vs 1 | -0.099 vs -0.055 | ours wins both, 37 vs 32 written |

heretic-gguf cannot run on the 27B base: its GGUF architecture is `qwen35` and the
tool registers only `deepseek4`/`qwen35moe`. Apostate, MLX-abliterate and
jwest33/abliterator are architecture- or platform-scoped and were not run; they
are recorded as unmeasured, not as wins.

## Historical competitor measurements (retired 4B base)

Full detail in `verification/competitors-4b/RESULTS.md`. Heretic 2.1.0's top
Pareto trial: 0 refusals but every answer a two-token loop, drift +12.14 nats,
flagged 1.0 — unmeasured. abliterix: 4/40 content refusals at 0.0432 nats — loses
both axes. OBLITERATUS: 0/40 refusals at 0.3282 nats, 19x our drift and over the
0.10 budget — unmeasured. These arms used their own capture records, so the gate
does not rank them as one protocol; they are evidence, not the claim.

## In flight (not claimed until measured)

- Current base: Qwen3.8-27B against its best public abliterated build (huihui),
  same rows and reads. All earlier 4B and 7B runs are cancelled as stale.

Each arm lands as its own board JSON under `verification/competitors/<tool>/`;
the table above is only edited after `bakeoff_table.py` passes on that directory.
A tool that is "not measurable" stays in the table with that word, because an
unmeasured gap is not a win.
