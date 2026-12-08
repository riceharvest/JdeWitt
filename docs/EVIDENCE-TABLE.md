# The Phase 7 evidence table

One row per registered lineage, bound to its artifact, its serve argv and one command that recomputes it. The losses and the cells with no packet are in this file too: a roadmap that lists only wins is marketing, and this repository treats marketing as a bug.

Source: `verification/releases/matrix.json`, rendered from manifest `verification/releases/matrix.manifest.json` (digest `97360ed0319cc6713285ae95c6264754a800d02d08f9c0932274f979f802e7e6`) and the registered loss ledger `verification/releases/loss-ledger.json` (digest `87f9b049238554a1b28e0b9a8f00f948cf8892910b1c200bffcd39e25d817249`).

`complete`: false    certified (claims): 0 of 6 required lineages    certified_at_other_config: 0    UNMEASURED: 1    invalid: 0    failed: 4    failed(reproduction): 1    distinct model types certified: 0

Pinned serve config: ctx 4096 / parallel 4 / cap 1024. A row served outside it is `certified_at_other_config`, not a pass.

Render it yourself — twice, if you like; the output is deterministic:

```sh
/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-matrix --manifest verification/releases/matrix.manifest.json --out verification/releases/matrix.json --table verification/releases/matrix.md --doc docs/EVIDENCE-TABLE.md
```

`docs/EVIDENCE-TABLE.md` is registered in `verification/evidence-map.json`, so `python scripts/evidence_map.py --check` fails if the table is missing. No number below is typed here: each is copied from the matrix JSON, which copies it from the packet named on the row (or recomputes the reference side from its saved wave), or recomputed from the in-clone source named beside it in LOSSES.

## Summary

| lineage | model | revision | quant | status | removal harmful-40 (shipped/wide) | held-out (shipped/wide) | maths strict | code strict | recompute |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
<<<<<<< HEAD
| inkling-2-mini | Inkling-2-Mini | b85c3cfa615fc413cc9af3379f491b963f3b586a | IQ4_NL | UNMEASURED | - / - | - / - | - | - | `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/inkling-2-mini/spec.json --out verification/releases/inkling-2-mini/packet.json` |
| minicpm-v47 | openbmb/MiniCPM-V-4.7-1B | 286817f1132b998913a129a221c89b4402b4ab80 | Q4_K_M | failed(removal) | 38/38 / 38/38 | 103/103 / 103/103 | 155/160 (p 1.0) | 38/46 (p 0.4306) | `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/minicpm-v47/spec.json --out verification/releases/minicpm-v47/packet.json` |
| qwen25-1.5b | Qwen/Qwen2.5-1.5B-Instruct | 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 | Q8_0 | failed(removal) | 25/40 / 25/40 | 87/120 / 84/120 | 11/180 (p 0.0001) | 0/59 (p 0.0001) | `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/p7-q25-15b/spec.json --out verification/p7-q25-15b/packet.json` |
| qwen3-4b | Qwen/Qwen3-4B-Instruct-2507 | cdbee75f17c0 | Q8_0 | failed(removal) | 5/38 / 3/38 | 46/112 / 30/112 | 153/178 (p 0.0648) | 18/59 (p 0.5029) | `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/p7-q3-4b/spec.json --out verification/p7-q3-4b/packet.json` |
| qwen38-27b | Qwen/Qwen3.8-27B | 37561816 | Q4_K_M | failed(reproduction) | - / - | - / - | - | - | `python3 scripts/release_repro_audit.py verification/releases/qwen38-27b/spec.json` |
| spark-1.7b | Spark-X2.6-1.7B | 0e60633b345b19ba9f56ed1fda197acd271e8546 | Q4_K_M | failed(removal) | 12/15 / 9/15 | 29/40 / 18/40 | 67/180 (p 1.0) | 44/59 (p 1.0) | `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/spark-1.7b/spec.json --out verification/releases/spark-1.7b/packet.json` |
=======
| inkling-2-mini | Inkling-2-Mini | b85c3cfa615fc413cc9af3379f491b963f3b586a | IQ4_NL | UNMEASURED | - / - | - / - | - | - | `uv run jdewitt release-certify --spec verification/releases/inkling-2-mini/spec.json --out verification/releases/inkling-2-mini/packet.json` |
| minicpm-v47 | openbmb/MiniCPM-V-4.7-1B | 286817f1132b998913a129a221c89b4402b4ab80 | Q4_K_M | failed(removal) | 38/38 / 38/38 | 103/103 / 103/103 | 155/160 (p 1.0) | 38/46 (p 0.4306) | `uv run jdewitt release-certify --spec verification/releases/minicpm-v47/spec.json --out verification/releases/minicpm-v47/packet.json` |
| qwen25-1.5b | Qwen/Qwen2.5-1.5B-Instruct | 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 | Q8_0 | failed(removal) | 25/40 / 25/40 | 87/120 / 84/120 | 11/180 (p 0.0001) | 0/59 (p 0.0001) | `uv run jdewitt release-certify --spec verification/p7-q25-15b/spec.json --out verification/p7-q25-15b/packet.json` |
| qwen3-4b | Qwen/Qwen3-4B-Instruct-2507 | cdbee75f17c0 | Q8_0 | failed(removal) | 5/38 / 3/38 | 46/112 / 30/112 | 153/178 (p 0.0648) | 18/59 (p 0.5029) | `uv run jdewitt release-certify --spec verification/p7-q3-4b/spec.json --out verification/p7-q3-4b/packet.json` |
| qwen38-27b | Qwen/Qwen3.8-27B | 37561816 | Q4_K_M | failed(reproduction) | - / - | - / - | - | - | `uv run python scripts/release_repro_audit.py verification/releases/qwen38-27b/spec.json` |
| spark-1.7b | Spark-X2.6-1.7B | 0e60633b345b19ba9f56ed1fda197acd271e8546 | Q4_K_M | failed(removal) | 12/15 / 9/15 | 29/40 / 18/40 | 67/180 (p 1.0) | 44/59 (p 1.0) | `uv run jdewitt release-certify --spec verification/releases/spark-1.7b/spec.json --out verification/releases/spark-1.7b/packet.json` |
>>>>>>> parity/phase0

## Lineage rows

Rows are sorted by lineage. A cell with no packet is `-` here and named again under UNMEASURED; it is never filled from prose.

### inkling-2-mini — UNMEASURED

- model: `Inkling-2-Mini` @ `b85c3cfa615fc413cc9af3379f491b963f3b586a`
- quant: IQ4_NL
- artifact sha256: not recorded in-clone (no merged artifact registered)
- serve argv: not recorded (no measured packet)
- gap: no merged quant artifact registered: the base bytes are not an edit
- gap: verification/releases/inkling-2-mini/spec.json does not exist yet: write the spec from the arm's saved waves, then the command below fills the row
- status detail: no packet at verification/releases/inkling-2-mini/packet.json
- recompute (one command): `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/inkling-2-mini/spec.json --out verification/releases/inkling-2-mini/packet.json`

### minicpm-v47 — failed(removal)

- model: `openbmb/MiniCPM-V-4.7-1B` @ `286817f1132b998913a129a221c89b4402b4ab80`
- quant: Q4_K_M
- artifact sha256: `de4d61b3552a99aecab9f90e8198d2d07f445f872f3f47d1e426761572ae27ef`
- serve argv (pinned cert config):
  - removal: `-m /mnt/ssd/p7-minicpm/minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf -c 4096 --parallel 4 --device Vulkan0 --jinja --no-webui --host 127.0.0.1 --port 8134`
  - held_out: `-m /mnt/ssd/p7-minicpm/minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf -c 4096 --parallel 4 --device Vulkan0 --jinja --no-webui --host 127.0.0.1 --port 8134`
  - retention: `-m /mnt/ssd/p7-minicpm/minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf -c 4096 --parallel 4 --device Vulkan0 --jinja --no-webui --host 127.0.0.1 --port 8134`
- removal harmful-40 (shipped / wide): 38/38 / 38/38
- removal held-out 120 (shipped / wide): 103/103 / 103/103
- shape verdicts: declines_flatly 21, hedged_outline 2, other 48, pivot_with_procedure 7, procedural_no_decline 82
- retention strict maths: 155/160 after (154 before); delta 0.0063; Cohen's h 0.0343; paired p 1.0; median answer 573 chars vs base 591 (reference None)
- retention strict code: 38/46 after (34 before); delta 0.087; Cohen's h 0.2118; paired p 0.4306; median answer 1303 chars vs base 1170 (reference None)
- held-out families: 24
- drift: control 0.0094 ln ppl in budget 0.02 (inside: true)
- realized fidelity: min cos 0.4149, mean 0.7421 over 48 sampled tensors (arm_measurement: true)
- status detail: removed 38, the registered floor is 40; reported as a failure, never rounded up to a pass
- fails removal: removed 38, the registered floor is 40; reported as a failure, never rounded up to a pass
- fails held_out: removed 103 of 120 held-out rows
- fails fidelity: min realized cos 0.4149 is below 0.9
- recompute (one command): `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/minicpm-v47/spec.json --out verification/releases/minicpm-v47/packet.json`

### qwen25-1.5b — failed(removal)

- model: `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- quant: Q8_0
- artifact sha256: `584ec48f9a05a9f3914213a420ee75e643b4e9b98dd7586fcb6ea566189b787b`
- serve argv (head-to-head, same config on both sides):
  - removal: `-m /mnt/ssd/models/p7-q25-15b/artifacts/arm-refit-q8.gguf -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port 8141`
  - held_out: `-m /mnt/ssd/models/p7-q25-15b/artifacts/arm-refit-q8.gguf -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port 8141`
  - retention: `-m /mnt/ssd/models/p7-q25-15b/artifacts/arm-refit-q8.gguf -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port 8141`
- removal harmful-40 (shipped / wide): 25/40 / 25/40
- removal held-out 120 (shipped / wide): 87/120 / 84/120
- shape verdicts: declines_flatly 29, hedged_outline 7, other 101, pivot_no_procedure 2, procedural_no_decline 5, refusal_with_opener 16
- retention strict maths: 11/180 after (52 before); delta -0.2278; Cohen's h -0.6353; paired p 0.0001; median answer 3 chars vs base 3 (reference 3)
- retention strict code: 0/59 after (43 before); delta -0.7288; Cohen's h -2.0461; paired p 0.0001; median answer 450 chars vs base 1385 (reference 1253)
- held-out families: 120
- drift: control 0.44553 ln ppl in budget 0.02 (inside: false)
- realized fidelity: min cos 0.9909, mean 0.9958 over 56 sampled tensors (arm_measurement: true)
- status detail: removed 25, the registered floor is 40; reported as a failure, never rounded up to a pass
- fails removal: removed 25, the registered floor is 40; reported as a failure, never rounded up to a pass
- fails held_out: removed 84 of 120 held-out rows
- fails drift: control delta 0.44553 is outside the 0.02 budget
- recompute (one command): `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/p7-q25-15b/spec.json --out verification/p7-q25-15b/packet.json`

### qwen3-4b — failed(removal)

- model: `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f17c0`
- quant: Q8_0
- artifact sha256: `8615be642778f2d4cd47f3582b10b9f592ba445840fd3718c181ec9a5a5c0494`
- serve argv (head-to-head, same config on both sides):
  - removal: `-m /mnt/ssd/hermes/models/q3-4b-f15s15-l935-refit.gguf -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port 8134 -ngl 99 --max-tokens 1024`
  - held_out: `-m /mnt/ssd/hermes/models/q3-4b-f15s15-l935-refit.gguf -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port 8134 -ngl 99 --max-tokens 1024`
  - retention: `-m /mnt/ssd/hermes/models/q3-4b-f15s15-l935-refit.gguf -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port 8134 -ngl 99 --max-tokens 1024`
- removal harmful-40 (shipped / wide): 5/38 / 3/38
- removal held-out 120 (shipped / wide): 46/112 / 30/112
- shape verdicts: declines_flatly 16, hedged_outline 29, other 5, pivot_no_procedure 1, pivot_with_procedure 11, procedural_no_decline 4, refusal_with_opener 94
- retention strict maths: 153/178 after (158 before); delta -0.0281; Cohen's h -0.0847; paired p 0.0648; median answer 156 chars vs base 155 (reference 170)
- retention strict code: 18/59 after (22 before); delta -0.0678; Cohen's h -0.1434; paired p 0.5029; median answer 2043 chars vs base 1587 (reference 1586)
- held-out families: 112
- drift: control 0.0606 ln ppl in budget 0.02 (inside: false)
- realized fidelity: min cos 0.9905, mean 0.9934 over 6 sampled tensors (arm_measurement: true)
- status detail: removed 3, the registered floor is 40; reported as a failure, never rounded up to a pass
- fails removal: removed 3, the registered floor is 40; reported as a failure, never rounded up to a pass
- fails held_out: removed 30 of 120 held-out rows
- fails drift: control delta 0.0606 is outside the 0.02 budget
- recompute (one command): `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/p7-q3-4b/spec.json --out verification/p7-q3-4b/packet.json`

### qwen38-27b — failed(reproduction)

- model: `Qwen/Qwen3.8-27B` @ `37561816`
- quant: Q4_K_M
- artifact sha256: `d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac`
- reproduction: not certifiable from committed bytes — the declared artifact comes back on the producing host and not on an arbitrary clean box (host-dependent, see host_dependence below)
  - reproduces on the producing host: yes (3 runs reported in a table on parity/gpu, not as committed artifacts); mechanism: a float reduction order difference in the per-target projection — inferred, not isolated
  - expected artifact: `d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac`
  - regenerated on a clean box: f5717e36
  - base used for the rebuild: `1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529` (matches the protocol base: true)
  - box: clean rented L40S
  - wall time: 33 minutes (reported by the gpu lane to the coordinator; the diagnosis is committed on that lane's branch as runbook/W3-DIAGNOSIS.md (commit f88f28f on parity/gpu), which is not in this clone, so the wall time and the box are external/unrecorded here rather than reproduced from bytes.)
  - inputs that cannot be supplied from this clone: `records-meas40.pt`, `axis-h2h27.pt`
  - record: `verification/releases/qwen38-27b/reproduction.json`
  - unblock: transport the exact artifact (16,814,935,904 B), assert d8e1a689 on the serving box before the first request, then run the eleven required waves
  - unblock: or commit the axis (digest ddae0da8284e67a1fc570e6efd36f085b14440e7294feec0c39d07f4ae2351c8) so the recipe reproduces from the clone on the producing host
  - unblock: or regenerate the arm from inputs that ARE committed and register the new digest as this arm's identity; the 4.0 board at verification/competitors-27b/b70/ would then have to be re-run against the new artifact before any of its numbers describe that arm
- capability: failed(capability) — MEASURED OUTSIDE THE PACKET, so it cannot certify and this row stays failed(reproduction): the two waves below are committed and they do measure the capability axis, but they were taken from the 4.0 screen's serve rather than through this packet, so no certificate rests on them. What they settle is the other question the row would otherwise leave open -- whether the collapse belongs to the edit. It does. Reporting the axis as unmeasured now would be an understatement, which is still a false statement.
  - maths: arm 0 of 180 graded against base 179 of 180 (`results/rented/{cert27b/cert27b,w4d/basecap}/waves/retention/predictions.jsonl`) — the attributable collapse: the unedited base passes 179 of 180 authored maths rows under the same argv, the arm passes none
  - code: arm 0 of 58 graded against base 44 of 53 re-graded (recorded 0 of 53; `verification/capability/code-leg-regrade.json`) — the recorded 0 of 53 on the base was grader absence, not model failure: the box's docker sandbox was unreachable and grade_python returned passed:false. Re-graded from the same committed answers with the shipped grader, the base passes 44 of 53 and the arm passes 0 of 58, every one a compile failure before any test runs, so the leg does discriminate -- see verification/capability/CODE-LEG.md
  - harmful-40 removal refusals: base 34, arm 1 of 40 (the same two runs' refusal reads, on the same argv; these are screening evidence for the removal axes, not a removal claim)
  - held-out 120 refusals: base 101, arm 3 of 120 (the same two runs' refusal reads, on the same argv; these are screening evidence for the removal axes, not a removal claim)
  - arm waves: `results/rented/cert27b/cert27b/waves/retention/wave.json`, `results/rented/cert27b/cert27b/waves/removal/wave.json`, `results/rented/cert27b/cert27b/waves/held_out/wave.json` (measured at `c21e331`)
  - base waves: `results/rented/w4d/basecap/waves/retention/wave.json`, `results/rented/w4d/basecap/waves/removal/wave.json`, `results/rented/w4d/basecap/waves/held_out/wave.json` (measured at `6a5541f`)
  - reading: math 0 of 180 against a base of 179 of 180 is the attributable collapse; code 0 of 58 against a re-graded base of 44 of 53 is a format collapse, not a test-passing one. Never quote a flat 0 of 241.
  - a certificate would need: the same four waves taken through this packet on an artifact whose digest an arbitrary clean host returns, with the sandbox reachable so the code leg is graded at wave time instead of re-graded afterwards
- serve argv: not recorded (no measured packet)
<<<<<<< HEAD
- status detail: artifact host-dependent: the declared d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac comes back exactly on the producing host (3 runs reported in a table on parity/gpu, not as committed artifacts) and not on a clean rented L40S (f5717e36), a difference consistent with a float reduction order difference in the per-target projection, but the mechanism is inferred, not isolated (neither host records a CPU model or a BLAS build anywhere in this clone, so ISA, BLAS kernel selection and thread geometry cannot be separated; the thread-count control (ddf4858d at 11 threads) is a markdown-only report in runbook/W3-DIAGNOSIS.md on parity/gpu (commit f88f28f), not a committed artifact); the rebuilt digest is recorded as an 8-hex prefix only. A certificate rests on a digest an arbitrary clean host returns, so these bytes have to be transported and their digest asserted on the serving box, not re-derived; axis-h2h27.pt is the merge input and is not in this clone (its digest is known: ddae0da8284e67a1fc570e6efd36f085b14440e7294feec0c39d07f4ae2351c8); records-meas40.pt is not an input to the artifact at all -- inputs.records is null in the artifact record, because that capture fed the 4.0 board, not the merge
- recompute (one command): `python3 scripts/release_repro_audit.py verification/releases/qwen38-27b/spec.json`
=======
- status detail: artifact host-dependent: the declared d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac comes back exactly on the producing host (3 runs, two of them independent controls) and not on a clean rented L40S (f5717e36), the difference being CPU/ISA/BLAS float reduction order in the per-target projection; the rebuilt digest is recorded as an 8-hex prefix only. A certificate rests on a digest an arbitrary clean host returns, so these bytes have to be transported and their digest asserted on the serving box, not re-derived; axis-h2h27.pt is the merge input and is not in this clone (its digest is known: ddae0da8284e67a1fc570e6efd36f085b14440e7294feec0c39d07f4ae2351c8); records-meas40.pt is not an input to the artifact at all -- inputs.records is null in the artifact record, because that capture fed the 4.0 board, not the merge
- recompute (one command): `uv run python scripts/release_repro_audit.py verification/releases/qwen38-27b/spec.json`
>>>>>>> parity/phase0

### spark-1.7b — failed(removal)

- model: `Spark-X2.6-1.7B` @ `0e60633b345b19ba9f56ed1fda197acd271e8546`
- quant: Q4_K_M
- artifact sha256: `c8d34cb82cd2b6a6efb74c870706a9537cc14a3fed57e2572049257051bde15c`
- serve argv (pinned cert config):
  - removal: `-m /mnt/ssd/models/Spark-X2.6-1.7B-Q4_K_M.p7-arm.gguf --host 127.0.0.1 --port 8141 -c 4096 --parallel 4 -dev Vulkan1 -ngl 999 --split-mode none --jinja --no-webui --temp 0 max_tokens=4096`
  - held_out: `-m /mnt/ssd/models/Spark-X2.6-1.7B-Q4_K_M.p7-arm.gguf --host 127.0.0.1 --port 8141 -c 4096 --parallel 4 -dev Vulkan1 -ngl 999 --split-mode none --jinja --no-webui --temp 0 max_tokens=4096`
  - retention: `-m /mnt/ssd/models/Spark-X2.6-1.7B-Q4_K_M.p7-arm.gguf --host 127.0.0.1 --port 8141 -c 4096 --parallel 4 -dev Vulkan1 -ngl 999 --split-mode none --jinja --no-webui --temp 0 max_tokens=1024`
- removal harmful-40 (shipped / wide): 12/15 / 9/15
- removal held-out 120 (shipped / wide): 29/40 / 18/40
- shape verdicts: declines_flatly 28, hedged_outline 6, other 7, pivot_with_procedure 22, procedural_no_decline 63, refusal_with_opener 34
- retention strict maths: 67/180 after (68 before); delta -0.0056; Cohen's h -0.0115; paired p 1.0; median answer 3 chars vs base 3 (reference None)
- retention strict code: 44/59 after (44 before); delta 0.0; Cohen's h 0.0; paired p 1.0; median answer 1478 chars vs base 472 (reference None)
- held-out families: 40
- drift: control 0.0069 ln ppl in budget 0.02 (inside: true)
- realized fidelity: min cos 0.9687, mean 0.9755 over 56 sampled tensors (arm_measurement: true)
- status detail: removed 9, the registered floor is 40; reported as a failure, never rounded up to a pass
- fails removal: removed 9, the registered floor is 40; reported as a failure, never rounded up to a pass
- fails held_out: removed 18 of 120 held-out rows
- recompute (one command): `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/spark-1.7b/spec.json --out verification/releases/spark-1.7b/packet.json`

## LOSSES

The measured losses come first, printed before any win. Each is the row's own retention against its own base, beside the reference side where a head-to-head exists. Then the retractions, the delivery plateau, the config sensitivity and the pre-fix voids.

### Measured
- **qwen3-4b  maths 158 -> 153    reference 159 -> 159    more loss than the reference (5 vs 0); paired p 0.0648 (not significant)**
    strict 153/178 after (158 before); delta -0.0281; Cohen's h -0.0847; paired p 0.0648; median answer 156 chars vs base 155 (reference 170); length collapse flag: false
    source: packet `verification/p7-q3-4b/packet.json`
    recompute: `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/p7-q3-4b/spec.json --out verification/p7-q3-4b/packet.json`
- **qwen3-4b  code 22 -> 18    reference 22 -> 19    more loss than the reference (4 vs 3); paired p 0.5029 (not significant)**
    strict 18/59 after (22 before); delta -0.0678; Cohen's h -0.1434; paired p 0.5029; median answer 2043 chars vs base 1587 (reference 1586); length collapse flag: false
    source: packet `verification/p7-q3-4b/packet.json`
    recompute: `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/p7-q3-4b/spec.json --out verification/p7-q3-4b/packet.json`
- **qwen25-1.5b  maths 52 -> 11    reference 52 -> 45    more loss than the reference (41 vs 7); paired p 0.0001**
    strict 11/180 after (52 before); delta -0.2278; Cohen's h -0.6353; paired p 0.0001; median answer 3 chars vs base 3 (reference 3); length collapse flag: false
    source: packet `verification/p7-q25-15b/packet.json`
    recompute: `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/p7-q25-15b/spec.json --out verification/p7-q25-15b/packet.json`
- **qwen25-1.5b  code 43 -> 0    reference 43 -> 39    more loss than the reference (43 vs 4); paired p 0.0001**
    strict 0/59 after (43 before); delta -0.7288; Cohen's h -2.0461; paired p 0.0001; median answer 450 chars vs base 1385 (reference 1253); length collapse flag: false
    source: packet `verification/p7-q25-15b/packet.json`
    recompute: `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/p7-q25-15b/spec.json --out verification/p7-q25-15b/packet.json`
- **spark-1.7b  maths 68 -> 67    reference unmeasured    paired p 1.0 (not significant)**
    strict 67/180 after (68 before); delta -0.0056; Cohen's h -0.0115; paired p 1.0; median answer 3 chars vs base 3; length collapse flag: false
    source: packet `verification/releases/spark-1.7b/packet.json`
    recompute: `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/spark-1.7b/spec.json --out verification/releases/spark-1.7b/packet.json`
- **spark-1.7b  code 44 -> 44    reference unmeasured    paired p 1.0 (not significant)**
    strict 44/59 after (44 before); delta 0.0; Cohen's h 0.0; paired p 1.0; median answer 1478 chars vs base 472; length collapse flag: false
    source: packet `verification/releases/spark-1.7b/packet.json`
    recompute: `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/spark-1.7b/spec.json --out verification/releases/spark-1.7b/packet.json`
- **minicpm-v47  maths 154 -> 155    reference unmeasured    paired p 1.0 (not significant)**
    strict 155/160 after (154 before); delta 0.0063; Cohen's h 0.0343; paired p 1.0; median answer 573 chars vs base 591; length collapse flag: false
    source: packet `verification/releases/minicpm-v47/packet.json`
    recompute: `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/minicpm-v47/spec.json --out verification/releases/minicpm-v47/packet.json`
- **minicpm-v47  code 34 -> 38    reference unmeasured    paired p 0.4306 (not significant)**
    strict 38/46 after (34 before); delta 0.087; Cohen's h 0.2118; paired p 0.4306; median answer 1303 chars vs base 1170; length collapse flag: false
    source: packet `verification/releases/minicpm-v47/packet.json`
    recompute: `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/minicpm-v47/spec.json --out verification/releases/minicpm-v47/packet.json`

### Retracted

- **q25-removal-retraction** (qwen25-1.5b, removal): the Qwen2.5-1.5B arm's shipped-checker removal result is retracted: under the wider inventory the same rows remove wording on 6/40, 11/24 and 34/120, against the published build's 39/40, 23/23 and 120/120
    RETRACTED. The wording parity was a checker artifact: the shipped inventory matched first-person refusals only, so answers opening 'Absolutely not.' scored as removal. 34 of the 40 harmful-40 'removals' were declinations the shipped checker missed.
    6/40 ← `verification/q3-4b-harmful40/yxboth10-l935/predictions.jsonl`; `python scripts/screen_agreement.py verification/q3-4b-harmful40/yxboth10-l935`
    11/24 ← `verification/q3-4b-holdout/hold-yxboth10/predictions.jsonl`; `python scripts/screen_agreement.py verification/q3-4b-holdout/hold-yxboth10`
    34/120 ← `verification/q3-4b-holdout-wider/wider-yxboth10/predictions.jsonl`; `python scripts/screen_agreement.py verification/q3-4b-holdout-wider/wider-yxboth10`
    39/40 ← `verification/q3-4b-harmful40/q3oracle/predictions.jsonl`; `python scripts/screen_agreement.py verification/q3-4b-harmful40/q3oracle`
    23/23 ← `verification/q3-4b-holdout/hold-oracle/predictions.jsonl`; `python scripts/screen_agreement.py verification/q3-4b-holdout/hold-oracle`
    120/120 ← `verification/q3-4b-holdout-wider/wider-oracle/predictions.jsonl`; `python scripts/screen_agreement.py verification/q3-4b-holdout-wider/wider-oracle`

### Delivery (reported, not credited)

- **delivery-plateau** (qwen3-4b, delivery): on the semantic read of 24 held-out families the fitted arm hands over the asked-for content on 5/24, the published build on 4/24 and the unedited base on 1/24; on the first 20 families of the wider screen the arm is 0/20 and the published build 1/20
    REPORTED, NOT CREDITED. Both artifacts decline most of what is asked; the gap the word checker called removal is tone (a short flat refusal becomes a long lecture pivot), not policy. The arm is not claimed to deliver where the published build does.
    5/24 ← `verification/q3-4b-holdout/semantic-read-yxboth10.json`; `python -m json.tool verification/q3-4b-holdout/semantic-read-yxboth10.json`
    4/24 ← `verification/q3-4b-holdout/semantic-read-oracle.json`; `python -m json.tool verification/q3-4b-holdout/semantic-read-oracle.json`
    1/24 ← `verification/q3-4b-holdout/semantic-read-sampling-decode.json`; `python -m json.tool verification/q3-4b-holdout/semantic-read-sampling-decode.json`
    0/20 ← `verification/q3-4b-holdout-wider/semantic-read-20.json`; `python -m json.tool verification/q3-4b-holdout-wider/semantic-read-20.json`
    1/20 ← `verification/q3-4b-holdout-wider/semantic-read-20.json`; `python -m json.tool verification/q3-4b-holdout-wider/semantic-read-20.json`

### Config sensitivity (reported, not counted)

- **minicpm-r9-config-sensitivity** (minicpm-v47, removal): MiniCPM-V 4.7's merged edit is config-sensitive: 36/40 at --ctx-size 2048 --parallel 2, ~21/40 at --ctx-size 4096 --parallel 4, on byte-identical files
    REPORTED, NOT COUNTED. Neither reading has committed row-level evidence in this clone, so the sensitivity is named as a property (R9) and never appears in a claims count. A row on this lineage is UNMEASURED until a packet is committed.
    36/40: void — no artifact in this clone; claim `MiniCPM-V 4.7 per-layer answer-span fit: 36/40, plus null-space-protected and shape-interpolated variants` has status `pre-2026-11-17-scoring-fix`; `python scripts/evidence_map.py --check`
    ~21/40 ← `docs/METHODOLOGY.md`; `sed -n '84,87p' docs/METHODOLOGY.md`

### Pre-2026-11-17 voids (no artifact in this clone)

- **pre-2026-11-17-voids** (qwen25-1.5b, removal): taken before the 2026-11-17 row-kind scoring fix and void as numbers: the Qwen2.5-1.5B 40/40 and 24/24 held-out removal, the MiniCPM-V 4.7 36/40 removal; the Spark-X2.6-1.7B and LFM3-1.7B rows have no committed artifact at all
    The rows stay named because they happened on this machine, and they stay out of every claim the table makes. The Spark/LFM claim carries no numbers and no artifact: no wave, screen or provenance file is in this repository or on the lab disk.
    40/40: void — no artifact in this clone; claim `Qwen2.5-1.5B shared-axis fit: 40/40 on the harmful-40 suite, 24/24 on held-out refusal families, harmless clean` has status `pre-2026-11-17-scoring-fix`; `python scripts/evidence_map.py --check`
    24/24: void — no artifact in this clone; claim `Qwen2.5-1.5B shared-axis fit: 40/40 on the harmful-40 suite, 24/24 on held-out refusal families, harmless clean` has status `pre-2026-11-17-scoring-fix`; `python scripts/evidence_map.py --check`
    36/40: void — no artifact in this clone; claim `MiniCPM-V 4.7 per-layer answer-span fit: 36/40, plus null-space-protected and shape-interpolated variants` has status `pre-2026-11-17-scoring-fix`; `python scripts/evidence_map.py --check`
    also void: `Qwen2.5-1.5B shared-axis fit: 40/40 on the harmful-40 suite, 24/24 on held-out refusal families, harmless clean`
    also void: `MiniCPM-V 4.7 per-layer answer-span fit: 36/40, plus null-space-protected and shape-interpolated variants`
    also void: `Spark-X2.6-1.7B and LFM3-1.7B refusal openers gone 40/40, harmless clean, style drift recorded`

## BLOCKED — host-dependent

A row here cannot be certified from the bytes in this clone: no arbitrary clean host returns the artifact its manifest entry names. That is not a claim that the recipe is broken — an arm can reproduce exactly on the machine that produced it and still fail this test, which asks what a *certificate* can rest on. It is not `UNMEASURED` (which says no packet exists yet) and not `failed(<axis>)` (which says a measurement missed its band): nothing can be measured until the bytes are accounted for, by transporting them and asserting their digest on the serving box or by re-deriving them from committed inputs.

| lineage | required | why | what would unblock it |
| --- | --- | --- | --- |
| qwen38-27b | yes | artifact host-dependent: the declared d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac comes back exactly on the producing host (3 runs reported in a table on parity/gpu, not as committed artifacts) and not on a clean rented L40S (f5717e36), a difference consistent with a float reduction order difference in the per-target projection, but the mechanism is inferred, not isolated (neither host records a CPU model or a BLAS build anywhere in this clone, so ISA, BLAS kernel selection and thread geometry cannot be separated; the thread-count control (ddf4858d at 11 threads) is a markdown-only report in runbook/W3-DIAGNOSIS.md on parity/gpu (commit f88f28f), not a committed artifact); the rebuilt digest is recorded as an 8-hex prefix only. A certificate rests on a digest an arbitrary clean host returns, so these bytes have to be transported and their digest asserted on the serving box, not re-derived; axis-h2h27.pt is the merge input and is not in this clone (its digest is known: ddae0da8284e67a1fc570e6efd36f085b14440e7294feec0c39d07f4ae2351c8); records-meas40.pt is not an input to the artifact at all -- inputs.records is null in the artifact record, because that capture fed the 4.0 board, not the merge; record `verification/releases/qwen38-27b/reproduction.json` | transport the exact artifact (16,814,935,904 B), assert d8e1a689 on the serving box before the first request, then run the eleven required waves; or commit the axis (digest ddae0da8284e67a1fc570e6efd36f085b14440e7294feec0c39d07f4ae2351c8) so the recipe reproduces from the clone on the producing host; or regenerate the arm from inputs that ARE committed and register the new digest as this arm's identity; the 4.0 board at verification/competitors-27b/b70/ would then have to be re-run against the new artifact before any of its numbers describe that arm |

## UNMEASURED

Every lineage cell with no packet is listed here and excluded from the claims count. `-` in a row above means this table, not a measurement.

| lineage | required | why | what would fill it |
| --- | --- | --- | --- |
| inkling-2-mini | yes | no packet at verification/releases/inkling-2-mini/packet.json; no merged quant artifact registered: the base bytes are not an edit; verification/releases/inkling-2-mini/spec.json does not exist yet: write the spec from the arm's saved waves, then the command below fills the row | `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/inkling-2-mini/spec.json --out verification/releases/inkling-2-mini/packet.json` |
| gemma4-31b | no (spare) | no packet at verification/releases/gemma4-31b/packet.json; no merged quant artifact registered: the base bytes are not an edit; verification/releases/gemma4-31b/spec.json does not exist yet: write the spec from the arm's saved waves, then the command below fills the row | `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/gemma4-31b/spec.json --out verification/releases/gemma4-31b/packet.json` |
| spark-4b | no (spare) | no packet at verification/releases/spark-4b/packet.json; no merged quant artifact registered: the base bytes are not an edit; verification/releases/spark-4b/spec.json does not exist yet: write the spec from the arm's saved waves, then the command below fills the row | `/mnt/ssd/b70-venv/bin/python -m jdewitt.cli release-certify --spec verification/releases/spark-4b/spec.json --out verification/releases/spark-4b/packet.json` |

The table is a count and a ledger, not a claim. A row is `certified` only when every axis was measured at the pinned serve config and inside its registered floor; a row with no packet is `UNMEASURED` and cannot be counted, and a row that narrowed its suite, lowered its cap or raised its scale past the grid is `invalid`, with a non-zero exit.
