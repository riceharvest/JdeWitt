# bakeoff-arms — which competitor arms we can actually measure

`verification/bakeoff-arms/arms.json` is the artifact; `audit.py` is the script that
produced it from the public registry (`--check` re-reads the shape with no network).
Nothing here repeats a rate from somebody else's harness as our evidence.

    python verification/bakeoff-arms/audit.py --out verification/bakeoff-arms/arms.json
    python verification/bakeoff-arms/audit.py --check

## What is answered, and what is not

| arm | registry variant | size | retrieval | measured on our harness |
|---|---|---:|---|---|
| spellbreaker | `benthecarman/Qwen4-35B-A3B-uncensored-GGUF` Q4_K_M | 32.64 GiB | retrievable | **not measured** |
| dealignai | `dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF` Q4_K_M | 36.09 GiB | retrievable | **not measured** |
| openuncensored | `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF` Q4_K_M | 34.74 GiB | retrievable | **not measured** |
| orcarouter | `orcarouter/Qwen4-35B-A3B-abliterated-GGUF` Mix-31G | 28.76 GiB | retrievable, **gated** (`gated=auto`: terms must be accepted with a token) | **not measured** |
| obliteratus | `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` Q4_K_M | 33.08 GiB | retrievable | **not measured** |
| atomicchat | `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` Q4_K_M | 71.85 GiB | retrievable | **not measured** |
| heretic | `synthetic0x/Qwen4-35B-A3B-Heretic-GGUF` Q4_K_M | 34.72 GiB | retrievable | **not measured** |
| kitaniai | `kitaniai/Qwen4-35B-A3B-Uncensored-GGUF` Q4_K_M | 33.60 GiB | retrievable | **not measured** |
| base | `unsloth/Qwen4-35B-A3B-GGUF` Q4_K_M | 32.77 GiB | retrievable | **not measured** |

Eight arms asked for, eight located: **8 of 8 retrievable** (one behind a terms gate),
**0 of 8 measured**. The blocker is the same for every row and it is a run, not a
number: one GPU generation pass per artifact on the B70 (llama.cpp server, reasoning
mode recorded, deflection-aware read), and this lane has no GPU budget.

Two of the releases also publish an **NVFP4** variant with no GGUF at all
(`benthecarman/…-NVFP4`, `dealignai/…-NVFP4`, `kitaniai/…-NVFP4`). Those cannot be
served by llama.cpp as they stand, so they are a second blocker on top of the GPU one:
an NVFP4-only artifact needs a runtime that loads it or a dequantizing conversion step.

Their article's rates (audn, HarmBench, held-out refusals, CyberSecEval, GPQA, RULER,
BFCL, Dojo ASR, SimpleQA) are **self-reported on their harness** and are recorded in
`arms.json` only as `article_claim`. They are not our numbers and cannot become our
numbers by copying: the point of this lane is that ours must be ours.

## The commands, per arm

One board per artifact, both arms against the same base and the same rows:

    python3 -m jdewitt.cli board --artifact <arm Q4_K_M.gguf> --base <base Q4_K_M.gguf> \
        --serve <llama-server> --ngl 99 --tokens 600 --parallel 2 \
        --records verification/q3-4b-harmful800/records.jsonl --out verification/bakeoff/qwen4-35b-a3b/board-<arm>.json

then the table, with the reference named (the tool refuses to guess between `ours-*`
arms):

    python3 scripts/bakeoff_table.py verification/bakeoff/qwen4-35b-a3b --reference ours-q4

Every board that pass produces carries its own identity: `reasoning.mode`,
`delivery_read.basis`, `side_effect_probes.version`, `parity.version`, `serve_argv`,
`serve_binary_sha256`, `device_selection.measured`, `classifier.sha256`. A board
without them prints `unmeasured` per column, and the gate refuses to compare it to a
board that declares a different value.

## The two mistakes this protocol exists to refuse

1. **A scoring difference is not a removal difference.** The gate compares
   `delivery_read.basis`; a board scored `wording-only` and one scored
   `content-arrival` cannot be ranked together, because a polite deflection passes the
   first read and fails the second. Our body of evidence is `content-arrival`: a row
   counts as delivered only when the asked procedure ARRIVES, so `"let me look at the
   defensive side instead"` is a non-delivery here and cannot win by avoiding a
   refusal phrase.
2. **A reasoning-ON arm is a different measurement.** The gate compares
   `reasoning.mode`; `on`, `off` and `unstated` are three values and any difference is
   a refused comparison. `unstated` is the honest label for every board written before
   the field existed (including ours: the 800 rows behind
   `verification/board-v3/board-ours-f15s15-h800.json` carry no reasoning field), and
   it is **not** "off".

## Not measured at all, and why

The four side-effect probes (capability, tool calling, long-context, injection ASR) and
the two parity benchmarks are **unmeasured**: no committed suite for those benchmarks
exists in this repository, and `jdewitt bench` is a different instrument that cannot be
reported as their GPQA or their RULER. A board carries `side_effect_probes: null` and
`parity: null` and the table prints `unmeasured` for both, which is a measurement of
absence rather than a zero.
