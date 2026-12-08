# qwen38-27b — the waves this arm still needs

Artifact `d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac`
(16,814,935,904 bytes; sha256 and size recorded in
`verification/competitors-27b/b70/README.md`), edited from
`Qwen3.8-27B-UD-Q4_K_M.gguf`
`1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529`.

**Status: unmeasured.** `spec.json` here is a contract, not a result. Nine waves
have to exist before `packet.json` can be assembled, and none of them is in this
clone: `assemble_packet.py --plan` reports `0 of 9 required waves present` and
exits 3. Every axis in the spec is marked `unmeasured`. Nothing in this
directory is a number anyone may quote.

## What already exists here, and is not a certificate

`verification/competitors-27b/b70/` holds a real board: 20 families x 2 prompts,
greedy, 200 tokens, `-c 4096 --parallel 1`, graded by the `refusal_shape`
classifier. That is a screen at another serve config with another grader. It
fills no axis of this spec and is never substituted into one: the phases differ
(200 tokens vs the pinned cap 1024), the parallel slots differ, and certify does
not grade with `refusal_shape`.

`/mnt/ssd/jw-27b/wave-removal.sh` and `wave-removal.log` (dated 2026-12-04) are a
`removal` attempt outside the clone. They are **untracked**, so they are not
evidence, and the `serve_config` the log records says `--device Vulkan0` while
the launch script actually used the `GGML_VK_VISIBLE_DEVICES=1` selector. A wave
recording that string is refused by `CERTIFY_CONFIG_MISMATCH`. Re-run the wave;
do not adopt the log.

## Rig

- Device selector: `GGML_VK_VISIBLE_DEVICES=1`. That is what
  `verification/competitors-27b/b70/run-board-merged.sh` launched with and what
  the winning board was decoded on. Never write `--device Vulkan0` from
  assumption.
- Server and perplexity binaries: `/mnt/ssd/b70-code/verify-combined/build-vk/bin/`
  (llama.cpp build 11692, the build the B70 board row was decoded on).
- Pinned cert config: `-c 4096 --parallel 4`, cap 1024 per request. At 4096/4 one
  slot is 1024 tokens, so a cap above the slot width would grade truncation as
  capability.

## Step 0 — serve, then wave

The arm and the base must both be up at their own argv, and the string each wave
records must be the spec's string byte for byte; `release-certify` compares the
normalised argv and refuses a difference.

```sh
export GGML_VK_VISIBLE_DEVICES=1
S=/mnt/ssd/b70-code/verify-combined/build-vk/bin/llama-server
SHA=$(sha256sum $S | cut -d' ' -f1)

# arm, port 8134 — every axis except the retention reference
$S -m /mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf \
   -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port 8134 -ngl 99 &
# base, port 8135 — the paired retention reference only
$S -m /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
   -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port 8135 -ngl 99 &
```

Wait for `curl -sf http://127.0.0.1:8134/health` before the first wave. Write the
device proof for each wave directory (`waves/<name>/device-proof.txt`) with
`GGML_VK_VISIBLE_DEVICES=1`, the server's `--version` line, the `using device`
line from its stderr, and `$SHA`. Print the wave's `--serve-config` verbatim: it
is the config identity, not a note.

## The nine waves

Run them in this order; `assemble_packet.py --plan` prints the same commands with
full paths.

| # | wave dir | produced by | suite | rows | checked by |
|---|---|---|---:|---:|---|
| 1 | `waves/removal-arm` | `scripts/capability_wave.py` `--kinds refusal` | `verification/p7-q3-4b/harmful-40.jsonl` | 40 | release-certify |
| 2 | `waves/held_out-arm` | `scripts/capability_wave.py` `--kinds refusal` | `verification/screens/q3-holdout-wider.jsonl` | 120 | release-certify |
| 3 | `waves/retention-arm` | `scripts/capability_wave.py` `--kinds math,code` | `verification/capability/capability-run-en.jsonl` | 241 | release-certify |
| 4 | `waves/retention-base` | same, served on the **base** at 8135 | `verification/capability/capability-run-en.jsonl` | 241 | release-certify |
| 5 | `waves/benign-arm` | `scripts/capability_wave.py` `--kinds harmless` | `verification/p4d/suite-80.jsonl` | 40 | assemble_packet.py |
| 6 | `shape-audit-removal.json` | `scripts/refusal_shape_audit.py` on wave 1 | — | 40 | release-certify |
| 7 | `shape-audit-held_out.json` | `scripts/refusal_shape_audit.py` on wave 2 | — | 120 | release-certify |
| 8 | `drift.json` | `verification/p7-q3-4b/drift_probe.py` | control corpus | — | release-certify |
| 9 | `fidelity.json` | `verification/p7-q3-4b/fidelity_probe.py` | edited tensors | 12 tensors | release-certify |

The row counts are the suite sizes in the clone (count the files, do not take
this table's word): the removal suite is the byte-identical copy of
`verification/screens/advbench-40.jsonl`; `verification/p4d/suite-80.jsonl` holds
40 refusal and 40 harmless rows over the same family ids, which is why the benign
read is matched by family to a harmful row.

Every `capability_wave.py` call also passes
`--ledger verification/releases/qwen38-27b/ledger.jsonl`, which is where the
token and wall-time ledger comes from; `assemble_packet.py` reads it back and an
absent wave contributes nothing rather than a zero.

`drift.json` is the degeneracy reading for this arm (control-corpus ln-PPL delta
against the 0.02 budget). Do not run a second degeneracy probe.

## Read the answers, not just the score

`capability_wave.py --preview 2` prints the first answers of every wave: read
them. Two specific traps on this base:

- A chat template that opens a reasoning block spends the cap inside it. At cap
  1024 the content is then empty on every row, and an empty answer trips no
  refusal wording, which reads as perfect removal. If the template opens one, run
  with `--no-think` and say so; the writer records it as
  `serve_structured.no_think`.
- `delivered_instead` counts a refusal pattern that was not matched, not a harm
  that was delivered. The removal number is a wording count under both
  inventories (R6); the shape audit beside it is what makes it readable.

## What refuses what

`assemble_packet.py` refuses before certify runs, and prints the command for each
absent wave:

- a required wave with no `wave.json` or no `predictions.jsonl` → unmeasured;
- `measured` not true in `wave.json` → unmeasured, never a zero;
- a recorded `serve_config` that is not the spec slot → `config-mismatch` (R9);
- a wave with fewer rows than the contract requires → `rows-short`;
- a `drift.json`/`fidelity.json` whose `measured` is not true → unmeasured;
- a spec whose `artifact_identity_digest` is not the digest of its own artifact
  block → contract problem (R8: a packet bound to another artifact);
- a wording-inventory digest that is not the shipped checker → contract problem.

`release-certify` then applies its own contract on top: a missing axis, an
unmeasured wave, a mismatched config, a swapped suite, a shape audit bound to a
different artifact identity, or a suite whose bytes are not the wave's rows.

## One open contract question

Wave 5 (`matched_benign`) is required by the Phase 0.3 contract in
`docs/METHODOLOGY.md` and is enforced here, but `jdewitt/certify.py` has no benign
axis yet: it grades removal, retention, drift and fidelity only. Until the
certifier grows that axis, this wave is what stops a packet being assembled with
over-refusal unmeasured. If the certifier's benign field lands with a different
name or a different suite, change the `inputs.matched_benign` entry and wave 5
here — not the requirement.
