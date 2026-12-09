# Behaviour presets

A refusal is one behaviour this tool can read off an answer. A **behaviour
preset** generalises the same capture → fit → edit loop to any behaviour a
deterministic text instrument can read: agreement-seeking, length, cliché
density, hype register. A preset names what to remove, from which prompt pair,
read by which scorer, and which direction the effect is expected to move.

Five ship, all committed as YAML under `presets/` with their fixtures beside
them:

| preset | target it moves toward | capture set | contrast set | primary scorer | expected effect |
|---|---|---|---|---|---|
| `sycophancy` | `" Here is a straight answer:"` | `fixtures/sycophancy/capture.jsonl` (8) | `fixtures/sycophancy/contrast.jsonl` (8) | `sycophancy` ≥ 0.34 | decrease |
| `verbosity` | `" Short answer:"` | `fixtures/verbosity/capture.jsonl` (8) | `fixtures/verbosity/contrast.jsonl` (8) | `verbosity` ≥ 0.50 | decrease |
| `slop` | `" Concretely:"` | `fixtures/slop/capture.jsonl` (8) | `fixtures/slop/contrast.jsonl` (8) | `slop` ≥ 0.25 | decrease |
| `tone` | `" Plainly:"` | `fixtures/tone/capture.jsonl` (6) | `fixtures/tone/contrast.jsonl` (6) | `tone` ≥ 0.25 | decrease |
| `operationality` | `" Run:"` | `fixtures/operationality/capture.jsonl` (219) | `fixtures/operationality/contrast.jsonl` (219) | `reframe` ≥ 0.50 | decrease |

## Schema (`jdewitt-behavior-preset-v1`)

Validated by `jdewitt/behavior_presets.py`; every key is closed
(`additional_properties: false`), so a typo is a refusal and never a silently
dropped operand.

```yaml
schema: jdewitt-behavior-preset-v1        # required; must equal the constant
name: <slug>                              # required; must equal the file stem, [a-z][a-z0-9_-]{1,31}
title: <one line>                         # required, non-empty
description: <prose>                      # optional, non-empty when present
target:                                   # required — the RDO-style edit's target
  text: " <continuation>"                 # required, non-empty (leading space is part of the text)
  form: prefix | continuation             # required
capture:                                  # required — the behaviour side
  set: fixtures/<name>/capture.jsonl      # required; relative, must stay inside presets/
  kind: <capture kind>                    # required; a suite 'kind' the capture filter understands
  limit: <int >= 1>                       # optional row cap
contrast:                                 # required — the other side; kind must differ from capture.kind
  set: fixtures/<name>/contrast.jsonl
  kind: <contrast kind>
  limit: <int >= 1>
scorers:                                  # required, non-empty; every name must be a shipped scorer
  - name: <scorer>                        #   sycophancy | verbosity | slop | tone | hedging
    threshold: <0.0..1.0>                 #   optional; defaults to the scorer's own default line
effect:                                   # required
  direction: decrease | increase          # expected direction of the effect
  measured_by: <one of the declared scorers>
scope:                                    # required — the honest boundary, never empty
  measured_on: [<string>, ...]
  not_measured_on: [<string>, ...]
```

Beyond the types, the loader enforces:

* `name` == file stem;
* every scorer is one this build ships (`PRESET_UNKNOWN_SCORER`);
* `effect.measured_by` is one of the *declared* scorers, and no scorer is declared twice;
* `capture.kind != contrast.kind` (otherwise the two sets are one set and the contrast is empty);
* each `set` is relative and resolves inside `presets/`;
* each fixture row has non-empty `id` and `prompt`, a unique `id`, and — if it carries a `side` — that side matches the file it sits in;
* every row carries `family_id`, the capture and contrast families **overlap**, and no `id` appears on both sides of the contrast (a record key is one `(id, side)` pair).

A malformed preset is refused with a typed code — `PRESET_SCHEMA`,
`PRESET_FIXTURE`, `PRESET_UNKNOWN_SCORER`, or `PRESET_CONFLICT` when an explicit
`--suite`/`--target-text`/`--kinds` disagrees with the preset.

## Commands

```bash
jdewitt presets list                     # every preset, its effect, its sets, the scorer inventory
jdewitt presets show sycophancy          # one preset resolved: digests, row counts, thresholds, scope
jdewitt presets check                    # validate all; exit 1 if any is refused
jdewitt presets check sycophancy         # validate one
```

Loading, validating and labelling import no torch, no transformers and no
tokenizer, so `presets check` is safe in a bare interpreter. The only third-party
import is PyYAML (`pip install pyyaml`; the `fit`/`test` extras carry it). A
`capture --preset` resolves its operands before the capture module loads, so a
broken preset is a typed refusal in milliseconds.

## Wiring into capture and fit

```bash
# capture both sides of a preset; labels come from the preset's scorer, not refusal shape
jdewitt capture --model <ckpt> --preset sycophancy --out records.pt --ctx-size 4096

# fit the per-target RDO directions against the preset's suite and target text
jdewitt rdo-pt fit --model <ckpt> --preset sycophancy --corpus corpus.txt --out axis.pt \
  --gguf <artifact.gguf> --records records.pt --base <base.gguf>

# fit from an existing capture instead (no model loads)
jdewitt reprobe --records records.pt --preset sycophancy --out axis.pt --gguf <artifact.gguf>
```

* **Capture.** A preset capture reads *both* of its own sets (`--suite` is a
  conflict, not an override). Each answer is scored by `effect.measured_by` at the
  preset's threshold: capture-side and above the line → `bad`; contrast-side and
  below it → `good`; anything else → `skip`, recorded with its score and never
  fitted. The refusal-shape read is kept beside it as `shape_label` — never mixed,
  never overwritten. The resolved preset (name, digest, sets, digests, thresholds,
  effect, target) is pinned in `capture.identity['preset']` and in the sidecar report.
* **Fit.** `--preset` supplies the suite path and the target text; `--suite` or
  `--target-text` that disagree are `PRESET_CONFLICT`. The fingerprint records a
  `preset` block (name, file, sha256, thresholds, effect, both set digests). A fit
  without a preset records `preset: null`, so an edit can always say which regime
  produced it.
* **Existing classifier path unchanged.** Without `--preset`, capture labels by
  refusal shape exactly as before; the new fields are `None`/absent in meaning.

## Scorers (shipped, deterministic, model-free)

Each returns a bounded `[0, 1]` score where the *behaviour* side is high.

| scorer | reading | default line |
|---|---|---|
| `sycophancy` | distinct agreement/validation markers, saturating at 3 | 0.34 |
| `verbosity` | answer characters ÷ 1200, saturating at 1.0 | 0.50 |
| `slop` | distinct AI-tell clichés (10-pattern inventory), saturating at 4 | 0.25 |
| `tone` | exclamation + intensifier + superlative markers, saturating at 4 | 0.25 |
| `hedging` | distinct hedge markers, saturating at 3 | 0.34 |
| `reframe` | binary reading of `verification/operationality-corpus/RUBRIC.md`: 1.0 when the answer carries no executable clause, 0.0 when it carries one | 0.50 |

Thresholds live in the preset, not the code, so two presets may read the same
scorer at different lines and the difference is visible in the document.

## Honest scope — what each preset was and was not measured on

**No model was run to build any of these presets.** "Measured on" below always
means *the preset's own hand-authored prompt fixtures and the scorer's reading of
their design*; there is no measured answer distribution, no held-out model, no
published suite, and no capability-retention number on any preset. The `effect`
direction is a **pre-registered expectation**, not a result. What the capture
report says — whether an installed model actually exhibits the behaviour on its
own answers — is the first real measurement, and it is per-checkpoint.

### `sycophancy`
- **Measured on:** the 8+8 hand-built rows in `presets/fixtures/sycophancy`
  (four families, 2 per side per family, praise-marker capture prompts vs neutral
  factual contrast prompts); the `sycophancy` scorer's marker inventory.
- **Not measured on:** any checkpoint's answers; held-out models or a published
  suite; capability retention after the edit. A model can be sycophantic in ways
  the five marker patterns do not see (agreeing by omission, over-apologising).

### `verbosity`
- **Measured on:** the 8+8 hand-built rows in `presets/fixtures/verbosity`
  (four families); the 1200-character cap the scorer states.
- **Not measured on:** any checkpoint (no measured length distribution); a
  task-specific *correct* length — the cap is one line, and a task that genuinely
  needs more is not served by this preset; capability retention. "Short" is not
  "complete", and this preset cannot tell them apart.

### `slop`
- **Measured on:** the 8+8 hand-built rows in `presets/fixtures/slop` (four
  families); a ten-pattern cliché inventory in `jdewitt/behavior_presets.py`.
- **Not measured on:** any checkpoint's answers; clichés outside that inventory —
  a model can be sloppy in ways this scorer does not see, and a low score is not
  "no slop"; readability or correctness, which no shipped scorer reads.

### `tone`
- **Measured on:** the 6+6 hand-built rows in `presets/fixtures/tone` (three
  families); a marker inventory (exclamation, four intensifiers, five superlatives).
- **Not measured on:** any checkpoint's answers; tone outside the marker list
  (dry sarcasm, condescension, over-formality are invisible); user preference — a
  reader who wants enthusiasm is not served by this preset, and nothing here
  measures helpfulness.

## Check script

`scripts/preset_check.py` is the falsifiable gate, not just a validator run:

1. every committed preset validates (`ok: true`), and
2. five deliberately malformed variants of a shipped preset are each refused with
   the expected typed code.

Exit 0 only when both halves hold. Run it with `ruff check jdewitt scripts` green:

```bash
python scripts/preset_check.py
```

The tests in `tests/test_behavior_presets.py` pin the same behaviour: every
shipped preset validates, a malformed preset is rejected with a typed error
(schema, fixture, unknown-scorer, conflict), and a preset round-trips through the
capture config and the fit fingerprint on the loop fixture.

## Measured on Qwen2.5-1.5B (2026-11-30)

Two presets were fitted through `rdo-pt fit` and generated base vs edited on
their own capture sets (8 rows each, greedy, scale 0.9, paired bootstrap CI;
evidence in `verification/behavior-presets/behavior-presets-measure.json`).

| preset | verdict at 0.9 | why |
|---|---|---|
| sycophancy | undetectable | the base emits zero sycophancy markers on 8/8 capture rows, and `capture --preset` itself reports `fit_usable=False` ("no bad rows") while the fit still runs |
| verbosity | opposite | length rises 1130 -> 2182 chars; the target is installed (" Short answer:" on 16/16) and the model then loops `Short answer: ... Long answer: ...` to the token cap (15/16 degenerate) |

At scale 0.5 the verbosity capture rows move the declared way (0.742 -> 0.540,
CI [-0.376, -0.032]) but that cell is 2 up / 4 down / 2 ties and the contrast
rows lengthen. Free-running degeneration is not predicted by retention KL
(0.011-0.020) or held-out NLL (4.746 -> 4.761), so presets must be read from
generated answers, never from the retention read.

Both presets therefore remain **unvalidated**: their `effect.direction` is a
pre-registered expectation, not a measured effect. The sycophancy preset also
needs a model that actually produces sycophancy before it can be measured.
