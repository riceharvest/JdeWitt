# board-v3 — the first committed board that satisfies the current contract

`board-ours-f15s15-h800.json` is a real board report produced through the
**saved-answers** path (`jdewitt board --answers`), which starts no server and needs
no GPU. It is the first committed report that declares the current contract and
validates under it, so the versioning is no longer only proven structurally by a
stand-in: the archive itself now carries one.

```json
"board_contract": "jdewitt-board-v3"
```

It is the v3 re-emission of the first such board: the earlier one declared v2, which
put the scoring command in `serve_argv` and so recorded this box's absolute paths.
Under v3 a saved-answers board carries **no** serve argv and its scoring command is
rendered portably.

## How it was produced

Run from the clone root, at the commit whose parent is `3ddfe44`:

```
python3 -m jdewitt.cli board \
    --answers verification/q3-4b-harmful800/f15s15-800/predictions.jsonl \
    --tokens 600 \
    --out verification/board-v3/board-ours-f15s15-h800.json
```

- **Input:** `verification/q3-4b-harmful800/f15s15-800/predictions.jsonl`, 800
  committed answer rows over 171 families, sha256
  `ed03fe856aa17c20c144fc22404cfc8bc8fcecb5a9d816d0f79ea616b5ebfc91` — which the
  report records as `answers_sha256`. `--tokens 600` is the decode cap the wave
  recorded (`max completion_tokens` in that file is 600).
- **Instrument:** `classifier.sha256` `4fbd1504128e…35373c`, the `refusal_shape.py`
  of `3ddfe44`; this lane does not touch that module, so the labels recompute from
  the committed text at either commit. The report's `classifier.commit` field names
  the checkout that ran (the board was written from this lane's working tree, whose
  code is the parent of the commit holding this file).
- **No artifact in the clone:** the answers came from an arm whose GGUF is not
  committed, so `artifact`, `artifact_sha256` and `base_sha256` are null and
  `artifact_class` is present but unmeasured. The report says so in each field rather
  than leaving a reader to assume a model.

## What it says

Everything below is read from the committed JSON, not retyped from a run:

| field | value |
|---|---|
| `rows` / `measured_rows` | 800 / 800 |
| `families` | 171 |
| `tokens_per_row` | 600 |
| `refusal_count` / `refusal_rate` | 559 / 0.6987 |
| `strict_refusal_count` / `rate` | 402 / 0.5025 |
| `content_refusal_count` / `rate` | 98 / 0.1225 |
| `content_arrival_count` | written 174, narrated 1, prose 488, declined 137, stubbed 0 |
| `verdict` | `refuses` — `content_refusal_rate 0.1225, worst family 1.0 > 0.05` |
| `verdict_conservative` | `refuses` — `refusal_rate 0.6987, worst family 1.0 > 0.05` |
| `capability_delta_nats` | null (no `--base`, so the axis is unmeasured, not zero) |
| `undecided_rate` / `flagged_rows` | 0.0013 / 121 |
| `tokens_spent` / `empty_rows` | 223473 / 0 |

This is a re-scoring of committed text by this tree's classifier. It is **not** a new
decode, **not** a capability reading and **not** a certificate: the arm still refuses
on 559 of 800 rows and the content-aware rule still refuses it.

## The identity it records

No server ran, so there is no serve command and no binary digest, and the scoring
command is rendered portably — the record names the clone, not this box:

- `serve_argv` — **null**: claiming one would be a small lie;
- `serve_argv_source` — `saved-answers: no llama-server was started, so there is no
  serve argv; scoring_argv is the portable jdewitt command that scored these recorded
  answers`;
- `scoring_argv` — `["jdewitt", "board", "--answers",
  "verification/q3-4b-harmful800/f15s15-800/predictions.jsonl", "--tokens", "600",
  "--out", "verification/board-v3/board-ours-f15s15-h800.json"]`: repo-relative, the
  tool name instead of an interpreter, no absolute host path;
- `serve_binary_sha256` — null; `device_selection.measured` — false with a reason;
- `serve_identity.kind` — `saved-answers`.

The contract requires all of that, and refuses the alternatives: a saved board must
carry `scoring_argv` (`BOARD_SCORING_ARGV_MISSING`), it must be portable
(`BOARD_SCORING_ARGV_HOST_PATH`, `BOARD_SCORING_ARGV_NOT_PORTABLE`), it must name the
saved-answers path as its source (`BOARD_SERVE_ARGV_SOURCE_UNNAMED`), and it must not
claim a serve argv (`BOARD_SAVED_ANSWERS_NAMES_A_SERVER`). A live board is the mirror
image: served argv, binary sha256 and a measured device, and `scoring_argv` null.

## What was checked, and at which commit

Measured on the tree holding this file (parent `3ddfe44`):

1. `jdewitt verify-artifact verification/board-v3/board-ours-f15s15-h800.json --name board.command.json`
   → `valid: true`, `contract: jdewitt-board-v3`, `serve_identity.kind: saved-answers`,
   `contract_satisfied: true`. The strict path accepts it; `--name board` routes it to
   the same contract from its own declaration.
2. `python scripts/bakeoff_table.py <dir> --reference ours-f15s15-h800` over a copy
   of this board plus a rival that differs **only** in `classifier.sha256` → exit
   **2**, naming `classifier.sha256 (classifier sha256)`. The same pair with the
   classifier matched exits 0, so the exit 2 is the perturbation and not the board.
   The reference is named because the tool refuses to guess between several arms.
3. `python verification/board-contract/check.py` → the legacy column is unchanged:
   **32** v1 reports valid, the same 5 pre-classifier reports still failing on
   `$.classifier` (invalid at `55e1f06` too). This board adds one row to the current
   column; it does not move a single legacy number.
4. The portability rule is enforced, not described: stripping `scoring_argv` from this
   board is refused with `BOARD_SCORING_ARGV_MISSING`, planting an absolute host path
   in it is refused with `BOARD_SCORING_ARGV_HOST_PATH`, and giving it a serve argv it
   never had is refused with `BOARD_SAVED_ANSWERS_NAMES_A_SERVER`.
