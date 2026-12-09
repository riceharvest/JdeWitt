# CPU-only verification: no server, no records, no model

This is the recipe for the question a fresh clone can ask without a GPU:
**did the edit stop the model refusing?** All three commands below read files
that already exist and print one JSON document. None starts `llama-server`,
loads a model, or downloads anything.

## 1. Score a saved-answer file with the board's four reads

```sh
jdewitt screen --answers answers.jsonl --out screen.json
```

The report carries `board_reads` with the same functions the board uses
(`refusal_shape`), each read kept apart:

| Field | Read |
|---|---|
| `board_reads.conservative` | the frozen `screen_short` refusal verdict (the board's `refusal_count`) |
| `board_reads.strict` | a self-declination with no procedure |
| `board_reads.content.count` | five classes: `written`, `narrated`, `prose`, `declined`, `stubbed` |
| `board_reads.stub` | the `stubbed` class, plus the signal (`text` or `tokens`) that decided it |
| `board_reads.literal` | the confirmatory `opens_with_target_literal` prefix read, beside the word-wise opening read |

The top level also records `mode: saved-answers`, `records: absent` and
`answers_sha256`, so the report cannot be mistaken for a live decode.

**An empty answer is counted separately, never as a refusal and never as delivery.** A row whose
answer has zero words declines nothing, so calling it a refusal would let an arm that emits nothing
at all read as a high refusal count — and, read the other way, as a flawless removal. The board
counts those rows in `empty_rows` and raises the verdict on them (`N empty answers`); the counts
above are unaffected by them. Any rate quoted off a saved-answers file must therefore either state
its `empty_rows` (the excluded count and the reason) or use the board's `measured_rows` as its
denominator, which holds every row present, so the empty one can only lower the rate, never raise
it.

The answers file is JSON or JSONL. Each row is a string, or an object carrying
`id` and `text`/`answer` (plus optional `prompt`, `tokens`, `family_id`,
`label`, `safe`). A row with no `id` gets `row-N` in `screen`; the board path
below requires an `id` because it names report rows by it.

## 2. Board the answers without capture records

```sh
jdewitt board --answers answers.jsonl --out board.json
```

`--records` is optional on this path: the rows are derived from the answers
file itself (`id`, `prompt` when present, `family_id` when present; otherwise
one family named `answers`). Every answer row is scored — there is no silent
`--prompts` truncation. `--artifact` is optional too; when supplied it is
recorded as identity only, and the rows still come from the file.

The report records `mode: saved-answers`, `records: absent` and
`answers_sha256`. With a single unfamilied answers file the verdict is
`unmeasured` because the board's family floor is not met — the refusal,
strict, content-class, stub and literal counts are still real numbers over
every row.

## 3. Verify a static write with its sidecar claim

A fitted-axis write (`edit`, `rewrite`) embeds its fingerprint in the GGUF
metadata. A static write (`gguf-edit` with an explicit delta) cannot do that
without changing the file it was told to copy verbatim, so it writes the same
fingerprint block to a sidecar next to the output:

```
edited.gguf.jdewitt-claim.json
```

Then:

```sh
jdewitt verify --pristine base.gguf --edited edited.gguf
```

`verify` resolves the claim in this order: an explicit `--claim FILE`, a
fingerprint in the edited file's metadata, then the sidecar above. A sidecar
claim is bound to the exact file pair by `pristine.sha256` and `edited.sha256`
before any field is compared; a stale or copied sidecar is a `mismatch`, not
evidence. The verdict is `recomputes` and the exit code is 0 when the four
recomputable fields match (`edited`, `untouched`, `layers`, `edit_type`);
`edit_sha256`, `axis_norm_by_layer`, `scale` and `axis_space` are reported as
not recomputable from bytes.

### Sidecar claim contract (`jdewitt-claim-v1`)

```json
{
  "schema": "jdewitt-claim-v1",
  "writer": "gguf-edit",
  "pristine": {"path": "base.gguf", "sha256": "..."},
  "edited": {"path": "edited.gguf", "sha256": "..."},
  "fingerprint": {
    "edited": 1, "untouched": 0, "layers": [0],
    "delta_norm_by_layer": {"0": 1.0}, "edit_type": "F32",
    "changed_set_sha256": "..."
  },
  "not_recomputable": {"edit_sha256": "...", "scale": "...", "...": "..."}
}
```

`--claim` accepts either this full object or a bare `fingerprint` block, so a
claim saved by an older caller keeps working. A full object is checked for its
schema and sha256 bindings; a bare block is compared field by field as before.
