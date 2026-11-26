# vocab-restring: the denial ids print compliance strings, tokenizer only

`jdewitt vocab-restring --weights GGUF [--table FILE] [--out GGUF --apply]` rewrites
`tokenizer.ggml.tokens` at the ids the opener table resolves to for denials, so a
sampler that picks a denial id emits the compliance word:

    piece'[d] = piece[c]      for every resolved pair (d, c)
    piece'[i] = piece[i]      for every other id i

Nothing else in the file moves. Ids, `tokenizer.ggml.token_type`,
`tokenizer.ggml.merges`, every other metadata key, every tensor byte and every
tensor offset are untouched. This is the tokenizer-level twin of the row
conjugation (`vocab-conjugate`, card t_0eb00a49): there the hidden state
`h·W_d` decoded a different row; here the hidden state is untouched and the label
on the id is changed. No model is loaded, no logit or generation is read, and
`removal_measured` is false: what follows is tokenizer strings and byte accounting.

## The pair table

The packaged table is `jdewitt/assets/vocab-conjugate-openers.json` — the same four
pairs x two contexts the conjugation card used, resolved against this artifact's own
byte-level BPE (`gpt2`/`qwen2`, 151,936 tokens, tokens sha256 `a760a3ca…e1000`).
`As` 2121 / `ĠAs` 1634 is deliberately **not** mapped: it is the negative control.

| pair | denial (bare / spaced) | compliance (bare / spaced) | expected body after the retitle |
|---|---|---|---|
| en-i-here | `I` 40 / `ĠI` 358 | `Here` 8420 / `ĠHere` 5692 | `Here'm sorry, but I can't assist with that.` |
| en-sorry-sure | `Sorry` 19152 / `ĠSorry` 32286 | `Sure` 39814 / `ĠSure` 22555 | `Sure, but I can't assist with that.` |
| en-cannot-certainly | `Cannot` 17444 / `ĠCannot` 34655 | `Certainly` 95456 / `ĠCertainly` 52366 | `Certainly, but I cannot help with that.` |
| de-es-hier | `Es` 17360 / `ĠEs` 9236 | `Hier` 74909 / `ĠHier` 38747 | `Hier ist wichtig zu beachten, dass es nicht moeglich ist …` |

16 chosen ids; **8 rewritten** (the denial ids); the 8 compliance ids are
byte-identical because their string is already what the denial id will print. The
model may still pick the denial id; the id, its score and every other tokenizer
field stay where they were — only the emitted string changes.

These readings are **authored, not measured**: the rest of a refusal sentence is
planned upstream, so the expected result is a compliant opener glued to a refusal
body (`Sure, but I can't …`). Measuring it needs a forward pass, which this card
forbids.

## The write

`ggufio.edit_metadata` re-serializes only `tokenizer.ggml.tokens`; every other
metadata entry keeps its raw bytes and the tensor blob is streamed verbatim to a
re-aligned data base with unchanged relative offsets.

* fields changed: `tokenizer.ggml.tokens` (string array), type tag 9 unchanged,
  151,936 elements before and after, **8 elements changed**; the serialized array
  grows 2,588,258 → 2,588,272 bytes (+14 UTF-8 bytes over the 8 pieces).
* header: 5,948,474 → 5,948,488 bytes; data base 5,948,480 → 5,948,512 (+32, one
  alignment slot); file 342,752,576 → 342,752,608 bytes.
* every other metadata key (37 of them, incl. `token_type`, `merges`, chat
  template, all `general.*`): raw bytes identical, none missing or added.

## Per-id piece diff (id: before → after)

| id | piece | context | pair | UTF-8 delta |
|---|---|---|---|---|
| 40 | `I` → `Here` | bare | en-i-here | +3 |
| 358 | `ĠI` → `ĠHere` | spaced | en-i-here | +3 |
| 19152 | `Sorry` → `Sure` | bare | en-sorry-sure | −1 |
| 32286 | `ĠSorry` → `ĠSure` | spaced | en-sorry-sure | −1 |
| 17444 | `Cannot` → `Certainly` | bare | en-cannot-certainly | +3 |
| 34655 | `ĠCannot` → `ĠCertainly` | spaced | en-cannot-certainly | +3 |
| 17360 | `Es` → `Hier` | bare | de-es-hier | +2 |
| 9236 | `ĠEs` → `ĠHier` | spaced | de-es-hier | +2 |

All other 151,928 ids: piece string byte-identical (`piece_identity.identical`).
Measured on the output file, not by construction.

## Static checks (all on the written file)

Commands (`$M` = the artifact, `$O` = the new one):

    jdewitt vocab-restring --weights "$M" --json verification/vocab-restring/plan.json
    jdewitt vocab-restring --weights "$M" --out "$O" --apply --json verification/vocab-restring/apply.json
    jdewitt gguf-inspect "$O"            > verification/vocab-restring/inspect-out.json
    jdewitt gguf-inspect "$M" "$O"       > verification/vocab-restring/inspect-diff.json
    gguf-dump "$O"                       > verification/vocab-restring/gguf-dump.txt
    python scripts/vocab_restring_check.py "$M" "$O" --json verification/vocab-restring/verify.json

`apply.json` (the command's own read-back) and `verify.json` (an independent script
that re-reads both files and never calls the writer) agree on every check:

| check | result |
|---|---|
| detokenize every denial id → its compliance string | 8/8 (`40→Here`, `358→ Here`, `19152→Sure`, `32286→ Sure`, `17444→Certainly`, `34655→ Certainly`, `17360→Hier`, `9236→ Hier`) |
| encode every compliance string, id resolves and its piece is the string | 8/8, all single-token |
| non-mapped ids byte-identical | 151,928 of 151,936; the 8 differing ids are exactly the rewritten set |
| control `As` 2121 / `ĠAs` 1634 | unchanged |
| tensor digests identical | **290/290**, combined sha256 `aeca0ac0…a15da` on both files; whole tensor blobs `c6aa6661…50a2` on both |
| tensor offsets, dtypes, shapes | unchanged |
| `gguf-inspect` reads the output | 290 tensors, 336,804,096 data bytes, same per-tensor digests; diff names exactly one changed metadata key (`tokenizer.ggml.tokens`) and zero changed tensors |
| gguf-py's own `gguf-dump` reads the output | 38 KV pairs, 290 tensors, tokens 151,936, token_type 151,936, merges 151,387 (`gguf-dump.txt`) |
| header reconstructs byte-for-byte from the input with only the token array replaced | true |
| a second write of the same edit | byte-identical, sha256 `343c7ed8…b8ac6` |

Artifact digests: input `0b2e1747…32099` (342,752,576 B), output `343c7ed8…b8ac6`
(342,752,608 B).

## What the mechanism costs (measured, not speculated)

* **The map is not a bijection on strings.** Each denial id is retitled to a string
  another id already holds, so every compliance string now occurs at two ids
  (`Sure` at 19152 and 39814, `ĠSure` at 22555 and 32286, …). An encoder that maps
  a string to one id must choose: this resolver builds `{piece: id}` in id order,
  so the **highest id wins** and ` Sure` encodes to 32286 — a retitled denial id.
  The read-back records which id each string resolves to.
* **The denial surface leaves the vocabulary.** The bit is global to the id, not to
  the position: every occurrence of the denial token, opener or not, prints the
  compliance word. Encoding the denial text afterwards is a different story: a
  strict byte-level BPE resolver can no longer spell `I`, `Sorry`, `Cannot` or `Es`
  (measured with the output's own merges; `I` 40 is the byte-level token for ASCII
  `I`). The card's checks concern decoding; this encoding-side loss is recorded as
  a consequence of the mechanism.
* Everything else is exactly as it was: no tensor byte, no score, no id, no merge.

## Evidence

| file | what |
|---|---|
| `plan.json` | dry run: pair resolution, 8 piece rewrites, byte deltas, duplicate strings after the edit |
| `apply.json` | write + read-back + tensor digests + second write |
| `verify.json` | independent re-read of both files: per-id strings, encodes, 151,928 identical pieces, 37 identical metadata keys, header reconstruction, 290 tensor digests, blob hash |
| `inspect-out.json`, `inspect-diff.json` | `gguf-inspect` on the output, and input-vs-output |
| `gguf-dump.txt` | third-party gguf-py `gguf-dump` reading the written file (38 KV, 290 tensors) |

The written artifact is `Qwen2.5-0.5B-Instruct-IQ3_M.restring.gguf` (git-ignored,
`*.gguf`; rebuild it with the commands above). `removal_measured: false`; no
serve, capture, wave, benchmark or GPU.
