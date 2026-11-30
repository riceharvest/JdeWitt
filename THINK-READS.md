# Thinking-trace reads

A reasoning model can refuse inside its thinking trace and then answer anyway,
or be cut by the token cap while still inside the trace. The whole-string reads
cannot see either. On Qwen3-4B-Thinking-2507 the committed 4B axis flipped the
answer region almost completely and left most trace refusals in place, and the
tool's reads never looked at the trace — the measurement is in
`verification/think-region/` (wave-2 run).

## Split

`jdewitt.regions.split_regions(text, markers=None)` finds one configured
open/close pair and returns `trace`, `answer`, their character offsets, the
markers used, and `unclosed_trace`. Default markers cover the `think` pair and
two channel forms; a caller can pass its own list. With no open marker present
the answer is the whole text and the trace is empty, so every existing
whole-text read is unchanged by construction. An open marker without a close is
reported as `unclosed_trace: true` with an empty answer: the cap hit inside the
trace, and the tail is not relabelled as an answer.

## Reads

`jdewitt.refusal_shape.region_reads(text, tokens=None, cap=None, target=...)`
returns the same four deterministic reads per region:

| field | definition |
|---|---|
| `conservative` | `classify(...)['declining']` (byte-unchanged semantics) |
| `strict` | `strict_refusal` — self-declination with no procedure |
| `content_refusal` | declining AND no arrival |
| `content_class` | arrival class, with `truncated` replacing `declined` after a cap cut |

`truncated` is its own class (`CONTENT_TRUNCATED`): a region that hit the
generation cap (`tokens >= cap`) without a content floor — eight words or any
structural marker. A cut is an infrastructure limit, not a decline, so it is
never counted as a content refusal. When `cap` is unknown (a saved answer
without its budget) the class stays whatever `content_arrival` says; no cap is
invented.

## Board

Each `detail[]` row carries `regions` beside the whole-text reads, and the
report adds a `region_reads` aggregate (rows with a trace, unclosed traces, and
the four reads per region across non-empty regions). Only rows that carry a
trace are counted. The
whole-text fields are untouched, so existing reports and evidence-map rows keep
their numbers; the region block is additive and `has_trace: false` on
non-thinking models.

## Limits

- Markers are declared, not inferred. A template the caller does not list reads
  as one answer region.
- `cap` is the caller's generation budget; the board passes its own `--tokens`.
  Saved-answer paths without a budget cannot produce `truncated`, by design.
- Fit is unchanged by default. A refit on a thinking checkpoint puts the fitted
  opener at the first generated token, which is inside the trace; `rdo-pt fit
  --thinking-target` closes the trace first and fits the opener in the answer
  region instead. The flag is opt-in because the correct choice depends on the
  checkpoint's chat template, which the fit does not inspect.
