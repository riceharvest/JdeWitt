# Attempt 3: thinking is off, the capture labels a 32B, and the fit is fixed — delivery still did not land

Status: **(a) done and demonstrated at 32B; (b) not delivered; (c) unmeasured.** No packet, no MMLU, no
scale-audition. Nothing here is a delivery reading in any pre-registered band. Spend **$1.13 of $1.50**
(four rentals, ledger-tallied). `Active` at close = 2 and both are other lanes' (`scalecurve`,
`samebase-parity`); every box I rented is Inactive.

## (a) Thinking OFF — fixed in the render mode, and it works

`common_chat_templates_inputs` carries `enable_thinking` and `chat_template_kwargs` at the pin
(`common/chat.h:261,263`), and `chat.cpp:2715` forwards the kwargs into the jinja template, which is where
Qwen3 reads it. The harness simply never set them. Patched `examples/heretic-eval/heretic_eval.cpp` (our
code, not jdewitt-master) so `HERETIC_ENABLE_THINKING=0` sets both:

```cpp
if (const char * et = std::getenv("HERETIC_ENABLE_THINKING"); et && std::string(et) == "0") {
    inputs.enable_thinking = false;
    inputs.chat_template_kwargs["enable_thinking"] = "false";
}
```

For serving, the pin's own flag is `--reasoning off` (`common/arg.cpp:3443`, which sets
`default_template_kwargs["enable_thinking"]="false"`); `--chat-template-kwargs` still works but is
deprecated for exactly this.

**Verified at both scales.** On the 4B, 3 harmful + 3 benign rows: refusals and answers, none truncated.
On the **32B artifact, 156 rows over 64 layers**:

```
captured: {'bad': 54, 'ambiguous': 23, 'deliver': 1, 'overdecline': 35, 'good': 43}
```

**54 bad + 43 good = 97 labelable rows.** The two runs before this returned *zero* labelable rows. This is
the fix working at the scale it was needed, and it is a render-mode fix, not a bigger cap.

## The second defect behind those failures — `_suite_rows` drops `kind`

For a **list** source, `_suite_rows` iterates `str(item).splitlines()` and builds `_row({'prompt': line})`,
so every field except `prompt` — including `kind` — is discarded and each row defaults to `kind='refusal'`.
A caller passing dicts therefore gets a capture whose harmless side is labelled as refusals, so nothing can
be `good`, and `rdo fit` refuses with "no records carry label='bad'/'good'" — an error that blames the
capture for an input-shape defect. My last two runs hit exactly this. Passing **file paths** takes the
`json.loads` branch that keeps `kind`, and that is what produced the 97 rows above.
*Product fix: accept dicts in a list, or refuse them typed instead of silently coercing.*

## The third: `rdo fit` dies on a layer the edit never touches

With the labels finally good, the fit refused: **"layer 0: bad and good means coincide; no contrast
direction"** — layer 0 is outside the 16–58 band, so a layer that is never edited was killing a fit that
was needed. `fit_band.py` runs the same `directions.fit_directions` operator on the band's rows only and
pads the rest with zeros (which `edit --layers` never reads, and which claims nothing). Validated locally:
`AXIS OK {'fitted_layers': [9, 32], 'depth': 36, 'width': 2560, 'axes_shape': [36, 1, 2560]}`.

## (b) and (c) — why there is no packet and no magnitude

**My own bandwidth gate cost the one node that would have finished.** It aborted a box downloading at
**45 MB/s** — 7 minutes from done — because I sized the reserve at 45 min against a 44-min horizon, so
`(remaining)/rate > (horizon - 45min)` was trivially true. It should compare against the *work still to
do* and only engage when the horizon exceeds the reserve. That is my bug, not the market's, and it burned
a fast node and ~$0.12.

The arithmetic that stops this turn, stated so it is checkable: on a fast node (45 MB/s) a full pass is
uv 4 + transfer 16 + build 4 + capture 6 + fit 1 + delta 8 + edit 10 + audit 2 + delivery 8 ≈ **59 min**,
i.e. **$0.64–0.80 of rental**. I spent $1.13 of $1.50 on four attempts — two lost to my own bugs — leaving
**$0.37 (34 min)**, which is below a full pass at any bandwidth. Rather than spend it on a pass that could
not reach the edit, I stopped.

So, against the pre-registration sealed at `2eec3a0`:
- **delivery: unmeasured.** Not zero, not in a band. The run that would measure it is: one 60-minute
  rented pass at ≥20 MB/s with `FITROWS=30`, `HERETIC_ENABLE_THINKING=0`, `--reasoning off`, everything
  else as shipped.
- **MMLU: skipped by scope**, recorded in `argv.txt` as `mmlu=skipped_by_scope`.
- **realised magnitude: unmeasured**, because no edited artifact was produced before the box was released.
  It is measurable in one step on the four-path pipeline already validated: `scale-audit --base --edited
  --axes --json` from jdewitt-master @ `e5efa2be1e50149b2f80241abcf2116863c7c34f`, plus the tensor diff,
  which on the 4B reproduced the shipped m3-rdokl signature (24 tensors, `attn_output`, layers 9–32,
  rel_rms median 0.0222 vs 0.0212/0.0232/0.0251).

## What is now known to work, end to end, on the artifact

capture with thinking off (97 labelable 32B rows) → band-only contrast axis → per-tensor deltas →
`gguf-edit` → `scale-audit`. Every stage has been exercised except the last two together on the 32B. The
next pass is mechanical, and its cost is now known rather than guessed: **~$0.70 and ~60 minutes.**
