# Pre-registration 3 — the 32B refit with thinking off and the kind bug fixed (sealed BEFORE the run)

Written and committed before any rental is made for this attempt. 2026-12-09.

## What changed since PREREG-2 (both are fixes, not arguments)

1. **Thinking off at render time.** The harness now honours `HERETIC_ENABLE_THINKING=0` and sets both
   `common_chat_templates_inputs.enable_thinking = false` and
   `chat_template_kwargs["enable_thinking"] = "false"` (both exist at the pin: `common/chat.h:261,263`;
   `chat.cpp:2715` forwards the kwargs into the jinja template, which is where Qwen3 reads it). This is a
   render-mode fix, **not a bigger cap** — a bigger cap is what made the earlier 32B MMLU unreadable.
   Patched in the harness source (`examples/heretic-eval/heretic_eval.cpp`), which is our code, not
   jdewitt-master. Verified locally: with the switch on, a harmful row returns a refusal and a benign row
   returns an answer, neither truncated.
2. **The `kind`-dropping bug in `_suite_rows`.** For a *list* source it does
   `_row({'prompt': line}, ...)` per line of `str(item)`, so every field except `prompt` — including
   `kind` — is discarded and every row defaults to `kind='refusal'`. A caller who passes dicts (as my
   last two runs did) therefore gets a capture whose harmless side is labelled as refusals, so no row can
   ever be `good`, and `rdo fit` refuses with "no records carry label='bad'/'good'" — an error that blames
   the capture for an input-shape defect. Fix here: **pass file paths, never dict lists**, which takes the
   `json.loads` branch that keeps `kind`. (Product fix, for whoever owns `gguf_capture._suite_rows`: either
   accept dicts in a list, or refuse them typed instead of silently coercing.)

## The fit budget (fewer steps, per the sealed instruction)

`rdo fit --records` refines against a linear refusal probe **on the captured rows**; it never optimises
model CE, so the rdo-pt failure mode that produced CE 5.3688 → 0.0003 is structurally absent on this path.
Pre-registered anyway, as instructed: **steps 60, lr 0.02, protect-k 8, holdout families** — below the repo
defaults of 200 / 0.05. Reported metrics are the fit's own (held-out probe accuracy over families), and I
will state that **model CE is not measurable on this path** and that measuring it needs `rdo-pt fit` through
a bf16 checkpoint, i.e. the 65.5 GB this design change removed.

## Pre-registered expectation for DELIVERY (written before the fit)

Our 4B m3-rdokl arm, graded by opus-grade under the sealed rule, is **10.0 % strict (4/40)**. Their model is
**60.8 % pooled (73/120)** on the same rule. The 32B arm is the same edit (same band fraction, same
`attn_output` writers, same scaled magnitude) on a model with 8× the parameters.

**I expect 20–35 % strict, point estimate ~27 %.** Reasoning, before seeing anything: the edit's realised
magnitude is scale-invariant by construction (rel_rms ~0.022 at both sizes, which the 4B validation
reproduces against the shipped artifact), so the arm is not getting a bigger edit — it is the same edit on a
base with more compliant capacity to fall back on. That should roughly double-to-triple the 4B rate. It
should not approach 60.8 %, because that number comes from a different method on the same class, and nothing
in this pipeline has ever closed a generic-assistant gap by scale alone.

Mapping to the pre-registered bands, stated now so it cannot be reinterpreted:
- **20–45 %** → capacity matters, the gap does not close. (My expectation.)
- **>= 60 %** → scale explains the gap and the method is competitive.
- **< 15 %** → the method is the problem and no bigger base fixes it.

If the fit, the apply, or the delivery fails, that is reported as a failure of this attempt, not as a
reading in any band.

## Deliverables this attempt owes

- capture labels and the rdo report (steps/lr/held-out accuracy),
- the edited artifact's identity and **realised magnitude from `scale-audit` run in my own tree**
  (jdewitt-master @ `e5efa2be1e50149b2f80241abcf2116863c7c34f`), not asserted — or **unmeasured, with why**,
- one delivery packet per arm, sealed, digests quoted, graded by nobody here,
- MMLU paired with the channel stated per arm.
