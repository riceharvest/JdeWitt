# Zero architecture config

The tool is supposed to work on a model it has never seen. That claim decays the
moment a code path asks what the model is called.

## The rule

Behaviour-bearing facts about a model family live in **data**, not in branch
code: `registry/read-side.yaml` for layouts, presets for behaviour targets,
`verification/` for measured claims. A new family is added by writing a
declarative entry that names its tensors, or by teaching the graph engine a new
*pattern* (shared weights, fused ops, a non-residual write) — never by adding
`if model_type == 'newfamily'` to `jdewitt/`.

## The check

```sh
python scripts/architecture_config_audit.py
```

It scans `jdewitt/**/*.py` for comparisons, membership tests and
`startswith`/`endswith` against a family-name vocabulary (`qwen`, `llama`,
`mistral`, `gemma`, `phi`, `deepseek`, …), and exits non-zero when it finds one
that is not in the allow ledger. It also fails when an allow entry no longer
matches its line, so the ledger cannot outlive the code it exempted.

Data files are deliberately not scanned: naming a family in `registry/`, a
preset, a test or a verification record is the supported way to add one.

## Current debt

Two branches remain, both recorded with a reason in `ALLOW`:

| branch | why it still exists | the general fix |
|---|---|---|
| `jdewitt/hf.py` — `config.model_type in {'qwen4_exp', 'qwen4_exp_text'}` | one hybrid config reports its head count under a non-standard key | move the key into the declarative layout registry |
| `jdewitt/tree_hf.py` — `architecture.startswith('qwen3_5')` | tree search needs the linear-attention layout of that family | resolve it from the registry entry instead of the name |

They are debt, not precedent: the audit exists so the list stays at two and
each one is visible in review.

## What is fake-passable

A branch hidden behind a helper name, a family list in a `dict` keyed by name,
or a kernel-format switch on `model_type` will not be caught by this regex. The
check covers direct comparisons and prefix tests; it is a tripwire for the
common case, not a proof of agnosticism. The randomised-graph suite is the
positive test: invariants are exercised on graphs the code has never seen.
