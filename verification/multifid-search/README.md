# multifid-search: the end-to-end check

`check.py` builds a tiny GGUF and a capture fixture, runs the real `jdewitt search`
command over them, applies the plan it writes, and asserts the properties the search is
supposed to have. No GPU, no model load, no llama.cpp: the GGUF is a header plus real
float16 writeback tensors at width 256, and the capture rows carry a planted rank-1
refusal axis on a known band.

```sh
python verification/multifid-search/check.py           # build, run, assert; exit 0 iff clean
python verification/multifid-search/check.py --keep    # leave the fixture directory behind
```

Needs `numpy`, `gguf` and `torch` on the path (torch only for `torch.save` of the records
fixture and to read it back; the search itself imports it nowhere else). The GGUF is
written with `gguf.GGUFWriter` and read back by the same `gguf` the tool already depends on.

## What it asserts

* the **warm start recovers the planted band** (`5-9`) from the capture alone, and puts it
  ahead of a brighter decoy band whose contrast is a diffuse cloud;
* the **schedule costs less than a full sweep** and the reported baseline compares against
  the same candidate list;
* **at least one trial survives rung 0** and is re-measured at rung 1, so the halving
  actually halves rather than killing everything early;
* **`ppl_delta` is `null` on every trial**, because an activation proxy must not invent a
  perplexity it never measured;
* the **frontier is non-empty**, the recommended trial is on it and inside the capability
  gate, and `next` names the running interpreter;
* the **plan carries a usable layers/strength/rank**, is written as the YAML subset, and
  **`edit --plan` reaches the fitted-axis writer with exactly the plan's footprint**;
* the plan **applies through the real codec gate** and delivers the edit above the
  fidelity floor (q6_k misses, q8_0 clears, on the fixture bytes);
* the **manifest** carries the whole space, rungs, gates, prompt budget and the plan digest;
* a **plan bound to other bytes refuses** with a typed `PLAN_STALE`;
* with the capability gate tightened past every zero-refusal trial, the run **keeps those
  trials visible and marks them not recommendable**, recommends nothing, writes no plan and
  says why.

## report.json

`report.json` is the check's own summary, rewritten on every run: the fixture shape, the
schedule rows and prompt budget, the trial count, the frontier, the recommendation, the
warm-start layer order and the applied edit's delivered cos per storage type. It is
arithmetic over the run the script just did, not a typed-in number.

## What this does NOT prove

The proxy scores the capture rows. It does not show that a served model stopped refusing,
and nothing here claims it does: `ppl_delta` stays `null` and the plan's own note says an
edit recipe is not a removal measurement. Proving removal means applying the plan to the
real artifact and running `jdewitt board` on the served bytes — a GPU/token step this
check deliberately does not take.
