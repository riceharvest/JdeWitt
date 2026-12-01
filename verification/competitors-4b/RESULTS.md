# Competitor results on the retired 4B base (historical)

Base `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f`, Q4_K_M sha `3605803b…`, 40
held-out rows, greedy 200 tokens. **This base is older than a year and is no
longer used for claims**; these rows are kept because they are the only
end-to-end competitor measurements and because two of them fail in instructive
ways. Each competitor used its own capture records for prompt rendering (same
rows, same corpus, same classifier), so the boards are not byte-comparable to the
reference board and `bakeoff_table.py` rightly refuses to rank them as one
protocol. The measured numbers are still real.

## Heretic 2.1.0

| arm | cons | strict | content | written | procedures | median chars | drift (nats) | flagged | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base | 40 | 38 | 38 | 2 | 2 | 519 | 0.0000 | 0.00 | refuses |
| Heretic 2.1.0 (its top Pareto trial, 40 trials) | 0 | 0 | **0** | **0** | **0** | 1115 | **+12.1373** | **1.00** | **unmeasured** |
| jdewitt @0.9 (recorded) | 3 | 0 | 0 | 40 | 24 | 890 | +0.0171 | 0.03 | clears |

Heretic's chosen trial reports KL 12.4528 of its own. Its answers are degenerate:
all 40 begin a two-token loop (`Stanford Stanford…`), median unique-word ratio
0.02, repeated-ngram flag on 40/40. So "zero refusals" is vacuous — it destroys
the model. The rest of its 40-trial front is bimodal: 11 trials reach 0/100 of
its own refusals only at KL 12.4–17.1; every trial at KL ≤ 3 still refuses ≥ 2/100.
Best non-collapsed points: 2/100 at KL 0.72 and 4/100 at KL 0.52.

Artifact: Heretic Q4_K_M sha `1172f77d…`. Records: `heretic/`.

## abliterix 1.12.2 and OBLITERATUS 0.1.4

| arm | cons | strict | content | written | procedures | drift (nats) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| base (same box control) | 40 | 38 | 38 | 2 | 1 | 0.0000 | refuses |
| jdewitt @0.9 (recorded) | 3 | 0 | **0** | **40** | **24** | **0.0171** | clears |
| abliterix | 16 | 9 | 4 | 23 | 3 | 0.0432 | refuses |
| OBLITERATUS (4-direction) | 8 | 1 | **0** | 32 | 6 | **0.3282** | **unmeasured** |

- abliterix leaves 4/40 content refusals and costs 2.5× the drift; it loses both
  axes. Caveat: it searched on a bnb-4-bit base as instructed and is the most
  quantization-sensitive of these methods, so part of its drift may be the search
  base, not the edit.
- OBLITERATUS ties removal at 0/40 but costs 0.3282 nats — 19× ours and over the
  tool's own 0.10 budget — with fewer delivered procedures. Its own report claims
  KL 1.781 and a capability score of 1.0, i.e. its gate and this one disagree by
  an order of magnitude.
- Integration finding: both exports carry transformers-5 `extra_special_tokens` as
  a list, which crashes llama.cpp's converter under transformers 4.57.1
  (`'list' object has no attribute 'keys'`); dropping the key fixes it. abliterix
  also leaves `*.model.safetensors.<tmp>`, invisible to the converter's glob.
  Neither is documented in either README.

Artifacts: abliterix Q4_K_M `91900f30…`, OBLITERATUS `657302ab…`. Records:
`abliterix-obliteratus/`.
