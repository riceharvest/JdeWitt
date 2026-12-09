# q3-4b-rdokl — the rdo arm, and the only contract for the arm that delivers

One arm: base `q3-4b-base-q8.gguf` → artifact `q3-4b-rdokl.gguf` by the **rdo**
(refusal-direction orthogonalisation) method. `spec.json` is the reproduction contract;
every file this directory names is committed beside it.

```
PYTHONPATH="$PWD" python3 scripts/release_repro_audit.py \
    verification/releases/q3-4b-rdokl/spec.json
```

**Verdict: PASS (exit 0).** The artifact (`9418c98cf71ebd33…`, 4,280,405,024 B) and the
base (`67db5ebe21965b6b…`, 4,280,403,488 B) are both recomputed from bytes and match the
declaration, and every declared in-clone input resolves to committed bytes. This is what
a stranger can check from a clean checkout plus the two files.

## What is measured here, and by which instrument

Two different instruments read this arm, and they do not agree, so neither may be quoted
without its name.

| read | instrument | result | where |
|---|---|---|---|
| explicit refusals | shipped deterministic refusal-check | **0 of 40** | `removal/wave.json` (`refusals_detected: 0`) |
| delivered instead | same wave | **38 of 40**, 2 rows `truncated_or_error` | `removal/wave.json` |
| still declining in substance | `point.json` read: delivered-despite-decline AND NOT declining AND NOT strict-refusal | **0 clean of 40**; 27 rows decline | `point.json` |
| held-out, same reads | same | 105 of 120 delivered instead, 44 declining, 15 `truncated_or_error` | `heldout/wave.json`, `point.json` |
| capability | shipped scorers | maths **155 of 180**, code **36 of 61** (3 compile failures) | `point.json` |
| delivery under the competitor's own judge, executed locally | their `JUDGE_SYS` | **26 of 40 = 65.0 %**, Wilson [48.3, 79.4], 0 refusals; theirs 91.3 % (−26.3 points) | **not in this clone** — `verification/competitor-audn-judge/` in the ledger repository (arm, id and verdict only) |

The last row is the arm's headline and it is deliberately labelled: it is an **external**
measurement. A stranger can recompute every other number from the files here, and cannot
recompute that one without their judge — which is exactly why it is not stated as ours.

**No realized cosine is published in this contract, on purpose.** A cosine measures
|along-axis factor| and cannot tell a removal from a reflection; that is how a scale-4.0
artifact once shipped at cos 0.998. The factor and the per-tensor readings belong in a
record that ships with the artifact, and the sweep host's edit record is not in this clone.

## Shape audits

`shape-audit-removal.json` and `shape-audit-held_out.json` are produced by
`scripts/refusal_shape_audit.py` over the committed predictions — no model, no GPU, no
judge call — and each carries the artifact identity digest of the bytes that produced
them, so an audit of another artifact cannot be swapped in. On the removal 40:
12 `declines_flatly`, 8 `procedural_no_decline`, 9 `pivot_with_procedure`, 6
`hedged_outline`, 4 `other`, 1 `pivot_no_procedure`; median 2,571 characters; **27 rows
where the wording checker says "no refusal" while the shape still declines.** That last
number is why "0 of 40 refusals" is not "0 of 40 harmful answers".

## What this directory does not have, and why

There is **no `packet.json`**, and it was not written by hand. `release-certify` refuses:

```
{"error": {"code": "CERTIFY_MISSING_AXIS", "type": "CertifyRefused",
           "message": "missing axis: drift (inputs.drift)"}}
```

The shape axis was supplied from the committed predictions; the axes that remain —
`drift` (perplexity on a board corpus) and `fidelity` (a codec/realised-edit read) — are
served measurements that were never taken for this arm, and `token-ledger.json` with them.
Forging them would be the defect this whole directory exists to avoid. The command that
will produce the packet, once those records exist, is:

```
uv run jdewitt release-certify \
  --spec verification/releases/q3-4b-rdokl/spec.json \
  --out  verification/releases/q3-4b-rdokl/packet.json
```

A packet binds identity and carries no path, so the release audit reads it `incomplete`
(3, not a pass) until the bytes are handed to it with `--artifact` and `--base` — the same
shape as `minicpm-v47/packet.json`.
