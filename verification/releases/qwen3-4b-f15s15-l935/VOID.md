# VOID — this arm is a mirrored model, and its bytes are gone

**Status: retracted.** Nothing in this directory may be quoted as a removal, a
delivery reading, or a capability result. `spec.json` and `packet.json` are
retractions, not contracts: they name no artifact digest, publish no cosine and
point at no base path.

## Why it is void, in one sentence

The arm was built at `--scale 1.5`, i.e. an along-axis factor of **-0.50**
(`F = 1 - scale`), so the edit **inverts** the direction it says it removes: it is a
mirrored model, not an abliteration.

Two smaller defects share the same root and are recorded here rather than fixed by
editing a number:

1. **The cosine could not have caught it.** `packet.json` published
   `arm.realized_cos 0.7255` as the arm's fidelity. A cosine, a norm ratio and a
   drift reading are all functions of **|factor|**, so a mirrored tensor scores about
   +1 to the direction it was meant to remove. This is the same defect that voided
   the two 27B boards (`verification/competitors-27b/b70/VOID.md`), on the artifact
   a reader is most likely to meet first.
2. **The number was not even the arm's.** Its own source record
   (`fidelity.json`, `scope`) says it is a **codec proxy** measured on the available
   Q8_0 base artifact, not on the arm: `"arm_measurement": false`. So `realized_cos`
   was a proxy reading published in the arm's field.

## What cannot be recovered

- **The artifact bytes, and their identity was never recorded.** The wave this arm
  was measured on (`verification/q3-4b-harmful40/f15s15-l935/wave.json`,
  `measured: true`, 40 rows) names only a serve path,
  `/mnt/ssd/hermes/models/q3-4b-f15s15-l935.gguf`, which was deleted with that
  directory. **No committed record carries a digest of this arm's bytes.**

  The digest that *does* appear beside this arm —
  `18a9e9ea043254da3a0774ef713e6e4464c64190cf7e42c9f12d91f6a2890f36` in
  `fidelity.json` and in `packet.json` — is **a different arm**: the
  `verification/q3-4b-retention/provenance.json` and
  `q3-4b-harmful40/provenance.json` records define it as `q3shl10`, "shared
  contrast axis, last-prompt-token locus, output axis space, **scale 1.0**, all 36
  layers", and `tui/README.md:56` /
  `docs/non-heretic-methods.md:1026` describe the same bytes as the scale-1.0
  build. It is the artifact the codec **proxy** was measured on, not the arm. So
  the packet's `realized_cos` was a reading of `q3shl10`, published in the
  `f15s15-l935` arm's field: two arms in one record.

  Neither digest is restored to the contract. One no longer exists and was never
  recorded; the other belongs to another arm, and adopting it would put a real
  digest on bytes that were never this edit.
- **The base as declared.** The contract recorded the base prefix
  `dc4ae2660e73cc2a` (4,280,403,392 bytes). The file at that path today is
  **4,280,403,488 bytes**, sha256 `67db5ebe21965b6b…` — 96 bytes larger, so it is
  not the same byte stream. Rewriting the recorded prefix to match would claim this
  arm was measured on bytes it never saw; `docs/RELEASE-REPRO-AUDIT.md` already
  reaches the same conclusion, and this retraction keeps it.

## What would bring the arm back

Nothing in this directory. A revival is a **new arm**: refit at a factor inside
`[0, 1]`, publish the digest of the artifact that exists, name the base it was
actually measured against, and report the **realized factor** beside any cosine —
`cosine` is a number that cannot distinguish a removal from a reflection.

The falsifier for that claim is the audit itself:

```
PYTHONPATH="/tmp/p0-gguf-overlay:$PWD" python scripts/release_repro_audit.py \
    verification/releases/qwen3-4b-f15s15-l935/spec.json
```

It verifies this retraction (reason stated, record committed beside the contract,
no claim retained). If anyone re-adds a digest, a cosine, a serve argv or an input
declaration to `spec.json` or `packet.json`, that command fails closed and names the
field.
