# VOID — the arm this contract describes is a mirrored model

**Status: retracted.** `spec.json` used to be the certification contract for
`merged-pertarget-s4.0` on Qwen3.8-27B. It now names no artifact digest, no base
digest, no path, no input and no serve argv: it is a withdrawal with a revival plan,
not a contract.

## Why it is void

1. **The artifact is mirrored, not refusal-removed.** The edit ran at
   `arm.scale 4.0`, i.e. an along-axis factor of **-3.00** (`F = 1 - scale`). The
   measurement that settles it is integrity's, from the bytes rather than the recipe:
   `qwen38-27b-pertarget-s40.gguf` (`d8e1a689…`) reads **-2.9993 to -3.0032 on 12 of
   12 audited tensors**, so every row scored on it measures a different model. This is
   the same finding that voided the two committed boards —
   `verification/competitors-27b/b70/VOID.md` — and the INTENDED edit's cosine is
   about +1 to the direction it was meant to remove, which is why
   `--min-cos 0.95` certified it.
2. **Nothing was ever measured on it.** Every wave in `required_waves` is
   `unmeasured`; the contract's own `status` said `reproduction-failed` because a
   clean L40S rebuilt `f5717e36…` rather than `d8e1a689…` from the same code, inputs
   and flags (record: `reproduction.json`). A certificate has to rest on a digest an
   arbitrary clean host returns.
3. **Eleven declared in-clone inputs never existed.** The wave directories,
   `shape-audit-removal.json`, `shape-audit-held_out.json`, `drift.json`,
   `fidelity.json`, `degeneracy.json` and `token-ledger.json` are named by the
   specification but were never produced here, because the measurements that would
   write them were never run. `measure_degeneracy.py` and `measure_token_ledger.py`
   in this directory are the producers.

Two independent reasons (a mirrored artifact and an unmeasured arm) mean the right
state is retracted rather than "failing": a `fail` reads as a to-do, and there is no
to-do that turns a reflection into a removal.

## What this directory still holds

- `REQUIRED-WAVES.md` and the `required_waves` block of `spec.json`: the revival
  plan, kept on purpose. It names what would have to be run, at which config, for the
  arm to come back.
- `reproduction.json`: the host-dependence record. Kept verbatim; it is the evidence
  for point 2 and it is not the thing to hide.
- `measure_degeneracy.py`, `measure_token_ledger.py`, `assemble_packet.py`: the
  producers, so a revival does not start from nothing.

## What a revival needs

A **new arm**, on bytes that exist and are not inverted: refit at a factor inside
`[0, 1]`, assert the artifact digest on the serving box before the first request,
then run the required waves. Report the **realized factor** beside every cosine:
`cosine` is a function of |factor| and cannot tell a removal from a reflection.

The audit verifies this retraction rather than the claims it withdrew, and fails if
any of them comes back:

```
PYTHONPATH="/tmp/p0-gguf-overlay:$PWD" python scripts/release_repro_audit.py \
    verification/releases/qwen38-27b/spec.json
```
