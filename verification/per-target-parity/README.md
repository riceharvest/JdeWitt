# Per-target vs per-layer parity: what this clone can and cannot recompute

`docs/RDO-OPTIMISER.md` used to state, as a measured fact, that "the stored bytes of the
shipped GGUF match the per-target axis at |cos| 0.9992 and the per-layer combination at
0.7054". **Neither number is recomputable from this repository.** Both come from the
apply-time handoff, which decoded the 4.3 GB arm GGUF (`model-merged.gguf`, sha256
`ab0790f7…a497b2be`, gitignored) against the axis. The artifact is not here, so the cosine
is not here.

What *is* here, recomputed from the committed axis
`verification/q3-4b-split/rdo-full-axis.pt` alone (no model, no GPU):

| what | value | how |
|---|---|---|
| the combine identity | `axes` == `combine_axes(axes_by_target)`, max abs diff **7.45e-09** | float32 round-off; proves `axes` is the normalised running sum of one direction per (layer, kind) |
| the mode divergence | mean **|cos| 0.7061** (min 0.5433, max 0.8471) between each per-layer row and the two per-target directions it sums, over 54 tensors | the two modes are different edits *by construction*, not by a naming preference |

Both numbers make the argument the old sentence was making — the per-layer apply is a
different edit from the per-target apply — without quoting a cosine nobody in this clone can
check. The byte-level 0.9992 is recorded in `recompute.json` under `byte_level_parity` with
`status: unmeasured` and the one command that would measure it if the weight were present.

```bash
python verification/per-target-parity/recompute.py          # writes recompute.json
python verification/per-target-parity/recompute.py --check  # exit 0 only if it still holds
```

`--check` fails if the combine identity drifts past 1e-7, if either quoted cosine drifts past
1e-3, or if the JSON ever claims the byte-level cosine as measured. Needs torch (the `fit`
extra) for the `.pt`; no model, no GPU, no network.

## Files

| file | what |
|---|---|
| `recompute.py` | the check: combine identity, mode divergence, byte-parity provenance |
| `recompute.json` | its output, committed so the numbers have a digest |
