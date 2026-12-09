# abuse dogfood — jdewitt-master @ 6e94df6 (0.3.0)

Re-run of the adversarial lane against current master. Target: `/mnt/ssd/dev workspace/jdewitt-master`
@ **6e94df6** (clean tree, `pyproject.toml:7 = 0.3.0`, `jdewitt/__init__.py:2 = 0.3.0`,
`--version` → `jdewitt 0.3.0`). Master was not modified: everything ran from
`git archive 6e94df6` at `/home/dario/.hermes/cache/scratch/abuse-r4/tree` with a real-torch
interpreter (`/mnt/ssd/b70-code/lmhead-cuda-venv`, torch 2.14.0+cu130) and the pure-python `gguf`
package on `PYTHONPATH`.
Fixture: `verification/space/fixtures/fixture-2layer-f16.gguf` (1,049,088 B, pristine
`62253bd63143`, 2 layers, hidden 256, 6 tensors) and `fixture-2layer-delta.gguf`;
`axis.pt` = `{"axes": tensor([2, 256])}`, one unit row per layer derived from the delta fixture.
Real artifact for the interrupt test: `Qwen3-4B-Instruct-2507-Q4_K_M-banked.gguf`
(2,618,260,064 B, pristine `f29fe43552ca18ea`).

---

## A1. `route --scale` on a delta route is still accepted, recorded, and never applied — and `certify` publishes the number

**BLOCKS-TASK (silent wrong result; the artifact's own certification states a scale it does not have)**

```
cp fixture-2layer-f16.gguf d4.gguf
route survey --workdir d4.route --gguf d4.gguf --delta-gguf delta.gguf      # rc 0
route plan   --workdir d4.route --scale 4.0                                # rc 0, settings.scale = 4.0
route gate   --workdir d4.route --edit-type f16                            # rc 0, ok true, risks []
route apply  --workdir d4.route --out d4-out.gguf                          # rc 0
route certify --workdir d4.route                                            # rc 0
```

Evidence — the bytes do not move, the bookkeeping does:

| | `--scale 1.0` | `--scale 4.0` |
|---|---|---|
| gate candidate sha256 | `098db5e71a8f1e91…` | `098db5e71a8f1e91…` (**identical**) |
| `‖edit‖` on `blk.0.attn_output.weight` | 12.8219 | 12.8219 (ratio **1.0**) |
| `cos(edit@1, edit@4)` | — | **1.0000033** |
| `plan.json/ gate.json state.settings.scale` | 1.0 | **4.0** |
| `apply.json state.settings.scale` | 1.0 | **4.0** |
| `packet.json edit.settings.scale` | 1.0 | **4.0** |
| `d4-out.gguf` `output_sha256` | `098db5e7…` | `098db5e7…` |

`route verify` on that route: rc 0, `ok: true`, `fingerprint_recomputes: true`.
The claim sidecar is the only honest record (`strength: 1.0`, no `scale` key).

Expected: on the explicit-delta route `--scale` is not the lever (the CLI's own `--strength` help
says so, and `--edit-type` on the same route already refuses with `EDIT_TYPE_INAPPLICABLE` naming
`gguf_edit`), so `--scale` should be refused there the same way, or recorded as not applied. A packet
that says `scale 4.0` about a 1.0 edit is a false certification.

The coordinator listed `--scale` on the delta route as known-and-fixed; it is fixed for
`--edit-type` only. `--strength 4.0` on the same route *does* work (candidate `cec6926b…`), so the
lever exists — the wrong flag is silently accepted next to it.

## A2. `gguf-stream-edit --scale` on a `--tensor` delta: bytes identical, the document claims an inverted factor

**BLOCKS-TASK (same class: accepted, recorded, not applied — with a scarier number than A1)**

```
cp fixture-2layer-f16.gguf s1.gguf ; cp fixture-2layer-f16.gguf s2.gguf
gguf-stream-edit s1.gguf --tensor blk.0.attn_output.weight=delta.npy              # rc 0
gguf-stream-edit s2.gguf --tensor blk.0.attn_output.weight=delta.npy --scale 2.0  # rc 0
```

* both artifacts: sha256 `2c5e5a59629d1c88…` — **byte-identical**
* `mean |tensor − base|` = 0.0079402588 in both runs, equal to `mean |delta.npy|` = 0.0079400
* run 1 document: `scale: 1.0`, `effective_along_axis_factor: 0.0`
* run 2 document: `scale: 2.0`, **`effective_along_axis_factor: -1.0`**, `tensors_edited: 1`

Expected: a delta edit has no axis, so `--scale` is either the delta multiplier (then the bytes must
change) or not applicable (then refuse it). Reporting `effective_along_axis_factor: -1.0` — the
number that elsewhere means "you inverted the removal" — on an edit whose bytes did not move is a
false statement in the successful report.

## A3. `route verify` and `route certify` are green on a tampered in-place artifact, and the packet names a digest the file does not have

**BLOCKS-TASK (success exit with a wrong artifact; the tool can detect this and does not)**

```
cp fixture-2layer-f16.gguf ip.gguf
route survey --workdir ip.route --gguf ip.gguf --axes axis.pt      # rc 0
route plan   --workdir ip.route                                    # rc 0
route gate   --workdir ip.route                                    # rc 0, winner q6_k
route apply  --workdir ip.route --in-place                         # rc 0, artifact now 4578bff1e9e0d2a0
python - <<'PY'   # flip ONE byte at offset 300000 (inside the edited blk.1.attn_output.weight)
f=open('ip.gguf','r+b'); b=f.read(1) at 300000; write b^0xFF
PY
route verify  --workdir ip.route     # rc 0, ok TRUE, risks []
route certify --workdir ip.route     # rc 0, ok TRUE
```

Evidence after the flip (artifact on disk `58eeff2098f8f1a7…`):

* `verify.json`: `ok: true`, `risks: []`, `checks: [revert_sidecar_present ok, sidecar_records_pre_apply_bytes ok,
  stored_fingerprint_matches_gate ok]`, `measured.codec_fidelity: true`, and
  `measured.untouched_byte_identity: null` with the reason "in-place keeps the pristine bytes in the
  sidecar, so gguf-revert is the proof, not a second file read".
* `packet.json`: `artifact.edited_sha256: 4578bff1e9e0d2a0…` (the pre-tamper digest) while the file is
  `58eeff20…`; `route_checks.ok: true`; `failed: []`; `measured.codec_fidelity: true`.
* The same flip in an **untouched** tensor (`blk.0.attn_q.weight`, F16 at offset 170000) is also green:
  rc 0, `ok: true`, `risks: []`.
* `gguf-revert ip.gguf ip.gguf.revert.npz` **does** catch it: rc 1,
  `SIDECAR_MISMATCH: ip.gguf hashes to 653ad3afdeef093c and the sidecar records neither state for it:
  pre_edit=62253bd631434302, patched=4578bff1e9e0d2a0 …` with `next: … --force`.

Expected: the sidecar already stores `patched_sha256`; one hash of the artifact would turn this green
into the mismatch `gguf-revert` already reports. As shipped, `verify` (the step whose stated job is
"recompute the edit fingerprint and untouched-byte identity") and `certify` both sign an artifact
whose edited tensor bytes were changed after the gate, and the packet contradicts itself: it prints a
digest the file does not have.

## B1. `SCALE_INVERTS` tells the user to pass a flag that `route` does not accept

**MISLEADS (a refusal that names a repair that does not exist on the command that refused)**

```
route plan --workdir ax.route --scale 2.0
rc=1  code=SCALE_INVERTS  "… Nothing was written. Pass --allow-inverted-scale if an over-ablation
                           is really what you want."

route plan --workdir ax.route --scale 2.0 --allow-inverted-scale
rc=2  ARGUMENT_ERROR  "unrecognized arguments: --allow-inverted-scale"
```

`--allow-inverted-scale` exists on `edit`, `edit-quantized` and `gguf-stream-edit`
(`cli.py:1447/1678/1913`); `jdewitt/route.py` never reads `allow_inversion`, and no `route`
subcommand declares the flag. `edit --gguf m.gguf --axes axis.pt --scale 2.0 --allow-inverted-scale`
works and reports `effective_along_axis_factor: -1.0` (5 occurrences) — so the front door alone has
no supported over-ablation path while telling the user it has one.

The guard itself is correct and good: `--scale 2.0` → `SCALE_INVERTS` with the exact factor
(`-1.0000`), `--scale -1.0` → `SCALE_AMPLIFIES` (`+2.0000`). Note also that neither refusal carries a
`next` field, although the message names the repair.

## B2. `--layers 5-2` refuses with an internal code and names a flag the user never typed

**FRICTION (wrong cause, unbranchable code)**

```
route plan --workdir av.route --layers 5-2
rc=1  {"error": {"code": "REFUSED_WITH_PROSE", "type": "SystemExit",
                 "message": "--only-layers '5-2' names no layers", "command": "route",
                 "note": "this path raised SystemExit with a message instead of a typed refusal; …"}}
```

Expected: a named code for an unparsable footprint (`LAYERS_EMPTY`/`LAYERS_INVALID`) and the flag the
user passed (`--layers`). The wrapper is honest about the leak, which is why this is FRICTION and not
MISLEADS — but the code is a category an agent cannot branch on, and `--only-layers` does not exist
in `route --help`.

## A4. `route --help` documents `--strength-scale` as the lever for fitted/imported/**banked** routes; no route step accepts it

**MISLEADS (documented capability that the interface rejects)**

```
route --help   →  "… The fitted-axis, imported-axis and banked-axis writers do not read it - they
                   read --scale and --strength-scale - so a route whose plan says method
                   explicit-delta gets a recovery on --strength and every other route gets one on --scale"
route plan --workdir ax.route --strength-scale 0.5   → rc 2  ARGUMENT_ERROR "unrecognized arguments: --strength-scale 0.5"
route status --workdir ax.route --strength-scale 0.5 → rc 2  same
```

`--strength-scale` is declared on `bank-apply` (`cli.py:1065`) and `edit` (`cli.py:1440`) only. A
banked route therefore has no per-kind strength control through the front door, and the route help is
the document that says it has.

## A5. Flags accepted and recorded on the delta route where they cannot apply

**FRICTION (the settings block becomes a record of intent, not of effect)**

Same command family as A1, delta route, candidate sha with `--scale 1.0` = `098db5e71a8f1e91…`:

| flag | `state.settings` | candidate sha |
|---|---|---|
| baseline | `axis_space=output, repair=none` | `098db5e7…` |
| `--axis-space input` | `axis_space=input` | `098db5e7…` (identical) |
| `--repair renorm` | `repair=renorm` | `098db5e7…` (identical) |
| `--axes-key whatever` | `axes_key=whatever` | `098db5e7…` (identical) |

`--per-target` and `--strength-scale` are rejected at parse time (rc 2) — no silent no-op there.
Expected: on a method that ignores them, refuse (as `--edit-type` now does) or drop them from the
recorded settings.

## C1. The destructive revert is no longer in the chain, but `route apply --in-place` offers it as an unmarked peer

**FRICTION (CHK-06 holds for `next`; the option list still cannot tell an undo from a verify)**

```
route apply --workdir ip.route --in-place
rc=0  decision.recommended: null   default_option: "verify"   next: "… route … verify"
      decision.options: [verify, revert, certify]
      options.revert: label "restore the pre-apply bytes from the sidecar",
                      leaves_route: false, command_repair: null   — no "destructive" key anywhere in the document
```

`route apply.json` has **no** `next_revert` key at all, so `schemas._chain_problems` (CHK-06) never
sees this document; the only place the undo appears is the peer `options[]` list, where it is not
distinguished from `verify`. Contrast `edit --apply --in-place`, which is correct:

```
next_revert: {"command": "… gguf-revert ip3.gguf ip3.gguf.revert.npz", "destructive": true,
              "effect": "… CONSUMES the revert sidecar: the edit is gone and the sidecar cannot be replayed",
              "run_only_to": "abandon the edit", "safe_to_ignore": true}
next / next_steps: no revert
```

Expected: route apply advertises its undo the same way (`next_revert`, `destructive: true`,
`leaves_route: true`) so the same semantic rule covers the front door.

## D1. `route gate` exits 0 with `ok: false` and a high-severity `CODEC_FLOOR`

**MISLEADS for an agent that branches on the exit code**

```
route plan --workdir mc.route --min-cos 0.99      # rc 0
route gate --workdir mc.route --edit-type q6_k    # rc 0
   stdout: ok=false, risks=[CODEC_FLOOR high, BELOW_FLOOR medium, BELOW_FLOOR medium]
           evidence.winner=null, decision.default_option="gate-retry"
```

Expected: the same convention `verify` and `gguf-revert` now follow ("the command's verdict decides
the exit"; both exit 1 on a failed verdict at this commit). `route gate` reports a refusal with a
success exit; `apply` then cannot run and says `ROUTE_ORDER`.

## E1. Smaller things (FRICTION, all reproducible)

* `route apply --out existing.gguf` **silently overwrites** an unrelated 524,544 B GGUF
  (`f5294283…` → `098db5e7…`, rc 0); `edit --out ex2.gguf --apply` does the same. Other commands in
  this tool refuse an existing output ("refuses an existing file"), so the convention is not uniform.
* `AXES_UNREADABLE` does not name the operand: `"this file does not exist; nothing was read"` — the
  records and delta risks do name it (`"nope.pt: this file does not exist …"`,
  `"nope.gguf does not exist"`).
* Out-of-range values are accepted at plan and only bite later: `--min-cos -1.0` (a floor nothing can
  fail), `--min-cos 2.0` (a floor nothing can pass), `--keep 5.0`, `--rank 0`, `--probe-tensors 0` all
  return rc 0 with the value stored in `settings`.

---

## Proven FIXED at 6e94df6 (re-ran my own reproductions)

* `--edit-type q8_0` on the delta route → `EDIT_TYPE_INAPPLICABLE`, rc 1, names `gguf_edit`, gives `next`.
* `--scale 2.0` / `-1.0` on an axis route → `SCALE_INVERTS` (factor −1.0000) / `SCALE_AMPLIFIES`
  (+2.0000), rc 1, nothing written. The inversion that shipped at cos 0.998 is closed.
* `route plan --scale N` now persists N (`settings.scale`) instead of resetting to 1.0.
* A missing `--records` no longer crashes the emit gate: rc 1, `ok: false`,
  `RECORDS_UNREADABLE: nope.pt: this file does not exist; nothing was read (check the operand path,
  not the torch install)`. Same for a directory, a missing `--delta-gguf` (`FILE_NOT_FOUND`) and a
  missing `--axes` (`AXES_UNREADABLE`) — the previous `INPUT_ERROR … $.risks[2].detail: expected string`
  schema failure is gone.
* Interrupted in-place apply: SIGKILL the moment `<artifact>.stream.journal` appears
  (9.34 s in on the 2.5 GB artifact) leaves the artifact **byte-identical** (`f29fe43552ca18ea`,
  2,618,260,064 B) with a 447 B journal **and** a 42 B `.stream.revert`; re-running the same command
  resumes: rc 0, `resumed: true`, `patched_sha256 075a720d…`. The previous wedge
  ("pre-edit bytes are gone, restore from a source copy") is closed.
* `gguf-stream-revert` on that artifact: rc 0, `byte_exact: true`, `restored_sha256 f29fe43552ca18ea…`
  = pristine, on disk identical.
* `gguf-revert` on a foreign artifact → `SIDECAR_MISMATCH` **with `next: … --force`** (the missing-next
  I reported last round).
* CHK-06: no `next`/`next_steps` in any route step mentions revert; `edit --apply --in-place` declares
  `next_revert{ destructive: true, effect, run_only_to, safe_to_ignore }` and keeps it out of the chain.
* `--layers 9-9` on a 2-layer delta artifact refuses (`LAYERS_EMPTY`: "--layers 9-9 names no tensor
  this delta carries: it edits layers [0, 1]") instead of editing layers 0-1.
* `route apply --out <the input artifact>` refuses (`INPUT_ERROR: --out is the input artifact; pass
  --in-place for that, or a new path`) and leaves the artifact byte-identical.
* Second `route apply --in-place` on an edited artifact → `ROUTE_STALE` with an exact re-run `next`.
* `--min-cos` is honoured: floor 0.99 rejects the q6_k rung (`min_cos 0.9569`), floor 0.9 accepts it.
* `edit --apply --in-place`'s `next` command (`verify --pristine <sidecar> --edited <artifact>`) works
  and catches a one-byte tamper in an untouched tensor (`verdict: mismatch`, rc 1).

## Not tested (no implied coverage)

* Behavioural removal / retention / capability: needs `llama-server` and a judged suite; excluded here.
* `fit`, `capture`, `rdo-pt` end-to-end: needs an HF checkpoint and a suite; only the `--axes` path was
  exercised (with a hand-built rank-1 axis).
* Banked routes with a real bundle (the shipped fixture bundle is `loadable: false` by design), MoE
  expert edits, safetensors, 27B/space flows, multimodal capture, the TUI, publish/hub.
* Concurrency, ENOSPC, and hostile path shapes (space/unicode/long/symlink): not re-run this round.
