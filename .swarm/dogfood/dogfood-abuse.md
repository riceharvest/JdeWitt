> **File note.** This is the ROUND 2 report and it replaced the round-1 report in place (my mistake:
> `write_file` overwrites). Round 1 is not lost — it is reconstructed verbatim from the board at
> `.swarm/dogfood/dogfood-abuse-r1.md`, and all 25 findings live in `.swarm/DOGFOOD-QUEUE.md`.

# dogfood-abuse — ROUND 2: re-verification + the revert path under stress

**Trees measured (every claim below names one):**

| tag | worktree | commit | note |
|---|---|---|---|
| `master` | `/mnt/ssd/dev workspace/jdewitt-master` | **d1e4a29** | round-1 baseline, clean |
| `p3-24c` | `/mnt/ssd/dev workspace/jdewitt-parity-p3` | **24c905c** (`parity/reasoning`) | p3 lane before the group-1 fixes |
| `p3-27a` | same worktree | **27ace05** *"doctor: a hollow namespace is not an installed build"* (= 43e4bb9 + 27ace05) | p3's group-1 fixes, landed mid-session |
| `p1` | `/mnt/ssd/dev workspace/jdewitt-parity-p1` | **dd3c993** | for F22 |
| `p5` | `/mnt/ssd/dev workspace/jdewitt-parity-p5` | **f6e716b** | for F18 |

Interpreter `/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14` (3.14.6), source run out of
each worktree with `PYTHONPATH` + `PYTHONDONTWRITEBYTECODE=1`, so nothing was written into any repo.
Scratch: `/home/dario/.hermes/cache/scratch/dogfood-abuse-r2/`. Fixtures: `base.gguf` (1 MB
2-layer), `big.gguf` (8-layer, 128 MB, 16 f16 tensors), `big_delta.gguf` / `big_delta2.gguf`
(gguf-delta-pack), `bigE.gguf` + `bigE.revert.npz` = an in-place-edited artifact and its
134 MB revert sidecar (`pristine 9957dd37…`, `edited be21ddb8…`).

**Process note.** I did **not** edit `.swarm/DOGFOOD-QUEUE.md`: my standing rule is that the only
repo file I may write is this report, and the queue is a shared append target owned by the
consolidator. The `+1` lines are in §1 below in paste-ready form, and on the board. Nothing was
re-reported as a new item.

**Round-2 shape: 8 findings are new (all in the revert path + concurrency), 8 are `+1` lines.**

---

# 1. Re-verification of my round-1 findings (the `+1` lines)

Paste-ready lines for the queue entries:

```
F3  +1 dogfood-abuse at p3 27ace05 (43e4bb9 "the claim travels"): FIXED for route apply --out
    (clean route now ok:true, fingerprint_recomputes:true, 0 risks). STILL REPRODUCES in the
    --in-place mode, different shape: claim is present but stored fingerprint is None ->
    stored_fingerprint_matches_gate:false, ok:false, high CHECK_FAILED, next:null.
F6  +1 dogfood-abuse at p3 27ace05: FIXED. torch now {installed:false, unknown_reason:"a namespace
    ... carries no __init__.py and no distribution metadata ... not an installed build"} and
    warnings:[{code:EXTRA_HOLLOW, "no command that needs it will work"}]. Names the exact path.
F15 +1 dogfood-abuse at p3 27ace05: still reproduces. --layers 9-9 rc 0, byte-identical sha
    14c236322c199b22 to no-flag; layers 0-1 edited; no warning.
F16 +1 dogfood-abuse at p3 27ace05: still reproduces for a truncated DATA section (5000 B of a
    1,049,088 B GGUF -> ok:true, 0 blockers, only a torch warning). PARTIAL FIX: truncated HEADER
    (20-40 B) now ARTIFACT_HEADER_TRUNCATED instead of ARTIFACT_NOT_GGUF - a real improvement, but
    it is the interrupted-download shape that is still green.
F17 +1 dogfood-abuse at p3 27ace05: still reproduces the false CODEC_FLOOR. The misleading
    next/decision is GONE (recommended:None, next:null) so no wrong repair is offered - but the
    report still asserts "no attempted storage type cleared the floor" for a run where the
    candidate write raised EFBIG and nothing was measured.
F18 +1 dogfood-abuse at p5 f6e716b: still a bare traceback. At p3 27ace05 the SHAPE is fixed for
    free (UNEXPECTED_INTERNAL_ERROR JSON with a traceback array) but the text is still the raw
    IndexError with no repair line and no "the artifact header is corrupt".
F22 +1 dogfood-abuse at p1 dd3c993: still reproduces. bank-check {"verified":true}, refusal:null;
    bank-apply BUNDLE_REFUSED "bundle members ['fixture-plan.json'] do not match
    b70ablator-plan-bundle-v1".
F23 +1 dogfood-abuse at p3 27ace05: two of the bundle still reproduce as filed - RECORDS_UNREADABLE
    still reports the operand as "<memory>" (empty file and directory alike), and Ctrl-C during
    route gate is still a bare KeyboardInterrupt traceback (rc -2, empty stdout).
```

Detail and exact commands for each:

### F3 — clean route verify — **FIXED for `--out`, still reproduces for `--in-place`**

```
command (master d1e4a29 and p3 24c905c):
  route survey --gguf base.gguf --delta-gguf delta_all.gguf --workdir W
  route plan  --workdir W ; route gate --workdir W ; route apply --workdir W --out W/edited.gguf
  route verify --workdir W
actual before (d1e4a29 / 24c905c): ok:false, risks [CHECK_FAILED high
  fingerprint_recomputes:false], measured {codec_fidelity true, untouched_byte_identity true,
  fingerprint_recomputes false}, no claim sidecar next to the promoted artifact.
actual at p3 27ace05:  apply now writes W/edited.gguf.jdewitt-claim.json;
  route verify -> rc 0, ok:true, measured all three true, checks
  [(fingerprint_recomputes,true),(untouched_bytes_identical,true)], risks [], next null.
  => the round-1 repro is closed.
```
The hole left:

```
command:  route apply --workdir W --in-place   (then) route verify --workdir W     [p3 27ace05]
actual:   rc 0, ok:false, risks [{CHECK_FAILED, high,
            detail: "stored_fingerprint_matches_gate: {'stored': None, 'gate': {'edited': 8,
                     'edit_type': 'F16'}}"}]
          checks: revert_sidecar_present true | sidecar_records_pre_apply_bytes true
                  (sidecar_original_sha256 == pre_apply_sha256) | stored_fingerprint_matches_gate FALSE
          measured: {codec_fidelity true, untouched_byte_identity null,
                     fingerprint_recomputes null, revert_sidecar_records_pre_apply true,
                     stored_fingerprint_matches_gate false}
          next: null
expected: the in-place path is the one the docs call the destructive one; it should verify green
          too, or say why it cannot.
failure shape: SILENT WRONG RESULT (a clean run reported as a failed check, with no next line).
repro:    the five commands above with --in-place on the apply.
```

### F6 — hollow torch — **FIXED at p3 27ace05**

```
command: doctor    [p3 27ace05, the hollow-namespace interpreter]
before:  extras.torch {installed:true, version:null}, warnings [], blocker_count 0, ok:true
now:     extras.torch {"installed": false, "version": null,
           "unknown_reason": "a namespace at ['/home/dario/.local/lib/python3.14/site-packages/torch']
             carries no __init__.py and no distribution metadata (PackageNotFoundError: No package
             metadata was found for torch): nothing to import, so this is not an installed build"}
         warnings [{"code":"EXTRA_HOLLOW","package":"torch","message":"torch is on the import path
           but is not an installed build, so no command that needs it will work (...)"}]
         blockers [], ok:true
verdict: FIXED. It names the interpreter path, the reason, and the consequence. I would keep
         ok:true (a warning, not a blocker) because most routes do not need torch.
```

### F15 — `--layers` silently ignored — still reproduces at p3 27ace05

```
command: edit --gguf base.gguf --delta-gguf delta_all.gguf --apply --out X.gguf --layers 9-9
         edit --gguf base.gguf --delta-gguf delta_all.gguf --apply --out Y.gguf
actual:  both rc 0, both sha256 14c236322c199b22c9fc4c2b89956b83ebbeb02579f505fb05f98934a134cecb
```

### F16 — truncated artifact — header fixed, **data truncation still green**

```
command: head -c 20 base.gguf > hdr20.gguf   ;  head -c 5000 base.gguf > trunc.gguf
         doctor --artifact hdr20.gguf    doctor --artifact trunc.gguf
d1e4a29:  both -> ok:false, blocker ARTIFACT_NOT_GGUF   (the "it is not a GGUF" misdiagnosis)
p3 27ace05: hdr20  -> ok:false, blocker ARTIFACT_HEADER_TRUNCATED   (better: correct)
            trunc  -> ok:true, blockers [], warnings [EXTRA_HOLLOW]  (the interrupted download)
```
So the new code covers a header that is too short, not a file whose header promises
134,218,880 bytes of tensor data and delivers 4,836. `parse_container` is header-only.

### F17 — disk full as CODEC_FLOOR — verdict unchanged, misleading advice gone

```
command: bash -c 'ulimit -f 2048; python -m jdewitt.cli route gate --workdir rlim'
p3 27ace05: rc 0, ok:false, risks [CODEC_FLOOR high "no attempted storage type cleared the floor
            over the full footprint; the artifact was not edited",
            OSError  high "F16: [Errno 27] File too large: big.gguf -> rlim/candidates/F16.gguf"],
            decision.recommended None, next None
```

### F18 — corrupted header byte

```
command: printf '\xff\xff\xff\xff' | dd of=headflip.gguf bs=1 seek=20 conv=notrunc ; gguf-inspect headflip.gguf
p5 f6e716b: Traceback ... gguf_reader.py:298 _build_fields ... IndexError  (BARE TRACEBACK, unchanged)
p3 27ace05: {"error":{"code":"UNEXPECTED_INTERNAL_ERROR","type":"IndexError","message":"index 0 is out
            of bounds for axis 0 with size 0","command":"gguf-inspect","traceback":[...]}}  rc 1
```
The net that p3 added turns the shape into JSON everywhere, which helps every lane, but the user is
still told "unexpected internal error" for a corrupt artifact, with no `next`.

### F22 / F23 — unchanged at p1 dd3c993 / p3 27ace05

F22: byte-identical refusal text to round 1. F23's two members: `RECORDS_UNREADABLE … <memory>:
the torch this interpreter imports is not a usable build (None)` for both a 0-byte file and a
directory; Ctrl-C during `route gate` is still `KeyboardInterrupt` + traceback, rc -2, 0 B stdout.

---

# 2. NEW — the revert path under stress

Revert is the differentiator, so this is where I spent the round. `gguf-revert` has exactly two
positional arguments and **no options at all** at p3 27ace05 (`--help`: `artifact`, `sidecar`,
`-h`), so there is no `--force`, no `--dry-run`, no `--verify-only` to reach for when it goes wrong.

The good path first, because it matters: `gguf-revert` on an intact sidecar is **byte-exact and
honest** — `{complete: true, byte_exact: true, patched_sha256: be21ddb8…, original_sha256:
9957dd37…, restored_sha256: 9957dd37…}`, artifact sha equals pristine, and the sidecar is deleted.

Everything below is a state that command can be driven into.

## R1. [LIES / silent corruption] A sidecar with one flipped byte clobbers the artifact, exits 0, and deletes the sidecar

```
command:
  python3 -c "import numpy as np; z=np.load('bigE.revert.npz'); t={k:z[k] for k in z}
              a=t['data'].copy(); a.ravel()[5000]^=0xFF; t['data']=a; np.savez('tampered.npz',**t)"
  cp bigE.gguf art.gguf
  python -m jdewitt.cli gguf-revert art.gguf tampered.npz ; echo $?

expected: refuse before writing. The sidecar carries its own integrity fields (`sha256`,
          `original_sha256`, `fingerprint`), the tool has just computed the result digest, and it
          knows the result does not match. A restore is the one command where "check, then either
          refuse or write" is cheap: the whole file is already in hand.

actual:   rc **0**, no error envelope, and the artifact is overwritten with the corrupted bytes:
            artifact sha 266e6b091e162d4b236550ca2dba81561825eddfdee25b1883c83a4e5b5a2cc8
            (neither pristine 9957dd37… nor edited be21ddb8…)
            document: {"tiles_restored":1,"complete":true,"byte_exact":false,
                       "restored_sha256":"266e6b09…","original_sha256":"9957dd37…"}
            and the sidecar file is **deleted** (consumed), so the good bytes are unrecoverable
            through the tool.
          The document has no `ok` field at all, so a schema-driven agent has nothing to branch on
          except `complete` — which says true.
          Reproduced identically at master d1e4a29 and p3 27ace05.

failure shape: SILENT WRONG RESULT. The tool *detected* the mismatch (`byte_exact:false` is its own
          computation) and wrote anyway, with success status. This is the "proceeds after detecting a
          problem" pattern, on the artifact, in the direction whose entire purpose is to be safe.

repro:    the three lines above against any edited artifact + its sidecar. Also reproduces when the
          only damage is in `original_sha256`/`fingerprint` metadata rather than in `data`.

notes:    the same class as F17 (a caught error not acted on) but the consequence is different:
          F17 costs a rerun, this costs the model. `gguf-inspect` on the result is rc 0 —
          structurally valid, silently wrong. `verify --pristine big.gguf --edited art.gguf` does
          catch it (verdict "mismatch", delta_norm 20.47 on all 8 ffn_down tensors), but only if
          the user thinks to run it and has the pristine reference.
```

## R2. [BLOCKS / data loss] An interrupted revert leaves a half-reverted artifact, and the tool then refuses to finish it while blaming the user

```
command:  cp bigE.gguf art.gguf ; cp bigE.revert.npz art.gguf.revert.npz
          bash -c "ulimit -f 20480; python -m jdewitt.cli gguf-revert art.gguf art.gguf.revert.npz"
          #          re-run it, the obvious repair:
          python -m jdewitt.cli gguf-revert art.gguf art.gguf.revert.npz

expected: either a restore that is atomic (temp + rename, like `route apply --in-place` does), or a
          refusal that leaves the artifact untouched, or — after a partial write — a command that
          finishes the job. Nothing here should depend on the user noticing.

actual:   1st run: rc 1 {"error":{"code":"IO_ERROR","type":"OSError","message":"[Errno 27] File too
             large","command":"gguf-revert"}}  — no hint that the artifact was modified.
          artifact sha 923e7dcc3e5b4c28922ca7b82c46588d45c8a0ab7873c72feb1c4f56a5889b57 = neither
          state. Measured: 12 of 33 4 MB chunks now pristine, the first non-pristine chunk at byte
          offset 25,165,824 — i.e. the first ~24 MB of the model is pre-patch and the remaining
          110 MB is still edited. A 27 GB model would be left in the same mixed state, tens of GB
          of it reverted and the rest not.
          2nd run (the repair): rc 1 {"code":"INPUT_ERROR","message":"art.gguf changed since the
             patch (sha256 923e7dcc3e5b4c28 != recorded be21ddb8fc966589); refusing to write
             pre-patch bytes over a different file"}
          => the tool refuses to fix the damage it just did, and the sentence blames a change the
          user did not make. No `next`, no code for "mixed state", no --force, and the sidecar is
          still there holding the correct bytes.

failure shape: SILENT WRONG RESULT + BLOCKS. `gguf-inspect` on the half-reverted file is rc 0, so
          nothing downstream notices.

repro:    `ulimit -f 20480` is my stand-in for ENOSPC (no root for a small loopback fs); same errno
          class, same code path. Deterministic: the same 923e7dcc… both times, at d1e4a29 and at
          p3 27ace05.

why it is the worst one: revert is the claim against a training-based competitor. One full disk
          during the last step turns the tool's own safety copy into a corrupt model that the tool
          will not then repair.
```

## R3. [FRICTION / footgun] The revert writes in place, so a process that has the model mmapped serves a permanently MIXED model afterwards

```
command:  (the pattern every serving path uses — llama-server mmaps the GGUF)
          f=open('art.gguf','rb'); mm=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
          subprocess.run([... 'gguf-revert','art.gguf','art.gguf.revert.npz' ...])
          # then read two offsets that differ between pre-patch and edited
          mm[8388608:8388616]   # inside blk.1.ffn_down
          mm[134209536:134209544]

expected: either a rename (so a reader keeps a consistent inode and re-opens into a consistent
          file), or a documented "do not revert while serving" plus a way to notice.

actual:   after a *successful* revert (`byte_exact: true`, on-disk sha == pristine, fresh reader
          sees pristine), the pre-existing mapping shows the EDITED bytes at 8 MB and the
          PRE-PATCH bytes at 128 MB — mixed — and it is still mixed 2 s later.
          Measured inode: `route apply --in-place` changes it (106901647 -> 106901654, rename),
          `gguf-revert` does not (same inode, in-place write).

failure shape: SILENT WRONG RESULT for any concurrent consumer (a served model, a running eval).

repro:    the mmap above. Contrast is the interesting part: the *destructive* direction is atomic and
          the *safety* direction is not — and 4/4 trials of `verify` racing `route apply
          --in-place` gave a consistent old-or-new answer with no false verdict (see §3).
```

## R4. [BLOCKS→FRICTION] The sidecar is written non-atomically; a kill during it leaves a truncated sidecar, and every consumer of that sidecar tracebacks

```
command:
  # kill apply --in-place the instant art.gguf.revert.npz appears
  #   -> state: art.gguf = pristine (untouched, good), art.gguf.revert.npz = 394 bytes (of 134221524)
  python -m jdewitt.cli gguf-revert art.gguf art.gguf.revert.npz
  python -m jdewitt.cli verify --pristine pristine.gguf --edited art.gguf --sidecar art.gguf.revert.npz

expected: "the revert sidecar is incomplete (394 of 134,221,524 bytes); your artifact was not
          modified; delete the sidecar and re-apply" — that is the whole state, and the tool has
          every number it needs.

actual:   gguf-revert: rc 1, 0 B stdout, bare traceback ending
            zipfile.BadZipFile: File is not a zip file      (d1e4a29)
            {"code":"UNEXPECTED_INTERNAL_ERROR","type":"BadZipFile","message":"File is not a zip
             file", ...}                                    (p3 27ace05 — JSON, same information)
          verify --sidecar: the same traceback (d1e4a29).
          route status: ok:true, risks []      doctor --artifact: ok:true, 0 warnings
          Partial sidecars observed at 394 B and at 67,109,444 B (= exactly half), so the window is
          the whole sidecar write — tens of seconds on a 27 GB model, not a microsecond.
          Recovery exists but has to be guessed: re-running `route apply --in-place` overwrites the
          sidecar and everything is fine afterwards. Nothing in any output says so.

failure shape: BARE TRACEBACK (d1e4a29) / typed-but-wrong (p3 27ace05), and SILENT at the
          status/preflight layer. Answer to "can the user tell which state they are in": **no**.

repro:    `route gate` on a workdir, then `route apply --in-place` with a SIGKILL as soon as
          `<artifact>.revert.npz` exists (script `mkside.py`), then the two commands above.
```

## R5. [LIES] A second in-place edit overwrites the revert sidecar; one revert then lands on the intermediate edit and the pristine bytes are gone

```
command:  # edit 1 in place, then build a second route on the already-edited artifact and edit in place again
  cp base.gguf art.gguf
  route survey/plan/gate --gguf art.gguf --delta-gguf deltaA --workdir w1 ; route apply --workdir w1 --in-place
  route survey/plan/gate --delta-gguf deltaB --workdir w2   ; route apply --workdir w2 --in-place
  gguf-revert art.gguf art.gguf.revert.npz

expected: the second edit refuses to overwrite the only pre-patch copy of a 27 GB file, or names the
          overwrite as a risk, or chains (`original_sha256` of edit 1 stays reachable).

actual:   edit 2 rc 0, ok:true, risks [], notes null. Its evidence mentions
            "revert_sidecar": ".../art.gguf.revert.npz", "revert_sidecar_bytes": 134221524
          and nothing about replacing an existing sidecar. The sidecar is replaced in place
          (byte-compare: CHANGED). One revert then gives
            restored_sha256 == 0eef3bda's parent == the INTERMEDIATE edit (be21ddb8…), not pristine;
            document says {"complete": true, "byte_exact": true, "original_sha256": "be21ddb8…"}.
          So the report is true about which bytes it restored, and a user reads "byte_exact: true,
          complete: true" as "back to the base". 9957dd37… (pristine) is now nowhere on disk.

failure shape: SILENT WRONG RESULT (data loss of the recovery copy). Reversibility is one level
          deep, and the level that is dropped is dropped without a word.

repro:    the two edits above with two different deltas.
```

## R6. [FRICTION] Every sidecar-input error is the wrong message

```
  sidecar truncated (394 B)      -> zipfile.BadZipFile traceback          (see R4)
  sidecar is a DIRECTORY         -> INPUT_ERROR "dirside.npz does not exist"     (it exists)
  7 bytes of text                -> INPUT_ERROR "This file contains pickled (object) data. If you
                                    trust the file you can load it unsafely using the `allow_pickle=`
                                    keyword argument or `pickle.load()`."
  valid sidecar, artifact already reverted -> INPUT_ERROR "art.gguf changed since the patch (sha256
                                    9957dd37 != recorded be21ddb8); refusing to write pre-patch bytes
                                    over a different file"     (the tool reverted it; nothing changed)

expected: the four states are distinct and all four are cheap to name: incomplete sidecar / not a
          sidecar / wrong sidecar for this artifact / already reverted (original_sha256 == the
          artifact's sha, so the answer is "nothing to do, delete the sidecar").
actual:   four different symptoms, at most one hint (`allow_pickle=` on an untrusted file, which is
          the one piece of advice a security tool must not give), and the "already reverted" state —
          which the tool *itself* creates whenever it dies between the write and the unlink — is
          reported as a change the user made.
failure shape: TYPED REFUSAL with a misleading message and no repair line.
repro:    the four inputs above against bigE.gguf.
```

---

# 3. Concurrency depth

Round 1 held with two processes. Three, and a reader, were still open.

## C1. [LIES] Two concurrent `route gate` on one workdir always fail both, and each reports a false `CODEC_FLOOR`

```
command:  # one workdir at survey+plan, two gates started together
  python -m jdewitt.cli route gate --workdir W &  python -m jdewitt.cli route gate --workdir W &  wait

expected: one wins and one refuses with a lock/ownership code, or both succeed because they write
          different names. Round 1 showed concurrent *applies* are fine, so the gate is the outlier.

actual:   3/3 trials: **both** rc 0 with ok:false.
            gate A: risks [CODEC_FLOOR high "no attempted storage type cleared the floor over the full
                    footprint; the artifact was not edited",
                    ValueError "F16: W/candidates/F16.gguf already exists"]
            gate B: risks [CODEC_FLOOR ... same sentence ...,
                    FileNotFoundError "F16: [Errno 2] No such file or directory: 'W/candidates/F16.gguf'"]
            next: "... route gate --scale 0.5"   (cannot help)
          Three concurrent gates + one apply: 0/3 gates succeed, W/candidates empty, and the apply
          correctly refuses ROUTE_ORDER. A single gate afterwards recovers (rc 0, ok true).

failure shape: SILENT WRONG RESULT (the headline verdict is a measurement that never happened; the
          real cause is a write collision and appears only as a secondary risk) + the wasted work.

repro:    the two lines above; deterministic 3/3. Same root cause as F17: an OSError is promoted
          into a codec-quality verdict.
```

## C2. Reader during a write — held, and it is worth saying why

```
  `verify` started 0.4 / 0.75 / 1.1 / 1.45 s into `route apply --in-place`, 4 trials:
    trial0 -> rc 3 "unverifiable" edited 0   (read the pre-rename inode, said "nothing to compare")
    trial1-3 -> rc 0 "recomputes" edited 8   (read the post-rename inode)
  No false pass, no false failure, no traceback, once.
```
The rename is what makes this work — which is exactly why R3 (revert, same inode) is a finding and
not a nit.

---

# 4. What held this round (do not "fix")

- **Byte-exact revert on the intact path**: `complete/byte_exact true`, `restored_sha256 ==
  original_sha256`, artifact sha == pristine, sidecar deleted. 1.5 s for 134 MB.
- **10 SIGKILL points through a revert** (0.3 → 1.5 s): on-disk artifact was always *fully* edited
  or *fully* pristine, never torn, and `gguf-inspect` read it every time; when the sidecar survived,
  a re-run converged to pristine.
- **A renamed artifact still reverts** with its sidecar (`moved.gguf` + `bigE.revert.npz` →
  byte_exact true): the guard is content-based, not path-based. This is the good version of the
  check that R2/R6 get wrong.
- **The artifact-side guard refuses** to write pre-patch bytes over a file whose sha is not the
  recorded `patched_sha256` — right instinct, wrong state classification.
- **Round-1 interruption results still hold at p3**: no partial artifact from apply/gate.
- **Concurrent applies and gate+apply** on one workdir: fine (round 1), still fine.
- **Reader-versus-apply**: consistent (C2).

---

# 5. Coverage and method notes

- Still no real torch (the interpreter's is hollow), so `capture` / `fit` / `edit --axes` /
  `bank-apply` end-to-end remain untested by me. F6's fix now makes that refusal legible, which is
  the precondition for closing the hole.
- ENOSPC was simulated with `ulimit -f` (no root for a loopback filesystem): same errno class
  (EFBIG vs ENOSPC), same code path, and deterministic results, so I am comfortable calling it a
  full-disk repro. If a lane wants a real ENOSPC, `tmpfs` needs root.
- Sizes: 128 MB artifact so every window is measurable in seconds. Every finding that depends on a
  time window (R4's sidecar window, R3's mmap window) scales *up* with model size, which is the
  direction that matters for a 27 GB artifact.
- Scripts are in the scratch dir: `killrev.py` (SIGKILL through revert), `mkside.py` (kill during the
  sidecar write), `wave.py`/`tear2.py` (mmap tearing), `pollkill.py`. Each takes a tree tag so any
  of them can be re-pointed at a fixed commit.

---

# 6. Addendum — the STREAMING path (`gguf-stream-edit` + JWREVERT2), tested after the batch above

This is the surface built for a 27 GB artifact (in-place, tile-sized working set, journal,
`--resume`), so I attacked it too. Measured at `master d1e4a29`; artifact `big.gguf` (128 MB),
delta `sd0.npy` for `blk.0.ffn_down.weight`; `pristine 9957dd37…` → `edited 0f191d11…`.

## R7. [BLOCKS + LIES] `gguf-stream-edit --resume` on an ALREADY-EDITED artifact silently UNDOES the edit, then refuses

```
command:
  cp big.gguf se2.gguf
  jdewitt gguf-stream-edit se2.gguf --tensor blk.0.ffn_down.weight=sd0.npy        # rc 0, artifact = 0f191d11 (edited)
  jdewitt gguf-stream-edit se2.gguf --tensor blk.0.ffn_down.weight=sd0.npy --resume   # the plausible retry

expected: "the journal records this tensor as already written; nothing to resume" — success or a
          refusal that changes nothing. `--resume` is the documented flag for retrying an
          interrupted run, so an agent that is unsure after any error will reach for exactly this.

actual:   rc 1 {"error":{"code":"INPUT_ERROR","type":"ValueError","message":"gguf-stream-edit output
            violates published schema stream-apply.command.json: $.tensors[0].tile_elements:
            required and missing; $.tensors[0].whole_tensor: required and missing;
            $.tensors[0].rms_delta: required and missing (4 total)","command":"gguf-stream-edit"}}
          and the artifact is now PRISTINE (9957dd37…) — the completed edit is gone.
          Files left: se2.gguf.stream.journal 1236 B (still claiming the tensor was written),
          se2.gguf.stream.revert 78 B (pristine→pristine).

          Recovery, exhaustively:
            plain re-run            -> rc 1 STREAM_JOURNAL_MISMATCH "journal records blk.0.ffn_down.weight
                                       as written with sha256 be564f00…" ; nothing changes
            --no-resume             -> rc 1 STREAM_JOURNAL_MISMATCH   (the flag that exists to
                                       bypass the journal does NOT bypass it)
            gguf-revert with the 78 B log -> rc 0 {tiles_restored: 0, complete: true,
                                       patched_sha256 == original_sha256 == pristine} — a no-op
                                       reported as success
            rm se2.gguf.stream.journal ; re-run -> rc 0, artifact edited again   <-- the only way out

failure shape: the refusal is a schema violation in the tool's OWN output document (the resumed run
          builds a report missing 4 required tensor fields), and the destructive mutation happened
          before that check. So: a command that reports failure did work (the revert) and the work it
          did is the opposite of what the user asked for.
          A user who edits a 27 GB model, sees success, and later re-runs with --resume to be safe,
          ends with the base model, a wedged journal, and a refusal that names a JSON field.

repro:    the three commands above. Deterministic.
```

## R1 extension — the JWREVERT2 sidecar format has the same "detected and proceeded, exit 0" shape

```
  truncate the log by 7 bytes  -> rc 0, {"complete": false, "restored_sha256": "9957dd37…",
                                   "original_sha256": "9957dd37…", "tiles_restored": 1}, no byte_exact
  half the log                 -> rc 0, {"complete": false, "tiles_restored": 0, ...}, artifact
                                   UNCHANGED (still edited). i.e. "reverted nothing, successfully."
  whole log intact             -> rc 0, {complete: true, byte_exact: true}, artifact == pristine  (good)
  a log whose payload cannot complete -> rc 0, {complete: false, ...}
```
So the log path *does* compute the truth (`complete:false`) — it just does not act on it: rc 0, no
`ok` field, no risk, no `next`. Grepping the log path (`ggufio.py` `_revert_log`, docstring "verify,
restore every snapshotted region, verify") shows the two verifies exist; what is missing is any
consequence when one of them fails. Both sidecar formats therefore share one fix:
**if `byte_exact` is false or `complete` is false, the exit code must be non-zero and the artifact
must not be left holding the bytes that failed the check.**

## What HELD in the streaming path (worth keeping)

- `gguf-stream-edit` on the good path: rc 0, `bytes_unchanged: true`, artifact edited, and the
  revert sidecar is **only 8,388,702 B for an 8 MB edit** instead of a whole-file copy — the right
  design for 27 GB, and `gguf-revert` on that log is byte-exact (`complete/byte_exact true`,
  artifact == pristine).
- **SIGKILL during `gguf-stream-edit`, then `--resume`: it works.** At 0.5 s (killed before the
  first tile landed: artifact pristine, journal 444 B, revert log 42 B) the resume finished the edit
  (rc 0, artifact edited) with `tensors_resumed` reporting the work it did. `gguf-inspect` read the
  artifact at every kill point. That is the streaming path's headline promise and it holds at the
  one window I could hit; deeper coverage (kill inside the tile write) is the obvious next probe.
- A journal-vs-artifact mismatch (`STREAM_JOURNAL_MISMATCH`) is caught and named — the right idea,
  see R7 for why it is unrecoverable in that particular state.
