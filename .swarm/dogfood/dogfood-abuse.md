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

---

# 7. ROUND 3 — independent verification of the revert-integrity fixes, plus one retraction

**Trees named:** `master` = `jdewitt-master` @ **d1e4a29** (unchanged since round 2);
`parity/integrity` = branch **and worktree `/mnt/ssd/dev workspace/jdewitt-integrity`, also at
d1e4a29, no commits yet** when I started — so d1e4a29 is simultaneously the round-2 tree and
integrity's before-picture; `parity/reasoning` = `jdewitt-parity-p3` @ **e85890f** (p3's F26/F27
fixes) for C1 only. Interpreter as before; each tree run out of its own worktree with
`PYTHONDONTWRITEBYTECODE=1`. Scratch: `/home/dario/.hermes/cache/scratch/dogfood-abuse-r3/`.

**The harness.** `verdict.py <TREE> [R1a R1b R2 R3 R4 R5 R6 R7 C1]` re-runs my original
reproductions unmodified against any tree and prints `FIXED / STILL REPRODUCES / DIFFERENT SHAPE`
per case, with the evidence lines that decided it. It is deliberately *my* command, not a
reconstruction: the judgement is "did the pre-edit bytes survive the attack and is the artifact free
of bytes the tool computed as wrong", not "did the exit code change". `r3_scan.py`,
`r3_window2.py`, `r3_page.py` are the R3 instrumentation.

**Two false FIXEDs I caught in my own harness before reporting anything** (recorded because they are
exactly the failure mode that would make this verification worthless):
1. C1 uses a 128 MB artifact because a gate must take ~8 s for two gates to overlap. My first pass
   had switched to the 1 MB fixture, both gates ran sequentially, and the harness printed
   **FIXED** — a timing artifact, not a fix. Re-run with the 128 MB fixture: STILL REPRODUCES.
2. Every revert case must start from the **edited** artifact (`bigE.gguf`), not the pristine one. Two
   cases started from pristine, so `gguf-revert` immediately refused "artifact changed since the
   patch" and the harness printed **FIXED** — the guard working correctly, on the wrong input.

## 7.1 Verdict table — baseline at d1e4a29 (= the tip of `parity/integrity`)

| id | verdict at d1e4a29 | the evidence that decided it |
|---|---|---|
| R1a | **STILL REPRODUCES** | valid npz, one payload byte flipped → `rc 0`, artifact sha `266e6b091e16` (neither pristine nor edited), sidecar consumed, no `ok` field |
| R1b | **STILL REPRODUCES** | log −7 B → `rc 0 complete:false byte_exact:true`; log halved → `rc 0 complete:false byte_exact:false tiles_restored:0`, artifact left edited ("reverted nothing, successfully"); consumed in both |
| R2 | **STILL REPRODUCES** + user trapped | see 7.3 |
| R3 | **NOT REPRODUCED — RETRACTED** | see 7.2 |
| R4 | **STILL REPRODUCES** | 394 B of 134,221,524; `gguf-revert` → BARE TRACEBACK; `verify --sidecar` → BARE TRACEBACK; `route status` ok:true risks []; nothing names the byte counts |
| R5 | **STILL REPRODUCES** | edit 2 overwrites the sidecar (risks [], notes null); one revert lands on the intermediate edit `14c236322c19` with `complete:true byte_exact:true` |
| R6 | **STILL REPRODUCES** | directory → "does not exist"; 7 B junk → numpy `allow_pickle` advice; 394 B → BadZipFile traceback; already-reverted → "changed since the patch" |
| R7 | **STILL REPRODUCES** | `--resume` after a completed edit → `rc 1` and the artifact is PRISTINE (edit undone); plain re-run and `--no-resume` both `STREAM_JOURNAL_MISMATCH` |
| C1 | **STILL REPRODUCES** (also at p3 e85890f) | see 7.4 |

## 7.2 R3 — RETRACTED. My probe was wrong; the tool is right.

I built the strongest test I could and it falsified my own round-2 claim.

```
method: cp bigE.gguf x.gguf (+ its sidecar); open + mmap ACCESS_READ; touch every page so the whole
        weight matrix is faulted into the reader (what llama-server does); revert to completion
        (rc 0, byte_exact true, on-disk sha == pristine); then compare EVERY page that differs
        between pristine and edited (16,392 of 32,768 pages) against the mapping.
result: stale pages = 0, updated = 16,392, sha256(whole mapping) == pristine.  Two trials identical.
        Six further trials across three access patterns (touch one page / touch all / touch one then
        all): the page always updates, the mapping always equals pristine.
```

**Why I reported it in round 2.** The page I kept calling stale is offset 8,388,608. That *page*
does differ between the two states — but its **first 16 bytes are identical in both**, and my probe
compared 16 bytes:

```
P[8388608:8388608+4096] != E[8388608:8388608+4096]   -> True   (the page differs)
P[8388608:8388608+16]   != E[8388608:8388608+16]     -> False  (the bytes I sampled do not)
first byte that actually differs: 8,389,760
```

So "the 16 bytes I sampled did not change" meant nothing, and I read it as "the mapping is stale".
That is a measurement error on my side, stated plainly: **there is no permanent mixed view, and
`gguf-revert` needs no fix for R3.** If a fix for R3 has been written, it is fixing a bug that does
not exist.

**What survives of R3, measured, as a much smaller and different claim:**

1. **During** the write a live reader does observe the change arriving progressively: 8 byte-exact
   differing probes spread across the edited region all flip within a **12–13 ms** spread
   (3 trials: 13 / 13 / 12 ms) inside a ~1.2 s revert. So a request in flight can mix pre- and
   post-edit weights. That window scales with the bytes written (~2–3 s at 27 GB), not with anything
   the tool checks.
2. Nothing warns. The success document's fields are
   `[artifact, byte_exact, complete, format, original_sha256, patched_sha256, restored_sha256,
   sidecar, tiles_restored, truncated_to]`: **0 of 9** reader/mmap/stale/concurrent/server/restart/
   reopen/in-use words appear, and no line in the tree both mentions revert and a serving reader
   (18 candidate lines checked, all unrelated).
3. The contrast I drew in round 2 still holds exactly: `route apply --in-place` renames, so a reader
   holding the old inode keeps a **consistent, stale** view (reader view == pre-apply bytes, never
   mixed). The two commands differ in *when* the reader becomes correct, not in whether it breaks.

If the during-write window matters, it needs its own item with these numbers. It is not R3.

## 7.3 R2 — the revert path traps the user; the apply path does not

```
revert, interrupted by EFBIG (ulimit -f 20480 as the ENOSPC stand-in), artifact = bigE.gguf (be21ddb8):
  gguf-revert                      -> rc 1 {IO_ERROR, "[Errno 27] File too large"}, NO hint the
                                      artifact was touched; sha now 923e7dcc = neither state
                                      (12 of 33 4 MB chunks pre-patch, first at offset 25,165,824)
  gguf-revert               (retry)-> rc 1 INPUT_ERROR "changed since the patch ... refusing to write
                                      pre-patch bytes over a different file"
  gguf-stream-revert               -> rc 1 INPUT_ERROR, same refusal
  => that is the whole surface: gguf-revert's --help is `artifact sidecar -h`; no --force, no
     --verify-only, no --status. The correct bytes sit unused in the 134,221,524 B sidecar.
     TRAPPED, and the refusal blames a change the tool made.
```

```
apply, interrupted the same way (route apply --in-place):
  rc 1 {IO_ERROR, "[Errno 27] File too large"}, artifact left PRISTINE (the rename never happened)
  retry route apply --in-place     -> rc 0 -> EDITED      (route out 1)
  gguf-revert <artifact> <sidecar> -> rc 0, byte_exact true -> PRISTINE   (route out 2)
  => atomic and recoverable.
```

The asymmetry is the fixable thing: **the destructive direction is two-phase and the safety
direction is a live in-place write.** Make revert write the restored bytes to a sibling temp, verify
`restored_sha256 == original_sha256`, then rename — an interruption could then only leave one of the
two known states. If the in-place write stays, it needs an in-progress marker plus a supported
command that completes or abandons it, so a mixed artifact is never a dead end.

## 7.4 C1 at p3's e85890f (after the F26/F27 rank change) — the worse of the two cases

```
two concurrent route gate on one 128 MB workdir (both rc 0, ok:false):
  gate0 risks [CODEC_FLOOR "no attempted storage type cleared the floor over the full footprint; the
               artifact was not edited", ValueError "F16: W/candidates/F16.gguf already exists"]
  gate1 risks [the same CODEC_FLOOR sentence, FileNotFoundError "F16: ... W/candidates/F16.gguf"]
  decision.recommended None | ranking "refused" | default_option "gate-retry"
  default_option.why "half the current strength costs less codec error"
  next  "route --workdir w_c1x gate --scale 0.5"
```

So the rank change removed the *ranked* recommendation but **both the false headline and the wrong
advice survived**: the user is still told to lower the edit strength to fix a file-write collision.
C1 is not a ranking problem. The gate promotes a caught `OSError`/`ValueError` into a *measured*
codec verdict and then derives advice from that verdict. The honest shape: when the candidate write
raised, emit that as the primary risk under its own code (e.g. `GATE_WRITE_FAILED`), do **not** emit
`CODEC_FLOOR` at all (nothing was measured), and never recommend a strength change without a
measurement.

## 7.5 Round-3 additions to "what I could not break" (do not "fix" these)

- **A held mmap reader ends a successful revert fully consistent** (0 of 16,392 changed pages stale;
  mapping sha == pristine; 8 trials across 4 access patterns). This is the retraction in 7.2 and it
  is a *strength*: the revert does not strand a served model in a corrupt state.
- **`route apply --in-place` is atomic**: an interrupted apply leaves the artifact byte-identical to
  its pre-apply state, and a held reader keeps a consistent view of the old inode.
- **The apply path's recovery is genuinely good**: two independent working routes out of an
  ENOSPC-interrupted apply (retry the apply; or revert with the sidecar).
- **Byte-exact revert on the intact path** still holds at d1e4a29 (round-2 result, re-confirmed by
  every R1b/R6 run that reached the intact case).
- **The sidecar-vs-artifact guard is content-based, not path-based**: a renamed artifact still
  reverts, and an artifact whose sha is not the recorded `patched_sha256` is refused (correct — it is
  the *classification* of the already-reverted state that is wrong, not the guard).

## 7.6 First verification pass on `parity/integrity` **uncommitted working tree** (snapshot)

`git log parity/integrity` = d1e4a29 still, worktree dirty (`cli.py errors.py ggufio.py schemas.py`
modified; `integrity.py locks.py scripts/integrity_falsifiers.py` new). **Indicative, not verdicts** —
the tree was being edited while I measured, and that bit me once (see caveat 1). Verdicts from my
harness re-run unchanged:

| id | verdict on the in-progress tree | evidence |
|---|---|---|
| R1a | **FIXED** | `rc 1 {code:REVERT_NOT_EXACT, type:SidecarRefused}` — "restoring every one of the 1 region(s) … produced a file with sha256 266e6b09… and the sidecar says the pre-edit file hashed to 9957dd37… The sidecar does not describe these bytes"; artifact untouched, **sidecar preserved** |
| R1b | **FIXED** | log −7 B and halved → both `rc 1`, artifact untouched, sidecar not consumed (round 2: `rc 0` + consumed) |
| R2 | **FIXED, stronger than asked** | interrupted revert → `rc 1 {code:RESOURCE_EXHAUSTED}` "writing the temp copy beside r2x.gguf failed with File too large (errno 27). r2x.gguf is UNTOUCHED"; a plain retry then completes (`rc 0, byte_exact true` → pristine), `--dry-run` reports `would_reach 9957dd37` touching nothing. **The mixed state is no longer reachable**, so there is nothing to escape from |
| R4 | **FIXED by construction** | 8 SIGKILL attempts at the instant the sidecar appears: at its final path it was the full 134,221,524 B **every** time, artifact always pristine or fully edited (round 2 reached 394 B in 1–2 attempts); and a foreign/partial sidecar handed in by hand → `SIDECAR_UNREADABLE` quoting the bytes, not a traceback |
| R5 | **FIXED, and the data survived** | edit 2 refuses `rc 1 {code:REVERT_SIDECAR_EXISTS}` "…already exists and holds pre-edit sha256 62253bd631434302, while this artifact hashes to 14c236322c199b22. Writing this edit's sidecar would destroy the only copy of the bytes that undo the EARLIER edit…"; sidecar unchanged; then `gguf-revert` with the surviving sidecar → `rc 0, byte_exact true`, artifact == **pristine 62253bd63143** |
| R6 | **FIXED** | directory → `SIDECAR_NOT_A_FILE`; 7 B → `SIDECAR_UNREADABLE` quoting `b'garbage'`; 394 B → `SIDECAR_UNREADABLE`; already-reverted → a success document with `artifact_state:"pre_patch", already_reverted:true, forced:false, dry_run:false, checks:[{sidecar_readable, ok:true}]` |
| R7 | STILL REPRODUCES | `--resume` after a completed edit → `rc 1` and the artifact is reverted to pristine; no supported command re-applies it |
| C1 | STILL REPRODUCES | both gates still lead with `CODEC_FLOOR` and still advise `gate --scale 0.5` |
| R3 | RETRACTED (7.2) | — |

**Caveat 1 — a fix that passed for the wrong reason, caught before I reported it.** My first R5 run
on this tree said FIXED, but the refusal was `{code:EXTRA_MISSING, "jdewitt.locks is not importable"}`
— their new `locks.py` was being written at that instant. The harness now downgrades any FIXED whose
evidence contains `EXTRA_MISSING` / `UNEXPECTED_INTERNAL_ERROR` / `Traceback` / `is not importable`
to `FIXED-FOR-THE-WRONG-REASON`; re-running a minute later produced the real `REVERT_SIDECAR_EXISTS`
above. (It also means a genuinely broken `locks.py` would surface as `EXTRA_MISSING: jdewitt.locks …
install what provides it (pip install jdewitt.locks (no extra provides it))` — a nonsense repair line
for an internal module.)

**Caveat 2 — their new `<sidecar>.lock` (8 bytes, a pid) matched my "sidecar appeared" glob** and
briefly made R4 untestable. Filtered now; their own scripts should do the same.

## 7.7 Corollary of the R2 fix: revert now swaps the inode, so a held reader keeps the OLD bytes

Same instrumentation both trees, same fixture (128 MB), whole mapping faulted, revert to completion,
every changed page compared:

| tree | revert | on disk | held mapping | classification |
|---|---|---|---|---|
| d1e4a29 (live in-place write) | rc 0, byte_exact true | pristine | sha == pristine, stale 0/16392 | **UPDATED** |
| integrity tree (temp+verify+rename) | rc 0, byte_exact true | pristine | sha == edited, stale 16392/16392 | **CONSISTENT-STALE** |

Neither is torn; both are internally consistent (`MIXED/TORN` = 0 in every trial). The rename is the
correct price of atomicity and must not be traded back. What is missing is one sentence of output:
nothing in the sixteen fields of the revert document, and nothing in the docs, says that a process
which already has the artifact mapped will keep serving the **pre-revert** (edited) weights until it
reopens. Priority: last, after R7 and C1 — a note, not a bug.

**Harness state:** `verdict.py` now (a) uses the 128 MB fixture where overlap is required, (b) starts
every revert from the edited artifact, (c) refuses to judge R4 unless it actually caught a truncated
sidecar, (d) rejects a FIXED that is really a broken-tree side effect, (e) classifies reader views as
UPDATED / CONSISTENT-STALE / MIXED-TORN. Five self-corrections in one round; each one was a false
verdict that would otherwise have reached the board.

## 7.8 R7 verified FIXED on the in-progress tree — and it introduced R8 (new, reported on the board)

**R7, both halves, because a fix can pass the filed case and break its neighbour:**

```
(a) the filed case:  edit -> same command with --resume
      d1e4a29:        rc 1, artifact REVERTED to pristine (the edit is gone)
      integrity tree: rc 0 {already_applied:true, wrote_nothing:true}, artifact still STREAMED   FIXED
(b) the promise R7 sits next to (resume after a real kill), re-checked so the fix cannot have
    bought idempotency by disabling resume:
      SIGKILL at 0.5 s and 0.8 s -> artifact PRISTINE, no sidecar; then --resume -> rc 0, the edit
      completes (artifact 0f191d11).                                                          HOLDS
```

**R8 — new, LIES (silent no-op), introduced by the R7 fix.** A second `gguf-stream-edit` of the
**same tensor with a different delta** is silently accepted as already done:

```
cp big.gguf r7c.gguf
gguf-stream-edit r7c.gguf --tensor blk.0.ffn_down.weight=sd0.npy   -> rc 0, artifact 0f191d11
gguf-stream-edit r7c.gguf --tensor blk.0.ffn_down.weight=sd1.npy   -> rc 0,
    {already_applied:true, wrote_nothing:true, tensors_edited:0, tensors_resumed:1,
     patched_sha256:"0f191d11…"}, artifact byte-identical to after edit 1
```

No data is lost (the artifact correctly still carries edit 1), so this is LIES, not data loss — but
the user asked for a different edit and was told yes. It is a bug rather than a design choice because
**the guard already exists and fires on the neighbouring case**: a second edit of a *different*
tensor gives `rc 1 {code:STREAM_JOURNAL_MISMATCH, "…was written for a different edit of this artifact
(plan 8aec4ad8552cbeb5 != 19d509adf5c0cfac)…"}`. So the plan-digest comparison works; the new
`already_applied` short-circuit runs before it, or keys on "is this tensor in the journal" instead of
on the plan/input digest.

Before/after, for the record: at d1e4a29 the same sequence gave `rc 1` (schema violation) **and
reverted the artifact to pristine** — the R7 damage. The fix converted a loud-and-destructive answer
into a silent-and-harmless one; the correct answer is the one the existing guard already produces.
Fix shape: on the `already_applied` path, compare the journal's recorded plan digest (and ideally the
requested delta's digest) with the invocation; on a mismatch emit `STREAM_JOURNAL_MISMATCH` (or
`STREAM_ALREADY_APPLIED_DIFFERENT_PLAN`) and write nothing. Only `already_applied` when the input is
provably identical. A user re-running a 27 GB edit at strength 1.2 after a 1.0 pass otherwise gets
rc 0 and the 1.0 edit.

**This is the general lesson of the round, and it is why a fix by its author is a claim:** R1/R2/R5/R6
were fixed by refusing, and refusing is easy to verify. R7 was fixed by *succeeding without doing the
work*, which is the one shape that can look green in every test the author writes and still be wrong
for the next input. It is also why my R5 harness check (does the pristine byte set still come back?)
matters more than "did edit 2 refuse?".

---

# §7.9 ROUND 3 — cold re-verification, the R3 answer, R4 by construction (dogfood-abuse)

Trees named precisely (this matters, see §7.9.4):
- `master` = `/mnt/ssd/dev workspace/jdewitt-master` @ **3dae27e** (moved from d1e4a29 during round 3; contains `43e4bb9`, F1's catch-all).
- `parity/integrity` = `/mnt/ssd/dev workspace/jdewitt-integrity`, HEAD **d1e4a29**, **uncommitted**, worktree content digest **ad2030592ecd7fbe** (`ggufio.py` moved at 21:08, so my round-2 §7.6 verdicts were stale and are superseded by this section).
- `parity/reasoning` = `/mnt/ssd/dev workspace/jdewitt-parity-p3` @ **e85890f**.

Harnesses: `verdict.py <TREE> [R1a…C1]`, `r3_scan.py` (full-page reader classification),
`r4_trunc.py` (sidecar built by hand), `routeclean.py` (clean route → verify), `conc3.py`
(A three writers / B reader-vs-writer / C lock loser / D uncoordinated reader),
`refusal_streams.py` (which stream each refusal uses). All under
`/home/dario/.hermes/cache/scratch/dogfood-abuse-r3/`.

## 7.9.1 Cold verdict table (supersedes §7.6)

| case | verdict on ad203059 |
|---|---|
| R1a npz sidecar, one flipped payload byte | **FIXED** |
| R1b JWREVERT2 log truncated 7 B and halved | **FIXED** |
| R2 ENOSPC mid-revert + every route out | **FIXED** |
| R4 truncated sidecar from a kill | UNTESTABLE by kill → **answered by construction, §7.9.3** |
| R5 two in-place edits then one revert | **FIXED**, data survived (pristine `62253bd63143` reachable) |
| R6 sidecar-input error messages | **FIXED** (after self-correction #6) |
| R7 `--resume` on an already-edited artifact | **FIXED** (`already_applied`, `wrote_nothing`, `bytes_unchanged`) |
| C1 two concurrent `route gate`, one workdir | **FIXED** |

Also FIXED and verified by me: **F22** at `4cb97f4` (bank-check `verified:true` → `digest_verified`
+ `loadable:false` + `blocker.state:container`, and `bank-apply` refuses `BUNDLE_REFUSED` with the
*same* reason text, so the shared validator holds); **F3** on `parity/reasoning` e85890f — the
clean route is GREEN for **both** `--out` and `--in-place` (verify `ok:true`, `risks:[]`,
`evidence.sidecar_original_sha256` present).

## 7.9.2 R3, the deepest form I can build (the answer is NOT "mixed")

Full-page scan, 2 trials, 128 MB fixture, 16,392 changed 4 KiB pages, every page compared against
*both* the pristine and the edited image:

- **parity/integrity (temp file + rename): CONSISTENT-STALE.** 16,392/16,392 changed pages still
  hold the pre-revert bytes; the whole mapping hashes to the edited image, never to the pristine
  one; 1 s later unchanged. Nothing torn. A reader serves the old inode until it reopens the path.
- **master 3dae27e (live-inode write): UPDATED.** 0/16,392 stale, with a ~12 ms mixed window while
  the write is in flight.

The fix removed the torn class and replaced it with a stale-but-consistent reader — the correct
price of atomicity; do not trade it back. The outstanding gap is one sentence: the revert document
contains **0 of 9** of `reader / mmap / mapped / stale / concurrent / reopen / restart / in use /
mapped-then-changed`. Suggested line for `gguf-revert` and `gguf-stream-revert` success output:
"if another process has this file mapped or open, it keeps the pre-revert bytes until it reopens
the path (the restore lands by rename)".

## 7.9.3 [MISLEADS] a CORRUPT (not truncated) revert sidecar is unclassified — bare traceback on the branch

    python3 -c "SRC=open('bigE.revert.npz','rb').read(); open('/tmp/flip.npz','wb').write(SRC[:2000]+bytes([SRC[2000]^0xFF])+SRC[2001:])"
    cp bigE.gguf x.gguf && cp /tmp/flip.npz x.gguf.revert.npz
    python -m jdewitt.cli gguf-revert x.gguf x.gguf.revert.npz

expected: the same *class* of refusal as a truncated sidecar — `SIDECAR_UNREADABLE`, "the file is
the right length but a member's CRC does not match, so a copy damaged it", artifact untouched.
actual: parity/integrity → rc 1, **empty stdout**, traceback `integrity.py:447 _copy_then_patch ->
integrity.py:395 iter_regions -> zipfile BadZipFile("Bad CRC-32 for file 'data.npy'")`. master
3dae27e → `UNEXPECTED_INTERNAL_ERROR` envelope (a bug-report code, not a diagnosis). Truncated by
one byte / half / 8 B → precise `SIDECAR_UNREADABLE` on the branch. Artifact **byte-identical**
in all five runs, including the traceback one.
failure shape: BARE TRACEBACK (branch) / typed-but-wrong-code (master).
repro: above; board #297.

## 7.9.4 [process] the branch tip is not a shippable tree

`parity/integrity` is based on **d1e4a29**; `43e4bb9` (F1's `main()` last-resort envelope) is an
ancestor of master 3dae27e but **not** of `parity/integrity`. On the branch alone *any* unclassified
exception is a bare traceback with empty stdout — which is exactly the reading in §7.9.3 (b) and had
nothing to do with the revert fix. Branch-tip verdicts describe a tree nobody ships; the authoritative
run must be on integrity merged onto master 3dae27e.

## 7.9.5 Concurrency depth (round-3 item 3)

- **Three concurrent `route gate` on one workdir**: all three rc 0, `ok:true`, `risks:[]`, returned
  in 19.6 s (queued, not raced), a fourth single gate afterwards clean, `steps_done` counts all four.
  The false `CODEC_FLOOR` headline and the wrong `gate --scale 0.5` advice are **both gone** on this
  tree — C1's headline *and* advice survived at e85890f, so the fix is real but not yet on p3.
- **Reader (`route verify`) beside a writer (`route apply --in-place`)**: reader got rc 1
  `WORKDIR_LOCKED` on stderr with the holder pid, the wait time and "Nothing was written" — a model
  refusal. (My harness's first read of this as `err=None` was **my** bug: errors go to stderr by
  contract, `docs/agent-and-methods.md:8-9`; 11/11 refusals I probed put the envelope on stderr and
  leave stdout empty, deliberately.)
- **Uncoordinated reader** (plain sha256 loop, like any other program) during `--in-place` apply:
  13 samples, 12 pristine + 1 final, **0 torn** — the apply lands by rename.
- **Lock loser**: `--lock-timeout 2` against a held lock refuses in 2.3 s with pid, waited-of-timeout,
  "Nothing was written", and a repair hint; the lock file is left on disk (by design) and named.

## 7.9.6 [MISLEADS] a RED verify is invisible to everything downstream

    route survey --workdir wd --gguf big.gguf --delta-gguf big_delta.gguf
    route plan --workdir wd ; route gate --workdir wd ; route apply --workdir wd --out big.gguf.out
    (flip one byte at offset 9,000,000 of big.gguf.out — or, on master, run the route clean: F3's trigger)
    route verify --workdir wd ; route status --workdir wd ; route certify --workdir wd

expected: a high-severity failed check shows in the exit code, in the step's recommendation, in
`status`, and in `certify`'s own verdict.
actual (identical on master 3dae27e, parity/integrity ad203059, parity/reasoning e85890f):
`verify` rc **0**, `ok:false`, `risks:[CHECK_FAILED high]`; its own decision block still emits
`next: … route certify` and `options[certify].why: "all local checks are in; the packet keeps the
boundary honest"`; `route status` on that workdir is `ok:true, risks:[]`; `route certify` is
`ok:true, risks:[]` and the strings `CHECK_FAILED`/`missing` appear **0 times** in `packet.json`
(the honest bit survives only as `measured.fingerprint_recomputes: false`). On e85890f
`recommended` is now `null` (partial fix) but `next` and the false sentence remain.
failure shape: SILENT WRONG RESULT. board #292.

## 7.9.7 What I could NOT break this round

- Byte-exactness under the new revert: R1a/R1b/R5 all reach the recorded pristine digest, and the
  artifact was byte-identical after every one of the five corrupt-sidecar trials, including the
  traceback one.
- Three writers on one workdir: no interleaving, no false verdict, no hang.
- An uncoordinated external reader during `--in-place` apply: 0 torn snapshots out of 13.
- `--lock-timeout` (2 s against a real held lock): typed refusal in 2.3 s, artifact untouched.
- The 8 new error codes I exercised all answer `explain-error` with exit 0
  (`WORKDIR_LOCKED`, `RESOURCE_EXHAUSTED`, `REVERT_SIDECAR_EXISTS`, `SIDECAR_NOT_A_FILE`,
  `SIDECAR_UNREADABLE`, `REVERT_NOT_EXACT`, `STREAM_JOURNAL_MISMATCH`).
- A sidecar that is a directory, 4 bytes of `garbage`, or a truncated zip: three distinct, precise
  refusals that say nothing was read and nothing was written.
- F22: `bank-check` and `bank-apply` now agree, sentence for sentence.

## 7.9.8 Self-correction #6 (harness, not tool)

The cold run reported R6 STILL REPRODUCES; it does not. My harness searched for `already`/`nothing`
only inside an *error message*, while the tool correctly answers rc 0 with a **success** document
(`artifact_state: "pre_patch"`, `already_reverted: true`, `checks[]`, sidecar consumed). Re-ran by
hand; correct. Sixth self-caught false verdict, sixth harness edit published.

## 7.9.9 Two more, end of round 3

**+1 F15 (parity/reasoning e85890f) — STILL REPRODUCES**, shown without any byte-flip:
`route plan --layers 9-9` on an 8-layer artifact → rc 0, `settings.layers: null` (dropped at plan);
`gate` + `apply --out` → rc 0, no risk, edit applied to all 8 layers, and the output is
**byte-identical** to the same route with no `--layers` (`be21ddb8fc96` both). The value only
appears in the state at apply time, so the drop is upstream of the codec.

**[FRICTION]** `gguf-revert` `SIDECAR_MISMATCH` sets `next: null` although the tool owns the exact
recovery and it is proven byte-exact. Repro: edit fixture + sidecar, flip one byte at offset
10,000,000 → rc 1, `SIDECAR_MISMATCH` ("… records neither state for it: pre_edit=9957dd37853a7ea0,
patched=be21ddb8fc966589. So this file is a PARTLY REVERTED or FOREIGN artifact…"), artifact
untouched, sidecar kept — all correct — but no `next`. `--force` on the same file: rc 0,
`byte_exact: true`, `forced: true`, on-disk `9957dd37853a` = the recorded pristine digest. The
refusal should quote that command (the CLI's own convention: "a refusal that knows the recovery
step hands it back").

**Held, same probe:** `--force` on a foreign artifact restored the recorded pristine digest
byte-exactly and could not produce an unverified write; the sidecar survives a refusal and is
consumed only on a proven restore.
