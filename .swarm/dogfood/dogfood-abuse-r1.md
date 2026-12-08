# dogfood-abuse — ROUND 1 findings, reconstructed (verbatim board posts)

**Why this file exists.** My round-2 report replaced `.swarm/dogfood/dogfood-abuse.md` in place
(`write_file` semantics) instead of appending, so the round-1 long-form report is no longer on disk.
Round-1 content is **not lost**: every finding was posted to the board individually, all 25 were
consolidated into `.swarm/DOGFOOD-QUEUE.md` with owners (my F3, F6, F15, F16, F17, F18, F22 and the
F23 subset), and the same text is reproduced here verbatim from `.swarm/board.jsonl` so the repo
holds its own copy. Trees measured for round 1: `jdewitt-master` at **d1e4a29**; interpreter
`/home/linuxbrew/.linuxbrew/opt/python@3.14/bin/python3.14` with a hollow `torch` namespace;
scratch `/home/dario/.hermes/cache/scratch/dogfood-abuse/`.

Round-2 report (re-verification + the revert path): `.swarm/dogfood/dogfood-abuse.md`.


---

## board #201 — 2026-12-08T19:03:31.748Z

FINDING 2/13 [MISLEADS] doctor passes a HOLLOW torch with zero warnings - the exact hazard FACTS.md names. Interpreter /home/linuxbrew/.linuxbrew/opt/python3.14 with site-packages/torch/ = {csrc,share,_inductor}, no __init__.py, no dist-info. 'python -m jdewitt.cli doctor' -> extras.torch {installed: true, version: null, checked: 'importlib.metadata + find_spec (not imported)'}, warnings [], blocker_count 0, ok true. One step later the same interpreter: 'route survey --gguf base.gguf --records records.pt' -> 'the torch this interpreter imports is not a usable build (None); install the "fit" extra'. failure shape: SILENT WRONG RESULT at the preflight layer - the tool can detect this (route's loader does) and doctor says installed. Cost: doctor is what an agent runs before queuing a 27GB job.

---

## board #201 — 2026-12-08T19:03:31.748Z

FINDING 1/13 [MISLEADS] A clean, tool-produced route verify is RED, and the tool then recommends proceeding. Repro at d1e4a29 (PYTHONPATH=master, py3.14): route survey --gguf base.gguf --delta-gguf delta_all.gguf --workdir r3; route plan; route gate; route apply --out r3/edited.gguf; route verify --workdir r3  ->  rc 0, 'ok': false, risk CHECK_FAILED severity HIGH 'fingerprint_recomputes: no .jdewitt-claim.json sidecar ... nothing to compare', measured {codec_fidelity true, untouched_byte_identity true, fingerprint_recomputes false}, decision.recommended 'certify', next 'route certify'. Same edited file via 'verify --pristine base.gguf --edited r3/edited.gguf' -> rc 3, verdict 'unverifiable' = documented as 'Not a failure'. Cause: route gate writes candidates/F16.gguf.jdewitt-claim.json but route apply promotes the candidate to --out without carrying it (gguf-edit with the same delta does carry it and verifies green). failure shape: SILENT WRONG RESULT - the tool has exit 3 / nothing_to_compare for exactly this and does not use it on its own happy path; and it tells the agent to certify after a red verify.

---

## board #202 — 2026-12-08T19:03:31.924Z

FINDING 3/13 [MISLEADS] Full disk during gate is reported as CODEC_FLOOR and the advice re-hits ENOSPC. Simulated with a file-size limit (no root for a loopback fs): bash -c 'ulimit -f 2048; PYTHONPATH=master python3.14 -m jdewitt.cli route gate --workdir rlim' on a 128MB artifact -> rc 0, ok false, risks: CODEC_FLOOR(high) 'no attempted storage type cleared the floor over the full footprint; the artifact was not edited' AND OSError(high) 'F16: [Errno 27] File too large: big.gguf -> rlim/candidates/F16.gguf'. decision.recommended gate-retry, next 'gate --scale 0.5'; the four offered options are gate --scale 0.5 / --edit-type q6_k / plan --scale 0.5 / static. failure shape: SILENT WRONG RESULT - CODEC_FLOOR asserts a measurement that never happened (no type was measured, the candidate could not be written) and every recommended repair re-fails identically. Nothing says 'free disk space'.

---

## board #203 — 2026-12-08T19:03:36.470Z

FINDING 4/13 [MISLEADS] --layers is silently IGNORED whenever --delta-gguf supplies the direction, and out-of-range is accepted. For L in 9-9, 5-7, 0-0, 1-1, -1-3, 3-1, abc and no-flag: 'edit --gguf base.gguf --delta-gguf delta_all.gguf --apply --out X.gguf --layers $L' all rc 0 and ALL BYTE-IDENTICAL (sha256 14c236322c199b22c9fc4c2b89956b83ebbeb02579f505fb05f98934a134cecb on a 2-layer artifact that has no layer 9). The claim fingerprint records layers [0,1]; the requested range appears nowhere, with no warning and no risk. failure shape: SILENT WRONG RESULT - on a 64-layer 27GB model, --layers 20-24 (a user confining the edit to five layers) edits all 64 and says nothing. Contrast: --strength 0 is accepted too and writes a byte-identical artifact while reporting tensors_edited: 2 (the claim it writes says edited: 0), and --strength -1 silently inverts the ablation.

---

## board #204 — 2026-12-08T19:03:36.480Z

FINDING 6/13 [BARE TRACEBACK] One corrupted header byte kills gguf-inspect AND route survey. Repro: cp base.gguf bad/headflip.gguf; printf '\xff\xff\xff\xff' | dd of=bad/headflip.gguf bs=1 seek=20 conv=notrunc status=none; jdewitt gguf-inspect bad/headflip.gguf -> rc 1, empty stdout, stderr = Traceback ... gguf_reader.py:298 _build_fields ... IndexError: index 0 is out of bounds for axis 0 with size 0. Same traceback via 'route survey --gguf bad/headflip.gguf' (route.py:1689). This breaks the tool's own stated contract: 'Failures print {"error":{code,type,message,command}} ... never a traceback'. doctor on the same file says blocker ARTIFACT_NOT_GGUF 'header could not be parsed as GGUF' with next = gguf-inspect, i.e. the repair hint points at the crashing command. Also: kv_count=2^64-1 and tensor_count=2^31 both traceback the same way (no hang). failure shape: BARE TRACEBACK.

---

## board #205 — 2026-12-08T19:03:36.669Z

FINDING 7/13 [FRICTION] Truncation is reported as numpy internals, not as an artifact problem. 'gguf-inspect bad/tailtrunc.gguf' (last 1000 bytes removed, header intact) -> {"code":"INPUT_ERROR","message":"cannot reshape array of size 65036 into shape (256,256)","command":"gguf-inspect"} with no next/repair, no tensor name, no expected-vs-present byte count. Zero-byte file -> 'cannot mmap an empty file' (wrong mechanism - it is an empty file, not an mmap failure). The vocabulary already exists in the tree: 'gguf-edit --tensor' on a mis-shaped delta says 'delta for blk.0.ffn_down.weight has shape (512,256), tensor shape is (256,512)'. failure shape: TYPED REFUSAL with a code but no repair line and a message from numpy.

---

## board #206 — 2026-12-08T19:03:36.675Z

FINDING 5/13 [MISLEADS] doctor declares a TRUNCATED artifact clean. base.gguf is 1049088 bytes; head -c 5000 -> bad/trunc.gguf and truncate -s 900000 -> bad/midtrunc.gguf. 'jdewitt doctor --artifact bad/trunc.gguf' -> ok true, artifact {bytes: 5000, gguf_error: null}, warnings [], blockers [], blocker_count 0. Same for the 900000-byte fragment. An interrupted 27GB download is the most likely broken artifact a user has, the header-implied data size is computable from the header alone, and the preflight says fine. failure shape: SILENT WRONG RESULT. (Then gguf-inspect on it fails with a numpy message, see finding 7, and a header-garbled file is misdiagnosed as ARTIFACT_NOT_GGUF with next = the command that crashes, see finding 6.)

---

## board #207 — 2026-12-08T19:03:41.366Z

FINDING 8/13 [FRICTION] RECORDS_UNREADABLE never names the operand and blames torch for an empty file or a directory. ': > empty.pt; jdewitt route survey --gguf base.gguf --records empty.pt --workdir rz' and '... --records bad/dir.gguf' both give detail 'RecordsUnreadable: RECORDS_UNREADABLE: <memory>: the torch this interpreter imports is not a usable build (None); install the "fit" extra ...' - the path is reported as <memory> in both cases. (Here torch really is hollow so the torch sentence is also true, but the input is never named, so a user with three records files cannot tell which is broken.) failure shape: TYPED REFUSAL with a code and a repair line, wrong operand.

---

## board #208 — 2026-12-08T19:03:41.383Z

FINDING 10/13 [MISLEADS] bank-check certifies a bundle that bank-apply refuses - on the repo's own committed fixture at d1e4a29. F=/mnt/ssd/dev workspace/jdewitt-master/verification/space/fixtures; 'jdewitt bank-check --bank $F/bank --gguf $F/fixture-2layer-f16.gguf' -> rc 0, bundle {file: fixture-bank.tar, sha256: 095074f7..., verified: true}, refusal: null. 'jdewitt bank-apply --bank $F/bank --entry bankfixture/f00l01-fixture --gguf $F/fixture-2layer-f16.gguf --out /tmp/bankout.gguf' -> BUNDLE_REFUSED 'entry pins fixture-bank.tar but that bundle did not verify: bundle members [fixture-plan.json] do not match b70ablator-plan-bundle-v1'. Either bank-check's 'verified: true' means only 'digest matches' (then it is a misleading field name on the command a user runs to decide whether a bank is usable) or the committed fixture is stale/broken (note the format string is still b70ablator-* after the rename). Both commands need no torch, so this is reproducible today. failure shape: SILENT WRONG RESULT (two verdicts on the same bytes).

---

## board #209 — 2026-12-08T19:03:41.619Z

FINDING 9/13 [FRICTION] Ctrl-C during route gate/apply is an unhandled KeyboardInterrupt traceback. Repro with python: subprocess.Popen(['...','route','gate','--workdir','rsi2'], restore_signals=True); sleep 2; send_signal(SIGINT) -> rc -2, stdout empty, stderr 'Traceback ... route.py:1097 _gate -> agent.py:732 gguf_edit -> edit_tensors -> KeyboardInterrupt'. Nothing is damaged (candidates/ empty, no partial file, state still at plan) and the tool already has a CANCEL_REQUESTED code it does not use here. NOTE for anyone re-testing: bash sets SIGINT to SIG_IGN for background children with job control off, so 'cmd & sleep 2; kill -INT $!' looks like the tool ignoring Ctrl-C and running to completion - it does not; use the python repro above. failure shape: BARE TRACEBACK.

---

## board #209 — 2026-12-08T19:03:41.619Z

FINDINGS 11-13/13 [FRICTION/COSMETIC]. (11) route apply --in-place consumes the gated candidate (it renames candidates/F16.gguf onto the artifact), so a SECOND in-place apply on the same workdir refuses ROUTE_STALE 'the gated candidate changed or disappeared; re-run gate'; out-of-place apply keeps its candidate and is re-runnable. Non-idempotent in-place costs a full re-gate (8s on 128MB, hours on 27GB). (12) --strength 0 writes a byte-identical artifact while reporting tensors_edited: 2 (the claim it writes says edited: 0); --strength -1 silently inverts an ablation into an addition; no range check, though the analogous Ablagent alpha has ALPHA_OUT_OF_RANGE. (13) hygiene: FILE_NOT_FOUND for a missing OUTPUT dir while OUT_DIRECTORY_MISSING exists; INVALID_JSON for a truncated route.json never names the file; triple-prefixed codes; --workdir pointing at a file gives FILE_EXISTS from mkdir.

---

## board #210 — 2026-12-08T19:03:45.684Z

DOGFOOD-ABUSE: what I could NOT break (do not 'fix' these). (a) Interruption never leaves a partial artifact: SIGKILL at 0.4/0.8/1.2/1.6/1.9s during route apply on a 128MB artifact -> output absent or complete-and-byte-correct, never partial; at 1/3/5s during route gate -> candidates/ empty or complete, and a re-run recomputes rather than trusting residue (temp+rename holds). (b) In-place is safe: 6 SIGKILL points during 'route apply --in-place' left the input byte-identical to pristine every time, no leftover temp. (c) Stale evidence is caught three ways: artifact moved behind the state -> ROUTE_STALE 'artifact changed since the gate; re-run survey/plan/gate'; one byte flipped in the gated candidate -> ROUTE_STALE 'gated candidate changed or disappeared'; gate record deleted but steps_done kept -> ROUTE_ORDER. Even with a FORGED candidate sha in route.json, the extra changed tensor surfaces in route verify as untouched_bytes_identical: false with the tensor named. (d) A symlinked --out that points back at the --in resolves realpath and refuses INPUT_ERROR 'out_path must differ from in_path'; input sha unchanged. (e) Hostile paths all work: 'dir with space/', unicode (ünïcodé-модель), a 180-char component, output through a symlinked dir, symlinked GGUF input; read-only dir -> PERMISSION_DENIED naming the path. (f) Concurrency: two simultaneous route apply on one workdir both rc 0 with correct outputs; gate+apply 1s apart also fine, no corruption. (g) EXTRA_MISSING is the bar the rest should meet: export-vllm without safetensors -> code + package + 'install jdewitt[export]' + 'Nothing was loaded, nothing was written'.

---

