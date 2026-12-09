# What `edit --apply` reads and writes, and what it does not have to

A defect report said `edit --apply` is a full-footprint scan: "685 MB processed in 16
minutes, 0.7 MB/s, roughly 13 hours on a 34.8 GB artifact to apply an edit that touches 24
tensors". This is the measurement that came out of it, the line that makes it true, and the
delegation that removes it without changing a byte of the edit.

CPU only. No model loaded, no GPU, no rentals. One artifact, one edit, timed on both paths
as master's code and this branch's code, back to back in the same minutes.

## 1. The measurement, first

Artifact `/mnt/ssd/hermes/models/q3-4b-base-q8.gguf`, **4,280,403,488 B**, Q8_0, 398
tensors. The edit: `--axes verification/rdo-variants/rdo-4b-kl0.1.pt --layers 9-32
--kinds attn --scale 1.0 --edit-type q8_0`, i.e. **24 tensors, `blk.9..32.attn_output`,
267,386,880 edited bytes** — the same footprint the shipped `q3-4b-rdokl` arm carries.

| run | wall clock | peak RSS | written |
|---|---|---|---|
| `--apply --out`, copy path (master) | **66.62 s** | **4.84 GiB** | 4.28 GB + 0.27 GB sidecar |
| `--apply --out`, bounded path (branch) | **37.93 s** | **1.84 GiB** | 4.28 GB copy + 0.27 GB sidecar |
| `--apply --in-place`, copy path (master) | **91.78 s** | **8.32 GiB** | **8.56 GB** |
| `--apply --in-place`, bounded path (branch) | **53.55 s** | **1.82 GiB** | **0.53 GB** |

(Master's figures were taken by `git stash push jdewitt/edit.py`, running the same command,
then popping — not by reasoning about the code. `/usr/bin/time -f "%e s %M KiB"`.)

**The rate does not reproduce.** 4.28 GB in 66.62 s is **64 MB/s**, not 0.7 MB/s, on a
box with 62 GB of RAM and an SSD. The 0.7 MB/s / 16-minute figure is about the host: the
same code on a network volume, or on a host whose RAM cannot hold what this writer buffers,
produces exactly that shape. `edit --apply --out` needed **4.84 GiB resident to edit 267 MB
of a 4.28 GB file** — 1.13x the artifact — so on a host with less free RAM than that the
kernel pages and the write crawls. That is a property of the code, not of the host, and it
is why the number is not reproducible while the defect is real:

* the copy path reads **every** tensor's bytes into a dict before it writes the first byte
  (`jdewitt/ggufwrite.py:194-212`, `write_container`: `entries.append({... 'payload': payload})`),
  so peak RSS tracks artifact size, and a 34.8 GB artifact would need ~40 GB resident;
* `--in-place` additionally writes a **whole-file** revert sidecar
  (`ggufio.save_whole_file_revert`), so it writes 2x the artifact;
* the ladder then re-reads the shipped tensors to gate them.

So: the magnitude is the reporter's host, the shape is ours. Confirmed in kind, refuted in
rate, and the part that decides whether a 34.8 GB edit is possible at all — resident memory
— reproduces exactly.

## 2. Where the time goes

`cProfile` on the real file, copy path, 112.85 s profiled:

| term | cost | where |
|---|---|---|
| `GGUFReader.__init__`, 5 calls | **48.99 s** | `_build_fields`/`_get_str`: 1.5M Python string reads of the tokenizer arrays. Metadata, not data |
| `rewrite_with_edits` (the write) | **41.20 s** | reads all payloads into RAM, writes a new container |
| `compare_edit` (the gate) | **32.24 s** | of which `load()` 24.9 s over 48 tensors, and two more `GGUFReader`s |
| plan/preview (`_axes_edits`) | 20.36 s | `open_reader` 9.6 s + `preview_edit` 9.7 s |
| `file_digest` (record identity) | 6.94 s | whole-file sha256, twice |

The full-footprint scan is the second row: **`rewrite_with_edits` -> `write_container`**. It
is not a digest, not dequantization, and not the round-trip machinery. On this box one
sequential copy of the same file is 1.5 s, so the write is not I/O-bound here either — it is
`write_container`'s read-everything-into-RAM design plus `verify_untouched`'s read-back of
both files.

The first row is the one I did not expect: **56 s of a 84 s bounded-path run is gguf-py
parsing the artifact's metadata six times** (plan, `gguf_weight_shapes` twice, the writer,
`compare_edit` twice). It is O(header) and O(vocab), not O(file), which is why it never
appears in a "MB/s" number — and why removing the file copy alone does not make the command
13 hours faster on a host where the copy is not the cost.

## 3. `gguf-stream-edit` is not the answer, and the repo already had the answer

The bounded writer exists twice in this repository:

* `jdewitt.stream` — `gguf-stream-edit`: hard RSS cap, journal, resume, byte-exact
  `gguf-stream-revert`. **It measures no fidelity at all.** Its in-place model also leaves
  nothing for a fidelity check to compare against: after the patch the pre-edit bytes live
  only inside its own tile log, which is not a GGUF, so `compare_edit` cannot read a source.
* `jdewitt.ggufio.project_tensors_inplace` — the writer `edit --apply --moe-axes` already
  uses. Patches only the planned tensors' block ranges, measures `--min-cos` per tensor on
  the bytes it just requantized, rolls the whole patch back from its pre-write log when a
  tensor misses, and records a per-tensor read-back proof.

Delegating to the stream writer would have meant dropping the codec-floor gate `edit`
promises, or writing a temp copy to gate against — the whole-file write the change exists to
remove. Measured on the 4.28 GB artifact, same 24-tensor edit: **42.4 s** for the stream
writer, **30.7 s** for `project_tensors_inplace`, and **24/24 byte-identical tensors for
both**. The delegation goes to `project_tensors_inplace` for the gate, and the stream writer
keeps its own verb.

## 4. When it delegates, and when it must not

`_bounded_transport` answers one question about the **request**: does every edited tensor
keep the type it is stored in? A type change moves every following byte by definition, so a
whole-file rewrite is the right answer there and stays. It also declines when the request
carries an operand defined over a whole tensor's re-encode — a rounding policy
(`--round-error-diffuse`), `--repair`, or a projection mode.

Declined, the copy path runs unchanged. `--edit-type auto` is declined by name: the ladder
picks the storage type, so which bytes ship is a decision the gate has not made yet.

## 5. The acceptance test

The fast path has to reproduce the shipped signature, not merely run.

* footprint: **24 tensors, `attn_output` only, layers 9-32** — the shipped
  `q3-4b-rdokl` footprint, which I re-derived from the arm's bytes rather than took on
  report: it differs from the base in exactly those 24 tensors, Q8_0 -> Q8_0.
* edited bytes: **24/24 byte-identical** to the copy path — on the fixture (31/31) and on
  the real artifact, for all three writers (copy, stream, patch). Identical bytes is the
  claim band membership cannot make.
* `rel_rms` against the base over those 24: min **0.0204**, median **0.0222**, max
  **0.0250** — the number the other lane reported for its own fast path, independently.
* The shipped arm's own spread, measured over its own 24 tensors: min **0.0212**, median
  **0.0232**, max **0.0251**. Those are **one arm's min/median/max**, not three arms. A
  median of 0.0222 sits inside that spread, so band membership cannot distinguish "the same
  edit" from "a slightly weaker one" — which is why byte-identity, not the band, is the
  acceptance criterion here.
* The two paths do **not** produce the same file: the copy path re-lays the container and
  embeds `jdewitt.fingerprint`, the patch path keeps the base's layout byte for byte. Same
  edited tensors, different container. That is stated in the report as `transport`.

## 6. Provenance

A range patch cannot append a metadata key (it moves every tensor offset and invalidates the
revert log that undoes it). So the fingerprint travels in `<edited>.jdewitt-claim.json`, the
sidecar `verify` already reads second — written from the blocks the writer moved and read
back, bound to the same two digests, and recomputed field by field when anyone runs
`verify --edited`. `verify` on a patched artifact exits **0** (4/4 claimed fields
recomputed, 0 mismatched); on a *slow* copy-path `--out` artifact it also exits 0, by way of
the metadata fingerprint it can embed. Neither path is verified by trust.

`gguf-revert` on the in-place patched artifact restores it byte-exactly to
`67db5ebe21965b6b…`, the digest the released arm's `spec.json` publishes as the base.

The whole-file digests the record needs are the writer's own: it hashed the artifact before
and after patching, and the record reuses those rather than reading 4.28 GB twice more.

## 7. Gates

Measured on this branch at the commit below, quoted with every non-green row and its rc:

* `ruff check jdewitt scripts` — rc **0**, "All checks passed!"
* `python3 scripts/evidence_map.py --check` — rc **0**, findings 0, claims 31, 83 numbers
  checked
* `python3 scripts/digest_audit.py` — rc **0**, 19 pages verified, 0 failures
* `/mnt/ssd/b70-venv/bin/python scripts/gate_all.py --fast` — **13/14 green, 1 declared
  non-green, 0 regressions, exit 2**. The declared row is `assemble_packet_check` **rc 3**,
  "No packet may be assembled for a withdrawn arm" — the same row and rc as master. Nothing
  else non-green. 7 core rows are not run by `--fast` (`study_flow`, `job_parser_diff`,
  `job_import_graph`, `behavioral_smoke`, `pytest_ratchet`, `readme_verbatim`,
  `release_repro_audit`), and an unrun gate is not a green gate.
* `scripts/pytest_ratchet.py` — rc **0**: 75 failed, 8 errors, 2904 passed, 2993 collected,
  identical to the baseline, at or under the ratchet of 83. Five of those known failures are
  in `tests/test_cli_honesty.py` and fail with `EXTRA_MISSING: gguf is not importable in this
  interpreter`: their subprocesses do not see the overlay `PYTHONPATH`. Checked against
  master's own `edit.py` (083c37a) — same five, same message — so they are environmental and
  not this change.

**Committed numbers and digests that move: none.** No registry YAML, no
`assets/layouts.json`, no test file, no generated doc, no release record, and no fixture. The
shipped arms' `.gguf` files and their published digests are untouched.

## 8. Left undone, and why

* **`write_container` itself still buffers the whole file.** A type-changing edit needs a new
  container, so it keeps the copy path; making *that* stream (write header, then copy payloads
  tile by tile) would cut its RSS without touching its bytes, and it is the naturally next
  fix. Out of scope here: it changes what a type-changing apply allocates, and this round is
  about the transport for an edit that does not need a new container.
* **`gguf_weight_shapes` opens the reader twice and `compare_edit` once per artifact.** With
  six `GGUFReader` constructions at ~9.3 s each on this artifact, that is the largest single
  term left in a bounded run. It is a metadata-parse defect, not a footprint defect, and it
  is shared with the plan phase, so it belongs to its own measurement.
* **No `--transport` flag.** The decision is about the request, so it is made from the
  request; a flag would let a caller ask for the 8.56 GB in-place write on purpose, which
  nobody needs.
* **No new tests.** The evidence is the paired A/B on the real artifact, byte comparison of
  all 24 edited tensors across three writers, `verify` and `gguf-revert` on the patched
  artifact, and the repo's own gate scripts.
