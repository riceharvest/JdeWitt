# jdewitt — draft release note for the next cut

**Status: draft. This is not a tag, it names no version, and it must not be uploaded or
tagged as it stands.** `pyproject.toml` and `jdewitt/__init__.py` still say `0.2.0`. Fill the
version in, follow "To cut this" at the bottom, and delete this paragraph.

**`0.2.0` is published and immutable** (PyPI, 2026-12-08T18:31Z, from the maintainer host,
unsigned — see `docs/releases/v0.2.0/RELEASE-NOTES.md`). Two consequences for this cut:
the next version is a *new* version, never a re-upload of `0.2.0`; and `v0.2.0` keeps meaning
exactly the bytes the index serves, which is the assumption `scripts/release_package.py
--check` already makes when it resolves that directory's evidence index at its tag.

Why a file and not a directory: `scripts/evidence_map.py` reads every
`docs/releases/<directory>/*.md` as a claim about the tag `<directory>`, resolved with
`git show <tag>:verification/releases/matrix.json`. A draft directory would therefore be an
unresolvable tag and would fail the count gate on every run, which is a real check and not
something to route around. `docs/releases/UNRELEASED.md` is outside that glob.

## What changed since `v0.2.0`

Measured range: `v0.2.0` (`0732bee`) → `f30f5dd`, 92 commits. Every line below names the
commit that carries the change; `git log --oneline 0732bee..<cut>` reproduces the list.

### Reproduction and evidence identity

- `d630f94` — the 27B arm's matrix status becomes `failed(reproduction)`.
- `8c3053a` — the record is rewritten as **host dependence**, not a broken recipe: the arm
  reproduces `d8e1a689` on the producing host under two independent control sets and differs
  on a rented box by float reduction order in the per-target projection
  (`verification/releases/qwen38-27b/reproduction.json`, `schema_version` 2).
- `7fa36e2` — the matrix records that verdict at its source and the table is re-rendered.
- `8742fe4`, `1dd53ff`, `e533489`, `0435067` — the zoo, the status table and the release
  check all say "clean-host scope", and the board numbers are scoped to the artifact digest
  they were measured on.
- `2dcd5ab` — an edit record must name its inputs, its base and the bytes it wrote.
- `b2bdcaa`, `fcf4a74` — a digest in a page is a claim about a named commit, verified with
  `git cat-file`; gitignored artifacts stop being false failures.
- `130f795`, `5f8b567` — pages recomputed against the commit they quote, with a gate on it.

### The gate set as one table

- `8549312` — `scripts/gate_all.py`: one table, the exit code each gate may return, and
  which of them is green, so a red gate is a regression and not a state of the world.
- `0114526` — the docs point at that table instead of restating it in sixteen files.
- `f30f5dd` — `absence_audit` joins the table: a claim of absence is compared to the
  package's exports.
- `d9235fc`, `e1ce346`, `9baa9f0` — a doc that restates a stale matrix count now fails;
  `bd30ee1` counts each parenthesised status on its own so a correct doc is not called
  stale.
- `19a6178` — release records are resolved at their own tag, not against HEAD.
- `568f9ed`, `c981998` — the status page resolves the commit it names.

### Packaging and the release check

- `5c6a669`, `db8f6a1`, `c33b8d3` — `release_package.py --check` resolves the evidence index
  against the tag the directory names; `--against head` is the opt-in comparison.
- `010644c`, `52a47ed`, `54cc82e` — artifact digests are cached (`cached_sha256`,
  `--force-rehash`), so the reproduction audit stops re-reading 33 GB cold.
- `02ab82c`, `a3c8fe8`, `1c3f881`, `2aa460e` — the README is run verbatim: every fenced
  command executed as written, and the ones that need a server, a GPU or your own files are
  marked instead of looking runnable. `capture` carries the `--ctx-size 4096` the CLI
  requires (`jdewitt/cli.py`, `route.py:696`, `board.py`, `certify.PINNED_CERT`,
  `bench_suite.py`).
- `7d05d51` — the `v0.1.0` evidence index is restored to the digests that tag carries.

### Measured work

- GPU: `22a59b7` wave-1 rail proof on a rented 4090; `c449314` 888 MB byte-exact transport;
  `c21e331` transport-and-certify (the patch reassembled to the certified digest on a box
  that is not this host); `d5b8807` base-control wave, which is what attributed the 27B
  capability collapse (maths 179 of 180 on the base, 0 of 180 on the arm).
- `639f06b`, `8a800bd` — the twelve-row method lab, measured on the planted fixture on CPU.
- `da79b94`, `60fc213` — every bench digest names the tracked file that carries it.
- `cc2d1ca`, `9ddac56` — the first board that satisfies the current contract, re-rendered.

### Inferred, not measured

- The 27B reproduction difference is **host-dependent**: measured and committed are the
  producing-host cosine, `f5717e36` from a clean host under identical code, inputs and
  flags, and that box's own cosine shift in its `timeline.log`. What is **inferred** is the
  mechanism's name — float reduction order in the per-target projection. Neither host's CPU
  model or BLAS build is recorded anywhere in the clone, so ISA, BLAS kernel selection and
  thread geometry cannot be separated. Write "consistent with reduction order", not "the
  mechanism is".
- `6537a57` (`runbook/W3-DIAGNOSIS.md`) and the thread-count control it reports
  (`ddf4858d` at 11 threads, `d3190e4`) are doc-only: the numbers exist as a hand-written
  table in that markdown, and the apply records were deleted after their digests were
  recorded. It is listed here rather than under measured work for that reason.

## What the cut must state

- The release matrix, quoted from `verification/releases/matrix.json` (its `counts` block) or
  from `docs/EVIDENCE-TABLE.md`. Do not restate the counts by hand: `scripts/evidence_map.py`
  fails a doc whose restated count disagrees with the artifact.
- **No lineage is certified.** The 27B arm is `failed(reproduction)` and host-dependent, which
  is not a removal failure and not "cannot be rebuilt" — both of those framings were retracted
  at `8c3053a` and `1dd53ff`.
- The artifacts are new bytes. `0.2.0`'s wheel is frozen at tag `v0.2.0` (`0732bee`); the
  sdist and wheel for the next cut must be rebuilt from the cut commit and their digests
  recorded in a fresh `SHA256SUMS` and `EVIDENCE-INDEX.md`, not copied forward.
- The index history: `0.2.0` was published on 2026-12-08 from the maintainer host, unsigned,
  and is immutable. If this cut is not uploaded (no token, no decision), say so in the notes
  rather than implying a published history that does not exist; if it is uploaded, record the
  upload time, the host it ran from, and that no signature exists yet.
- **The PyPI listing must not repeat `0.2.0`'s "not published" text.** The 0.2.0 long
  description still says `pip install jdewitt` does not work and points at a
  `docs/releases/…whl` path only a clone has (dogfood F24). That text is frozen with the
  published artifact and cannot be edited; the fix is the next release's description, which
  must open with the install line, name the index as live, and carry the wheel's own digests
  rather than a repo-relative path. Check it by pasting the rendered description into a clean
  venv before uploading, not after.

## To cut this

```sh
# 1. version, in both places
#    pyproject.toml: version = "<version>"   jdewitt/__init__.py: __version__
#    pyproject.toml: Changelog URL -> docs/releases/v<version>/RELEASE-NOTES.md
# 2. move this file into place and fill the heading
mkdir -p docs/releases/v<version>
git mv docs/releases/UNRELEASED.md docs/releases/v<version>/RELEASE-NOTES.md
# 3. build, checksum, index, prove the install (never uploads)
python3 scripts/release_package.py
# 4. the gate table, all green or an explained tolerated code
python3 scripts/gate_all.py --extended
# 5. commit, then the tag and the push the user has to authorise
git tag -a v<version> -m "jdewitt <version>"
git push origin parity/phase8 v<version>
# 6. upload, only after the token exists, and only the version being cut
cd docs/releases/v<version>
UV_PUBLISH_TOKEN=pypi-… uv publish --username __token__ \
  --check-url https://pypi.org/simple/ jdewitt-<version>-py3-none-any.whl jdewitt-<version>.tar.gz
```
