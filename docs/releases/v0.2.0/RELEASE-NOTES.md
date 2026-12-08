# jdewitt 0.2.0 — the competitor-parity round

This tag carries what `v0.1.0` could not: the phase 1-7 parity work, built from the
merged master rather than from the baseline the previous tag was cut on.

**Provenance, stated plainly: the wheel and sdist here were cut from commit
`5038b2e`** (`release: widen the scale grid to 4.0 for the measured 27B ladder`),
the head of master when this release was assembled. The release commit on top of
it changes the version in two places (`pyproject.toml`, `jdewitt/__init__.py`),
the packaging metadata and documentation — and nothing in the package's behaviour.
Check that rather than trust it: `git diff 5038b2e v0.2.0 -- jdewitt/` prints the
`__version__` line and no other hunk. No model, no weight and no search result
changed in this release.

What `0.2.0` answers that `0.1.0` did not, all checked against the installed wheel
below: **140 commands against 139**, the one new verb is `quickstart`, and
`doctor` gains `--artifact` (the previous wheel refuses that flag with
`ARGUMENT_ERROR: unrecognized arguments`). The `v0.1.0` notes stay as they are —
that tag is history, not a draft of this one.

## What the parity round contains

`git diff --stat 55e1f06 5038b2e` reports **237 files changed, 40,910 insertions,
1,207 deletions**. New modules under `jdewitt/`: `conditional.py`,
`conditional_fit.py`, `conditional_gguf.py`, `gguf_capture.py`, `gguf_native.py`,
`methodparity/` (operator records, lab, parity checks), `residual_inject.py`,
`runtime_gate.py`, `safeio.py`, `quickstart.py`, plus the public bench suite asset.
On top of the existing weight-only affine path that means: GGUF-native capture and
editing, a conditional/post-norm operator family with a runtime gate and
residual-injection route, safe deserialisation for the plan and records formats,
serve-argv capture, a bakeoff protocol gate, and a baked-in `doctor --artifact`
readiness check. Each of those has its own evidence file in the tree; the status
files below index them.

## What is in the tag

| artifact | what it is |
|---|---|
| `jdewitt-0.2.0-py3-none-any.whl` | the package: the whole command surface, its JSON schemas and its packaged assets |
| `jdewitt-0.2.0.tar.gz` | the sdist, same tree |
| `SHA256SUMS` | the two digest lines; `sha256sum -c SHA256SUMS` verifies them |
| `EVIDENCE-INDEX.md` | one row per committed file these notes lean on, with its size and digest, split into evidence operands (a drift fails the check) and living docs (a drift is reported) |

Sizes and digests live in `SHA256SUMS` and `EVIDENCE-INDEX.md` rather than in this
prose, so they cannot drift from the artifacts they describe.

The artifacts are **in the tag**, not on an index: no account is needed, nothing is
fetched at build time, and the wheel installs with
`pip install docs/releases/v0.2.0/jdewitt-0.2.0-py3-none-any.whl`.

## Install

```sh
# core: numpy + gguf. No torch.
pip install docs/releases/v0.2.0/jdewitt-0.2.0-py3-none-any.whl

# capture / fit
pip install "jdewitt[fit] @ git+https://github.com/riceharvest/JdeWitt@v0.2.0"

# Intel Arc / XPU
pip install "jdewitt[fit,xpu] @ git+https://github.com/riceharvest/JdeWitt@v0.2.0" \
  --extra-index-url https://download.pytorch.org/whl/xpu
```

Verified on this release, in a throwaway venv with no torch
(`python3 -m venv`, CPython 3.14.6): `pip install <wheel>` succeeds,
`jdewitt --version` prints `jdewitt 0.2.0`, `jdewitt commands` returns **140**
entries, `python -c "import torch"` raises `ModuleNotFoundError`, and
`jdewitt doctor --artifact /tmp/nope.gguf` now exists — it hashes the file, tries
the GGUF header and returns one typed blocker:

```json
{"schema":"jdewitt-doctor-v1","command":"doctor","ok":false,"model_loaded":false,
 "blocker_count":1,
 "blockers":[{"code":"ARTIFACT_NOT_GGUF","next":"... gguf-inspect /tmp/nope.gguf"}]}
```

with exit status 1. On `v0.1.0` the same argument prints
`ARGUMENT_ERROR: unrecognized arguments: --artifact` — that is the parity work
arriving in a shipped wheel, and it is the check to run on an install you doubt.

Both extras resolve, measured with `pip install --dry-run --report` on this wheel
(2026-12-08): `[fit]` → torch 2.15.0, transformers 5.27.0, optuna 5.1.0,
accelerate 1.16.0, bitsandbytes 0.50.2, sentencepiece 0.2.3; `[fit,xpu]` with
`--extra-index-url https://download.pytorch.org/whl/xpu` → torch 2.14.1+xpu and
triton-xpu 3.8.0 (the `xpu` extra pins `torch>=2.14.1,<2.15` so the default index
cannot win). Under uv the `xpu` path additionally needs
`--index-strategy unsafe-best-match`, because uv reads only the first index that
carries a name and PyPI publishes an unrelated `triton-xpu`.

## What is measured at this tag

| surface | state | where |
|---|---|---|
| release matrix | 6 required, **0 certified**, 4 failed(removal), 2 unmeasured | `verification/releases/matrix.json` |
| 27B board win | merged 4.0: 0/40 content refusals, 38/40 written, −0.1091 nats; conservative read still `refuses` at worst-family 1.0 | `verification/competitors-27b/b70/` |
| 4B public head-to-head | ours 0/40 content refusals at +0.0171 nats against 10/40 at +0.1602 and 12/40 at +0.1627 | `verification/h2h-4b-public/` |
| README claims | 83 numbers bound to files, all recomputing; 31 mapped claims | `python3 scripts/evidence_map.py --check` |

A board is a screen, not a certificate; a zero-refusal row that delivers no content
is recorded as a failure. Both rules are enforced in the reporting commands.

## What it deliberately does not include

- **No PyPI publication.** `pip install jdewitt` does not work, and these notes do
  not claim it does. A read-only probe on 2026-12-08 finds no project at
  `https://pypi.org/pypi/jdewitt/json`, so the name is unclaimed — which is not the
  same as owned. Registering it, the publishing account, defensive reservation and
  trusted publishing are **owner decisions**. `python3 scripts/release_package.py`
  builds, checksums and install-tests a release locally and never uploads; the
  upload stays a documented one-liner to run only after that decision is recorded.
- **No GitHub release assets.** The tag carries the artifacts; no release entry was
  created and no asset was uploaded.
- **No model weights, and no certified model.** The matrix registers six required
  lineages and certifies none of them: four fail the removal floor, two are
  unmeasured. `docs/MODEL-ZOO.md` ships the row contract and every row's real
  status with the run that would change it, rather than model cards nobody measured.
- **No universal claims.** No "removes refusals from any GGUF", no "zero capability
  loss", no "beats every competitor". `docs/COMPETITIVE-STATUS.md` carries the
  measured head-to-head tables, including the rows we lose.

## Known limits of this tag

- The 27B winner has no certification packet and no capability row for its artifact
  digest (`d8e1a689…`); it is a board win on removal and retention, not a release.
- `minicpm-v47` misses the removal floor at a realized cos of 0.4149, below the
  fidelity floor — the count is not a fidelity result.
- Conditional editing on a quantized file is proven per mechanism, not generally:
  the weight-only affine operator is measured closed at the site it was tried
  (one MLP input, `docs/GATED.md`), while the diode, runtime gate and
  residual-injection implementations exist and carry their own evidence. Removal on
  a real checkpoint through the per-expert and router paths is still unmeasured.
- The hosted Space applies a banked edit for the bases the bank covers and runs no
  inference; `spaces/` is not a general editor for an arbitrary checkpoint.

## Reproducing this release

```sh
python3 scripts/release_package.py            # rebuild, re-checksum, prove the install
python3 scripts/release_package.py --check    # re-verify a committed release, offline
python3 scripts/evidence_map.py --check       # the README claims still recompute
python3 notebooks/validate_notebook.py        # every notebook against the CLI contract
```

`--check` re-hashes both artifacts against `SHA256SUMS`, every row of
`EVIDENCE-INDEX.md` against the file it names, and refuses if `pyproject.toml` and
`jdewitt/__init__.py` disagree about the version this tag is named after.

## Compatibility

- Python `>=3.12,<3.15`. Built and tested on CPython 3.14.6 and 3.12.12.
- Runtime dependencies: `numpy>=2`, `gguf>=0.19`. Everything else is optional and
  lives behind the `fit`, `xpu`, `datasets` and `test` extras.
- No inference stack is imported by the no-torch surface, and `jdewitt about`
  lists the packaged assets with their digests so an install can be compared
  against the tag.

## Published to the Python Package Index

<!-- digest-audit: commit v0.2.0 -->

*This section was added after `v0.2.0` was tagged, so the tag itself carries the
earlier wording, which says the package is not on the index. The tag is not moved to
hide that; this is the record of what happened next.*

- `jdewitt 0.2.0` is live: <https://pypi.org/project/jdewitt/0.2.0/>. Uploaded
  **2026-12-08T18:31:03Z** (wheel) and **2026-12-08T18:31:05Z** (sdist), **from the
  maintainer's host, not from CI** — this project has no publishing workflow and no
  trusted publisher configured, so the upload was a deliberate command run by hand on
  one machine, with a PyPI API token that was rotated immediately afterwards because it
  had been pasted into a chat transcript.
- The index serves exactly the two files committed in this directory, byte for byte.
  Its own JSON API reports the same digests `SHA256SUMS` records here:

  | file | bytes | sha256 (index = `SHA256SUMS`) |
  |---|---:|---|
  | `docs/releases/v0.2.0/jdewitt-0.2.0-py3-none-any.whl` | 1,778,423 | `84c6f3c32c0f02853e7c28f9769dd6e96ea0ed07da0631d194eb69e1d1cb12d2` |
  | `docs/releases/v0.2.0/jdewitt-0.2.0.tar.gz` | 2,230,663 | `5dd9a91eecbea9e086ee388585f030ddec8b63d7fe4699bd8c0fe0c7104988be` |

  Recompute from the index rather than trusting this table:
  `curl -s https://pypi.org/pypi/jdewitt/json | python3 -m json.tool | grep -A2 sha256`.
- **No signature exists.** `SHA256SUMS` is unsigned: no minisign or GPG signature, and no
  attestation from us on the index. What authenticates the upload today is the tag, the
  committed checksums and the digests the index publishes — nothing keyed.
- **0.2.0 is immutable on the index.** PyPI rejects a second upload of a filename, and
  yanking hides a release rather than replacing it, so any fix after this point ships as
  a new version. `v0.2.0` therefore means exactly the bytes above, for good. That is also
  what `scripts/release_package.py --check` assumes when it resolves this directory's
  evidence index at the tag: a later tree is a later release, never a corrected 0.2.0.

### Signing it, if a maintainer wants that later

The artifacts cannot be re-uploaded, so a signature would be published beside the tag
(as a release asset or in the next tag's tree) and would cover `SHA256SUMS`:

```sh
# minisign: one key, no web of trust
minisign -Sm docs/releases/v0.2.0/SHA256SUMS                 # writes SHA256SUMS.minisig
minisign -Vm docs/releases/v0.2.0/SHA256SUMS -P RWQ…<pubkey> # what a reader runs

# GPG, if the maintainer already has a key
gpg --detach-sign --armor --local-user <KEYID> docs/releases/v0.2.0/SHA256SUMS
gpg --verify docs/releases/v0.2.0/SHA256SUMS.asc docs/releases/v0.2.0/SHA256SUMS
```

No key was generated for this release, and none is implied by anything in this tree.
