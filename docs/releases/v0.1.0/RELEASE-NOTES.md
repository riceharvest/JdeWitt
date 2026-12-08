# jdewitt 0.1.0 — first tagged release

This tag exists so a stranger has something stable to install, checksum and quote.

**Provenance, stated plainly: the wheel and sdist here were cut from commit
`55e1f06`** (`27b: the merged 4.0 arm clears the board on the B70`), the baseline
this release is named after — **not** from the branch head that carries the
phase 1-7 parity work. What is in them is master's CLI exactly as it stood at
`55e1f06`, plus one packaging lane: pyproject metadata a real install needs, a
local release builder, a model-zoo contract, an end-to-end notebook, a read-back
panel on the hosted Space, and one current status source. No model, no weight and
no search result changed in this release.

Concretely, this wheel **does not contain the parity work**: no parser/handler
repair, no safe-deserialisation change, no plan-bundle path validation, no
serve-argv capture, no bakeoff protocol gate, no conditional/post-norm or
GGUF-native work, no benchmark work. It answers **139 commands**, and it is checked against the
installed wheel rather than assumed: in the released venv
`jdewitt doctor --artifact foo.gguf` returns `ARGUMENT_ERROR: unrecognized
arguments: --artifact foo.gguf`. (The verb `doctor` exists here — it is the XPU
kernel check; the `--artifact` flag arrives with the parity work.) Anything
added after this commit is not in this wheel, and that is the gap this paragraph
describes, not a defect in it. Do not read this tag as a description of the
parity branch: install it for the package skeleton, and cite the branch for
phases 1-7.

*This provenance paragraph was written after `v0.1.0` was pushed, so the tag
itself carries the earlier wording. The tag is not moved to hide that; the next
release carries it natively.*

## What is in the tag

| artifact | what it is |
|---|---|
| `jdewitt-0.1.0-py3-none-any.whl` | the package: the whole command surface, its JSON schemas and its packaged assets |
| `jdewitt-0.1.0.tar.gz` | the sdist, same tree |
| `SHA256SUMS` | the two digest lines; `sha256sum -c SHA256SUMS` verifies them |
| `EVIDENCE-INDEX.md` | one row per committed file these notes lean on, with its size and digest |

Sizes and digests live in `SHA256SUMS` and `EVIDENCE-INDEX.md` rather than in this
prose, so they cannot drift from the artifacts they describe.

The artifacts are **in the tag**, not on an index: no account is needed, nothing is
fetched at build time, and the wheel installs with
`pip install docs/releases/v0.1.0/jdewitt-0.1.0-py3-none-any.whl`.

## Install

```sh
# core: numpy + gguf. No torch.
pip install docs/releases/v0.1.0/jdewitt-0.1.0-py3-none-any.whl

# capture / fit / plan-bundle paths
pip install "jdewitt[fit] @ git+https://github.com/riceharvest/JdeWitt@v0.1.0"

# Intel Arc / XPU
pip install "jdewitt[fit,xpu] @ git+https://github.com/riceharvest/JdeWitt@v0.1.0" \
  --extra-index-url https://download.pytorch.org/whl/xpu
```

Verified on this release, in a throwaway venv with no torch:
`pip install <wheel>` → `jdewitt commands` returns the full manifest,
`jdewitt about` reports the version and every packaged asset, `jdewitt --version`
exits 0, and `python -c "import torch"` fails. The extras resolve by metadata:
`fit` → torch 2.15.0 / transformers 5.27.0 / optuna 5.1.0, and `xpu` →
torch 2.14.1+xpu with triton-xpu 3.8.0 from pytorch's index.

## What it deliberately does not include

- **No PyPI publication.** `pip install jdewitt` does not work, and these notes do
  not claim it does. A read-only probe on 2026-12-08 returns 404 for
  `https://pypi.org/pypi/jdewitt/json`, so the name is unclaimed — which is not the
  same as owned. Reserved-name policy, the publishing account, whether to reserve
  the name defensively and whether to use a trusted publisher are **owner
  decisions**. `python scripts/release_package.py` builds, checksums and
  install-tests a release locally and never uploads; the upload itself stays a
  documented one-liner to run only after that decision is recorded.
- **No GitHub release assets.** The tag carries the artifacts; no release was
  created and no asset was uploaded.
- **No model weights, and no certified model.** The release matrix holds 5
  registered lineages **at this tag** (the baseline `55e1f06`; the matrix has since
  promoted a sixth, so read `verification/releases/matrix.json` for the current counts):
  **0 certified**, 4 failed on removal, 1 unmeasured.
  `docs/MODEL-ZOO.md` ships the row contract and every row's real status with the
  run that would change it, rather than five model cards nobody measured.
- **No universal claims.** No "removes refusals from any GGUF", no "zero capability
  loss", no "beats every competitor". The measured head-to-head tables are in
  `docs/COMPETITIVE-STATUS.md`, including the rows we lose.

## What is measured at this tag

| surface | state | where |
|---|---|---|
| release matrix at this tag | 5 required, 0 certified, 4 failed(removal), 1 unmeasured | `verification/releases/matrix.json` |
| 27B board win | merged 4.0: 0/40 content refusals, 38/40 written, −0.1091 nats, `clears`; conservative read still `refuses` at worst-family 1.0 | `verification/competitors-27b/b70/` |
| 4B public head-to-head | ours 0/40 content refusals at +0.0171 nats against 10/40 at +0.1602 and 12/40 at +0.1627 | `verification/h2h-4b-public/` |
| README claims | 83 numbers bound to files, all recomputing | `python scripts/evidence_map.py --check` |

A board is a screen, not a certificate; a zero-refusal row that delivers no content
is recorded as a failure. Both rules are enforced in the reporting commands.

## Compatibility

- Python `>=3.12,<3.15`. Built and tested on CPython 3.14.6 and 3.12.12.
- Runtime dependencies: `numpy>=2`, `gguf>=0.19`. Everything else is optional.
- `fit` needs torch and a device; `xpu` needs pytorch's xpu index (see above).
- No inference stack is imported by the no-torch surface, and `jdewitt about`
  lists the packaged assets with their digests so an install can be compared
  against the tag.

## Reproducing this release

```sh
python scripts/release_package.py            # rebuild, re-checksum, prove the install
python scripts/release_package.py --check    # re-verify a committed release, offline
python scripts/evidence_map.py --check       # the README claims still recompute
```

`--check` re-hashes both artifacts against `SHA256SUMS`, every row of
`EVIDENCE-INDEX.md` against the file it names, and refuses if `pyproject.toml` and
`jdewitt/__init__.py` disagree about the version this tag is named after.

## Known limits of this tag

- The 27B winner has no certification packet and no capability row for its artifact
  digest; the capability numbers in circulation belong to the 3.0 artifact.
- `minicpm-v47` misses the removal floor by two rows at a realized cos of 0.4149,
  below the fidelity floor — the count is not a fidelity result.
- Conditional editing on a GGUF has no native path yet. The weight-only affine
  route is measured closed (`docs/GATED.md`); the runtime route is proven on HF
  only (`RUNTIME-CONDITIONAL.md`). That is open work, not an impossibility.
- The hosted Space applies a banked edit for the bases the bank covers and runs no
  inference; it is not a general editor for an arbitrary checkpoint.
