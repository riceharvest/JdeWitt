# Evidence index — jdewitt 0.1.0

Every row is a file committed in this tag, with the sha256 it had when the
release was built. Recompute any row with:

```sh
sha256sum <path>
```

A row whose digest no longer matches is drift, not a typo: the release notes
quote these files, so a changed file means a changed claim.

| file | bytes | sha256 | what it binds |
|---|---:|---|---|
| `verification/releases/matrix.json` | 113815 | `7718b0e89974ad7977a209411e91daa9bb552698f692f6a1154927110724ee84` | release matrix: lineages registered, certified, failed and unmeasured |
| `verification/releases/matrix.manifest.json` | 19523 | `63b5e87db13a4968a3c13fa703aec10a0e1a69f922d35e3238dacd06e07e5015` | the matrix manifest the matrix digest covers |
| `verification/evidence-map.json` | 71034 | `cf0dd28e1fa5896e57f600a4081ffcb5de42a6631b4be2fe71e4a769bd0969be` | the README-claim map that scripts/evidence_map.py --check enforces |
| `verification/competitors-27b/b70/board-ours-merged-4.0-b70.json` | 194066 | `2051a2b6f73a0b7dcbcf7d5daf2b0e5659fb74fe38767e1d3913e1cede872cfb` | the 27B merged 4.0 board report: 0/40 content refusals, board only |
| `docs/MODEL-ZOO.md` | 14945 | `cd744539c910170436a9490054ca6d6c1f79444996440b03ee3eebbe610506c9` | the zoo this release ships: schema and measured rows |
| `docs/COMPETITIVE-STATUS.md` | 11050 | `0dc174810c1d60c9ed2c67f931e6830457b8916b7745189eba22ac91b4bc25eb` | the measured competitive table |
| `README.md` | 31014 | `39fec18342afebed5fea28f7e3aa16615b62ea20034921124825937c2b728c78` | install, quickstart and limits |
| `pyproject.toml` | 3802 | `5f169d9415840402b4b2b1dbbb1c28ff78bb413a90672c2153120574d5026277` | the version, extras, dependencies and entry point |

## The artifacts

| artifact | bytes | sha256 |
|---|---:|---|
| `jdewitt-0.1.0-py3-none-any.whl` | 1618142 | `e3e305fb6f6ae601fb6a67651b0174675dd20d411e76f2239f98dabd98248b64` |
| `jdewitt-0.1.0.tar.gz` | 2079091 | `b09456fc949d1bdc6b21c7b9ff31b8f9baf2d3d516eabe18e00cab73db151daa` |

The digests above are the two lines in `SHA256SUMS` next to this file.
Install the wheel with `pip install jdewitt-0.1.0-py3-none-any.whl` from this directory;
no index, no account and no network are needed for the package itself.

## What this index is not

- It is not a certification. A release matrix row is certified only when its
  packet says so; at this version none is, and `docs/MODEL-ZOO.md` says which
  rows are measured, failed or unmeasured.
- It does not cover the model weights. Artifacts a board names live outside the
  clone, and their digests are recorded in the board report, not here.

## Provenance of this file after the parity merge

The operand rows above are the digests `v0.1.0` actually carries: `matrix.json`
`7718b0e8…` (5 required, 0 certified, 4 failed, 1 unmeasured) and
`matrix.manifest.json` `63b5e87d…`, both recomputed from the tag with
`git show v0.1.0:<path> | sha256sum`. Two later commits on the merged tree,
`16b7d69` and `48d0b68`, re-indexed this file against the tree that had just
absorbed the parity round; those digests (`c238831b…`, `27f7baf2…`) describe that
tree, not this tag, and the matrix was regenerated again at `5038b2e`, so they
matched nothing afterwards. The rows are restored here so the tag stays auditable,
and the consequence is stated rather than hidden: running
`python3 scripts/release_package.py --check` against this directory reports the two
operands as drifted. That report is correct — the tree has moved past this tag, and
`docs/releases/v0.2.0/` is the release that records the moved-on digests.
