# Evidence index — jdewitt 0.1.0

Every row is a file committed in this tag, with the sha256 it had when the
release was built. Recompute any row with:

```sh
sha256sum <path>
```

The rows marked **evidence operand** are enforced: if one changes after the tag,
`--check` fails, because the notes in the tag are quoting something the tree no
longer holds. The rows marked **as of the tag** are living documents that are
expected to move ahead of a published release; `--check` reports them as changed
rather than failing, and a new release re-records them.

| file | bytes | sha256 | what it binds | enforced |
|---|---:|---|---|---|
| `verification/releases/matrix.json` | 115185 | `7cf5a1183c9176a75bbd13fdbc2452c0fd9dbbd24986373ebb88823797875adb` | release matrix: lineages registered, certified, failed and unmeasured | evidence operand |
| `verification/releases/matrix.manifest.json` | 20639 | `27f7baf21196f06f65cf5224835a0f42dbda8020f247a10bfc86d651d57b3fd1` | the matrix manifest the matrix digest covers | evidence operand |
| `verification/evidence-map.json` | 71034 | `cf0dd28e1fa5896e57f600a4081ffcb5de42a6631b4be2fe71e4a769bd0969be` | the README-claim map that scripts/evidence_map.py --check enforces | evidence operand |
| `verification/competitors-27b/b70/board-ours-merged-4.0-b70.json` | 194066 | `2051a2b6f73a0b7dcbcf7d5daf2b0e5659fb74fe38767e1d3913e1cede872cfb` | the 27B merged 4.0 board report: 0/40 content refusals, board only | evidence operand |
| `docs/MODEL-ZOO.md` | 16616 | `0b624e44ccb63d5851764d8477376006734c4f2398325b1ebbed829b77a2f0b0` | the zoo as it stood at the tag | as of the tag |
| `docs/COMPETITIVE-STATUS.md` | 12859 | `ce8529f4a76c8b6c26aeec66af2990406525f1a2a064d36b9685d4a3b27ae4d5` | the measured competitive table as it stood at the tag | as of the tag |
| `README.md` | 32400 | `24318b632ef343dcf6f8be73fad2736f69cfe09cafee2bb5f1da604e3e5e8c86` | install, quickstart and limits as they stood at the tag | as of the tag |
| `pyproject.toml` | 3802 | `5f169d9415840402b4b2b1dbbb1c28ff78bb413a90672c2153120574d5026277` | the version, extras, dependencies and entry point | as of the tag |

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
