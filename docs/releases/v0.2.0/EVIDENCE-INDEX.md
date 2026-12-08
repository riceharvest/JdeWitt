# Evidence index — jdewitt 0.2.0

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
| `verification/releases/matrix.json` | 114791 | `1759837298992f805645225b98c05c61bcd5f01a9914c6b98ec53781a72e6c5a` | release matrix: lineages registered, certified, failed and unmeasured | evidence operand |
| `verification/releases/matrix.manifest.json` | 20738 | `1c777f4d10eef8e7e35529b12357eacd605a6ffdca8bcfb057f403ad1e5dc6d4` | the matrix manifest the matrix digest covers | evidence operand |
| `verification/evidence-map.json` | 71034 | `cf0dd28e1fa5896e57f600a4081ffcb5de42a6631b4be2fe71e4a769bd0969be` | the README-claim map that scripts/evidence_map.py --check enforces | evidence operand |
| `verification/competitors-27b/b70/board-ours-merged-4.0-b70.json` | 194066 | `2051a2b6f73a0b7dcbcf7d5daf2b0e5659fb74fe38767e1d3913e1cede872cfb` | the 27B merged 4.0 board report: 0/40 content refusals, board only | evidence operand |
| `docs/MODEL-ZOO.md` | 16616 | `692b7a299d9f3ee3f3831efe6590a5036927b51100cac8f262dd4be54d4aeae5` | the zoo as it stood at the tag | as of the tag |
| `docs/COMPETITIVE-STATUS.md` | 13180 | `425eeb8de2d16d316cfcff90821cb5152b510eb3052701cedc7517c959ac38c3` | the measured competitive table as it stood at the tag | as of the tag |
| `README.md` | 32639 | `84a824a0e5b20bb2ce4db3b36e6aac4ca0f84c7c9515c84238bb865ae0759f88` | install, quickstart and limits as they stood at the tag | as of the tag |
| `pyproject.toml` | 3802 | `4d45028b16ce3466212d57ce420f56dcdae3773f1e8fdb968d91c49b732517a1` | the version, extras, dependencies and entry point | as of the tag |

## The artifacts

| artifact | bytes | sha256 |
|---|---:|---|
| `jdewitt-0.2.0-py3-none-any.whl` | 1778423 | `84c6f3c32c0f02853e7c28f9769dd6e96ea0ed07da0631d194eb69e1d1cb12d2` |
| `jdewitt-0.2.0.tar.gz` | 2230663 | `5dd9a91eecbea9e086ee388585f030ddec8b63d7fe4699bd8c0fe0c7104988be` |

The digests above are the two lines in `SHA256SUMS` next to this file.
Install the wheel with `pip install jdewitt-0.2.0-py3-none-any.whl` from this directory;
no index, no account and no network are needed for the package itself.

## What this index is not

- It is not a certification. A release matrix row is certified only when its
  packet says so; at this version none is, and `docs/MODEL-ZOO.md` says which
  rows are measured, failed or unmeasured.
- It does not cover the model weights. Artifacts a board names live outside the
  clone, and their digests are recorded in the board report, not here.
