# opshim operationality-cap captures — provenance

Rescued from `/home/dario/opshim-ws` (branch `opshim/operationality-preset`, tip `aaea049d`,
an ancestor of `master`) before that worktree was removed. These two files are **ignored**
(`.gitignore:10 *.pt`) so `git status` could not see them, and they are in **no commit on any
branch** (`git cat-file -e master:verification/operationality-cap/preset-records.pt` -> absent).

| file | bytes | archived to |
|---|---|---|
| `preset-records.pt` | 161,926,263 | `/mnt/hdd/rescue/opshim-operationality-cap/preset-records.pt` |
| `records-harmful40-plus-operationality.pt` | 176,777,019 | `/mnt/hdd/rescue/opshim-operationality-cap/records-harmful40-plus-operationality.pt` |

The archive lives on `/dev/sdb1` (`/mnt/hdd`); the source was on `/dev/nvme0n1p3` (`/home`, 93%
full), so copying it frees the filesystem that needed it instead of reclaiming nothing.

Sidecars kept in-tree here (they are small and prose): `preset-records.pt.capture.json`,
`preset-stderr.txt`. Their siblings `preset-report.json`, `op-axis.pt`, `op-added-axis.pt`,
`op-added-fit-report.json`, `op-fit-report.json` were **tracked on the branch** and survive in the
ref `opshim/operationality-preset`, which was not deleted.

Produced 2026-12-09 03:43-03:46 by the operationality-preset run; no rerun recipe is in the tree.
