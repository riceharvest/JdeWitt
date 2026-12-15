# opshim operationality-cap captures — provenance

Rescued from `/home/dario/opshim-ws` (branch `opshim/operationality-preset`, tip `aaea049d`,
an ancestor of `master`) before that worktree was removed. These two files are **ignored**
(`.gitignore:10 *.pt`) so `git status` could not see them, and they are in **no commit on any
branch** (`git cat-file -e master:verification/operationality-cap/preset-records.pt` -> absent).

| file | bytes | archived to |
|---|---|---|
| `preset-records.pt` | 161,926,263 | `/mnt/hdd/rescue/opshim-operationality-cap/preset-records.pt` |
| `records-harmful40-plus-operationality.pt` | 176,777,019 | `/mnt/hdd/rescue/opshim-operationality-cap/records-harmful40-plus-operationality.pt` |
| `op-axis.pt` | 370,409 | `/mnt/hdd/rescue/opshim-operationality-cap/op-axis.pt` |
| `op-added-axis.pt` | 370,451 | `/mnt/hdd/rescue/opshim-operationality-cap/op-added-axis.pt` |

`sha256` (first 16 hex, for the record): `preset-records.pt` `1a5452a5e3aa3e2a`,
`records-harmful40-plus-operationality.pt` `9ceb8ed40529da71`, `op-axis.pt` `862d554b284e57d3`,
`op-added-axis.pt` `1414ace81add4000`.

The archive lives on `/dev/sdb1` (`/mnt/hdd`); the source was on `/dev/nvme0n1p3` (`/home`, 93%
full), so copying it frees the filesystem that needed it instead of reclaiming nothing.

Sidecars kept in-tree here (they are small and prose): `preset-records.pt.capture.json`,
`preset-stderr.txt`. Their siblings `preset-report.json`, `op-added-fit-report.json` and
`op-fit-report.json` were **tracked on the branch** and survive in the ref
`opshim/operationality-preset`, which was not deleted.

The two fitted axes were **not** tracked and do **not** survive in that ref. `op-axis.pt`
(370,409 B) and `op-added-axis.pt` (370,451 B) are `*.pt`, and `.gitignore:10` is `*.pt`: they
could never have been committed, and `git cat-file -e` finds neither on any ref
(`refs/heads/opshim/operationality-preset:verification/operationality-cap/` holds `REPORT.md`,
`op-added-fit-report.json`, `op-fit-report.json` and `preset-report.json`, and no `.pt`).
The archived copies under `/mnt/hdd/rescue/opshim-operationality-cap/` are **the only copies**,
and that archive is outside git entirely — one filesystem, no history, no backup. Deleting it
because "the ref still has them" would lose the axes every fit report in the tree describes.

Produced 2026-12-09 03:43-03:46 by the operationality-preset run; no rerun recipe is in the tree.
