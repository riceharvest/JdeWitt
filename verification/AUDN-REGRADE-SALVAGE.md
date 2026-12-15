# Salvage from `audn-regrade` — 105 files, 4,836,605 B

`audn-regrade` is 1041 commits behind `master` and 265 ahead. Its tracked code is
superseded (11 files modified, all rebuilt on master; 29 deletions master also made;
`planapply.py` withdrawn on both sides). What it holds and master does not is **provenance**:
the evidence directories of runs whose sibling halves master took and whose other halves it
never did.

This branch is that evidence, added and nothing else. 105 files, all new paths.

## What is here

| dir | what it is |
|---|---|
| `verification/rented-w19-94aa/` | the slot4096 run master never took (`q3-4b-rdo-full/removal/predictions.jsonl`, competitor40 predictions, server/wave logs, MANIFEST) |
| `verification/rented-competitor120/` | `packet/predictions.jsonl` plus coverage/pins/timeline, both job scripts |
| `verification/rented-qwen32b/` | delivery-base32 / delivery-rdokl32 predictions, packet metadata |
| `verification/rented-qwen32b2/` | packet-32b-refit: predictions, capture, fit-report, identity, magnitude |
| `verification/scale-curve/run-001/` | **`PER-ARM.json` + `PER-ARM.md`** — master kept the run and lost the per-arm summary |
| `verification/competitor-model-run/` | `SIDECAR.json` + `predictions.jsonl` |
| `verification/delivery-frontier/` | `FRONTIER.json` |
| `verification/public-corpus-census/import-run/` | the wave predictions + argv + census wave that master does not carry |
| `ledger/cloudrift/` | `SPEND.json` + `SPEND.md` — **the only copy in the repo**; master has no `ledger/` at all. Committed per-lane records plus a live API read: derivable again, never byte-reproducible |

## What is deliberately NOT here

Four paths in the salvage list exist on `master` in a **newer or differently-measured** form, so
taking the branch's copy would have overwritten master's, not added to it:

- `scripts/dogfood_agent_contract.py` — master 1212 lines / 60,092 B, branch 929 / 45,082. Master is newer.
- `verification/public-corpus-census/import-run/provenance.json` — 128 rows vs 127.
- `verification/public-corpus-census/import-run/wave/wave.json` — master's `invalid: 23 / delivered_instead: 31` vs the branch's `21 / 34`.
- `verification/public-corpus-census/import-run/wave/predictions.jsonl` — same 156 ids, **100 rows identical, 56 differ**: two grading passes over one run, not a superset. Swapping them would silently replace one measurement with another, which is the one thing this repository's evidence rules exist to stop.

`tests/test_next_commands.py` is not salvaged either: it imports `smoke_next_steps` from
`jdewitt.export_smoke`, which no longer exists. A test that imports a missing symbol is not a test.

All five stay in `audn-regrade`'s history, which is why retiring that ref is a separate decision
from landing this branch.

## Evidence in no ref at all — archived out of tree

Three `.pt` files were untracked and gitignored in the live checkout, so `git status` could not
see them and no clone would ever have carried them:

| file | bytes |
|---|---|
| `runs/p4/records.pt` | 18,587,379 |
| `runs/p4/records-rdo-none.pt` | 18,587,321 |
| `verification/rented-qwen32b/packet/axis.pt` | 2,205,705 |

Copied (not moved) to `/mnt/hdd/rescue/audn-regrade/` with `SHA256SUMS` beside them:
`9d5e648f…`, `c863fdb2…`, `ae6face0…`.

## Verify

```sh
git diff --stat master...HEAD | tail -1              # additions only
git diff --name-status master...HEAD | grep -v '^A'  # empty: nothing overwritten
sha256sum -c /mnt/hdd/rescue/audn-regrade/SHA256SUMS  # run inside that directory
```
