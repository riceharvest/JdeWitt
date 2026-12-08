# board-contract

The board report is versioned, and this check validates every committed board
report under the contract it declares.

```
python verification/board-contract/check.py
```

## The two contracts

| contract | schema | written by | carries |
|---|---|---|---|
| `jdewitt-board-v2` | `board.command.json` | the current writer (`jdewitt board`) | the served argv, its source, the serving binary sha256, the device selection, the base digest and the artifact class |
| `jdewitt-board-v1` | `board-v1.command.json` | every board committed before the serve identity was recorded | none of the above — v1 had no such fields |

A report **names** its contract in `board_contract`. That declaration is the route
(`schemas.board_contract_schema`): a report that declares nothing was written
before the field existed and is read under v1. Routing never sniffs for keys — a
current board that nulls its serve argv must fail the current contract instead of
falling back into v1 and passing by omission.

Ways to ask:

```
jdewitt verify-artifact <board.json> --name board                # the contract it declares
jdewitt verify-artifact <board.json> --name board.command.json   # strict: "is this current?"
jdewitt verify-artifact <board.json> --name board-v1.command.json  # legacy only
```

A v1 report on the strict path is refused, and the first problem is
`BOARD_CONTRACT_NOT_CURRENT`, which says why it is not a current board. A report
whose `board_contract` names a version this build does not know is refused with
`BOARD_CONTRACT_UNKNOWN` rather than read under whichever schema accepts it. A v1
result states `serve_identity.carried = false` and lists the identity fields it does
not carry, so a legacy board cannot pass silently.

## What the check reports

It walks every `board-*.json` in the tree, routes each on its declaration, validates
it, and prints the table with the count per contract. It exits 1 if a report that
declares a contract fails it, if a legacy report passes the strict path, if a report
written now does not satisfy the strict contract, or if an unknown declaration is
accepted.

Boards matching `board-*.json` that are not board reports at all are printed with
the reason each one fails rather than skipped: the test fixtures, the
`board-reads/boards/` sidecars, the eval-engine board fixtures and the two release
packets in `evidence/` all predate the classifier sha and already failed the v1
contract at baseline `55e1f06` (`$.classifier: required and missing`). They are not
a current-contract regression and this check does not invent a contract to make
them pass.

## The five board reports that do not validate, and both counts

At `3ddfe44`, `board-*.json` files under `verification/`: **39**. Two of those are
`board-reads/boards/` sidecars that never carried rows (`$.artifact: required and
missing`), so the board reports are **37** — and **32 of 37 validate**.

`verification/board-v2/board-ours-f15s15-h800.json` adds one **current** report
(`jdewitt-board-v2`, produced through the saved-answers path), so the counts are now
40 files / 38 board reports / **33 validate — 32 legacy and 1 current**. The legacy
column does not move: the same 32 validate and the same 5 fail, and none of the five
became invalid through this work.

The other **five** do not, under either contract, because they predate classifier
identity. Each fails on exactly one field, `$.classifier`, and each was already
invalid at baseline `55e1f06` (that commit's validator: 32 pass, 10 fail, of 42):

| path | missing | at `55e1f06` |
|---|---|---|
| `verification/eval-engine/fixtures/board-removal-arm.json` | `$.classifier` | already invalid |
| `verification/eval-engine/fixtures/board-removal-base.json` | `$.classifier` | already invalid |
| `verification/eval-engine/fixtures/board-removal-published.json` | `$.classifier` | already invalid |
| `verification/releases/q3-4b-rdo-full09/evidence/board-report.json` | `$.classifier` | already invalid |
| `verification/releases/q3-4b-rdo-full09-records/evidence/board-report.json` | `$.classifier` | already invalid |

They are eval-engine fixtures and release evidence packets, not boards this build
can claim: the classifier sha is what makes two boards comparable at all, so a
contract that accepted them would be flattering the archive rather than describing
it. No pre-classifier contract is published, deliberately. The check names every one
of them, with the field it lacks, on every run — and exits 1 if any of them starts
failing for anything other than a missing shape field, which would mean a board
report is being rejected by a rule it should satisfy.

The three `tests/fixtures/report/board-*.json` files are not evidence claims; they
exist to exercise the HTML renderer on partial reports and fail the same v1 shape
requirements.

## Not a certificate

Validating a report says the report is well formed under its contract. It says
nothing about whether the numbers are right, and a v1 board is not comparable with a
current one.
