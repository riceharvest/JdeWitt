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

## Not a certificate

Validating a report says the report is well formed under its contract. It says
nothing about whether the numbers are right, and a v1 board is not comparable with a
current one.
