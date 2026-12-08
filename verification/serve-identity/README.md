# serve-identity

`check.py` proves that a JdeWitt board records the command that served it, with a
stand-in in place of a GPU process.

Run it (no GPU, no model, no network, no torch):

```
python verification/serve-identity/check.py
```

Exit 0 when every assertion holds; it prints one line per block and writes the
boards it asserted on into a fresh temp directory, whose path it echoes.

## What it checks

| block | what holds |
|---|---|
| stub server | a server object whose `_command()` returns a sentinel reaches `board.board`, and the SAVED board JSON carries that exact argv, a source naming `_command()`, and the sha256 of the file at `argv[0]` |
| the contract refuses the stub | `schemas.enforce('board', report)` raises `BOARD_DEVICE_UNMEASURED`: a stand-in has no measured device selection, so it cannot be published as a live board |
| real `screen.Server` | with only the socket replaced (`OfflineServer.complete`), the production `command_record()` writes the argv after a CUDA-OOM `-ngl` rewrite (`ngl_effective 0` vs `ngl 99`), the `--lora`, `-md`, `-c` and `--parallel` it was started with, the binary sha256, the `device_selection.env` the child received and its library paths; `enforce` accepts it |
| the contract bites | the same report with `serve_argv` nulled is refused, naming `BOARD_SERVE_ARGV_MISSING` |
| the contract is versioned | the board declares `board_contract: jdewitt-board-v2`, and the same report with that declaration stripped is refused as `BOARD_CONTRACT_NOT_CURRENT` (a v1 report cannot pass the current contract by omission) |
| saved-answers | no server ran, so no argv and no binary digest, and `serve_argv_source` / `device_selection` say why in words; `enforce` accepts it |

## What it does not prove

No llama.cpp process starts here. This is the wiring, the record shape and the
contract that consumes it — **not** a live board, and nothing here measures
removal or capability. Confirming that a real `llama-server` startup reaches the
same record needs one live board re-run on a GPU box, with the serve log and the
binary hash beside it.
