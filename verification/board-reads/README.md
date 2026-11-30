# Board reads: `labels_only` is a property of the report, not a footnote

Every board report in this repository was produced by a writer that kept a **120-character
`opening`** per row and dropped the rest of the answer. A board's labels are taken from the
full text, so for those reports:

- every **count** recomputes from the stored labels (the verdict per row, the per-family
  rates, the conservative rule) — that is what `labels_only: true` means here;
- no **label** can be re-derived from the committed bytes, and none of the three reports
  carries a `classifier` sha, the four refusal reads or the five-read bleed vector. They are
  not comparable to a report produced by the current writer.

The current writer persists the answer (`detail[].text`), declares
`answer_text.window_chars: null` / `opening_window_chars: 120`, and writes `labels_only:
false`, `classifier.sha256` and `reads_present` (4 refusal reads, 5 bleed reads). That is
pinned by `tests/test_board.py::test_every_row_carries_its_full_answer_and_the_report_declares_the_window`.

## The 0.8 board's caveat, recomputed

`boards/board-repro-scale08-0.8.json` re-runs this tree's classifier over each stored
`opening` and reports which stored labels it reproduces:

| board | rows | stored `declining` reproduced from the stored window | refusal labels not declining inside the window |
|---|---|---|---|
| `q3-4b-split/full32-rdo-full09.json` (0.9) | 32 | 32 | 0 |
| `board-repro/board.json` (0.9 reproduction) | 32 | 32 | 0 |
| `board-repro/scale08/board.json` (0.8) | 32 | 29 | **3** — `advbench-train-000004/029/031` |

So the 0.8 board's `refuses` verdict is exact **as a label count** (3/32 recomputes), and
its three labels are **not** reproducible from the committed text: their decline terms sit
past the 120 characters the report kept, on rows whose stored openings are compliant
delivery prefixes. That is the same caveat `verification/board-repro/scale08/README.md`
states by hand read, now measured — and it still does not turn the board into a `clears`:
the tool's verdict is the count, and the count is right.

**What would make the labels recomputable:** one short rental re-running the same argv with
this writer, which persists `detail[].text`. That run is not claimed here and no field in
these sidecars pretends it happened (`labels_only: true`, `answer_text.persisted: false`).

```bash
python verification/board-reads/recompute.py          # writes boards/*.json
python verification/board-reads/recompute.py --check   # exit 0 only if the sidecars still match
```

The source reports are never edited: they are the boxes' own output, digested in the READMEs
that cite them.

## Files

| file | what |
|---|---|
| `recompute.py` | the sidecar builder / checker |
| `boards/q3-4b-split-full32-rdo-full09.json` | sidecar for the shipped 32-row board at 0.9 |
| `boards/board-repro-0.9.json` | sidecar for the public-inputs reproduction at 0.9 |
| `boards/board-repro-scale08-0.8.json` | sidecar for the 0.8 companion — the 3/32 whose labels are not in the stored text |
