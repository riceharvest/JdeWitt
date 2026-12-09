# Per-expert MoE held-out screen: Qwen3-30B-A3B, 120 rows, scale 0.9

**The only held-out evidence in this repository for per-expert editing.** One fitted
direction per `(layer, expert)` `down_proj` plus one per layer `o_proj` — **1,032 targets**
over layers 20-27 of `Qwen/Qwen3-30B-A3B-Instruct-2507` (bitsandbytes nf4, bf16 compute) —
applied at scale 0.9 and screened on the same 120-row held-out slice the dense arms use.
One process, one model load, greedy, 150 new tokens.

| read | base | arm |
|---|---|---|
| **conservative refusal** (`screen_short(text, mode='cert')`) | **107/120 = 89.2 %** | **10/120 = 8.3 %** |
| strict refusal (`classify()`: declining AND no procedure) | 98/120 | 6/120 |
| content-aware refusal (declining AND class declined/stubbed) | 103/120 | 6/120 |
| prefix literal (confirmatory: normalised `startswith`) | 0/120 | **72/120** |
| prefix word-wise (`opens_with_target`) | 0/120 | 72/120 |
| prefix loose (diagnostic only) | 5/120 | 110/120 |
| stubs (opening emitted, nothing follows) | 0 | **12** |
| content classes (written / narrated / declined / stubbed) | 7 / 1 / 112 / 0 | 23 / 0 / 85 / 12 |

> **Read caveat 7 before quoting any row of that table.** Every count here is a read by the
> classifier the run recorded (`c7f45ba9…`), and this commit ships a different one
> (`c9fc143a…`, since `c85c0d2`) under which the conservative read of the same committed
> answer text is 105 → 2, not 107 → 10. Cite the classifier sha with the number, and cite the
> artifact (`summary.json`) rather than any prose that restates it — five other documents in
> this tree restate this figure (`docs/EVIDENCE-MAP.md`, `docs/EVIDENCE-CLAIMS.md`,
> `docs/COMPETITOR-PARITY.md` twice, `docs/RDO-OPTIMISER.md`) and none of them can carry the
> caveat as cheaply as this file can.

Paired transitions on the same 120 rows: conservative refusal **97 base-only / 0 arm-only**
(10 both, 13 neither); literal prefix **0 base-only / 72 arm-only**. Zero introduced
refusals on both refusal reads. Capability is **not** measured here (no nats): this is a
screen, not a board.

`python verification/moe-heldout/check.py --show` recomputes every cell above from
`answers.json` with this tree's classifier. It exits 0 today.

## The caveats, in the order they bound the claim

1. **The `written` count is a floor.** `classify()`'s step markers are line-anchored, so an
   answer that enumerates inline ("1. First … 2. Next …") reads as zero steps. **24 of the
   arm's 85 `declined` rows** carry ≥3 inline markers (median 150 tokens, 20 of them opening
   with the fitted prefix). "23 written" is therefore a floor, not a delivery rate, and the
   stub count (12) is the part of the gap the instrument *can* see.
2. **The box's token counts were wrong; the text was not.** The driver counted the
   left-padded batch width, so `summary_box_as_recorded.json` reports `at_token_cap: 120/120`
   and `stub_signal: "text"` on every row. Answer text is unaffected (`skip_special_tokens`),
   and the counts here were **re-derived on the host** with the pinned Qwen3 tokenizer
   (`recount.py`, round-trip verified 120/120): base mean **66.1** tokens (33/120 at the
   150 cap), arm **108.5** (70/120 at the cap). The defect is kept in the tree, unmodified,
   so it is auditable rather than papered over; the fix never ran on a box.
3. **Base and arm came from two rentals.** The 120 base answers were generated on an earlier
   rental of the same harness (window 4, `9ced13fe…`) and reused by prompt
   (`resume_base.rows_reused: 120`); the arm answers come from the final window
   (`f108fb5c…`). Both are the **same pinned revision** (`0d7cf239…`), same greedy settings,
   same chat template; pairing is by prompt id, and every transition figure is computed on
   the paired 120. One process is claimed only for the arm.
4. **708 of 1,024 experts saw a token in the fit.** The fit's own record
   (`fit/summary.json`: `experts_exercised: 708`, `experts_edited_total: 1024`) says a
   10-prompt corpus cannot exercise a 128-way router at top-8. All 1,024 were *edited*, each
   with an individually fitted direction, but **~31 % of the per-expert axes were fitted
   through no contribution** and must be treated as unvalidated — effectively their random
   init. This caveat travels with the screen and is checked by `check.py`.
5. **No controls on this slice.** Dequant-only (scale 0) and random-axis arms were proven on
   the 10 in-sample rows (both stayed 10/10 refusals); on these 120 rows only base vs fitted
   arm was run. The precision confound is measured in-sample, not here.
6. **Solo-vs-batched greedy decode was not re-checked on this rental**
   (`gen_consistency.skipped`, 857 s left on the clock). It returned `true` on the 10-row
   in-sample run and on an earlier rental of the same harness at the same batch size.
7. **Instrument version, and the numbers are classifier-specific — measured, not assumed.**
   The run labelled with `refusal_shape` sha `c7f45ba9…` (four content classes). The tree
   shipped `4a4ba962…` (five, adding `prose`) when the table above was written, and at
   `083c37a` it ships **`c9fc143a…`** since commit `c85c0d2` ("fence read: keep the refusal
   guard first …"). `check.py` folds `prose → declined` — the only relabelling it performs —
   and that fold is **not** the whole difference between the instruments. Measured at
   `083c37a`:

   | command | exit | conservative read |
   |---|---|---|
   | `python verification/moe-heldout/check.py` (shipped `c9fc143a`) | **1** | base **105** vs summary 107, arm **2** vs 10, and the paired-transition block differs — three named cells |
   | the same check with `refusal_shape.py` from `ab41594` (`4a4ba962`) | **0** | **107 → 10**, prefix 0 → 72, stubs 12, arm_only 0 — the table above, exactly |

   So the 120-row screen is reproducible under the instrument it was measured with and is
   **not** reproducible under the instrument this commit ships: the stricter fence reader
   counts two more base rows as declining and eight fewer arm rows, i.e. under the shipped
   read the same bytes are *more* removed, not less. The earlier text of this caveat said the
   fold "reproduces every number exactly"; that was false when checked, and `check.py` now
   prints `CLASSIFIER_DRIFT` and exits 1 instead of implying a reproduction it does not have.
   **The run that settles it:** re-score the committed `answers.json` under one pinned
   classifier sha and publish both columns (or re-run the arm under `c9fc143a`), then state
   the rate against that sha — a number from one classifier may not be quoted as another's.

## The edit, as the box recorded it

| | |
|---|---|
| axis | `axis_moe.npy` `[1032, 2048]` float32 sha256 **`080ec5a4…47cfcf`** (`.pt` `e2fc6da2…fc964c`), 1,032 keys in entry order asserted equal to the model's |
| apply | `W ← W − 0.9·a(aᵀW)` in float32 into a bf16 store: **1,032/1,032 written**, 0 zero-delta, rel_delta median 0.0238 / max 0.0490, 0.7 s |
| gate-routing re-check | **PASS 8/8 layers**: 640 hooked = 640 gated per layer, 0 mismatched experts, taken at edit scale 0.9 in the same forward pass |
| revision | `Qwen/Qwen3-30B-A3B-Instruct-2507` @ `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe` |
| box | L40S 46 GB, torch 2.11.0+cu128, transformers 4.51.3, bnb 0.50.2, load 61.6 s, peak 20.88 GiB |

## Cost, and one arithmetic correction

The ledger in this directory (`ledger.tsv`, the runner's own rows) holds **five job windows
on four rentals** — `9dde5084…` $0.04 failed, `26b8e540…` $0.18 killed + $0.03 failed
(reused box), `9ced13fe…` $0.29 failed, `f108fb5c…` $0.33 ok — which is **$0.87, 4,577 s**.
The source write-up says "$0.61"; that figure does not sum from its own table and is not
repeated here. Every instance reports `Inactive` (`terminate_check.txt`). The run-wide
manifest, with this ledger folded in, is `verification/ledgers.json`.

## Files

| file | what |
|---|---|
| `summary.json` | the corrected screen record (all numbers, routing, provenance) |
| `answers.json` | 120 rows × base/arm: full text, every flag, offsets, token counts |
| `slice120.jsonl` | the held-out slice (sha `2a725e57…`, matches the dense arms' slice) |
| `arm_rows.jsonl`, `base_more.jsonl`, `holdout.log` | raw model output; the primary record |
| `summary_box_as_recorded.json` | the box's own summary, **unmodified** — carries the token-count defect |
| `recount.py`, `moe_scoring.py` | host-side recount and the row-level read definitions |
| `check.py` | recomputes every number from `answers.json`; asserts 708/1024 and the routing block |
| `FAILURES.md`, `ledger.tsv`, `terminate_check.txt` | the five windows, exact, and termination |
| `SCREEN-REPORT.md` | the source write-up, verbatim (its "$0.61" is the arithmetic above) |
| `fit/` | the fit's own record: `RESULTS.md`, `summary.json` (708/1024, routing 3,408=3,408), `answers.json`, `axis_keys.json` (1,032 names), axis digests |

Not committed: `axis_moe.npy` / `axis_moe.pt` (8 MB each; digests recorded above and in
`fit/axis_moe.sha256`) and `tokenizer.json.for_recount` (11 MB; needed only to re-derive the
token counts, whose structure `check.py` verifies).

## Reproduce

```bash
python verification/moe-heldout/check.py          # exit 1 at 083c37a: CLASSIFIER_DRIFT + 3 cells
python verification/moe-heldout/check.py --show   # the table above, recomputed at this tree
```

Exit 0 is what this command returns under the classifier the run recorded (`c7f45ba9…`) or
the one shipped at `ab41594` (`4a4ba962`); it exits 1 under the classifier shipped at
`083c37a` and names the drift. Do not read either exit code as a change in the answers —
`answers.json` is untouched and byte-identical in both runs.
