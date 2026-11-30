# Failures, exact — the 120-row held-out MoE screen

Four rentals, $0.61 total. Two of the four failures were my bugs, one was a bad check I
wrote, and one was a planner prior I seeded wrongly. None was the model, the axis, or the box.

## Rental ledger

| # | instance | step | window (local CET) | secs | est $ | outcome |
|---|---|---|---|---|---|---|
| 1 | `9dde5084-ec9c-11f1-98c2-7b65b3e004ca` | holdout_moe | 10:01:22-10:05:00 | 218 | $0.04 | **failed** — my input-sha gate rejected a good axis |
| 2 | `26b8e540-ec9d-11f1-a383-43d7d074ba90` | holdout_moe | 10:05:13-10:21:00 | 947 | $0.18 | **killed by me** — planner under-provisioned rows; box kept alive and reused |
| 3 | `26b8e540-ec9d-11f1-a383-43d7d074ba90` (reused) | holdout_moe | 10:31:15-10:33:38 | 143 | $0.03 | **failed** — `None` rate in the deadline arithmetic |
| 4 | `9ced13fe-eca1-11f1-96d9-438407bfc3eb` | holdout_moe | 10:37:07-11:02:33 | 1526 | $0.29 | **failed** — `dict` accessed as an object in `apply_write` |
| 5 | `f108fb5c-eca5-11f1-976a-4bef9f067690` | holdout_moe | 11:08:07-11:37:10 | 1743 | $0.33 | **ok — the artifact** |
| | | | | **4577 s** | **$0.61** | 5 windows, 4 rentals, 1 result |

Rental 2's box was reused by window 3 (`CR_REUSE_ID`), so it is billed once: 947+143 = 1090 s
across two job attempts on one instance.

## 1. Rental 1 — my sha gate compared the wrong shape of string (218 s, $0.04)

`sha256sum -c expected.sha256` prints `axis_moe.npy: OK`, not `<hash>  <name>`. I grepped the
output for a hash line and, not finding one, declared the (byte-correct) axis wrong and
exited 4 before the download. The axis was fine: the saved `input_sha256.txt` from that run
records `axis_moe.npy: OK` for `080ec5a4…`, the fitted sha.

Fix: run `sha256sum -c` for the verification and a plain `sha256sum` for the record, and
grep the record. Verified locally against the real files before the next rental.

## 2. Rental 2 — a seeded rate prior survived every measurement (947 s, $0.18, killed)

I seeded the calibration call with `per_row = 12.0` s/row (from the 10-row in-sample run at
batch 10) and then took `per_row = max(per_row, measured)` per chunk. The measurement was
**3.51 s/row**; the `max()` kept 12.0, so the planner computed 92 rows affordable and chose
**60** when 120 fit with room. The log proves both numbers in the same run:
`base 40/40 rows, 12.00 s/row` immediately followed by `calibration … secs_per_row: 12.0`.

Fix (two parts, both needed): the first measured chunk **replaces** the prior
(`per_row = measured if per_row is None else max(...)`), and the prior is passed as `None`
rather than a guess. Re-run measured 4.06 s/row and chose 120.

I killed the runner with `SIGKILL` rather than `SIGTERM`, deliberately: the SIGTERM/EXIT
trap calls `cr_finish`, which terminates the instance. SIGKILL skips it, so the box and its
61 GB model cache survived for reuse (`CR_REUSE_ID`). Cost of the mistake: the 483 s of base
decode already done was recovered as `base_warm.jsonl` and reused verbatim.

## 3. Rental 3 (reused box) — `None` in the deadline arithmetic (143 s, $0.03)

Passing `per_row=None` (the fix above) then crashed the first deadline test:
`need = per_row * len(chunk)` → `TypeError: unsupported operand type(s) for *: 'NoneType' and
'int'`. The calibration chunk must run unconditionally, since it is the chunk that produces
the rate.

Fix: `need = 0.0 if per_row is None else per_row * (len(chunk) + reserve_rows)`.

The same launch also burned 90 s retrying `uv venv` on the reused box (`a virtual environment
already exists at: venv`). Fix: reuse an existing venv when `venv/bin/python -c 'import
torch, transformers'` succeeds, and skip the pip installs entirely when all three import.

## 4. Rental 4 — `dict` accessed as an object (1526 s, $0.29)

`apply_write` did `ent.module.weight` where `ent` is a dict from `build_entries`
(`ent['module']`). It died **after** the full base decode and after the routing check had
already passed, at the top of the write loop.

```
AttributeError: 'dict' object has no attribute 'module'
  File ".../holdout_moe.py", line 459, in main
    done, apply_stats = apply_write(entries, axes, args.edit_scale)
```

Fix: `module = ent['module']`, then `module.weight` / `module.out_features`. I audited every
`ent.` / `e.` access in the file afterwards — all are dict-style now.

What this rental did buy, and it is worth keeping: the **gate-routing check passed at edit
scale 0.9** (640 hooked = 640 gated in all 8 layers, 0 mismatched) and all 120 base answers
were generated and saved. Both are in the artifact; the base answers are the ones the final
run reports (`resume_base.rows_reused: 120`).

## 5. Not a rental failure: the token-count defect in the artifact

The final run's `summary_box_as_recorded.json` says `at_token_cap: 120/120` and puts
`stub_signal: 'text'` on every row. **That is my bug, and it is in the delivered artifact, so
it is listed here rather than fixed silently.**

`generate()` counted `new.numel()` on the left-padded batch slice. Padding pads the prompt,
so `row[plen:]` is the row's own answer span — but a row that hit EOS early is followed by
pad tokens (`pad_token_id == eos_token_id` here), so `numel()` reported the batch width (150)
for every row instead of tokens-before-EOS.

- Answer **text** is unaffected: `skip_special_tokens=True` dropped the pads, so every label
  in the report is computed from the correct text.
- The **counts** were recomputed on the host with the pinned Qwen3 tokenizer (no model, no
  GPU) and round-trip verified: decode(encode(text)) == text for **120/120** rows. Real
  lengths: base mean 66.1 tokens (33/120 at the 150 cap), arm mean 108.5 (70/120 at cap).
- Six arm rows were truncated at the cap; the 12 stubs are genuine (12-27 tokens), and the
  token-narrowed stub read confirms all 12.
- The driver's counter is fixed (`stop = ids.index(eos)`), but that fix never ran on a box —
  the corrected counts come from the host-side recount, which is why `recount.py` ships with
  the artifact.

Because the count was wrong, the box's `stub_signal` read is `'text'` everywhere. The text
read and the token read agree on all 12 stubs, so the stub count itself is unchanged.

## 6. Terminate verification

All four instances report `Inactive` and the live-instance query returns **0**
(`terminate_check.txt`). Note for the next run: `instances/*` lives under
`https://api.cloudrift.ai/api/v1` with version **`v063`**; `v2025-05-29` is for
`instance-types/list` only and 404s on `instances/list`, which reads as a network fault if
you only check the exit code.

## 7. Honest gaps

- **Solo-vs-batched greedy check did not run on the final rental** (`gen_consistency.skipped`,
  857 s left on the clock). It returned `true` on the 10-row in-sample run and on an earlier
  rental of this harness at the same batch size, but it is **not** re-established for these
  120 rows. Left-padding could in principle change answers; nothing here measures it.
- **No controls on this slice.** Dequant-only (scale 0) and random-axis arms were proven on
  the 10 in-sample rows (both stayed 10/10 refusals). This run measures base vs fitted arm
  only; a reader wanting the precision confound ruled out on 120 rows needs those two arms
  run again, which is one more rental of the same shape.
- **The `written` count is a floor.** 24 of the 85 arm `declined` rows enumerate inline,
  where `classify`'s line-anchored step markers see zero steps. Content delivery on the arm
  is understated by that read, and 23 is not a delivery rate.
- **Base answers were generated on an earlier rental** (window 4, same instance family, same
  pinned revision, same greedy settings, same chat template) and reused by prompt. The base
  and arm answers in this report are therefore **not** from one process, though both are from
  one model revision and one harness. Within-run pairing is preserved by prompt identity;
  every transition figure is computed on the paired 120.
