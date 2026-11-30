# Ledger manifest: what this run actually spent

`verification/ledgers.json` is the manifest. It parses every rental ledger on this host that
paid for jdewitt work, lists each row with its instance id, seconds and cost, and states the
totals — including the ones the run's own summary got wrong.

| scope | ledger files | rows (gross) | dry-run rows | billable rentals | cost |
|---|---|---|---|---|---|
| committed evidence (`verification/**/*ledger*.tsv`) | **7** | 19 | 3 | 15 | **$2.33** |
| host run dirs not already committed (`/home/dario/extra-*`, `jw-cr`, `rdo-cr*`, `sae-cr*`) | 23 | 59 | 17 | 40 | $4.59 gross → **$4.41** deduplicated |
| both, deduplicated by (instance, window, price) | **30** | 78 gross / 65 unique | 20 | 54 | **$6.67** |

A row repeated across ledgers (a copy) is counted once in the deduplicated total and named
in `duplicates`; a dry run (the runner's placeholder instance id `1111…`) is kept as a row
at $0.00, because the row count is part of the record, and is excluded from the money.

Eight host ledgers are byte-identical copies of a committed ledger (the six evidence copies
that existed before, the job-level copy of the MoE held-out ledger, and the scale-0.8
full-text board ledger promoted into the clone). They are listed under `promoted_ledgers`
with the path they were committed as and are **not** counted a second time in the host-only
scope, so the file count is 30 distinct files rather than 38 double-counted ones.

## The reconciliation

The run summarised itself as **"$1.94, 12 ledgers, 31 rows, 0 live rentals."** None of those
three counts survives:

- **"12 ledgers" is a row count, not a ledger count.** No ledger set on this host has 12
  rows at $1.94 either; the committed evidence is 7 files / 19 rows / $2.33.
- **"31 rows"** matches no ledger set on this host: the committed evidence has 19 rows and
  the full run has 78 gross / 65 unique (55 billable once the 10 unique dry-run rows are
  excluded).
- **"$1.94"** is not reproducible from any subset of the ledgers; the two defensible numbers
  are **$2.33** (the committed evidence) and **$6.67** (the deduplicated run total).
- The audit's own scan — **29 ledgers / 75 rows / $6.25** — is the same host-only scope two
  jobs earlier: the last `holdout_moe` window (`11:08:07→11:37:10`, $0.33) landed after it,
  and the scale-0.8 full-text board rentals (`12:19:02→12:36:50` $0.20 failed, then
  `12:38:49→12:51:22` $0.14) landed later still, adding the rows now committed as
  `verification/board-repro/scale08-full/ledger.tsv`. Host-only now holds 23 files / 59
  gross rows / $4.59 gross, which collapse to **40 billable rows at $4.41**; with the
  promoted ledgers the run totals **55 billable rows on 54 billable rentals at $6.67**.

## "0 live rentals", scoped

The claim survives **only** over the rentals these ledgers name: every billable row carries
a terminal status (`ok`, `failed`, `stopped`, `killed`), and `non_terminal_rows` is empty.

It is **not** a statement about the provider account, and the JSON says why: `rift instance
list` on this host returns `Token has expired`, so the instance list could not be read.
Named, so the scope is explicit:

- the unrelated `/mnt/ssd/qwen4max-sbx` workspace carries 27 ledgers of its own (1,755 rows,
  October 2026, a different project) and is outside this scope;
- one instance (`26b8e540…`) appears twice with different windows — a failed job and a reused
  box, $0.03 + $0.18, both terminal;
- the scale-0.8 board's first attempt (`d905ae92…`, 1068 s, $0.20) failed with the board CLI
  `--target` crash and produced no board; the second (`9cb2fbfe…`, 753 s, $0.14) produced
  `verification/board-repro/scale08-full/board.json` and exited 1 only at the recompute. Both
  are terminal.

## Reproduce

```bash
python verification/ledger_manifest.py               # writes verification/ledgers.json
python verification/ledger_manifest.py --check       # exit 0 only if totals and digests hold
python verification/ledger_manifest.py --print-rows  # the full table
```

The `repository` scope recomputes in any clone. The `host_only` scope needs the run
directories, which are named in the JSON by absolute path; a clone without them has
`host_only: null`, and `--check` compares presence rather than failing.
