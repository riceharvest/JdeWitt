# Ledger manifest: what this run actually spent

`verification/ledgers.json` is the manifest. It parses every rental ledger on this host that
paid for jdewitt work, lists each row with its instance id, seconds and cost, and states the
totals — including the two the run's own summary got wrong.

| scope | ledger files | rows (gross) | dry-run rows | billable rentals | cost |
|---|---|---|---|---|---|
| committed evidence (`verification/**/*ledger*.tsv`) | **6** | 17 | 3 | 13 | **$1.99** |
| host run dirs only (`/home/dario/extra-*`, `jw-cr`, `rdo-cr*`, `sae-cr*`) | 30 | 81 | 20 | 52 | $7.45 gross → **$6.33** deduplicated |
| both, deduplicated by (instance, window, price) | **36** | 98 gross / 63 unique | 23 | 52 | **$6.33** |

A row repeated across ledgers (a copy) is counted once in the deduplicated total and named
in `duplicates`; a dry run (the runner's placeholder instance id `1111…`) is kept as a row
at $0.00, because the row count is part of the record.

## The reconciliation

The run summarised itself as **"$1.94, 12 ledgers, 31 rows, 0 live rentals."** None of those
three counts survives:

- **"12 ledgers" is a row count.** The committed evidence was five ledger files with twelve
  rows totalling $1.12 (six files / 17 rows / $1.99 once the MoE held-out ledger landed).
- **"31 rows"** matches no ledger set on this host: the committed evidence had 12 rows
  (17 once the MoE ledger landed) and the full run has 98 gross / 63 unique.
- **"$1.94"** is not reproducible from any subset of the ledgers; the two defensible numbers
  are **$1.12** (the committed evidence at the time) and **$6.33** (the deduplicated run
  total).
- The audit's own scan — **29 ledgers / 75 rows / $6.25** — is the same host-only scope one
  row and one copied job-ledger earlier: the last `holdout_moe` window
  (`11:08:07→11:37:10`, $0.33) landed after it, and the job-level copy of that ledger landed
  at 11:46. Host-only now holds 30 files / 81 gross rows / $7.45 gross, which collapse to
  **53 billable rows on 52 distinct rentals at $6.33**.

## "0 live rentals", scoped

The claim survives **only** over the rentals these ledgers name: every billable row carries
a terminal status (`ok`, `failed`, `stopped`, `killed`), and `non_terminal_rows` is empty.

It is **not** a statement about the provider account, and the JSON says why: `rift instance
list` on this host returns `Token has expired`, so the instance list could not be read.
Named, so the scope is explicit:

- the unrelated `/mnt/ssd/qwen4max-sbx` workspace carries 27 ledgers of its own (1,755 rows,
  October 2026, a different project) and is outside this scope;
- one instance (`26b8e540…`) appears twice with different windows — a failed job and a reused
  box, $0.03 + $0.18, both terminal.

## Reproduce

```bash
python verification/ledger_manifest.py               # writes verification/ledgers.json
python verification/ledger_manifest.py --check       # exit 0 only if totals and digests hold
python verification/ledger_manifest.py --print-rows  # the full table
```

The `repository` scope recomputes in any clone. The `host_only` scope needs the run
directories, which are named in the JSON by absolute path.
