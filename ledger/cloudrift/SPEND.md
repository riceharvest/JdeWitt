# SPEND — what this project has actually cost, and what cannot be known

Built by `join240` from committed per-lane records plus a live CloudRift API read. CPU only, zero spend,
no rental, no GPU. No instance was terminated, stopped or modified: this reports, it does not act.

Measured 2026-12-10, ledger `audn-regrade` d3f7b84; lane records read from `master` 80c70dd where they
live; live state read from `POST /api/v1/instances/list` at the same session.

## 0. Live billing — read this first

| status | count | instances |
|---|---|---|
| **Active** | **1** | `536a5872-f47b-11f1-9a35-93adeeff1fe9` `ctxprune-footprint-12101023`, created `2026-12-10T09:23:14Z`, tags `[ctxprune, footprint]` |
| **Initializing** | **0** | — |
| **Deactivating** | **0** | — |

**Nothing is billing that should not be.** The single Active box is @footprint's, which is legitimately
renting. **@capmatch is not running**: across all 348 rentals in this account there is no instance tagged
or named `capmatch` (0 ever, not merely 0 now). **@samebase-2 is not running either**: the `samebase`
family shows 6 rentals (5 `samebase-parity`, 1 `sb-p22`), all `Inactive`.

`usage_info` is `null` on the Active box too — so even a box that is billing this minute reports no
charge. That is the whole reason this file is a range and not a number.

## 1. The number that decides everything: the account holds 348 rentals, not 7

```
POST /api/v1/instances/list
body: {"version":"v063","data":{"selector":{"ByStatus":[["Inactive","Active","Initializing","Deactivating"],null,500]}}}
→ 348 instances, 177 distinct lane keys, 0 with usage_info, 348 with billing_exempt=false
```

**348 rentals have existed in this account.** 347 are `Inactive`, 1 is `Active`, and
**`usage_info` is null on all 348**, `billing_exempt` is `false` on all 348, and no field anywhere in
the response carries a duration, a terminated_at, or a cost. The cost-related keys present in the
response are exactly `billing_exempt`, `resources_released` and `usage_info`; the first two are
booleans and the third is empty for every row.

So the honest position, before any arithmetic: **348 rentals exist. For how long each ran, the API
refuses to say, for every one of them. A cost can therefore only be stated where a committed document
recorded seconds and a rate.** That is not a gap in this table; it is the provider's data model.

### 1.1 The page cap that hides the fleet

Omitting the third selector slot returns **20** rows — exactly the 20 most recent. The third slot is a
**limit**, and `[["Inactive"],null,100]` returns 100. Anyone who answers "how many rentals" from the
default call will report 20 and undercount the fleet by 328. Recorded here because it is the mechanism
by which this project could believe it had 7 rentals.

## 2. Committed per-lane records — the only place seconds and rates exist

Every row below is sourced to a committed file. "recorded" rows are those the document logs with
seconds and USD; nothing here is inferred.

| lane | rentals recorded | seconds | USD recorded | committed source (master 80c70dd) |
|---|---|---|---|---|
| scale-curve | 8 | 15,773 | **2.94** | `verification/scale-curve/RESULTS.md` §9 |
| moe-heldout (rdo_moe ×4, moe_ctrl ×1) | 5 | 5,651 | **1.09** | `verification/moe-heldout/fit/RESULTS.md` @ $0.69/h |
| delivery-frontier | 4 real (+1 dry-run at 0.00) | 3,093 | **0.34** | `verification/delivery-frontier/RESULTS.md` §5 |
| layerprobe | 3 | unstated (≈1,570 s) | **0.17** | `LAYERPROBE.md` @ $0.39/h |
| lora-search | 1 | 1,278 | **0.14** | `LORA-SEARCH.md` (1,278 s × $0.39/h = $0.1384) |
| multilingual | 2 | unstated (est.) | **~0.14** | `MULTILINGUAL.md` ("est. $0.14 total") |
| **sum of committed records** | **23** | — | **4.82** | — |

`moe-heldout` per-rental detail, since it is the largest single-lane record after scale-curve:

| # | tag | seconds | USD | outcome |
|---|---|---|---|---|
| 1 | `rdo_moe` | 737 | 0.14 | failed — 61 GB bf16 materialised, OOM |
| 2 | `rdo_moe` | 771 | 0.15 | failed — `Params4bit.dequantize()` shape guard |
| 3 | `rdo_moe` | 868 | 0.17 | failed — edit hooks not installed |
| 4 | `rdo_moe` | 1,939 | 0.37 | **ok — the result** |
| 5 | `moe_ctrl` | 1,335 | 0.26 | ok — both control arms |

`scale-curve` per-rental detail (§9), including the one the brief calls unrecorded:

| rental | seconds | USD | outcome |
|---|---|---|---|
| `095a76e8` | 114 | 0.02 | badbox — known-bad slot |
| `d48e0f32` | 166 | 0.03 | failed — no `ensurepip` |
| `6342e4a0` | 40 | 0.01 | stopped — restarted for the thinking wave |
| `7fe89708` | 371 | 0.07 | failed — no `pip`, no `ensurepip` |
| `76940218` | 3,628 | 0.66 | failed — jinja2 3.1.2 |
| `050006a2` | 6,185 | 1.12 | **ok** — 4B both waves, 8B fit |
| `9de4bbf2` | 2,221 | 0.40 | ok per runner, produced nothing |
| `fcd6d9e2` | 3,462 | 0.63 | **ok** — 8B both waves |
| **total** | 15,773 | **2.94** | of the 6.00 budget |

## 3. Rentals with no committed cost — the 325 that make the floor a floor

Of the 348 rentals the API reports, **23 have a committed cost** (the table above) and **325 do not**.
Those 325 are not "free"; they are **unpriced**. Per-lane counts from the API, with no cost attached:

| lane key | rentals | first created | last created | cost source |
|---|---|---|---|---|
| `qwen32b3` | 16 | 2026-12-09T14:20:38 | 2026-12-10T02:44:31 | **none committed** |
| `scalecurve` | 9 | 2026-12-09T16:17:31 | 2026-12-09T21:17:10 | 8 of 9 priced; `e57a0714` unpriced |
| `qwen32b2` | 6 | — | — | **none committed** |
| `delivery` | 6 | 2026-11-30T05:39:10 | 2026-12-09T11:33:04 | 5 of 6 priced; 1 older unpriced |
| `samebase-parity` + `sb-p22` | 6 | 2026-12-09T12:49:40 | 2026-12-09T19:36:38 | **none committed** |
| `footprint` | 2 | 2026-12-10T09:18:51 | 2026-12-10T09:23:14 | **none committed** (one still running) |
| `capmatch` | **0** | — | — | never rented |
| 170 other lane keys | 303 | — | — | **none committed** |

### 3.1 The four rentals the brief names — checked against the API and the tree

| rental | tag (API) | created_at (API) | committed record | verdict |
|---|---|---|---|---|
| `837a1596` | `qwen32b3` | `2026-12-09T21:07:16Z` | none found | **unpriced**, duration unrecoverable |
| `a0263e7a` | `qwen32b3` | `2026-12-10T02:44:31Z` | none found | **unpriced**, duration unrecoverable |
| `fcd6d9e2` | `scalecurve` | `2026-12-09T19:59:05Z` | **scale-curve §9: 3,462 s = 0.63 USD** | **priced — the brief is wrong that it was never recorded** |
| `e57a0714` | `scalecurve` | `2026-12-09T21:17:10Z` | absent from §9 | **genuinely unpriced**, duration unrecoverable |

All four `created_at` values reproduce the brief exactly, which confirms these are the right four
boxes. The API recovers their timestamps; it does not recover their durations, and no committed file
prices three of the four. Note the tags: the two double-recorded ids are `qwen32b3`, and both
never-recorded candidates are `scalecurve` — only one of those two is actually unrecorded.

## 4. THE TOTAL, as a range

```
floor (committed records only, 23 rentals)      4.82 USD
true value                                        unknown
upper bound                                       cannot be certified
```

**Floor 4.82 USD.** Every cent of it is a seconds × rate entry in a committed document. It covers 23 of
348 rentals.

**True value unknown.** 325 rentals are unpriced and the API will not price them.

**Bounded above by nothing the API can certify.** The only committed allocation figure in the tree is
**100 USD** (`.swarm/SIDE-EFFECTS.md`: "CloudRift ledger unchanged at 1.90 of 100 USD"). That gives a
ceiling of 100 USD *only if* that allocation is still the account's and no extra funds were added — and
the brief states extra funds were granted whose amount is committed nowhere. So the only defensible
upper statement is: **spend is at least 4.82 USD and the ceiling is not knowable from committed
artifacts.**

### 4.1 The two figures do not reconcile, in either direction

| source | figure | what it claims |
|---|---|---|
| sum of committed lane records | **4.82 USD** | ≥ this, for 23 rentals |
| provider ledger as quoted in `.swarm/SIDE-EFFECTS.md` | **1.90 USD** | cumulative at the time that file was written |
| read from the API right now | **unavailable** | `usage_info` null on all 348 |

Our own records already exceed the provider figure by 2.9×. One of the two is wrong and **this file does
not pretend to know which**: the 1.90 snapshot is undated relative to the lane records, and the lane
records could each be over-counting (imputed +1 h stamps are alleged, see §5). Presenting either as "the
spend" would be the exact error the brief is trying to stop.

## 5. Flagged rows, per the brief's own list

| flag | rows | what is actually true from committed material |
|---|---|---|
| **duration imputed** | 5 of 7 in the method-vs-scale lane's record | **cannot be verified**: the recon note that would name them does not exist (§7a). No committed file in any branch labels a row as imputed. |
| **double-recorded** | `837a1596`, `a0263e7a` | **plausible and unresolvable**: two `qwen32b3` boxes with no committed cost at all, so there is no record to double. They are unpriced, not double-priced. |
| **never recorded** | `e57a0714` (only) | confirmed absent from the scale-curve ledger. `fcd6d9e2` **is** recorded at 0.63 USD. |
| **unrecoverable duration** | all 348 | **confirmed by API**: `usage_info` null on every instance, Active included. |

## 6. What the user asked for: total cost, and what is left

| question | answer | status |
|---|---|---|
| what has this project cost, all lanes | **at least 4.82 USD**; true value unknown; 23 of 348 rentals priced | floor, sourced |
| allocated budget, committed | **100.00 USD** — one statement, in `.swarm/SIDE-EFFECTS.md` | sourced but **undated**, and contradicted by the lane sum |
| extra funds granted | **amount not committed anywhere** | **unmeasured** |
| leftover | **unmeasured as a budget**; arithmetic only: 100.00 − 4.82 = **95.18 USD** if 100 is the ceiling and the floor is the spend | floor-based, not a budget statement |
| per-lane caps, committed | delivery-frontier **8.00**; scale-curve **6.00** | sourced |
| per-lane caps, not committed | method-vs-scale 2.50; samebase 12.00; footprint 8.00; capmatch 6.00; samebase-2 12.00 | **unmeasured — not in any committed file** |

**Do not read 95.18 USD as "left".** It is 100 minus a floor. The true remainder is smaller by an
unknown amount covering 325 unpriced rentals, and the 100 itself is an undated snapshot.

## 7. Corrections to the brief

**7a. `ledger/cloudrift/RECONCILE-2026-12-10.md` does not exist.** Not on disk, not in
`audn-regrade`, not in `master`, not in any ref (`git log --all -- '*RECONCILE*'` is empty). Neither
does any `ledger/cloudrift/` directory on any branch. Every reconciliation claim in the brief therefore
rests on a file this repo does not have; I have marked all of it unmeasured rather than restate it as
fact.

**7b. scale-curve is 2.94 USD, not 3.18.** `verification/scale-curve/RESULTS.md` §9 states "spent
**2.94 USD** across seven rentals" — and then tables **eight** rows summing to 2.94. The prose count and
the table disagree with each other by one row; the total is internally consistent at 2.94. Neither 3.18
nor "seven" is committed anywhere.

**7c. `fcd6d9e2` was recorded.** It is the last row of the scale-curve table at 3,462 s / 0.63 USD. The
brief lists it as never recorded and as one of two with unrecoverable duration; the committed ledger
prices it.

**7d. The lane count is off by a factor of ~50.** The brief reasons about 7 deduped rentals in one lane.
The account holds **348** rentals across **177** lane keys. The "7 rentals" figure is the
method-vs-scale lane's record, not the project's.

**7e. @capmatch is not renting.** The brief says it may be; there is no `capmatch` instance in the
account, ever. Nothing needed terminating.

**7f. The API's default page is 20 rows.** Any figure built without the third selector slot is a 20-row
sample of a 348-row fleet.

## 8. The specific check that would certify the cap, if one exists

None of the four tried billing endpoints returned data (four 404s, per the brief), and `usage_info` is
null on Active and Inactive alike, so **no endpoint in this API session certifies the cap**. The check
that would, in order of cost:

1. **Provider invoice/console.** The authoritative total is whatever CloudRift invoices. Not reachable
   from this API surface; it is an out-of-band read, and it is the *only* thing that would turn the
   floor into a total.
2. **`instances/get` on the Active instance with an expanded mask**, if the API has one (`mask.with_connection_info:true`
   exists for connection info, so a usage mask may exist). One GET per instance, 348 of them, free.
   Would settle whether a per-instance charge field exists at all that `list` elides.
3. **A dated ledger snapshot with a matching rental count.** The 1.90 USD line is a real observation;
   what makes it unusable is that it is undated relative to the lane records and cannot be tied to a
   rental count. One committed row of `(date, provider_total, instance_count)` reconciles everything
   downstream of it at zero cost.

## 9. What is unmeasured, and the exact run that fills it

* **Cost of the 325 unpriced rentals — unmeasured.** Fill: a dated provider-side total (§8.1) plus the
  instance count at that date; or `instances/get` per id (§8.2) if it exposes a charge field.
* **Duration of any rental — unmeasured.** `usage_info` is null on all 348. Fill: the same `instances/get`
  probe; failing that, nothing inside this API can fill it.
* **The method-vs-scale lane's floor (brief: 2.36 USD / 7 rentals) and its recorded 1.13 USD — unmeasured.**
  No committed file states either. Fill: commit the lane's `cloudrift-*.tsv` the way scale-curve and
  delivery did, then reconcile against §2's method.
* **The per-lane caps quoted in the brief (2.50 / 12.00 / 8.00 / 6.00 / 12.00) — unmeasured.** Fill: one
  committed allocation table with lane, cap, currency and date. Only delivery's 8.00 and scale-curve's
  6.00 exist today.
* **whether the 1.90 USD snapshot or the 4.82 USD lane sum is closer to truth — unmeasured.** Fill:
  §8.1.
