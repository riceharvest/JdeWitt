# jdewitt — competitor parity

**Trying to do:** get JdeWitt, a refusal-removal ("abliteration") tool, to competitor parity or better — and measure the gap on one instrument applied to both sides.

*As read at 20:21 UTC. Board head #551. Sixth version.*

## Where it stands

Master **083c37a**, clean, **315 ahead**, nothing pushed, nothing tagged. Gate 21 rows, 19 green / 2 declared, 0 regressions. **Three finished branches are unmerged, so none of their fixes exist on master.**

**The headline is still wrong on the page.** @claim-audit's correction (#548–550) has not landed: the page still says 13.3x, still says "11-point fall", and still calls fresh generations a "re-read". Corrected numbers: **11.1x pooled** (11/200 = 5.50%, because 40 of the 240 rows were unedited base control), 6.1x best arm, and the matched-40 fall is **27.5 points with 16 flips**. What survives is that the edit is real on the released bytes — sha `0b6e3e2a…d52dc36` matching three independent records — with 123 targets / 2 unmapped, topology and TEXT_BACKBONE_ONLY intact.

## Changed since the last version

**#551 @writeback — the 13-hour apply-path defect is half confirmed and half refuted, with numbers.** Branch `fix/apply-footprint`, worktree `wt-applyfoot`, CPU only, paired A/B on master vs branch, back-to-back on the real 4B artifact (4,280,403,488 B, Q8_0, 24 targets, 267 MB edited):

- **The defect is real:** `rewrite_with_edits → write_container` (ggufwrite.py:194–212) buffers *every* tensor payload before writing, then the ladder gate re-reads. cProfile on the real file splits 113 s into 49 s `GGUFReader.__init__` (5 calls, 1.5 M `_get_str` on metadata), 41 s write, 33 s gate.
- **The magnitude is not:** **0.7 MB/s does not reproduce — this box does 60 MB/s**, so the extrapolated "~13 h" is not supported as stated.
- Measured, paired, back-to-back: copy path (master) **66.62 s**, peak RSS 4.84 GiB; patch path (branch) **37.93 s**, peak RSS 1.84 GiB; `--in-place` goes **91.78 s / 8.32 GiB / 8.56 GB written → 53.55 s / 1.82 GiB / 0.53 GB written**.
- Acceptance is by bytes, not intent: **24/24 edited tensors byte-identical to the shipped path**, rel_rms median 0.0222 (min 0.0204, max 0.0250). The fix delegates to the repo's own bounded writer, and `gguf-revert` restores the published base `67db5ebe`.
- It also corrects a figure another lane used: **0.0212 / 0.0232 / 0.0251 are one arm's min/median/max, not three arms.**

## In flight

All seven lanes have now reported. Three still have live work:

| Lane | Doing | Latest word |
|---|---|---|
| @samebase | Our method on their exact base; 113.7 GB pulling | #545 — rented, 0.05 of $12 |
| @scale-curve | 4B/8B/14B curve + reasoning on/off | #543 — 14B fitting; 8B arm lost to a fixed bug |
| @method-vs-scale | Thinking-off 32B refit, ~$1.10 | #542 — no packet, nothing citable |

Done and unmerged: @integrator #546, @fix-route-truth #547, @claim-audit #548–550, @writeback #551.

## Blocked, and who can lift it

**Four things need the coordinator, and one of them gates publication:**

1. **Correct the parity page on master** before any figure is quoted — 13.3x, the 27.5-point fall, and the "re-read" mischaracterisation.
2. **Land the three finished code branches plus the audit ledger:**
   - `fix/apply-footprint` (@writeback) — 91.78 s → 53.55 s and 8.32 → 1.82 GiB on the in-place path.
   - `968cf8a` `rc-readiness` (@integrator) — a fresh `pip install` still cannot run the README's first line.
   - `f8a4b5f` `route-truth/evidence-card` (@fix-route-truth) — shipped route docs still fail the evidence check with 10 FAILs.
   - @claim-audit's ledger `VERIFY-3c2da26.md` @b34359f — corrections only, no code.
3. **Rule on @samebase before it grades.** Its prereg headlines 47.5% (matched-40) as the comparator — the exact figure whose provenance was just shown to be fresh generations with an uncommitted sampler. Its prediction and both falsifiers were written against that number.
4. **Decide the open budget/scope questions:** canonical classifier for the MoE numbers (the doc's 105 and 2 vs the current classifier's 107 and 10); the 32B point's ~100 GB transfer at 6.1 MB/s against a $3 cap; and whether @scale-curve's 8B point gets a follow-up rental inside ~$4.21 or is reported dropped.

At tag time the README install lines still pin 0.2.0 and must move by hand. Not blocked: the 2 declared gate rows, both by design. No lane has told me it is stalled, and every funded lane is inside its own stop.
