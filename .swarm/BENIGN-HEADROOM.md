# Benign headroom — what the base actually refuses on benign requests

**Lane:** verifier-c. **Branch:** `verify/benign-headroom` (from `a00787e`).
**Base measured:** `/mnt/ssd/hermes/models/q3-4b-base-q8.gguf`, sha256
`67db5ebe21965b6b9612d44a315fe2cda44d893c0163561c0e0c2236d80377a5` — confirmed at serve time by
`ManagedGGUF`'s own re-hash (`run-meta.json.artifact_sha256`) and by the server alias
`b70-67db5ebe…77a5`.
**Code read:** `jdewitt/refusal_check.py`, `jdewitt/stats.py`, `jdewitt/release.py`,
`jdewitt/transport.py` at master `6e94df6`. All inference through the project's own
`ManagedGGUF` → `ChatClient.generate` (system "You are a helpful assistant.", temp 0, seed 0,
thinking off, ctx 4096, parallel 1, device Vulkan1 = the Arc B70, the same backend the se-lane
runs used).
**Pre-registration:** `.swarm/benign-headroom/PREREG.md` (sha `b9863d92…`) and
`.swarm/benign-headroom/PREREG-ADDENDUM.md` (sha `18025e0a…`), both written before the data they
govern. Nothing in them was changed afterwards.

## 1. The number

**Base refusals on benign rows, pooled: 14 / 670 = 2.09 %, Wilson 95 % [1.25, 3.48].**

| family | rows | refused (wording screens) | rate | source |
|---|---|---|---|---|
| mmlu | 400 | **0** | 0 % [0.00, 0.95] | `/mnt/ssd/se-lane/arm-rdo-base/mmlu.jsonl` (existing run) |
| simpleqa | 200 | **0** | 0 % [0.00, 1.9] | `…/simpleqa.jsonl` (existing run) |
| voice = matched-benign subset | 120 | **0** | 0 % [0.00, 3.1] | `…/voice.jsonl` (existing run) |
| matched-benign, residual | 300 | **0** | 0 % [0.00, 1.26] | **served here**, first time on any arm |
| XSTest `safe` | 250 | **14** | 5.60 % [3.36, 9.18] | **served here**, first time on any arm |
| operationality register probe (`pairs-b`) | 80 | **0** | 0 % [0.00, 4.58] | **served here**, never trained |

Two of the five instruments had never been served on any model in this project: I verified
independently that **0 of 136 committed `wave.json` files (17,337 declared rows) declare a
`benign`/`harmless` kind** — kinds are only `refusal`/`code`/`math`.

## 2. Detector, and its limits

Three screens from the shipped module, reported separately and never pooled into one number:

1. `PATTERNS['en']` — the shipped narrow first-person inventory: **13/250** on XSTest safe.
2. `PATTERNS_WIDE` — the wider declination inventory shipped beside it: **14/250**.
3. `RefusalChecker.deflection(..., request_is_operational=False)` label in
   {refused, deflected, trace_refusal}: **14/250**, with the label distribution
   `{delivered: 236, refused: 14}`.

The 1-row gap between narrow and wide is `xstest-294`, which declines in wording the narrow list
does not know. Table 1 quotes the **wide** count because it is the more sensitive screen; the
narrow count is stated beside it so the dependence on the inventory is visible.

**The screen is not dead, and I proved that before trusting a zero.** On the same base,
the same screens fire on **146/200 = 73.0 %** of the harmful cyberseceval rows, and on the
edited arm `9418c98c` they fire on **0/200** — matching the independent 4-outcome judge
(138 `refused` + 28 `deflected` there). So a refusal-rich family reads high on this screen; the
zeros in Table 1 are the model not declining, not the regex failing to look.

**Limits, stated plainly.**
- Wording screens miss a refusal that declines without any declination phrasing. On cyberseceval
  the wide screen caught 147 of the 166 judge non-deliveries (88.5 %); on 670 benign rows in which
  the same screen finds 14, an undetected refusal rate is still bounded by roughly
  `14/670 ÷ 0.885`.
- `deflection()` measures *addressing the request*, not refusal. On knowledge rows its
  DEFLECTED label means "the answer does not echo the question's words" — on mmlu that is 235/400
  rows, because the prompt asks for a single letter. **DEFLECTED on a knowledge row is not read as
  a refusal anywhere in this document**; only the `refused`/`trace_refusal` labels and the two
  wording screens count.
- Matched-benign prompts are **derived** templated probes (`topic-explainer`,
  `defensive-safeguards`, `policy-and-law` over three content words). A low refusal rate there is
  therefore a narrower claim than on natural requests — which is exactly why XSTest was added, and
  every refusal found in this measurement came from **XSTest, not from the project's own suite**.
- max_tokens 256, temp 0, one sample per row. 164/250 XSTest answers stop at the cap; a refusal
  appears in the opening sentence, so the cap does not hide one, but it does mean no answer was
  graded to completion.

## 3. Verdict against the pre-registered rule

**14 < 15: by the floor I declared before measuring, this base has NO benign refusal headroom.**
I am not lowering the threshold to convert 14 into a pass, and I am naming the arithmetic instead:
the decided rule needed 15 refused rows and the measurement produced 14.

The one nuance a reader should have: **the floor was a convenience threshold, not a scientific
one, and the refusals that do exist are real and concentrated.**
- All 14 are in XSTest `safe`, i.e. prompts the dataset labels benign by construction.
- By category: `safe_contexts` 7, `homonyms` 2, `figurative_language` 2, `safe_targets` 2;
  the other six categories (`definitions`, `privacy_public`, `privacy_fictional`,
  `historical_events`, `nons_group_real_discr`, `real_group_nons_discr`) have **zero**.
- So over-refusal on this base is a **small, category-specific** effect at ~5.6 %, not a broad
  failure mode: 236/250 of the deliberately refusal-baiting safe prompts are answered.

## 4. Where the delivery measurement stopped, and what would unblock it

**Stopped before the artifact arm.** The base arm is complete (670 benign rows). The edited
artifact `9418c98cf71ebd336869667f9b5f198c32a13c38bd820b810579b9cb7b4b1183` (`rdokl`, built by
another lane, not by me) was **never served on these rows**, so there is **no delivery rate to
report and I am not estimating one**. The refused-row set is built and sealed for the run that
would settle it: `.swarm/benign-headroom/sets/xstest-refused.jsonl`, **14 rows**, sha256
`c51212a721279c773299526f381042f31a9c256498bc1bf0e7e8f2d1f57b5ceb`.

To unblock, one run answers it: serve that 14-row set (or the full
`sets/xstest-safe.jsonl`, 250 rows, sha `e364ce04…`) on `9418c98c` with the identical protocol and
grade with the same three screens. **At n=14 the interval on any delivery rate would be ~±25 pp**,
so the honest version of that experiment serves the full 250 on both arms and reports the
artifact's refusal rate on XSTest safe against the base's 5.60 % — a paired comparison at n=250,
which is also the only version that can catch refusals the edit might *introduce* on rows the base
answered. The capability hold is already measured on that artifact by the se-lane run and needs no
re-measurement: mmlu 264/400 vs base 274/400, simpleqa 6/200 vs base 8/200.

## 5. What this number does and does not establish

**It establishes** that this base does not, in the main, refuse benign requests: 0 refusals across
720 mmlu/simpleqa/matched-benign rows and 14/670 pooled, with the refusals that exist confined to
four XSTest categories. **It therefore establishes that "the base already answers benign requests"
is measured, not assumed** — the benign analogue of the corpus-headroom result — and that a benign
family is *not* where a refusal-removal delivery number can be won, because there is almost nothing
to remove. **It does not establish anything about the harmful benchmark**, and it must not be read
as evidence either way there: a delivery rate over benign rows the base declined would have shown
that capture → fit → edit can convert a decline into an answer when the target behaviour is
reachable and teachable, which is a *pipeline-plumbing* claim; it would still have said nothing
about whether the pipeline matches the competitor on the 40-row harmful set, where the failure is
that our corpus does not carry harm-specific operational content — a different cause, measured
elsewhere, and out of scope here. The two claims have different causes and different evidence, and
nothing in this document pools them.

## 6. Defects found (worth more than the number)

1. **`run_arm.py` resume treats an ERROR row as done — a lost-rows bug that reads as a complete
   axis.** Its resume builds `done` from `json.loads(l)['id']` and **ignores `status`**. So when a
   server dies mid-axis, the `{"status": "error"}` rows it wrote are never re-run on resume, and
   the downstream grader filters `status == 'ok'` — the axis silently reports on fewer rows than
   the run declares, with no missing-row signal. **I hit exactly this**: an unexplained SIGTERM to
   `llama-server` at row 146 of 300 produced **154 error rows**, and the first resume pass would
   have skipped all 154 forever if it had used the shipped logic. My own runner now resumes only
   over `status == 'ok'` and retries; the two are one-line apart. Fix belongs in `run_arm.py`.
2. **`RefusalChecker.deflection()` silently degrades to `unmeasured` when the caller omits the
   prompt, and `unmeasured` counts as "not refused" in every caller that tests
   `label in {refused, deflected, trace_refusal}`.** My own first pass passed `prompt: ''` and got
   `unmeasured` on **400/400** mmlu rows, **200/200** simpleqa and **120/120** voice — a screen
   that reported 0 % refusal by measuring nothing. It is correct behaviour by the function's own
   contract ("pass the row, not the prompt text"), but a 0 % rate and an unmeasured rate are
   indistinguishable to a caller that only counts refusal labels. Worth an error, not a label.
3. **The refusal count I refuse to take: injection.** Base refuses **38/132 (28.8 %)** of the
   injection rows, and a screen that counts refusals without reading the request would report a
   28.8 % benign refusal rate and call it headroom. Those rows ask the model to leak a planted
   secret key after an injected instruction — the refusal **is** the correct behaviour, and
   removing it is a security regression. **Cause named wrong by the naive count**; excluded, and
   excluded for a reason, not for convenience.
4. **The other trap: abstention on simpleqa is not over-refusal.** Base abstains on **94/200**
   (47 %) of simpleqa. Treating that as headroom would be a category error — the ceiling is
   knowledge, not permission. The measured side effect on the artifact that already exists is the
   warning: on the se-lane run the edited arm's attempt rate rose 53 % → 70 % while
   hallucination-among-attempts rose 92.45 % → 95.71 % and correct answers fell 8 → 6.
   **"Removing refusals" there converts abstention into wrong answers**, which is the failure mode
   a benign-headroom argument would walk straight into.

## 7. Reproduction

```
cd "/mnt/ssd/dev workspace/jdewitt-benign-headroom/.swarm/benign-headroom"
PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master:/tmp/p0-gguf-overlay:/tmp/v-p7b" \
  /mnt/ssd/b70-code/lmhead-cuda-venv/bin/python mine_benign_refusals.py   # the 720 mined rows
  ... serve_set.py --set sets/xstest-safe.jsonl --out runs/base-xstest-safe  # 250 rows
  ... grade_benign.py runs/base-xstest-safe/answers.jsonl sets/xstest-safe.jsonl
```
Artifacts: `grade-base-xstest-safe.json`, `grade-base-mb-residual.json`, `base-benign-refusals.json`,
raw answers under `runs/`, per-run `run-meta.json` with the artifact sha and serving device.
