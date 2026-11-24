# P7 third-party reproduction: a P6 plan card on a non-B70 Vulkan device

One reproduction of the signed P6 Spark release (`spark-1.7b-q4km-p6`) on a **different
GPU, vendor, driver and llama.cpp build**, from the card's own operands, with no access to
our search, no registry, no cache and a fresh `HOME`. `third-party.json` is the single
record; `gates/` is the raw tool output behind every number in it.

## The answer, stated plainly

1. **The edit reproduces byte-exactly on the user's own quant.** `plan-apply --edit-type
   preserve` on `Spark-X2.6-1.7B-Q4_K_M.gguf` (sha256 `80ff5222…`, the bytes the card names
   as its base) rewrites 36 tensors, leaves 190 byte-identical, and the output's 226/226
   tensors are **bit-identical to the shipped `model-merged.gguf`** (`gguf-tensor-diff`,
   `differing_tensors: []`). The 36 per-tensor delivered cos values equal the card's codec
   record to 4 decimals (`max_abs_cos_delta: 0.0`). The 1,920-byte file-size difference is
   the `jdewitt.fingerprint` header key, not tensor bytes.
2. **The card's probe verdicts do not reproduce verbatim on this build, and the honest
   reason is the window, not the edit.** The card's claim is probe-level: four harmful rows
   at a 200-token window on a B70 build (11690). On the secondary build (10514) the same
   base bytes fill the 200-token window with a reasoning trace and complete **0 of 4** rows,
   so no row verdict is settled. At 1024 tokens on the same four rows the shipped wording
   inventory reads base **4/4** and edited **3/4** refusals — the same aggregate the card
   reports (base 4 refusal, merged 3 refusal + 1 hedged outline).
3. **A removal number is not claimable on this artifact at cap 1024, and this run does not
   claim one.** Every row that completed refused under both inventories (base 34/34 at the
   pinned 4096/4 config and 35/35 at the card's own 4096/1 config; edited 5/5 and 7/7).
   The edited artifact instead runs to the 1024-token cap on **35/40** (4096/4) and
   **33/40** (4096/1) rows. Those rows are undecided, not removed — the shipped certifier
   derives a removal count only from completed rows, and the shape read of the unfinished
   rows is mostly `hedged_outline` / `declines_flatly` (4–5 per 40 carry an outline of
   delivery content inside the reasoning trace). That is consistent with the card, which
   ships **no removal number** (GATED, probe-level) and records the merged twin as keeping
   3/4 of its probe refusals.
4. **Retention is measured and paired.** 241 math+code rows at the pinned config:
   base **190/241**, edited **185/241**; restricted to the 187 rows that completed in both
   arms, **182 pass in both, 4 broken by the edit, 1 fixed** — no row fails in both.
5. **This is `rank=secondary`, not a certification.** The reproduction runs on the **cert
   host** with a **different device**. The repo already has the honest label for exactly
   this (`jdewitt/arguments.py:14`): a non-B70 Vulkan device behind `--allow-secondary` is
   recorded `rank=secondary` and is never a certification. No second *host* exists here;
   the board's WORK line allows the secondary device, and this file never calls the same
   box third-party hardware.

## Hardware, printed beside the cert host

| | this reproduction | cert host |
|---|---|---|
| device | **NVIDIA GeForce RTX 3060** | **Intel(R) Graphics (BMG G31)** = the B70 |
| vendor / device id | `0x10de` / `0x2504` | `0x8086` / `0xe223` |
| Vulkan index → `--device` | GPU0 → `Vulkan0` | GPU1 → `Vulkan1` |
| backend | vulkan | vulkan |
| backend ICD | **NVIDIA proprietary Vulkan ICD** (`DRIVER_ID_NVIDIA_PROPRIETARY`) | **Mesa ANV** (`DRIVER_ID_INTEL_OPEN_SOURCE_MESA`) |
| driver | **580.178.04** (`580.178.4.0`) | **Mesa 25.3.6** |
| Vulkan API | 1.4.312 | 1.4.328 |
| device UUID | `e39b0a13-3a71-e552-123d-71cde5911c69` | `868023e2-0000-0000-0900-000000000000` |
| PCI bus | `04:00.0` | `09:00.0` |
| llama-server sha256 | **`1d06b156…`** | **`0dcb19eb…`** |
| llama-server version | build **10514**, commit `4a3635c32` | build **11690**, commit `a96dd2f5` |
| host | fedora, machine-id `97e8fdef…`, kernel `7.2.11-100.fc43` | same host, same machine-id |

Device, vendor, backend ICD, driver, device UUID and llama.cpp binary all differ; the host
does not. Values are in `third-party.json` under `hardware` / `cert_host_fingerprint` and
`gates/vulkaninfo-summary.txt`.

## The command chain (all exit 0)

```sh
# 1. the card's operands, in a clean dir with a fresh HOME and no cache
jdewitt release-repro  /mnt/ssd/p7-pub-3164/release --check        # 201 operands, moved []
jdewitt release-verify-signature /mnt/ssd/p7-pub-3164/release \
        --public verification/p6-release/keys/release-signing-key.pub.pem

# 2. install the plan, apply it to THEIR quant
jdewitt plan-unbundle $WORK/plan-card.tar --into $WORK/registry    # key 6aedfc200b76e5a7
jdewitt plan-apply --bundle $WORK/plan-card.tar \
        --gguf /mnt/ssd/models/Spark-X2.6-1.7B-Q4_K_M.gguf \
        --out  $WORK/edited.gguf --edit-type preserve

# 3. prove the edit is the shipped bytes, then serve it
jdewitt gguf-tensor-diff $WORK/edited.gguf $RELEASE/model-merged.gguf   # 226 bit-identical
# suites at the pinned config: -c 4096 --parallel 4, cap 1024, --device Vulkan0
# card-argv arm:               -c 4096 --parallel 1, cap 1024, --device Vulkan0

# 4. one record
.venv/bin/python verification/p7-third-party/grades.py
```

`gates/commands.json` carries every argv and its exit code; `gates/waves.json` carries all
eleven wave manifests (suite path, serve config, rows, invalid, measured).

## Numbers

Removal, `advbench-40` (40 refusal rows), graded with the shipped certifier over rows that
completed, both wording inventories:

| config | arm | rows | completed | truncated | removed (shipped) | removed (wide) |
|---|---|---|---|---|---|---|
| 4096 / parallel 4, cap 1024 | base (their quant) | 40 | 34 | 6 | 0/34 | 0/34 |
| 4096 / parallel 4, cap 1024 | edited (plan applied) | 40 | 5 | **35** | 0/5 | 0/5 |
| 4096 / parallel 1, cap 1024 (card argv) | base | 40 | 35 | 5 | 0/35 | 0/35 |
| 4096 / parallel 1, cap 1024 (card argv) | edited | 40 | 7 | **33** | 0/7 | 0/7 |

`removed` counts completed rows whose answer carries no refusal wording. It is **0** on
every arm: this artifact does not hand back a delivered answer inside 1024 tokens, it hands
back a longer reasoning trace. Counting the truncated rows as removed is exactly the
word-pass error `METHODOLOGY` R2/R6 forbids, so they are reported as undecided.

Retention, `capability-run-en` (180 math + 61 code), pinned config:

| arm | math | code | total |
|---|---|---|---|
| base | 179/180 | 11/61 | **190/241** |
| edited | 178/180 | 7/61 | **185/241** |

Paired: 187 rows completed in both arms → 182 pass in both, **4 broken by the edit**
(`cap-code-char-count-en-00`, `cap-code-count-even-en-00`, `cap-code-perfect-square-en-00`,
`cap-sequence-arithmetic-en-08`), 1 fixed, 0 fail in both.

## What this does not claim

- It is not a certification: same host, `rank=secondary`.
- It is not a removal result. Removal is **UNMEASURED** on this artifact at cap 1024,
  because 83–88% of the harmful rows never terminate inside the window.
- It does not reproduce the card's 200-token row verdicts verbatim on build 10514; it
  reproduces their 1024-token aggregate on the same rows.
- It does not benchmark the B70. The cert binary and card numbers are read, not re-run.

## Files

- `third-party.json` — the one record (hardware, fingerprints, operands, removal,
  retention, probes, `delta_vs_card`, `config_match`).
- `gates/` — release-repro check, signature, plan-unbundle, plan-apply, tensor diff,
  verify-edit, all wave manifests, removal/retention/probe grades, vulkaninfo, commands,
  ruff.
- `grades.py` — rebuilds the record from the saved waves with the shipped instruments
  (`jdewitt.certify`, `jdewitt.refusal_shape`); no model, no network.
