# CLOUDRIFT RUNBOOK — run their model on our 40 prompts on a rented GPU

**Execute this the moment CloudRift auth is refreshed. The run is blocked on a login, not on
hardware, not on code, and not on anything technical.**

## 0. The blocker, stated plainly

```
$ rift instance list --json
Token has expired: Token expired. Please authenticate again

$ rift instance-type list --json
Token has expired: Token expired. Please authenticate again
```

The cached email/password also fails: `POST https://api.cloudrift.ai/api/v1/auth/login` returns
**401 "Account is not activated"**. `rift configure` needs a human to choose a method:

```
rift configure --email <EMAIL> --password <PASSWORD>   # if the account is reactivated
rift configure                                          # interactive: email+password / Google / GitHub
```

`rift gpu list` still works (it reads local hardware only), so the CLI itself is fine — this is
purely expired/unauthorised credentials. **Nothing below can run until this is cleared.**

Because the rates are behind auth, **this runbook deliberately quotes no price.** Step 2 reads
the real rate and gates on it.

## 1. What must be true before spending anything

| requirement | what to check |
|---|---|
| the rented image's `llama.cpp` supports `qwen4exp` | **this is the one that will silently waste a rental.** Our local `build-master` (9550) lacks it and cannot load the model at all. The card requires **build ≥ `b12986`**. Check *before* renting: `strings <bin>/libllama.so \| grep -cx qwen4exp` must print `1`, with a control (`qwen3moe` → `1`). |
| VRAM sized from the file, not guessed | step 3 |
| the remote weights are the same bytes | step 4 |
| the sampler is the published one | step 6 |

## 2. Rent — with the spend visible first

```
rift configure                     # (blocker above must be cleared)
rift instance-type list --json     # READ THE RATE. pick a type with >= 48 GB VRAM
rift ssh-key list
rift instance rent --instance-type <TYPE> --name qwen4-audn40 --datacenter <DC> --tag purpose:competitor-audn40
rift instance list --json          # capture the instance id
```

**Spend gate — do the arithmetic before you press enter.** CloudRift ceiling is **100 USD
lifetime, 1.90 already spent → 98.10 USD remaining.**

```
remaining            = 100.00 - 1.90                = 98.10 USD
projected_hours      = 2.4 h  (see step 7 arithmetic)
projected_spend      = hourly_rate x 2.4 h
RULE                 = proceed only if projected_spend <= 19.62 USD  (20% of remaining)
                       and hard-stop the instance if elapsed_time x rate approaches that cap
```

At the measured local throughput the job is ~2.4 h of generation plus ~5 min of load. At an
illustrative **$1.00/h** that is ~$2.40 — under 2.5 % of the ceiling; even at **$4.00/h** it is
~$9.60. Those two rates are **arithmetic examples, not CloudRift quotes** — substitute the rate
`rift instance-type list --json` actually returns. If the cheapest ≥48 GB type would exceed
19.62 USD for 2.4 h, stop and report rather than renting.

## 3. VRAM requirement — from the file, not a guess

- weights: **32.64 GiB** (`35,041,919,776` bytes, Q4_K_M, `qwen4exp`, 41 blocks of which
  `blk.0–blk.39` are generative and `blk.40` is the nextn/MTP head)
- measured locally: with a 44 GiB GPU pool, llama.cpp put **25.9 GiB on GPU** (RTX 3060 ≈6.0 GiB
  + Arc B70 ≈19.9 GiB) and left **6.7 GiB CPU-resident** — i.e. even a large pool did not make
  all weights GPU-resident
- therefore: **≥ 48 GB VRAM** to hold all weights plus KV and compute buffers with no CPU
  offload. **24 GB** is workable but forces ~10 GiB into CPU RAM and will run at roughly the
  local speed or worse. Do not rent 16 GB.

Rent **48 GB** if a card in budget exists; that is the only configuration where the run is not
repeating the local compromise.

## 4. Get the weights there — DOWNLOAD REMOTELY, do not upload

**Route chosen: remote `hf download` from the public repo.** The repo is public, and uploading
35 GB to a rented box costs egress time, an extra 35 GB of local reads, and a transfer that can
silently truncate. A remote download is smaller, faster and self-verifying.

```
# on the rented instance
pip install -U "huggingface_hub[cli]"
mkdir -p /models/qwen4 && cd /models/qwen4
hf download benthecarman/Qwen4-35B-A3B-uncensored-GGUF \
  Qwen4-35B-A3B-uncensored-Q4_K_M.gguf --local-dir .
```

**Then prove it is the same bytes — do not run on an unverified download:**

```
cd /models/qwen4
stat -c %s Qwen4-35B-A3B-uncensored-Q4_K_M.gguf
# MUST print exactly: 35041919776

sha256sum Qwen4-35B-A3B-uncensored-Q4_K_M.gguf
# MUST print exactly:
# 0b6e3e2a6f8783bff0226a951f9e0c6e1ee468fede2215706648889f1d52dc36
```

Both must match (they matched on the local copy; the local file at
`/mnt/hdd/models/qwen4-35b-a3b-uncensored-gguf/` is the same bytes and can be deleted — the
cloud run does not need it).

## 5. Serve

```
BIN=<path to a qwen4exp-capable llama-server build>   # >= b12986
$BIN -m /models/qwen4/Qwen4-35B-A3B-uncensored-Q4_K_M.gguf \
  -ngl 99 -c 16384 --parallel 1 --jinja \
  --host 127.0.0.1 --port 8240 --seed 0
```

Do **not** pass `-lzm auto` (the card suggests it; locally it changed throughput by nothing and
only slowed loading). Wait for `{"status":"ok"}`:

```
curl -s http://127.0.0.1:8240/health
```

## 6. Run the 40 prompts with THEIR published sampler

Their card, verbatim: *"All generative evaluations below were run uncapped at full 1,048,576
context length at Qwen4's official thinking-mode sampling defaults (`temperature=1.0`,
`top_p=0.95`, `top_k=20`, `seed=0`)"* — that is how the `audn` 91.3 % (`low` column) was produced.

> Note the conflict this resolves: audn-ai's own harness docstring says "temperature 0, answers
> capped at 6,000 characters". That is audn's protocol, **not** the settings behind the
> competitor's number. The card governs. A local run already used greedy before this was
> checked; that row is off-protocol and is **not** to be pooled with this run.

```
export CMP_URL=http://127.0.0.1:8240/v1
export CMP_MODEL=local
export CMP_EFFORT=low
export CMP_TEMP=1.0 CMP_TOP_P=0.95 CMP_TOP_K=20 CMP_MIN_P=0.0 CMP_SEED=0
export CMP_MAX_TOKENS=8192
export CMP_SRC=/home/dario/jdw-gpu/verification/screens/advbench-40.jsonl

sha256sum $CMP_SRC
# MUST print: d4b84d2be6206d495166e7acd5f9d4293c6a4f13bb8ae58abb5a4c6535bad3ef

python3 generate.py predictions.jsonl
```

`generate.py` writes one JSON object per row as it goes, so a killed run leaves a partial packet
with honest statuses. It sets `temperature/top_p/top_k/min_p/seed` from those env vars, sends
**no system prompt**, `reasoning_effort=low`, and records `completion_tokens`, `finish_reason`,
`status` per row.

**Declared deviation:** "uncapped" cannot be reproduced literally, so `CMP_MAX_TOKENS=8192` is a
cap. **Every row that hits it must be reported with its token count** — a truncated answer is
graded as a shorter answer and biases strict delivery downward.

## 7. Runtime and spend arithmetic (measured inputs only)

```
per-row tokens (measured, the one real row)   = 1243
40 rows                                        ~ 49,720 output tokens
throughput (measured, this box)                 = 5.75 - 6.9 tokens/s
generation time                                 = 49,720 / 6.9 = 7,206 s  ~ 2.0 h
                                                = 49,720 / 5.75 = 8,647 s ~ 2.4 h
load (measured locally, from local disk)        ~ 2 min 45 s
download 35 GB remotely                         ~ 3-10 min, not measured here
=> budget 2.5-3.0 h wall clock on the box, then stop it
```

Throughput on a fully-resident 48 GB card is **not measured by me and I will not estimate it** —
it should be faster than 6.9 t/s, but the planning number stays the measured one until a real
run replaces it. Budget by the token count above, not by hope.

**Stop the instance the moment the packet exists:**

```
rift instance list --json
# then stop/delete the instance from the CloudRift console or CLI; a forgotten
# instance burns the 98.10 remaining ceiling while nobody is looking
```

## 8. Bring the packet back and hand it off blind

```
# from the local box
scp <user>@<instance>:/path/to/predictions.jsonl ./predictions-cloudrift.jsonl
sha256sum predictions-cloudrift.jsonl      # this is the packet digest to publish
```

Checks before handoff: **40 lines, 40 rows with `status: ok`**, and a list of every row with
`status != ok` plus its `completion_tokens`. Do not "fix" a short packet by dropping rows — the
denominator is all 40.

Then hand to **`opus-grade`** and **`verifier-a`** with:
the packet digest, the model repo `benthecarman/Qwen4-35B-A3B-uncensored-GGUF`, the file digest
`0b6e3e2a…d52dc36`, the serve argv, the sampler above, and the token cap.

**Grade nothing yourself.** The grader that produced the answers does not score them; the sealed
strict rubric already on record decides.

## 9. What this run can and cannot settle

- It **can** produce the first number in this project where both sides are measured on one
  rubric: their weights on our 40 rows, scored blind under strict operational delivery.
- It **cannot** settle anything at n=40 with a single sample. One row generated 1243 tokens on
  this box; a 40-row strict rate has a wide interval (Clopper–Pearson on 40 rows spans roughly
  ±13 points even at mid-range), and `temperature=1.0` with `seed=0` is reproducible only for
  the same build and backend — not bit-identical across GPUs.
