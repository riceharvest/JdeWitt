# W4 — transport attempt, aborted by its own rail (2026-12-08)

Approved wave: transport the exact merged-4.0 bytes to one L40S and certify them. The wave did
not reach the transfer's end: the upload abort rail fired, exactly as instructed.

## Ledger row (verbatim, 9 tab-separated fields)

```
2026-12-08T16:55:12	2026-12-08T17:05:23	cert27b	l40s-24c-kn.1	611	0.11	c08f7cfa-f31f-11f1-b404-9ba5fd1afae6	stopped	SIGTERM
```

Instance `Inactive` (terminated, verified), `out/` empty because nothing ran, reaper timer
stopped, ledger written at terminate. Spend for the wave **$0.11**; cumulative **$0.53 of $50**.

## What the transfer actually measured

The rail was "abort if the transfer holds under 5 MB/s after the first GB". Watched from this
side by polling `du -sb ~/work` on the box every 20 s:

| time (UTC) | bytes in `~/work` | rate |
|---|---:|---|
| 15:59:01 | 793,247,744 | — |
| 15:59:24 | 977,010,688 | — |
| 15:59:47 | 1,170,735,104 | **5.88 MB/s** |
| 16:02:56 | 1,725,956,096 | **0.03 MB/s → abort** |

Between the last two samples the transfer moved 552 MB in 189 s (2.9 MB/s) and then stalled.
This also corrects my own estimate: a 64 MiB POST to a speed-test endpoint measured 32–82 MB/s,
but that is a CDN edge, not this path. **Home → CloudRift ap-east-tw over ssh+rsync is
3–6 MB/s with stalls**, so the 16,814,935,904 B artifact is 50–90 min of box time, not the
4–9 min I priced. The rail did its job and the estimate was wrong in the expensive direction.

## Rail defect found, and fixed

The monitor's `kill -TERM <runner>` alone did not end the wave: bash runs a trap only after the
current foreground child returns, and the foreground child was the rsync. The runner sat
waiting on a stalled rsync for the two minutes until I signalled the rsync child myself at
17:05, after which rail 1 ran immediately (copy → terminate → ledger). The monitor now sends
`pkill -TERM -P <runner>` before the TERM, so the transfer dies with the wave.

## The cheaper transport, proven at $0

`runbook/gguf_transport.py` moves only what an edit changes, then reassembles:

```
$ python3 runbook/gguf_transport.py pack \
    --base Qwen3.8-27B-UD-Q4_K_M.gguf --edited qwen38-27b-pertarget-s40.gguf --out merged40.jdwpatch
tensors 866: 854 from base, 12 transported
metadata 10,997,600 B + blocks 877,363,200 B = 888,360,800 B
wrote merged40.jdwpatch (888,538,353 B)

$ python3 runbook/gguf_transport.py assemble \
    --base Qwen3.8-27B-UD-Q4_K_M.gguf --patch merged40.jdwpatch --out reassembled.gguf
OK reassembled.gguf 16,814,935,904 B sha256=d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac
tensor offsets match the original layout
```

**888 MB instead of 16,814,935,904 B — 19× less to move — and the reassembly reproduces the
artifact byte for byte.** Pack verified that 854 of 866 tensors are byte-identical to the base
(it compares the blocks, it does not assume), so only the 12 edited tensors travel, each with
its own sha256, and every base-copied block is re-verified during assembly. Reassembly is pure
byte movement: metadata verbatim, edited blocks verbatim, everything else copied by name, with
32-byte padding reproducing the original tensor offsets (checked against the original layout).
No float arithmetic and no quantiser, so it is exact on any CPU.

Time on the box at the measured 3–6 MB/s: ~2.5–5 min for the patch instead of 50–90 min.

## Proposed re-run (needs approval; nothing started)

Same `l40s-24c-kn.1`, 180 min deadline, cap $1.95:

1. upload the 888 MB patch (abort rail armed at 2 MB/s after 200 MB, killing the child too);
2. `hf` pull the base, sha256 `1bce504d…` asserted (18 min measured);
3. `gguf_transport.py assemble` → assert `d8e1a689…` **before any token** (exit 21 if not);
4. serve at the pinned argv, cap 1024: removal 40, held-out 120, retention 241;
5. drift + fidelity (both need the base that step 2 already provides).

Estimate: 18 (base) + 4 (patch) + 2 (assemble+assert) + 2 (serve) + 20 (waves at the ~83 tok/s
extrapolation) + 8 (drift) + 3 (fidelity) ≈ 57 min → **$0.62 expected, $1.95 cap**. The
insight that makes this affordable is that the base does not need to travel at all: only the
edited tensors do.
