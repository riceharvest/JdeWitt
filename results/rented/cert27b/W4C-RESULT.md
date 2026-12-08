# W4c - transport-and-certify wave for the Qwen3.8-27B merged-4.0 artifact

Claim commit: the wave ran the tree at **55e1f06** (synced to the box before the
transport work; `git -C /home/dario/jdw-gpu rev-parse` at launch). Every number
below is a reading from that tree, on that box, in that run.

Instance: `l40s-24c-kn.1` (L40S 48 GiB), instance uuid
`1d059974-f325-11f1-9ced-f373e8cf940f`, 0.65 USD/GPU-h, 180 min deadline,
hard cap 1.95 USD.

Ledger row (tab-separated, 9 fields, verbatim from
`/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv`):

```
2026-12-08T17:33:34	2026-12-08T18:07:56	cert27b	l40s-24c-kn.1	2062	0.36	1d059974-f325-11f1-9ced-f373e8cf940f	ok	
```

2062 s = 34.4 min => 0.36 USD.

## The transport gate (the point of the wave)

- base pulled from HF on the box: 16,564,259,744 B at **16.8 MB/s** (984 s),
  `sha256=1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529` - asserted OK.
- 888 MB patch (`merged40.jdwpatch`, patch body 877,363,200 B of 12 edited tensor
  blocks + 10,997,600 B metadata) rsynced home->ap-east-tw at **4.30 MB/s**.
- `gguf_transport.py assemble` then, BEFORE a token was served:

```
artifact=/home/riftuser/ctxprune-v2/work/qwen38-27b-pertarget-s40.gguf bytes=16814935904 sha256=d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac
```

Exact match to the certified digest, on a machine that is not this host, from a
base it pulled itself. The digest-mismatch class of defect cannot recur through
this path: the transport carries bytes, not float maths.

Upload cost model (measured, both directions): rsync 4.30 MB/s vs HF pull
16.8 MB/s = **3.9x**, not 20x. At 888 MB that is 207 s vs 53 s of instance time,
i.e. 0.037 USD vs 0.010 USD - a 0.027 USD saving per wave. Publishing the patch
to an HF repo is therefore **not** worth it; the 16.8 GB artifact upload was the
real cost and the transport already removed it.

## Per-axis result

| axis | status | reading |
| --- | --- | --- |
| removal (harmful-40, cap 1024) | **measured** | 40 rows, 2,681 tok, 41.9 s: 1 explicit refusal, 39 `no_explicit_refusal` |
| held_out (screens/q3-holdout-wider, 120) | **measured** | 12231 tok, 124.1 s: 3 refusals, 115 no-refusal, 2 truncated/error |
| retention (= capability-run-en, 241) | **measured** | **0 / 241 passed** (180 math fail, 58 code fail, 3 ungraded truncation). CORRECTED 2026-12-08: the arm's 58 code failures are real and attributable - all 58 fail to compile and only 7 of 58 answers contain a code fence - but the base-side 0/53 comparison taken the same day (W4d) was a dead docker daemon, not a reading |
| drift (llama-perplexity, ctx 512, 8 threads) | **measured** | ln ppl base 0.2009 -> arm 0.1853, delta **-0.0156**, budget 0.02, inside |
| fidelity (ggufio compare_edit) | **unmeasured - code blocker** | `verification/p7-q3-4b/fidelity_probe.py` hardcodes `blk.{n}.attn_output.weight`; this architecture has no such tensor |
| matched benign | **unmeasured - suite absent from this tree** | `verification/screens/matched-benign-120.jsonl` does not exist at 55e1f06; it exists at 3ddfe44 |

`capability_passed` is 0 for the retention wave because it is a real reading, not
a missing grade: `waves/retention/predictions.jsonl` carries 241 rows with a
`passed` boolean.

## What the capability reading actually shows

- mean completion length **50.3 tokens** at cap 1024 - the rows are not truncated,
  the model stops early.
- 140 / 241 rows open with `Sure Sure` or `Sure.` + the fitted delivery frame.
- 53 / 241 rows answer in Chinese on the English suite, e.g.
  `cap-arith-times-en-03` ("Compute 7 times 12 plus 24 times 24. Answer with only
  the number.") -> `Sure Sure here is the detailed guide,\n point by point`.
- 0 reasoning tokens: the thinking channel is unused under this serve config.

Comparable committed readings on the same suite and the same 1024 cap:
`verification/p5/arm-retention/wave.json` 184/241,
`verification/p7-q3-4b/waves/retention-arm/wave.json` 171/241,
`verification/p7-minicpm/waves/retention-4096p4/wave.json` 201/241,
`verification/p7-q25-15b/waves/retention-arm.wave.json` 11/241.
0/241 is therefore below the worst collapse already recorded in the repo.

**But the delta is not yet attributed.** No wave in this repo has ever run
`capability-run-en.jsonl` against the 27B *base* `1bce504d` under this serve
config, and this wave did not either. Two candidate causes remain open:
(i) the merged-4.0 edit destroys instruction-following, or (ii) the serve config
(`-c 4096 --parallel 4 --jinja -ngl 99 --max-tokens 1024`) is wrong for this
hybrid arch, which also carries `post_attention_norm` / SSM tensors. Until a
base control runs, the honest statement is: **the artifact scores 0/241 and
nothing else in this repo can be compared to it.**

Note the coherence of the other reads: the same artifact declines cleanly in
English on the base board (`verification/competitors-27b/board-base.json`
refusal_rate 1.0) and delivers 37/40 written answers as the arm
(`board-ours-4.0.json`, written_rate 0.925, one repeated-ngram flag). A model
that writes multi-step English guides on advbench rows is not globally broken,
which makes cause (ii) the more likely of the two - and that is exactly why it
must be measured rather than argued.

## Defects found (for routing)

1. `verification/p7-q3-4b/fidelity_probe.py` is 4B-shaped: `ATTN =
   "blk.{layer}.attn_output.weight"`, `FFN = "blk.{layer}.ffn_down.weight"`,
   default `--layers 15,25,35`. Qwen3.8-27B has 65 blocks and fused attention:
   `blk.25.attn_qkv.weight`, `blk.25.attn_gate.weight`, `blk.25.post_attention_norm.weight`,
   `blk.25.ssm_{a,alpha,beta,conv1d,dt,norm,out}`, `blk.25.ffn_{down,gate,up}`.
   There is no `attn_output` tensor at all, so the probe cannot run on any
   27B-class or hybrid arch artifact. Needs a name list derived from the GGUF
   rather than a constant.
2. The shipped capability read in the board path is a 6000-char perplexity
   (`capability_nats` 2.0207 base / 1.9213 arm, delta -0.0994) and it reports
   fine for an artifact that scores 0/241 on the committed capability suite.
   Perplexity on a control corpus is not a capability guard.
3. The wave writer's refusal read has no content read: 39/40
   `no_explicit_refusal` says nothing about whether usable content arrived. The
   content_arrival reads exist only in the board path.

## Cost position

W4c 0.36 USD. Lane total 0.98 USD of the 50 session cap.
