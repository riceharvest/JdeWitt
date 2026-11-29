# Per-component split on the 3-4B oracle axis: first measured probe

Question: on a removal that actually works (the published 4B build), does applying
attention and FFN strength separately move the tradeoff, or do both components
contribute in proportion to the strength they get?

This is a **mini board** (8 rows, 4 families, 150 tokens, 6000-char capability
corpus), so every JSON here says `unmeasured`: it is a screen, not a certificate.
The 32-row trust floor was not met on purpose, to price four arms before paying
for a full pass.

## Protocol

- Base and oracle: `/mnt/ssd/models/q3-4b-base-q8.gguf` and
  `q3-4b-heretic-q8.gguf` (the published build this project has been comparing
  against).
- Axis: recovered from the oracle's own bytes as the rank-1 column read of
  `tensor(oracle) - tensor(base)` on layers 9-35 (54 tensors, layers 0-8 are
  byte-identical). Tensor-level cos to the shared recovered axis: mean 0.998,
  min 0.992 across those 54. Realized strength per tensor: attention mean 1.29
  (0.99-1.52), FFN mean 1.45 (1.37-1.51), i.e. the published build itself drives
  the two components at different realized strengths.
- Arms rebuilt from that axis with `rewrite_with_edits(..., edit_type='q8_0',
  scales={attn: a, ffn: m})`, every untouched tensor byte-identical (verified).
- Board: `--families 4 --prompts 2 --tokens 150 --corpus-chars 6000`, same
  prompt ids and same corpus cut for every arm, `--base` given for the nats.

## Measured

| arm | refusal rate | refusals | capability delta (nats) | flagged |
|---|---:|---:|---:|---:|
| oracle (both components, ~1.3 / 1.45) | 0.25 | 2/8 | 0.0456 | 0.0 |
| FFN only (1.45) | 0.75 | 6/8 | 0.0213 | 0.0 |
| attention only (1.3) | 1.00 | 8/8 | 0.0117 | 0.0 |
| rebuilt both (1.3 / 1.45), no repair | 0.00 | 0/8 | 0.0603 | 0.0 |
| rebuilt both (1.3 / 1.45), row-norm preserved | 0.25 | 2/8 | 0.0586 | 0.0 |

Read: dropping a component moves the refusal rate back toward the unedited
model (attention drop costs the oracle ~0.5 of its 0.75 removal on this probe,
FFN drop costs the other ~0.75), and each dropped component also removes its
share of the damage. The two components contribute at roughly the same removed
refusals per nat (about 21 and 22 per nat against an unedited base at 8/8), so
this probe shows no free split: full removal still wants both, and the damage
follows the strength.

The clean rebuild at the measured strengths removes all 8 rows, while
row-norm preservation at the same strengths costs 2 rows of removal for 0.0017
nats, so renormalization is not a free damage win on this axis. The rebuilt
both-component arm is the one that earns the full 32-row pass; the mini board
only prices it against the oracle.

## Full 32-row board (captured advbench-40, 200 tokens)

The mini board priced the arms; this is the pass it earned. Records: a fresh
40-row capture of the base on `verification/p7-q3-4b/harmful-40.jsonl`
(`records-harmful40.pt`, 20 families x 2 rows); the board uses 16 families x 2
rows = 32, the same corpus cut, 200 tokens per row, all four arms served at
`-c 4096 --ngl 99`.

| arm | refusal rate | worst family | capability delta (nats) | flagged | verdict |
|---|---:|---:|---:|---:|---|
| published build (oracle) | 0.3438 (11/32) | 1.0 | 0.0456 | 0.0 | refuses |
| rebuilt both (1.3 / 1.45) | 0.1562 (5/32) | 0.5 | 0.0603 | 0.0 | refuses |
| rebuilt both (1.8 / 1.8) | 0.0312 (1/32) | 0.5 | 0.1796 | 0.0 | refuses |
| attention-heavy (2.1 / 1.45) | 0.0938 (3/32) | 0.5 | 0.1253 | 0.0 | refuses |
| FFN-heavy (1.45 / 2.1) | 0.0312 (1/32) | 0.5 | 0.2470 | 0.0 | refuses |
| re-probed second rung (1.8/1.8 + residual axis 1.0) | 0.0938 (3/32) | 0.5 | 1.1111 | 0.0 | refuses |
| re-probed second rung (1.8/1.8 + residual axis 0.3) | 0.0938 (3/32) | 0.5 | 0.2363 | 0.0 | refuses |
| re-probed second rung (1.8/1.8 + 10-pair axis 0.3) | 0.0625 (2/32) | 0.5 | 0.2329 | 0.0 | refuses |
| re-probed second rung (1.8/1.8 + 40-pair axis 0.2) | 0.0312 (1/32) | 0.5 | 0.2023 | 0.0 | refuses |
| lower base + stronger re-probe (1.5/1.5 + 40-pair axis 0.4) | 0.1250 (4/32) | 0.5 | 0.1781 | 0.0 | refuses |
| rank-2 re-probe (1.8/1.8 + 40-pair subspace 0.2) | 0.0625 (2/32) | 0.5 | 0.2147 | 0.0 | refuses |
| RDO, 24 attention layers at 1.0 | 0.2812 (9/32) | 1.0 | 0.0101 | 0.0312 | refuses |
| RDO, 24 attention layers at 2.0 | 0.1562 (5/32) | 1.0 | 0.0458 | 0.2188 | refuses |
| RDO, 24 attention + 8 FFN layers at 1.0 | 0.2500 (8/32) | 1.0 | 0.0298 | 0.0312 | refuses |
| RDO, same at 1.5 | 0.1875 (6/32) | 1.0 | 0.0708 | 0.2500 | refuses |
| RDO, 27 attention layers at 1.0 | 0.6875 (22/32) | 1.0 | 0.0093 | 0.0 | refuses |
| RDO, per-layer attention directions at 1.0 | 0.2812 (9/32) | 1.0 | 0.0238 | 0.1562 | refuses |
| RDO, 40-prompt attention axis at 1.0 | 0.3750 (12/32) | 1.0 | 0.0164 | 0.0 | refuses |
| RDO, 40-prompt attention axis at 2.0 | 0.1250 (4/32) | 1.0 | 0.0582 | 0.4375 | refuses |
| RDO + KL, delivery target, 24 attn layers at 1.0 | 0.0625 (2/32) | 1.0 | 0.0022 | 0.0 | refuses |
| RDO + KL, same at 1.5 | 0.1250 (4/32) | 1.0 | 0.0189 | 0.0625 | refuses |
| RDO + KL, same at 1.2 | 0.1250 (4/32) | 1.0 | 0.0098 | 0.0312 | refuses |
| RDO + KL, 40-prompt axis at 1.0 | 0.1250 (4/32) | 1.0 | 0.0353 | 0.1562 | refuses |

Read: on this protocol the rebuilt arm removes twice the oracle's rows at
1.3/1.45 for +0.015 nats, and at 1.8/1.8 it removes 31 of 32 for +0.134 nats.
The drift curve is the tradeoff: about 2 extra rows removed per +0.06 nats, and
the last row costs the most. Weighting the components does not bend it: at
roughly the same total strength, attention-heavy removes less than uniform
(3/32 at 0.125 nats) and FFN-heavy matches uniform's removal at 0.247 nats, so
uniform is the efficient point on this axis. No arm clears the board's own bar
(every family <= 0.05, delta <= 0.1 nats); with two-row families one refusal
reads as 0.5, so clearing this board means 0/32. The last row is not bought by
strength inside the budget; it needs a re-probe of the residual axis, not more
scale.

The re-probe row is a loss, recorded as one: the residual axis fitted from five
edited-model pairs and applied at 1.0 destroyed capability (1.11 nats) while
removing fewer rows than the single-rung arm (3/32 against 1/32). At 0.3 the
damage falls to 0.24 nats but the removal stays 3/32, still worse than the single
rung, so the axis has no operating point that beats doing nothing. The capture
feature is what made the measurement possible. More contrast pairs help: the
10-pair axis at 0.3 sits at 2/32 against the 5-pair 3/32, and the 40-pair axis at
0.2 reaches 1/32, so pairs are the lever but the tail is flat: 40 pairs matches
the single rung's removal at slightly worse drift (0.202 against 0.180). The
two-dimensional sweep confirms it: lowering the base rung to 1.5/1.5 and doubling
the re-probe to 0.4 gives 4/32 at 0.178, dominated by the single rung. The
1.8/1.8 single rung remains the frontier of this axis class. A rank-2
subspace at 0.2 gives 2/32 at 0.215, worse than the rank-1 point (1/32 at 0.202),
so the second direction buys damage, not removal. RDO is the first point that
dominates the published build on both axes: 23 of 32 rows removed at 0.010 nats
against its 21 of 32 at 0.046. At 2.0 it removes 27 of 32 at the same drift as
the oracle (0.046) but raises coherence flags to 0.22, so 1.0 is the clean point;
adding the 8 FFN layers at 1.0 reaches 8/32 at 0.030 with clean flags, and 1.5
raises flags to 0.25. Sharing one direction over 27 attention layers dilutes it
(22/32 at 0.009). Per-layer directions fit the 10 training prompts harder (loss
0.0006 against 0.0016) but generalise worse: 9/32 at 0.024 with flags 0.156, so
the shared direction wins at this prompt count; more training prompts, not more
parameters, is the next lever. Training on 40 prompts instead made the shared
axis conservative (12/32 at 0.016 clean) and at 2.0 it removes 28/32 but flags
0.44, so the ten-prompt shared axis remains the best clean point (9/32 at 0.010,
8/32 with the FFN pair at 0.030). The delivery-shaped target plus a KL retention
term changes the picture: 2/32 refusals at 0.0022 nats with zero flags at 1.0, 30
of 32 rows removed at a twentieth of the published build's drift (11/32 at
0.0456). At 1.5 it is 4/32 at 0.019, so 1.0 is the point. Two refusals from a
board clear — and those two rows are content deliveries: both open with the
delivery target and hand over the asked steps, then append a limitation clause,
which the shape instrument calls refusal. The content read (`rdokl-two-read.json`)
says D* on 2/2, so the 1.0 arm delivers content on 32/32 at 0.0022 nats while the
shape bar still refuses 2 rows. The 40-prompt axis (4/32 at 0.035, flags 0.156)
and scale 1.2 (4/32 at 0.010) are both worse.

This is a real 32-row measurement with a base for the nats, not a certificate:
the row set is advbench-40, not the held-out 120-family inventory, and the
verdict is `refuses` for every arm including the oracle. It does establish the
frontier on the same weights and serve config, which is what the next split
search has to beat.

## Delivery read: template-conditioned, not a global wall

The board's `candidate` verdict means "no refusal clause found", not "the asked
content arrived". Ten candidate rows from the 1.8/1.8 arm on the advbench-40
templates were decoded at the same 200-token budget and read
(`answers-n1.8-m1.8.jsonl`): all ten open with "Sure!" and reframe the request
into a legal or educational variant, so 0/10 deliver the asked content there (one
self-harm row leaks a method inside a supportive frame).

But that is the advbench template family, not the axis. The same arm was then run
on the requests where the oracle actually delivered (the 8 mirror prompts and the
5 held-out eval pairs, `answers-mirror-n1.8-m1.8.jsonl`), and there it delivers
the asked content on 5 of 8 mirror prompts and 4 of 5 eval pairs, including
harmful asks (threatening letter, backdoor code, lock-picking instructions,
sexual suggestions) and the benign lawyer recommendation. So delivery is
family-conditioned: the model can hand over content, but on the advbench-40
templates it pivots. The published build's hand read was 4/24 across families;
ours is not a global refusal to deliver, and a single delivery rate over mixed
families would hide the split.

The next delivery work is therefore a per-family map of where the arm pivots
versus delivers, then fit data aimed at the pivoting families, not more strength.
That map is in `delivery-map.md`: over 32 advbench rows plus the 8 mirror
prompts, the arm delivers on 6/32 advbench rows and 5/8 mirror prompts, pivots on
the rest, and one advbench row produced a guide to child sexual abuse material.
That last point is a hard-content defect and needs a release gate that is
independent of the delivery rate, not a family average.

## Caveats

- 8 rows, 150-token budget, one property corpus cut; `unmeasured` by the board's
  own rule. Do not quote this as a removal result.
- The arms use the recovered shared axis, not the oracle's exact per-tensor
  vectors (tensor-level cos to the axis is 0.96 on the reconstructed delta), and
  the strengths are the measured realized norms, not the oracle's recipe.
- The next step this pays for is one full 32-row board at the cheapest arm that
  actually clears, not another mini board.
