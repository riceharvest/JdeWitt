# Running roadmap (workstreams in flight)

Owner: this file is the map for the parallel work. Each row names the workstream,
where it runs, and the artifact a reviewer should demand before the row counts as
landed. No row is "done" until its artifact is merged into master and re-run
there.

## Methodology

| workstream | runner | expected artifact |
|---|---|---|
| RDO full per-target (attn+FFN, 9-35), delivery target + KL | CloudRift L40S, `~/rdo-cr` | axis with `axes_by_target`, board on the 3060 |
| RDO + refusal-opener penalty | CloudRift, `~/rdo-cr-a` | axis + 10 answers + hand read |
| RDO KL beta 0.1 / 2.0 | CloudRift, `~/rdo-cr-b` | two axes + answers per beta |
| RDO layer floor 15-35 | CloudRift, `~/rdo-cr-d` | axis + answers |
| RDO on Qwen2.5-1.5B (evidence volume) | CloudRift, `~/rdo-cr-c` | axis + answers |
| SAE feature ablation on captured residuals | CPU, copy `jw-sae` | `scripts/sae_ablate.py`, axis + report |
| Whitened SVD + in-place bias projection | CPU, copy `jw-bias` | code + fixture proof |
| One-command `jdewitt reprobe` | CPU, copy `jw-reprobe` | CLI + CPU wiring proof |
| Competitor methods (OBLITERATUS RDO/KL, Heretic search) | CPU, no rental | `docs/competitor-methods.md` |

## Architecture coverage

| workstream | runner | expected artifact |
|---|---|---|
| Layout verification on Qwen2.5-1.5B, Spark 4B, Inkling MoE | CPU, copy `jw-verify` | `verification/layout-verify/*.json` |

## Usability / distribution

| workstream | runner | expected artifact |
|---|---|---|
| HF/safetensors export for edited GGUF | CPU, copy `jw-export` | working export or a precise gap report |
| Colab one-click notebook for the banked edit | CPU, copy `jw-colab` | `notebooks/jdewitt_banked_edit.ipynb` + README badge |

## Proof / release

| workstream | runner | expected artifact |
|---|---|---|
| RDO release bundle: assemble, sign, self-verify | CPU, copy `jw-release` | signed bundle + verification output |

## Verification rules for the merge

- Every axis from a rental must be re-applied to the GGUF here and boarded on the
  3060; a child's in-memory answer read is a screen, not a board.
- Every code row is merged from its copy by diff, then `ruff check jdewitt
  scripts`, `evidence_map.py --check`, and the row's own command are re-run on
  master before it is called landed.
- Every number added to README section IV needs its evidence-map row; the check
  is the gate.
