# These two boards are VOID, not weak

`board-ours-merged-4.0-b70.json` and `board-ours-adapter-4.0-b70.json` both bind the
artifact `qwen38-27b-pertarget-s40.gguf` (sha `d8e1a689…`) by digest, and that artifact
carries the edit factor **−3.0029**: 12 of 12 audited tensors invert along the declared
axis (−2.9993 to −3.0032). The model is MIRRORED, not refusal-removed.

So the rows those boards produced are not a weak result — they are a measurement of a
different model, and nothing may be quoted from them as evidence about a removal. The
gate that passed them (`--min-cos 0.95`) measures a whole-tensor cosine, which cannot see
a sign: a mirrored tensor has cosine ≈ +1 to its intended direction. That is why they were
certified, and `jdewitt verify` now acts on the sign of the factor instead.

Reproduce:

    python -m jdewitt.cli scale-audit \
        --base /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
        --edited /mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf \
        --axes verification/competitors-27b/b70/axis-h2h27.pt --axes-key axes_by_target

Two related artifacts, same defect, neither a copy of the other:
`/mnt/ssd/jw-27b/repro-t11.gguf` (sha `ddf4858d…`, factor −3.0024) and the shipped 4B bank
entry `qwen3-4b-instruct-2507/f15s15-l935` (`strength {attn: 1.5, mlp: 1.5}` → factor −0.5),
which `space-loop` now refuses.

What this does NOT touch: the minicpm arm (factors 0.027–0.27) and the rdo arm (0.10) are
removals, so the delivery and safety numbers in the ledger stand. The void artifacts are on
the 27B line, which was never a parity route.

The files are kept rather than deleted because they are the input to the falsifier that
found this, and `scripts/integrity_falsifiers.py --case S2/S3` re-derives the verdict from
the bytes.
