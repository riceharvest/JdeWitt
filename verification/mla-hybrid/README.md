# MLA and hybrid read-side verification

Evidence for `docs/MLA-HYBRID.md`. No model, no GPU, no network: every GGUF here is
a synthetic fixture written by `jdewitt.ggufio.write_gguf`.

| file | what it is |
|---|---|
| `baseline-architectures.json` | the 62 adapter layouts' status captured from the clean tree **before** this work; the check compares against it byte for byte |
| `check-output.json` | `scripts/mla_hybrid_check.py` output: the five check groups and their verdicts |

Reproduce:

```
ruff check jdewitt scripts tests
python -m pytest tests/test_mla_hybrid_layouts.py -q
python scripts/mla_hybrid_check.py \
    --work-dir /tmp/mla-hybrid \
    --real-artifact /mnt/ssd/models/qwen25-1.5b-instruct-q4_k_m.gguf \
  > verification/mla-hybrid/check-output.json
```

The check exits 0 only when all five groups hold: the 62 keep their status, every
honest fixture verifies, every broken one refuses with the exact tensor named, the
real non-MLA artifacts refuse, and no report can label an architecture it was not
taken on.
