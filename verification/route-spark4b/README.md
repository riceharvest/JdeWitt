# First contact: Spark-X2.6-4B Q4_K_M, a lineage this tool was not tuned on

`route survey` on a real artifact the tool had never been run on. No model load,
no tokenizer, no GPU, no tables: the decoder stack and the residual-write
tensors come from the file's own tensor table.

```
python -m jdewitt.cli route \
  --gguf /mnt/ssd/models/spark/Spark-X2.6-4B-Q4_K_M.gguf survey \
  --workdir <scratch>/route-spark
```

Artifact: spark2_5, 3,543,441,312 bytes, sha256 starts `91cb2811aebb47ac`,
291 tensors in BF16/F32/Q4_K/Q6_K/Q8_0 (a mixed-type file, not one uniform
quant).

Discovered (22 s, `survey.json`):

- architecture `spark2_5`, 36 layers, hidden width 2560;
- 36 writeback layers, each with `blk.N.attn_output.weight` and
  `blk.N.ffn_down.weight`;
- `unmapped_writeback_width: []` — nothing at the residual width was left
  unnamed;
- no risks raised; no axis source attached, so the decision is `capture` (the
  route never fits blind), with the exact command filled in and the static
  vocabulary option named as the zero-compute alternative.

What this proves: first contact on an unseen artifact works by discovery, and
the next command is produced with the artifact's own paths. What it does not
prove: any edit, removal or behaviour on this model; those are gated behind a
capture and a serve. `route.json` is the resumable state; `survey.json` is the
report above.
