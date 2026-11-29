# MoE discovery: stacked experts are residual-write targets

Header-only discovery on a real stacked-expert GGUF
(`Inkling-2-Mini-IQ4_NL.gguf`), with
`gguf_weight_shapes(..., include_experts=True)`:

- hidden width 2304, 24 layers;
- every layer exposes `blk.N.attn_output.weight` and
  `blk.N.ffn_down_exps.weight` (the expert down projection, 128 experts in a
  3-D stack `[in, out, experts]`), two tensors per layer;
- `blk.N.ffn_gate_up_exps.weight` is reported as unmapped on purpose: it is the
  fused gate/up expert tensor and does not write the residual stream;
- `attn_post_conv` / `ffn_post_conv` are reported unmapped for the same reason.

Per-expert edit-ability is proven separately: on a 3-D fixture the agent `edit`
path chooses Q6_K at whole-tensor cos 0.962 (floor 0.95), every untouched tensor
verified byte-identical. No model, no serve, `removal_measured` false.

Regenerate: run the same discovery over the artifact with
`python -m jdewitt.cli route --gguf <file> survey` (the survey now lists expert
writebacks) or the snippet in the repo history that wrote `inkling.json`.
