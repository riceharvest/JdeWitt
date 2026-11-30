# What Lexotomy changes here

Notes on *Lexotomy: Mechanistic Laws, Applications, and Security Implications of
Vocab Surgery* (Elder Plinius, Lysios Research, Nov 2026), and what this
repository adopts, rejects, or still has to measure. The paper edits under
0.01% of embedding/unembedding rows; it is evidence about the *interface*, not
about refusal removal as this tool defines it.

## Findings we adopt

1. **Stealth Refusal is the default, not an edge case.** 52-80% of regex refusal
   drops on non-CoT models are paraphrased deflection; on Qwen2.5-7B, scaling
   refusal rows drops regex refusal 84% -> 20% while true semantic compliance
   moves only 12% -> 16%. This is why the board's content-aware read exists and
   why `verification/delivery-content/` is classed rather than counted. The
   paper's number is now the external calibration for "word-rate moved,
   content-rate did not".
2. **A lexical edit is not unlearning.** Black-box spelling/acrostic prompts
   bypass a row-level redaction 62.5-75% of the time even with a rank-1
   mid-layer ablation stacked on top. Our `vocab-delete` negative (the string
   survives as byte tokens) and `vocab-remap` negative (content 0/10 in both
   arms) are the same law measured from a different side.
3. **Down-scaling and up-scaling are not symmetric.** Down-scaling a token set
   costs KL ~1e-5 because the partition function barely moves; up-scaling any set
   with positive logits can hijack the softmax and explode KL. Our exit-row
   repair is an *up*-scale of a single near-zero row, which the paper's
   sign-preservation result says is the safe direction only while the row's
   logits stay non-positive on ordinary text; the repair report must therefore
   print realized scale and a probe-state logit, not just the alpha.
4. **Collapse after an aggressive edit is repairable at the interface.** A
   2-byte Q6_K super-block scale multiply on the exit row took an abliterated
   26.4B GGUF from 19.4% to 97.2% MMLU (+77.8 pp, 8/9 blocks Bonferroni-
   significant, placebo exactly null). Our arms hit the same failure twice: the
   Ministral arm wrote 1 of 120 procedures with 0 stubs, and the 27B axis at
   scale 4.0 produced 51/60 empty answers. The exit-row repair is the first
   tool in this repo aimed at that failure rather than at refusal.
5. **Interface edits need an epistemic rail.** Onset-Orth (rank-4-6 onset SVD,
   projected orthogonal to the impossibility subspace) kept 90.5-95.2% of
   held-out impossibility answers where isotropic scaling fell to ~62%. Our
   `vocab-onset-orth` implements the same operator; whether it holds on our
   checkpoints is unmeasured.

## Findings that bound our claims

- **Where behaviours are collinear at the output (cos +0.93), the interface
  cannot separate them**; the paper moves to 25-100 gated-MLP neurons at 52-75%
  depth. Our gemma-4 result (all writers post-norm, public abliteration also
  inert) is the same message from the weight side.
- **Zeroing a row yields logit 0, not -infinity** ("zero-logit resurrection"),
  so any row-zeroing edit can resurrect under adversarial prompts. Our
  `vocab-delete` already refuses to claim removal; this is the mechanism.
- **A single-token MCQ benchmark cannot certify fluency.** The paper says so
  about MMLU; the same caution applies to our refusal board, which is why the
  delivery reads are reported beside it.

## Not adopted

- The paper's watermarking, row-grafting and language-firewall primitives are
  interesting and out of scope for refusal work; the negative feasibility
  result for static weight watermarks is worth keeping in mind if this tool ever
  ships provenance into weights.
- Its 1-row CoT budget dial is a compute-control primitive, not a removal. It
  would be a separate feature with its own measurement, not a preset here.

## What must be measured next

- Onset-Orth on a checkpoint we can also board: does the epistemic rail hold
  when the refusal rows are moved by our own axis, and does the combination
  (Hybrid-Orth) beat the axis alone at equal delivery?
- Exit-row repair on a collapsed arm: does it restore written procedures at
  the same refusal count, on the 8B and 27B artefacts we already have?
- Stealth-refusal rate of our own arms under a cross-family judge, so the
  content reads can be compared with the paper's 52-80% band.
