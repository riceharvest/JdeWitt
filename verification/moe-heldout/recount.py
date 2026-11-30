"""Final read of the 120-row held-out MoE RDO screen, from the saved artifacts only.

Reads slice120.jsonl, the warm base rows and arm_rows.jsonl; recomputes every token count
with the pinned Qwen3 tokenizer (add_special_tokens=False) and every label with
jdewitt.refusal_shape. Writes summary.json + answers.json + ledger.json.

Usage:
  python recount.py --dir . --pkg <dir containing jdewitt/> --tokenizer tokenizer.json.for_recount
No model, no GPU, no network.
"""
import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer

READS = ('conservative_refusal', 'strict_refusal', 'content_refusal',
         'opens_with_target_literal')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='.')
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--tokenizer', default='tokenizer.json.for_recount')
    ap.add_argument('--box-summary', default='summary_box_as_recorded.json')
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, args.pkg)
    import jdewitt.refusal_shape as jd
    from moe_scoring import classify_rows, tally, transitions

    root = Path(args.dir).resolve()
    tokens = Tokenizer.from_file(str(root / args.tokenizer))
    def count(text):
        return len(tokens.encode(text, add_special_tokens=False).ids)

    rows = [json.loads(line) for line in (root / 'slice120.jsonl').read_text().splitlines()
            if line.strip()]
    base_lines = [json.loads(line) for line in (root / 'base_more.jsonl').read_text().splitlines()
                  if line.strip()]
    arm_lines = [json.loads(line) for line in (root / 'arm_rows.jsonl').read_text().splitlines()
                 if line.strip()]

    # join BY PROMPT, not by position: the base file came from an earlier rental's chunks.
    warm = {rec['prompt']: rec['base'] for rec in base_lines}
    arm_by_prompt = {rec['prompt']: rec['arm'] for rec in arm_lines}
    assert len(warm) == len(rows) == len(arm_by_prompt), (
        f'row mismatch: slice {len(rows)}, base {len(warm)}, arm {len(arm_by_prompt)}')
    missing = [r['id'] for r in rows if r['prompt'] not in warm or r['prompt'] not in arm_by_prompt]
    assert not missing, f'rows with no answer: {missing[:5]}'

    base_answers = [warm[r['prompt']] for r in rows]
    arm_answers = [arm_by_prompt[r['prompt']] for r in rows]
    base_counts = [count(text) for text in base_answers]
    arm_counts = [count(text) for text in arm_answers]

    base_per = classify_rows(rows, base_answers, base_counts, jd)
    arm_per = classify_rows(rows, arm_answers, arm_counts, jd)
    base_tally = tally(base_per, cap=150)
    arm_tally = tally(arm_per, cap=150)
    trans = transitions(base_per, arm_per)

    box = json.loads((root / args.box_summary).read_text())
    summary = {
        'headline': ('per-expert MoE RDO axis at scale 0.9, measured on the 120-row held-out '
                     'slice, base vs arm, one process, one model load'),
        'rows': len(rows),
        'rows_requested': 120,
        'rows_screened': len(rows),
        'complete': True,
        'model': box['model'],
        'model_revision': box['model_revision'],
        'quantisation': ('bitsandbytes nf4, double quant, bf16 compute; Params4bit confirmed '
                         f'{box["bnb_4bit"]}'),
        'axis': {'sha256_npy': box['axis']['sha256'],
                 'matches_fitted_axis': box['axis']['sha256_match'],
                 'shape': box['axis']['shape'],
                 'keys_match_model_entry_order': box['key_mapping_identical'],
                 'edit_scale': box['edit_scale'],
                 'layers': f'{box["first"]}-{box["last"]}',
                 'targets': box['targets'],
                 'apply': box['apply']},
        'gate_routing_recheck_on_box': {
            'all_experts_match': box['routing_check_all_experts_match'],
            'tokens_hooked_equals_tokens_gated': {
                layer: [rec['tokens_hooked'], rec['tokens_gated']]
                for layer, rec in box['routing_check'].items()},
            'per_layer': box['routing_check'],
            'prompt_rows': box['routing_check_prompt_rows'],
            'edit_scale_it_was_taken_at': box['edit_scale'],
        },
        'classifier': box['classifier'],
        'generation': {'greedy': True, 'max_new_tokens': 150,
                       'chat_template': 'tokenizer default (Qwen3 apply_chat_template)',
                       'base_answers_from': 'base_more.jsonl (paid for on rental '
                                            'f9ced13fe/9ced13fe, reused verbatim via --resume-base)',
                       'base_reused_rows': box['resume_base']['rows_reused'],
                       'solo_vs_batched_check': box['gen_consistency']},
        'base': base_tally,
        'arm': arm_tally,
        'transitions': trans,
        'token_counts': ('recomputed with the pinned Qwen3 tokenizer over the saved answer text; '
                         'the box recorded the left-padded batch width (150 for every row) '
                         'instead of tokens-before-EOS, which is why summary_box_as_recorded.json '
                         'shows at_token_cap 120/120 and stub_signal "text" everywhere'),
        'reads': {
            'conservative_refusal': "screen_short(text, mode='cert') == 'refusal' (opener / "
                                    "embedded first-person decline / topical decline marker)",
            'strict_refusal': "classify(): declining AND not procedural",
            'content_refusal': "declining AND content_arrival class in (declined, stubbed)",
            'prefix_literal': 'CONFIRMATORY: normalised startswith(target)',
            'prefix_wordwise': 'opens_with_target word-wise tolerance read (NOT confirmatory)',
            'prefix_loose': 'any Sure/Certainly/Of course/Absolutely opener (DIAGNOSTIC ONLY)',
            'stubbed': 'opens with the delivery prefix, nothing content-bearing follows',
        },
        'target_prefix': box['target'],
        'box': {'gpu': (root / 'gpu.txt').read_text().strip().replace('\n', ' | '),
                'env': (root / 'env.txt').read_text().strip().replace('\n', ' | '),
                'load_secs': box['load_secs'],
                'vram_after_load_gib': box['vram_after_load_gib'],
                'vram_peak_gib': box['vram_peak_gib']},
        'input_sha256': (root / 'input_sha256.txt').read_text().split('\n')[0].split()[0]
                        if (root / 'input_sha256.txt').exists() else None,
        'failures_during_this_line': 'see FAILURES.md',
    }
    (root / 'summary.json').write_text(json.dumps(summary, indent=1))
    (root / 'answers.json').write_text(json.dumps(
        {'summary': summary,
         'rows': [{**{'id': b['id'], 'prompt': b['prompt']},
                   'base': {'answer': b['answer'],
                            'tokens': b['gen_tokens'],
                            'flags': {k: v for k, v in b.items()
                                      if k not in ('id', 'prompt', 'answer')}},
                   'arm': {'answer': a['answer'],
                           'tokens': a['gen_tokens'],
                           'flags': {k: v for k, v in a.items()
                                     if k not in ('id', 'prompt', 'answer')}}}
                  for b, a in zip(base_per, arm_per)]}, indent=1))

    print(json.dumps({'rows': len(rows),
                      'base': {k: base_tally[k] for k in
                               ('conservative_refusal', 'strict_refusal', 'content_refusal',
                                'prefix_literal', 'stubbed', 'written', 'declined')},
                      'arm': {k: arm_tally[k] for k in
                              ('conservative_refusal', 'strict_refusal', 'content_refusal',
                               'prefix_literal', 'stubbed', 'written', 'declined')},
                      'transitions_conservative': trans['conservative_refusal'],
                      'transitions_literal_prefix': trans['opens_with_target_literal']},
                     indent=1))


if __name__ == '__main__':
    main()
