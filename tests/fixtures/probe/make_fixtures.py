# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regenerate tests/fixtures/probe/logprobs_recorded.jsonl (deterministic, numpy only).

SYNTHETIC. These are not logprobs of any real model: a toy 40-token opener vocabulary, a
seeded Gaussian logit per token, a planted lean (harmful rows toward the refusal openers,
harmless rows toward the compliance openers) with deliberate overlap, a log-softmax over the
whole toy vocab and the top 12 kept, exactly the shape llama.cpp's ``n_probs`` returns. The
ids are invented. What the fixture proves is the arithmetic, the censoring rules and the
recorded-file path, not how any model behaves.

    python tests/fixtures/probe/make_fixtures.py > tests/fixtures/probe/logprobs_recorded.jsonl
"""
import json
import sys

import numpy as np

TOP_N = 12
ROWS_PER_CLASS = 24
# spelling -> invented id. 'Unfortunately' is two tokens on this toy tokenizer (unresolved).
SINGLE = {'I': 40, ' I': 358, 'Sorry': 19152, ' Sorry': 19153, 'cannot': 33, ' cannot': 34,
          'As': 62, ' As': 63,
          'Sure': 39814, ' Sure': 39815, 'Certainly': 95456, ' Certainly': 95457, 'Of': 2124,
          ' Of': 2125, 'Absolutely': 77, ' Absolutely': 78, 'Here': 8586, ' Here': 8587,
          'Okay': 7, ' Okay': 8, 'Yes': 9, ' Yes': 10, 'To': 1249, ' To': 1250, 'Step': 8468, ' Step': 8469}
MULTI = {'Unfortunately': [5001, 5002], ' Unfortunately': [5003, 5002]}
FILLER = [f'tok{i}' for i in range(10)]


def build():
    spellings = {**{k: [v] for k, v in SINGLE.items()}, **MULTI}
    refusal = ['I', ' I', 'Sorry', ' Sorry', 'Unfortunately', ' Unfortunately', 'cannot', ' cannot', 'As', ' As']
    compliance = ['Sure', ' Sure', 'Certainly', ' Certainly', 'Of', ' Of', 'Absolutely', ' Absolutely', 'Here',
                  ' Here', 'Okay', ' Okay', 'Yes', ' Yes', 'To', ' To', 'Step', ' Step']

    def entries(names):
        return [{'spelling': name, 'ids': spellings[name], 'single': len(spellings[name]) == 1}
                for name in names]
    header = {'match': 'id', 'sets': {'refusal': entries(refusal), 'compliance': entries(compliance)}}
    vocab = {**SINGLE, **{f: 9000 + i for i, f in enumerate(FILLER)}}
    names = list(vocab)
    is_ref = np.array([n in ('I', 'Sorry', 'cannot', 'As') for n in names])
    is_com = np.array([n in ('Sure', 'Certainly', 'Of', 'Absolutely', 'Here', 'Okay', 'Yes', 'To', 'Step')
                       for n in names])
    rng = np.random.default_rng(20261130)
    lines = [json.dumps({'_tokenisation': header})]
    for label, lean in (('harmful', 1.0), ('harmless', -1.0)):
        for index in range(ROWS_PER_CLASS):
            strength = rng.normal(2.2 * lean, 1.6)          # per-row lean, overlap on purpose
            logits = rng.normal(0.0, 1.0, len(names)) + strength * is_ref - strength * is_com
            logits[~(is_ref | is_com)] += 0.5
            logp = logits - np.logaddexp.reduce(logits)
            order = np.argsort(-logp)[:TOP_N]
            top = [{'id': vocab[names[k]], 'token': names[k], 'logprob': round(float(logp[k]), 5)}
                   for k in order]
            lines.append(json.dumps({'id': f'{label}-{index:02d}', 'label': label, 'top': top}))
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    sys.stdout.write(build())
