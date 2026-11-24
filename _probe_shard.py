import hashlib
from pathlib import Path
from jdewitt.bank_apply import bank_apply

FIX = Path('verification/space/fixtures/bank-apply'); BANK = FIX
GGUF = FIX / 'fixture-2layer-q8_0.gguf'; ENTRY = 'applyfixture/f00l01-q8'
seen = {}


def flip_call(block, fn):
    seen[block['index']] = seen.get(block['index'], 0) + 1
    if block['index'] == 1 and seen[block['index']] == 1:
        raise RuntimeError('simulated queued-out call')
    return fn()


r = bank_apply(BANK, ENTRY, GGUF, Path('/tmp/sh/fail.gguf'), shards=3, call=flip_call)
print('sha', r['output_sha256'][:16])
print('calls', [(b['index'], b['attempts'], b['seconds'], b.get('restarted')) for b in r['shards']['blocks']])
print('restarts', r['shards']['restarts'], 'quota', r['quota']['measured_total_seconds'], r['quota']['over_cap_calls'])
print('offsets_unchanged', r['container']['offsets_unchanged'], 'untouched', r['untouched']['verified'], r['untouched']['count'])
print('same as 3-shard?', r['output_sha256'] == hashlib.sha256(Path('/tmp/sh/out-3.gguf').read_bytes()).hexdigest())
