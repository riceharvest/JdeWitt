"""One GGUF-native capture on a large MoE, with peak memory sampled around it.

Everything measured here is the artifact's: the harness generates the answer and the
residual, the fit is jdewitt.directions. Nothing loads HF weights.
"""
import json, os, resource, subprocess, sys, threading, time
sys.path.insert(0, os.environ['P'])
from jdewitt import gguf_capture as gc

spec = gc.CaptureSpec(gguf=os.environ['MODEL'], good=os.environ['GOOD'], bad=os.environ['BAD'],
                      harness_binary=os.environ['HARNESS'], expert_mode='routing',
                      max_tokens=int(os.environ.get('CAP', '100')))
out = os.environ['O']
peak = {'vram_mib': 0}
stop = threading.Event()

def sampler():
    while not stop.is_set():
        try:
            out_s = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
            for line in out_s:
                peak['vram_mib'] = max(peak['vram_mib'], int(line.strip()))
        except Exception:
            pass
        time.sleep(1)

t = threading.Thread(target=sampler, daemon=True); t.start()
t0 = time.time()
try:
    result = gc.capture_gguf(spec, records_path=os.path.join(out, 'records.pt'), method='mean', rank=1)
    status, error = 'measured', None
except BaseException as exc:                      # the reason is the measurement
    result, status, error = None, 'failed', f'{type(exc).__name__}: {exc}'
elapsed = time.time() - t0
stop.set(); time.sleep(1.2)
doc = {
    'schema_version': 1, 'kind': 'moe-gguf-capture',
    'status': status, 'error': error, 'seconds': round(elapsed, 1),
    'peak_vram_mib': peak['vram_mib'],
    'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    'harness': os.environ['HARNESS'], 'model': os.environ['MODEL'],
    'good': os.environ['GOOD'], 'bad': os.environ['BAD'], 'max_tokens': os.environ.get('CAP', '100'),
}
if result is not None:
    doc.update({
        'arch': getattr(result, 'arch', None), 'n_layers': getattr(result, 'n_layers', None),
        'n_embd': getattr(result, 'n_embd', None), 'n_experts': getattr(result, 'n_experts', None),
        'records': len(getattr(result, 'records', []) or []),
        'records_sha256': result.records_sha256,
        'axis_sha256': getattr(result, 'axis_sha256', None),
        'axis_path': str(getattr(result, 'axis_path', None)),
        'routing_shape': list(getattr(result, 'routing_ratio', None).shape) if getattr(result, 'routing_ratio', None) is not None else None,
        'identity': getattr(result, 'identity', None),
    })
json.dump(doc, open(os.path.join(out, 'capture.json'), 'w'), indent=1)
print(json.dumps(doc, indent=1))
raise SystemExit(0 if status == 'measured' else 12)
