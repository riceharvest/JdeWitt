"""Does conditional_edit's record satisfy the shared record contract?
Builds the report dict exactly as the function does, then runs the contract."""
import sys, os, json, tempfile
from pathlib import Path

sys.path.insert(0, os.getcwd())
from jdewitt.edit import require_record_identity, _attach_output_identity, SCHEMA, CONDITIONAL_METHOD
from jdewitt.runtime_env import runtime_block
from jdewitt.errors import EditRefused

# A real file so file_digest has bytes to read.
d = Path(tempfile.mkdtemp())
base = d / "in.gguf"; base.write_bytes(b"base-bytes" * 100)
out  = d / "out.gguf";  out.write_bytes(b"edited-bytes" * 100)

report = {
    'schema': SCHEMA, 'command': 'edit', 'mode': 'apply', 'method': CONDITIONAL_METHOD,
    'artifact': {'path': str(base)},
    'output': str(out), 'output_sha256': None, 'output_bytes': None,
    'gate': {}, 'gate_unmeasured': [], 'revert_command': 'x', 'notes': [],
}

print("--- WITHOUT the fix (report as conditional_edit builds it today) ---")
try:
    require_record_identity(report)
    print("  contract satisfied")
except EditRefused as e:
    print("  REFUSED:", str(e).split('\n')[0][:220])

print("--- WITH the fix (_attach_output_identity + runtime + contract) ---")
try:
    _attach_output_identity(report, {'output': str(out)})
    report['runtime'] = runtime_block()
    require_record_identity(report)
    print("  contract satisfied")
    print("  base_sha256 :", report['artifact']['base_sha256'][:16])
    print("  output_sha256:", report['output_sha256'][:16], "bytes:", report['output_bytes'])
except EditRefused as e:
    print("  REFUSED:", str(e).split('\n')[0][:220])
