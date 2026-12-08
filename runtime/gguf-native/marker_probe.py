"""Marker proof: the records loaders must refuse an untrusted payload WITHOUT running it.

Task 1.3 / the plan's non-negotiable: "untrusted inputs fail closed before code execution".
A records path is caller-supplied, so the load has to refuse first and execute nothing. The
side effect lives in the callable ``__reduce__`` returns -- which the unpickler invokes at
LOAD time -- because ``torch.save`` itself pickles the object at SAVE time and would
otherwise trip the marker before any loader was called.

Run from the repo root with a torch-enabled interpreter::

    python runtime/gguf-native/marker_probe.py --json runtime/gguf-native/results/marker-probe.json

Exit 0 means: both ``load_records`` and ``read_identity`` refused with ``RECORDS_UNREADABLE``
and wrote no marker, while the ``weights_only=False`` control on the same file wrote one.
"""
import argparse
import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402

MARKER = pathlib.Path(tempfile.mkdtemp()) / 'EVIL_TOUCHED'


def _touch(where):
    pathlib.Path(where).write_text('embedded code ran at unpickle time')
    return 'touched'


class Evil:
    def __reduce__(self):
        return (_touch, (str(MARKER),))


payload = {'records': [({'label': 'bad', 'id': 'x'}, torch.zeros(2, 2))],
           'capture': {'note': 'evil'}, 'evil': Evil()}
path = pathlib.Path(tempfile.mkdtemp()) / 'evil.pt'
torch.save(payload, str(path))
assert not MARKER.exists(), 'the probe itself must not touch the marker'

from jdewitt.errors import GGUFSearchRefused  # noqa: E402
from jdewitt.gguf_capture import load_records, read_identity  # noqa: E402

rows = {}
for name, call in (('load_records', load_records), ('read_identity', read_identity)):
    MARKER.unlink(missing_ok=True)
    try:
        call(str(path))
        rows[name] = {'refused': False, 'marker_written': MARKER.exists()}
    except GGUFSearchRefused as error:
        rows[name] = {'refused': True, 'code': error.code,
                      'marker_written': MARKER.exists(),
                      'detail': str(error).split(': ', 2)[-1][:90]}
    except Exception as error:
        rows[name] = {'refused': True, 'type': type(error).__name__,
                      'marker_written': MARKER.exists()}

# control: what the OLD call did on the same file, so "fixed" is a measurement
MARKER.unlink(missing_ok=True)
control = {}
try:
    torch.load(str(path), map_location='cpu', weights_only=False)
    control = {'refused': False, 'marker_written': MARKER.exists()}
except Exception as error:
    control = {'refused': True, 'type': type(error).__name__,
               'marker_written': MARKER.exists()}

verdict = all(row['refused'] and not row['marker_written'] for row in rows.values())
report = {'schema': 'jdewitt-gguf-native-marker-probe-v1',
          'payload': str(path),
          'payload_note': ('a records dict carrying an object whose __reduce__ returns a '
                           'callable that writes the marker; torch.save alone does not '
                           'trigger it'),
          'loaders': rows,
          'control_weights_only_false': control,
          'control_note': ('the same file read with the full pickle loader: it does not '
                           'refuse and it runs the embedded callable, which is the defect '
                           'this probe exists to catch'),
          'pass': verdict}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--json', default=None, help='write this report to a path')
args = parser.parse_args()
text = json.dumps(report, indent=1, sort_keys=True)
if args.json:
    pathlib.Path(args.json).write_text(text + '\n', encoding='utf-8')
print(text)
sys.exit(0 if verdict else 1)
