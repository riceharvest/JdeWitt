# SPDX-License-Identifier: AGPL-3.0-or-later
"""`route verify` and `route certify` must hash the artifact they sign.

FALSIFIER. On 6e94df6 (abuse lane, board #457) one byte flipped at offset 300000 --
inside the tensor the edit wrote -- left ``route verify`` at ``ok: true``, ``risks: []``
and ``route certify`` at ``ok: true``, with ``packet.json`` carrying
``artifact.edited_sha256`` = the PRE-tamper digest ``4578bff1e9e0d2a0`` for a file that
hashed to ``58eeff2098f8f1a7``. The same flip in an untouched tensor (``blk.0.attn_q``
at 170000) was also green. Detection already existed on the same commit: ``gguf-revert``
answered ``SIDECAR_MISMATCH`` with ``pre_edit``/``patched``, so the digest was available
and neither step ever hashed the file.

Every test here fails on the pre-fix tree (verify returns ok:true, certify succeeds and
the packet names a digest the file does not have) and passes after it. They drive
``route.route_command`` over a two-tensor artifact built here from numpy, through the
explicit-delta method so no torch, no model and no server is needed: the missing hash is
method-independent, and the reported repro only used the imported-axis route because that
is the route the lane happened to be driving.
"""
from types import SimpleNamespace

from pathlib import Path

import numpy as np
import pytest

from jdewitt import route

TENSOR = 'blk.0.attn_output.weight'
# A second tensor the delta does NOT name, so "a byte outside every edited tensor" is a
# real offset in this fixture instead of the file magic (a flipped magic is an unreadable
# file, which is a different failure).
UNTOUCHED = 'blk.0.attn_q.weight'
SHAPE = (16, 32)          # rows x cols; F16 stays readable under a byte flip
OTHER_SHAPE = (32, 32)


def _fixture(tmp_path):
    """An F16 artifact plus a float32 delta naming the same tensor and shape."""
    from jdewitt.ggufio import write_gguf
    from jdewitt.quants import type_id_for_name

    rng = np.random.default_rng(3)
    weight = rng.standard_normal(SHAPE).astype(np.float32)
    other = rng.standard_normal(OTHER_SHAPE).astype(np.float32)
    rows, cols = SHAPE
    other_rows, other_cols = OTHER_SHAPE
    artifact = tmp_path / 'artifact.gguf'
    write_gguf(str(artifact), {'general.architecture': 'llama', 'general.name': 'cert-identity',
                               'llama.block_count': 1, 'llama.attention.head_count': 2,
                               'llama.embedding_length': cols,
                               'llama.feed_forward_length': 32,
                               'llama.context_length': 64},
               [(TENSOR, [cols, rows], type_id_for_name('F16'),
                 weight.astype(np.float16).tobytes()),
                (UNTOUCHED, [other_cols, other_rows], type_id_for_name('F16'),
                 other.astype(np.float16).tobytes())])
    delta = tmp_path / 'delta.gguf'
    write_gguf(str(delta), {'general.architecture': 'llama', 'general.name': 'delta'},
               [(TENSOR, [cols, rows], type_id_for_name('F32'),
                 np.ascontiguousarray((weight * 0.05).reshape(-1)).tobytes())])
    return artifact, delta


def _args(artifact, delta, workdir, step, **overrides):
    values = dict(gguf=artifact, workdir=workdir, step=step, records=None, axes=None,
                  bank=None, entry=None, delta_gguf=delta, out=None, in_place=False,
                  shape=None, rank=None, scale=None, axis_space=None, layers=None,
                  edit_type=None, min_cos=None, repair=None, keep=None, probe_tensors=None,
                  axes_key=None, per_target=False, strength=None, strength_scale=None,
                  allow_inverted_scale=False, reasoning=None, reasoning_cap=None,
                  lock_timeout=0)
    values.update(overrides)
    return SimpleNamespace(**values)


def _applied(tmp_path, workdir_name='route', **overrides):
    """survey -> plan -> gate -> apply for the delta route. Returns the paths.

    ``--edit-type F16`` is passed because every tensor in this fixture is F16, so the run
    is labelled with the type the writer actually wrote and the clean path is green (a
    mixed-type fixture is labelled ``preserve`` and its sidecar fingerprint says the
    tensor's own type, a separate mismatch this round does not touch).
    """
    artifact, delta = _fixture(tmp_path)
    workdir = tmp_path / workdir_name
    for step in ('survey', 'plan', 'gate'):
        route.route_command(_args(artifact, delta, workdir, step, edit_type='F16'))
    applied = route.route_command(_args(artifact, delta, workdir, 'apply', in_place=True,
                                        **overrides))
    return artifact, delta, workdir, applied


def _tensor_data_start(artifact, name=TENSOR):
    """Where a tensor's stored bytes begin, read from the file's own header."""
    from jdewitt.ggufwrite import parse_container

    header = parse_container(str(artifact))
    tensor = next(item for item in header['tensors'] if item['name'] == name)
    return header['data_base'] + tensor['offset']


def _flip_one_byte(path, offset):
    with open(path, 'r+b') as handle:
        handle.seek(offset)
        byte = handle.read(1)
        handle.seek(offset)
        handle.write(bytes([byte[0] ^ 0xFF]))


def _sha(path):
    from jdewitt.storage import file_digest

    return file_digest(path)


def test_a_clean_run_still_verifies_and_certifies(tmp_path):
    """NOT a falsifier: it holds before the fix too.

    It is here so the refusals below cannot be satisfied by a verify/certify that simply
    refuses everything, which would pass the other tests and break every honest route.
    """
    artifact, _, workdir, applied = _applied(tmp_path)
    verified = route.route_command(_args(artifact, None, workdir, 'verify'))
    assert verified['ok'] is True, verified['risks']
    certified = route.route_command(_args(artifact, None, workdir, 'certify'))
    assert certified['ok'] is True
    import json

    packet = json.loads((workdir / 'packet.json').read_text())
    assert packet['artifact']['edited_sha256'] == applied['evidence']['output_sha256']
    assert packet['artifact']['edited_sha256'] == _sha(applied['evidence']['output'])
    assert packet['route_checks']['ok'] is True


def test_the_out_path_is_green_on_a_clean_run_and_red_on_a_tamper(tmp_path):
    """The `--out` path keeps its pristine source, so both checks must still bite."""
    artifact, delta = _fixture(tmp_path)
    workdir = tmp_path / 'route-out'
    for step in ('survey', 'plan', 'gate'):
        route.route_command(_args(artifact, delta, workdir, step, edit_type='F16'))
    applied = route.route_command(_args(artifact, delta, workdir, 'apply'))
    output = Path(applied['evidence']['output'])
    good = route.route_command(_args(artifact, None, workdir, 'verify'))
    assert good['ok'] is True, good['risks']
    _flip_one_byte(output, _tensor_data_start(output))
    bad = route.route_command(_args(artifact, None, workdir, 'verify'))
    assert bad['ok'] is False, (
        'the --out path passed an edited artifact whose bytes moved after apply')
    assert bad['evidence']['measured']['artifact_sha256_matches_apply'] is False


def test_verify_fails_on_a_byte_flipped_inside_the_edited_tensor(tmp_path):
    """The reported repro: one byte at an offset inside the edited tensor's storage."""
    artifact, delta, workdir, applied = _applied(tmp_path)
    offset = _tensor_data_start(artifact)
    pristine_sha = _sha(artifact)
    _flip_one_byte(artifact, offset)
    assert _sha(artifact) != pristine_sha, 'the flip did not change the file'
    assert _sha(artifact) != applied['evidence']['output_sha256']

    verified = route.route_command(_args(artifact, None, workdir, 'verify'))
    # OLD BUILD: ok is True here, with risks == [] - the step never hashed the artifact.
    assert verified['ok'] is False, (
        'route verify passed an artifact whose bytes were changed after apply: it never '
        'hashed the file it was verifying')
    assert verified['evidence']['measured']['artifact_sha256_matches_apply'] is False
    names = [check['name'] for check in verified['evidence']['checks'] if not check['ok']]
    assert names == ['artifact_sha256_matches_apply'], names
    detail = next(check['detail'] for check in verified['evidence']['checks']
                  if check['name'] == 'artifact_sha256_matches_apply')
    assert detail['on_disk_sha256'] == _sha(artifact)
    assert detail['apply_recorded_sha256'] == applied['evidence']['output_sha256']
    # The failure names its repair, so an agent reading risks[] is not stranded.
    repair = next(row for row in verified['risks'] if row['code'] == 'CHECK_FAILED')
    assert repair['next'] and ' apply ' in repair['next']


def test_verify_fails_on_a_byte_flipped_outside_every_edited_tensor(tmp_path):
    """In place there is no pristine copy, so a tamper anywhere must still be caught."""
    artifact, delta, workdir, applied = _applied(tmp_path)
    # A byte in a tensor the delta never named: the check is a digest of the whole file,
    # not of the edited footprint. (The abuse report's second case, at 170000.)
    _flip_one_byte(artifact, _tensor_data_start(artifact, UNTOUCHED))
    verified = route.route_command(_args(artifact, None, workdir, 'verify'))
    assert verified['ok'] is False, (
        'a tamper outside the edited footprint passed verify: only the edited tensors '
        'were ever compared')
    assert verified['evidence']['measured']['artifact_sha256_matches_apply'] is False


def test_certify_refuses_a_tamper_that_arrived_after_verify(tmp_path):
    """verify ran on the good bytes, THEN the file moved: certify must hash it itself."""
    artifact, delta, workdir, applied = _applied(tmp_path)
    verified = route.route_command(_args(artifact, None, workdir, 'verify'))
    assert verified['ok'] is True
    _flip_one_byte(artifact, _tensor_data_start(artifact))
    on_disk = _sha(artifact)
    assert on_disk != applied['evidence']['output_sha256']

    from jdewitt.errors import RouteRefused

    with pytest.raises(RouteRefused) as caught:
        route.route_command(_args(artifact, None, workdir, 'certify'))
    refused = caught.value
    # OLD BUILD: certify returns ok:true and writes a packet naming the PRE-tamper digest.
    assert refused.code == 'ARTIFACT_CHANGED_SINCE_APPLY'
    assert on_disk[:16] in str(refused)
    assert applied['evidence']['output_sha256'][:16] in str(refused)
    assert refused.next and ' apply ' in refused.next
    # Nothing was certified: a refusal must not leave a packet behind for the next reader.
    assert not (workdir / 'packet.json').exists()


def test_force_certify_cannot_launder_a_changed_artifact(tmp_path):
    """--force-certify overrides a failed VERDICT, not a byte-identity fact.

    A packet whose `edited_sha256` is not the file's digest is the defect itself, so the
    override must not reach it: a certificate is a statement about bytes.
    """
    artifact, delta, workdir, applied = _applied(tmp_path)
    route.route_command(_args(artifact, None, workdir, 'verify'))
    _flip_one_byte(artifact, _tensor_data_start(artifact))

    from jdewitt.errors import RouteRefused

    with pytest.raises(RouteRefused) as caught:
        route.route_command(_args(artifact, None, workdir, 'certify', force_certify=True))
    assert caught.value.code == 'ARTIFACT_CHANGED_SINCE_APPLY'
    assert not (workdir / 'packet.json').exists()
