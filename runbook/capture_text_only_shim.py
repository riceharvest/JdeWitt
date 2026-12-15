#!/usr/bin/env python3
"""Run ``jdewitt capture`` with the media guard in the right order.

WHY THIS EXISTS
---------------
jdewitt/capture.py:454 calls ``multimodal_inputs(processor, row, text)`` for EVERY
row, and that function raises at line 388 as soon as ``processor is None`` --
BEFORE it looks at the row and discovers the row carries no image and no audio.
Its own text path (``if not kwargs: return None, {}``) is therefore unreachable on
a text-only checkpoint, because a text-only checkpoint has no processor.

Measured consequence at commit 1deed95 with the shipped code, base
/mnt/ssd/models/Qwen3-4B-Instruct-2507 (modality profile: text_only true,
processor null):

    capture --suite 4 rows --out /tmp/op-records-test.pt
    rows_read 4, records_written 0
    discarded = {"this row carries image/audio inputs but the checkpoint has no
                 processor, ...": 4}

Every row of every text-only suite is discarded with a multimodal message, which
is why the fit could not start. p3 owns jdewitt/capture.py; this runner exists so
that a defect in someone else's file does not stop a zero-cost local experiment,
and so the diagnosis can be tested rather than asserted.

WHAT IT DOES NOT DO
-------------------
It does not weaken a check: if a row really carries ``inputs.image`` or
``inputs.audio``, the original function is called unchanged and still refuses a
checkpoint with no processor. It only skips the guard for rows that carry no
media at all -- the rows the guard was never about.

Delete this file when jdewitt/capture.py moves the ``processor is None`` guard
below the ``if not kwargs`` check.
"""
import sys

import jdewitt.capture as capture

_original = capture.multimodal_inputs


def multimodal_inputs_text_aware(processor, row, text, device="cpu"):
    inputs = row.get("inputs") or {}
    if inputs.get("image") is None and inputs.get("audio") is None:
        # No media on this row: the text path.
        return None, {}
    return _original(processor, row, text, device=device)


def main():
    capture.multimodal_inputs = multimodal_inputs_text_aware
    from jdewitt.cli import main as cli_main
    return cli_main()


if __name__ == "__main__":
    sys.exit(main() or 0)
