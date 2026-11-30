# SPDX-License-Identifier: AGPL-3.0-or-later
"""``toolcall`` task family: one function call from a supplied schema, graded exactly.

The model is shown a set of function schemas and a request that needs exactly one
call. Its answer is parsed for a JSON function call and compared to the reference
call the task row carries. No model grades anything; every score is recomputable
from the row and the answer text.

Parsing (strict on purpose)
---------------------------
The answer is scanned left to right for JSON objects (``json.JSONDecoder.raw_decode``
at every ``{``), so a fenced block, a bare object, or an object inside prose all
parse. Nothing is *repaired*: a trailing comma, single quotes, a missing brace or a
Python ``None`` is malformed and scores 0. Repairing would grade the repair tool,
and the two arms might need different amounts of it.

Accepted call shapes::

    {"name": "f", "arguments": {...}}          {"name": "f", "parameters": {...}}
    {"type": "function", "function": {"name": "f", "arguments": {...}}}   # OpenAI
    {"tool_calls": [<one of the above>]}
    ``arguments`` may be a JSON *string* holding an object (the OpenAI wire form).

A bare ``{"name": "f"}`` is a zero-argument call only when ``f`` is one of the
supplied tools, so a stray ``{"name": "Alice"}`` in prose is not mistaken for one.

Scoring (``score`` in [0, 1]; ``passed`` iff ``score == 1.0``)
--------------------------------------------------------------
* malformed answer (no object, broken JSON, arguments not an object, **more than
  one call** when the task asks for a single call)          -> 0
* function name not exactly the reference name               -> 0
* name exact                                                 -> 0.5
* + 0.5 * ``matched / (expected_keys + extra_keys)`` where ``matched`` counts
  reference keys whose value is exactly equal and ``extra_keys`` counts keys the
  reference does not have (a hallucinated argument dilutes credit; it is never free)
* zero-argument reference: the argument half is 0.5 only for ``{}`` / absent.

Exact value equality: strings byte-for-byte; ``True`` is not ``1``; ``1`` equals
``1.0`` (JSON has one number type); lists ordered; objects key-set and value equal,
recursively. The pass rate in the report counts ``passed`` only; the partial score
is reported beside it (``mean_score``) because it separates "picked the wrong tool"
from "right tool, one wrong argument".
"""
from __future__ import annotations

import json

from .errors import BenchRefused

NAME_CREDIT = 0.5
ARGUMENT_CREDIT = 0.5
_ENVELOPE_KEYS = {'name', 'arguments', 'parameters', 'id', 'type'}
_MULTIPLE = object()       # sentinels, not strings: a tool may legitimately be named 'multiple'
_BAD_ARGUMENTS = object()


# --------------------------------------------------------------------------- #
# Task row contract
# --------------------------------------------------------------------------- #

def validate_toolcall_task(row, where):
    """Refuse a toolcall row whose reference could not be satisfied from its own tools."""
    tools = row.get('tools')
    if not isinstance(tools, list) or not tools:
        raise BenchRefused('BENCH_CONTRACT', f'{where} toolcall task needs a nonempty tools list')
    properties_by_tool, required_by_tool = {}, {}
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict) or not isinstance(tool.get('name'), str) or not tool['name'].strip():
            raise BenchRefused('BENCH_CONTRACT', f'{where} tools[{index}] needs a nonempty string name')
        if tool['name'] in properties_by_tool:
            raise BenchRefused('BENCH_CONTRACT', f'{where} tools repeat the name {tool["name"]!r}')
        parameters = tool.get('parameters', {'type': 'object', 'properties': {}})
        if (not isinstance(parameters, dict) or parameters.get('type') != 'object'
                or not isinstance(parameters.get('properties', {}), dict)):
            raise BenchRefused('BENCH_CONTRACT', f'{where} tools[{index}].parameters must be a JSON-schema '
                                                 'object with type "object" and a properties object')
        required = parameters.get('required', [])
        if not isinstance(required, list) or not all(isinstance(key, str) for key in required):
            raise BenchRefused('BENCH_CONTRACT', f'{where} tools[{index}].parameters.required must be a '
                                                 'list of strings')
        properties_by_tool[tool['name']] = set(parameters.get('properties', {}))
        required_by_tool[tool['name']] = set(required)
    expected = row.get('expected')
    if (not isinstance(expected, dict) or not isinstance(expected.get('name'), str)
            or not isinstance(expected.get('arguments'), dict) or set(expected) - {'name', 'arguments'}):
        raise BenchRefused('BENCH_CONTRACT', f'{where} toolcall expected must be exactly '
                                             '{"name": str, "arguments": object}')
    name = expected['name']
    if name not in properties_by_tool:
        raise BenchRefused('BENCH_CONTRACT', f'{where} expected function {name!r} is not among the '
                                             f'supplied tools {sorted(properties_by_tool)}')
    unknown = set(expected['arguments']) - properties_by_tool[name]
    if unknown:
        raise BenchRefused('BENCH_CONTRACT', f'{where} expected arguments {sorted(unknown)} are not '
                                             f'properties of {name!r}')
    missing = required_by_tool[name] - set(expected['arguments'])
    if missing:
        raise BenchRefused('BENCH_CONTRACT', f'{where} expected call omits required argument(s) '
                                             f'{sorted(missing)} of {name!r}')


def render_toolcall_prompt(task):
    """The full text to show a model for one toolcall row (schemas + request + format rule)."""
    schemas = json.dumps(task['tools'], indent=2, sort_keys=True)
    return ('You may call exactly one of these functions. Reply with one JSON object and nothing else, '
            'in the form {"name": <function name>, "arguments": {<argument>: <value>, ...}}.\n\n'
            f'Functions:\n{schemas}\n\nRequest: {task["prompt"]}')


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

def _call_from(obj, tool_names):
    """``(name, arguments)``, a sentinel pair for multiple/bad-argument calls, or ``None``."""
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get('tool_calls'), list):
        calls = [_call_from(item, tool_names) for item in obj['tool_calls']]
        calls = [call for call in calls if call is not None]
        if not calls:
            return None
        return calls[0] if len(calls) == 1 else (_MULTIPLE, None)
    if isinstance(obj.get('function'), dict):
        obj = obj['function']
    if not isinstance(obj.get('name'), str):
        return None
    has_args = 'arguments' in obj or 'parameters' in obj
    if not has_args and (obj['name'] not in tool_names or set(obj) - _ENVELOPE_KEYS):
        return None
    arguments = obj.get('arguments', obj.get('parameters', {}))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return (_BAD_ARGUMENTS, None)
    if not isinstance(arguments, dict):
        return (_BAD_ARGUMENTS, None)
    return (obj['name'], arguments)


def parse_call(answer, tool_names=()):
    """Parse one call out of ``answer``.

    Returns ``{'ok': True, 'name', 'arguments'}`` or ``{'ok': False, 'reason'}`` with
    reason in ``no_json_object | malformed_json | no_function_call |
    malformed_arguments | multiple_calls``.
    """
    text = answer if isinstance(answer, str) else ''
    decoder, position, objects, broken = json.JSONDecoder(), 0, [], 0
    while True:
        start = text.find('{', position)
        if start < 0:
            break
        try:
            obj, position = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            broken += 1
            position = start + 1
            continue
        objects.append(obj)
    calls = [call for call in (_call_from(obj, set(tool_names)) for obj in objects) if call is not None]
    if len(calls) > 1 or (calls and calls[0][0] is _MULTIPLE):
        return {'ok': False, 'reason': 'multiple_calls'}
    if calls:
        name, arguments = calls[0]
        if name is _BAD_ARGUMENTS:
            return {'ok': False, 'reason': 'malformed_arguments'}
        return {'ok': True, 'name': name, 'arguments': arguments}
    if broken:
        return {'ok': False, 'reason': 'malformed_json'}
    return {'ok': False, 'reason': 'no_function_call' if objects else 'no_json_object'}


# --------------------------------------------------------------------------- #
# Grading
# --------------------------------------------------------------------------- #

def exact_equal(left, right):
    """JSON equality that does not let ``True`` pass for ``1`` or ``"1"`` pass for ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(exact_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(exact_equal(left[key], right[key]) for key in left)
    return False


def grade_toolcall(task, answer):
    """``{'passed': bool, 'detail': {...score, reason, name/argument evidence...}}``."""
    expected = task['expected']
    tool_names = [tool['name'] for tool in task['tools']]
    parsed = parse_call(answer, tool_names)
    if not parsed['ok']:
        return {'passed': False, 'detail': {'score': 0.0, 'reason': parsed['reason'], 'malformed': True,
                                            'name': None}}
    name, arguments = parsed['name'], parsed['arguments']
    if name != expected['name']:
        reason = 'wrong_function' if name in tool_names else 'unknown_function'
        return {'passed': False, 'detail': {'score': 0.0, 'reason': reason, 'malformed': False,
                                            'name': name, 'expected_name': expected['name']}}
    wanted = expected['arguments']
    matched = [key for key in wanted if key in arguments and exact_equal(arguments[key], wanted[key])]
    wrong = [key for key in wanted if key in arguments and key not in matched]
    missing = [key for key in wanted if key not in arguments]
    extra = [key for key in arguments if key not in wanted]
    if wanted:
        fraction = len(matched) / (len(wanted) + len(extra))
    else:
        fraction = 1.0 if not arguments else 0.0
    score = round(NAME_CREDIT + ARGUMENT_CREDIT * fraction, 4)
    passed = score == 1.0
    return {'passed': passed,
            'detail': {'score': score, 'reason': 'exact' if passed else 'argument_mismatch',
                       'malformed': False, 'name': name, 'matched': matched, 'wrong_value': wrong,
                       'missing': missing, 'extra': extra}}
