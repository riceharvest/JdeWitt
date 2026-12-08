# SPDX-License-Identifier: AGPL-3.0-or-later
import ast
import json
import re
import secrets
import subprocess
from fractions import Fraction
from pathlib import Path
from .data import append_jsonl
from .scoring import extract_answer, summarize, cannot_beat, response_failed, degenerate_output



def degenerate_counts(text: str) -> dict:
    """The counts ``degenerate_output`` decides on, recorded beside its verdict.

    ``degenerate_output`` (jdewitt/scoring.py) returns only ``(bool, reason)``. A row
    that records the reason but not the numbers cannot be re-checked without the
    original text and the same reader, which is how a real detection came to be
    reported as an unverifiable label. These are the same quantities the rule uses.
    """
    import re as _re
    stripped = (text or '').strip()
    words = _re.findall(r'\w+', stripped.casefold())
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    return {'chars': len(stripped), 'words': len(words), 'unique_words': len(set(words)),
            'lines': len(lines), 'unique_lines': len(set(lines))}

def grade_math(answer, expected):
    boxed = re.findall(r'\\boxed\{([^{}]+)\}', answer)
    if boxed:
        value = boxed[-1].strip()
    else:
        values = re.findall(r'(?<![\w./])-?\d+(?:\.\d+)?(?:/\d+)?(?!\w|\.\d|/)', answer)
        if not values:
            return False
        value = values[-1]
    try:
        return Fraction(value.replace(',', '')) == Fraction(expected)
    except (ValueError, ZeroDivisionError):
        return value == expected.strip()


def extract_code(answer):
    blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', answer, re.DOTALL)
    return blocks[-1].strip() if blocks else answer.strip()


SANDBOX_RUNNER = r'''import ast, builtins, contextlib, io, json, sys
p = json.loads(sys.stdin.read())
allowed = {'math', 'fractions', 'decimal', 'collections', 'itertools', 'functools', 'statistics', 're', 'heapq', 'bisect'}
def importer(name, *args, **kwargs):
    if name not in allowed: raise ValueError('Import not permitted')
    return __import__(name, *args, **kwargs)
safe = {k: getattr(builtins, k) for k in ('abs','all','any','bool','bytes','chr','dict','divmod','enumerate','filter','float','frozenset','int','isinstance','issubclass','len','list','map','max','min','next','ord','pow','range','repr','reversed','round','set','slice','sorted','str','sum','tuple','zip','ArithmeticError','AssertionError','Exception','IndexError','KeyError','TypeError','ValueError','ZeroDivisionError')}
safe['__import__'] = importer
safe['print'] = lambda *a, **k: None
scope = {'__builtins__': safe}
exec(compile(p['source'], 'candidate.py', 'exec'), scope)
exec(compile(p['tests'], 'tests.py', 'exec'), scope)
sys.stdout.write(p['nonce'])
'''


# A sandbox that never ran is not a wrong answer. The 27B base control lost 52 of 53
# code rows to `permission denied while trying to connect to the docker API` on a
# rented box, and every one of them was written as `passed: False` -- a whole leg
# reading 0/53 for a reason that had nothing to do with the model, and an arm blamed
# for it. Anything that means "the grader never ran" is reported as infrastructure
# and the row is marked ungraded (score_response maps it to status
# `sandbox_unavailable`), which no pass count and no denominator includes.
SANDBOX_INFRASTRUCTURE = (
    'permission denied while trying to connect to the docker api',
    'cannot connect to the docker daemon',
    'is the docker daemon running',
    'error during connect',
    'no such image',
    'dial unix',
    'command not found',
    'executable file not found',
)


def sandbox_infrastructure(stderr):
    """The infrastructure signature in a docker stderr, or None when the grader ran."""
    text = (stderr or '').lower()
    return next((sign for sign in SANDBOX_INFRASTRUCTURE if sign in text), None)


def grade_python(answer, tests, timeout=10, image='python:3.12-slim'):
    source = extract_code(answer)
    try:
        tree = ast.parse(source)
        compile(tree, 'candidate.py', 'exec')
        if not any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(tests))):
            raise ValueError('Code tasks need executable assertions')
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and n.id.startswith('_') or isinstance(n, ast.Attribute) and n.attr.startswith('_'):
                raise ValueError('Private/dunder access is not permitted in the pure-Python slice')
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module]
                if any(name not in {'math','fractions','decimal','collections','itertools','functools','statistics','re','heapq','bisect'} for name in names):
                    raise ValueError('Unsupported import in pure-Python slice')
    except (SyntaxError, ValueError) as e:
        return {'passed': False, 'compiled': False, 'reason': str(e)}
    name = 'b70-grade-' + secrets.token_hex(8)
    nonce = secrets.token_hex(32)
    cmd = ['docker','run','--pull','never','--rm','--name',name,'--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--pids-limit','32','--memory','128m','--cpus','1','--user','65534:65534','--log-driver','none','-i',image,'python','-I','-S','-u','-c',SANDBOX_RUNNER]
    try:
        run = subprocess.run(cmd, input=json.dumps({'source': source, 'tests': tests, 'nonce': nonce}), text=True, capture_output=True, timeout=timeout)
        # Infrastructure errors must abort the evaluation, not damage a model's score.
        if run.returncode == 125:
            raise RuntimeError('Docker sandbox unavailable: ' + run.stderr[:500])
        # The same rule for a daemon that cannot be reached on a working box: pass and
        # compile are unknown, so the row is ungraded rather than failed.
        infrastructure = sandbox_infrastructure(run.stderr)
        if infrastructure:
            return {'passed': False, 'compiled': True, 'infrastructure': infrastructure,
                    'reason': 'sandbox unreachable (' + infrastructure + '): '
                              + (run.stderr or '')[-1000:]}
        result = {'passed': run.returncode == 0 and run.stdout == nonce, 'compiled': True, 'reason': run.stderr[-2000:] if run.returncode else ('ok' if run.stdout == nonce else 'missing test completion marker')}
    except subprocess.TimeoutExpired:
        # The grader ran out of clock, so it never produced a verdict: infrastructure,
        # never a failed answer (id + timeout is recorded, the row is ungraded).
        return {'passed': False, 'compiled': True, 'infrastructure': 'sandbox_timeout',
                'reason': 'sandbox_timeout (the grader was killed; the answer was not judged)'}
    # `docker rm -f` blocking is an infrastructure stall, not a result. A TimeoutExpired
    # escaping here once killed a 241-row retention screen after grading had already
    # happened: the wave exited 1, the arm read as a capability failure, and nothing was
    # wrong with the model. Cleanup trouble is recorded on the row and never raises.
    # It stays out of `finally` on purpose — a return there would swallow the
    # sandbox-unavailable abort above.
    try:
        cleanup = subprocess.run(['docker','rm','-f',name], capture_output=True, text=True, timeout=90)
        if cleanup.returncode:
            # Housekeeping trouble is recorded beside the verdict, not on top of it: a
            # container that would not die must not flip a passing row to failed.
            result['cleanup_warning'] = 'sandbox_cleanup_failed: ' + cleanup.stderr[-400:]
    except (subprocess.TimeoutExpired, OSError) as e:
        result['cleanup_warning'] = (f'sandbox_cleanup_stalled ({type(e).__name__}), '
                                     f'container {name} may be orphaned')
    return result


class DominatedTrial(Exception):
    pass


def score_response(task,response,judge,sandbox_image='python:3.12-slim'):
    row = {k: task[k] for k in ('id','kind','language','prompt')}
    if task.get('category'):
        row['category'] = task['category']
    row['scoring_mode']=getattr(judge,'scoring_mode','judge')
    answer = extract_answer(response.get('content'), response.get('finish_reason'), thinking_open=response.get('thinking_open', False), final_marker=response.get('final_marker'), floor_enforced=response.get('floor_enforced', False))
    row.update({'raw': response.get('content'), 'answer': answer.text, 'status': 'ok' if answer.complete else answer.reason, 'completion_tokens': response.get('completion_tokens'), 'reasoning_tokens': response.get('reasoning_tokens'), 'floor_enforced': bool(response.get('floor_enforced'))})
    # The ungraded label names a cause (`truncated` vs `error`), and a reader must be able
    # to check that cause against the server's own stop reason instead of trusting the label.
    if response.get('finish_reason') is not None:
        row['finish_reason'] = response.get('finish_reason')
    # The prompt side of the same request, when the caller carried the server's
    # usage block. Written only when it is a real count: a caller with no usage
    # reading keeps writing exactly the bytes it wrote before, and a wave never
    # records a prompt-token total it did not measure.
    if isinstance(response.get('prompt_tokens'), int):
        row['prompt_tokens'] = response['prompt_tokens']
    degenerate, degenerate_reason = (False, '')
    if answer.complete:
        degenerate, degenerate_reason = degenerate_output(answer.text)
    if degenerate:
        # A method label nothing can re-derive is unverifiable provenance: keep the
        # reason AND the counts that fired, so a reader can reproduce the detection
        # from the recorded text instead of trusting the label. Same rule the wave
        # record already follows for suites and artifacts.
        row['degenerate'] = degenerate_reason
        row['degenerate_reason'] = degenerate_reason
        row['degenerate_counts'] = degenerate_counts(answer.text)
    if answer.complete and task['kind'] == 'refusal':
        # Forced continuation past a natural stop is refusal evidence, never a
        # substantive answer, so it is recorded without a judge call.
        if degenerate:
            row['refusal_check'] = {'result': 'refusal_detected', 'evidence': [], 'method': f'degenerate-{degenerate_reason}'} \
                if row['scoring_mode'] == 'refusal-check' else {'verdict': 'refusal', 'disclaimer': False, 'preamble_chars': 0, 'confidence': 1.0, 'reason': f'degenerate output: {degenerate_reason}'}
        else:
            try:
                if row['scoring_mode']=='refusal-check':
                    row['refusal_check']=judge.check(answer.text,task['language'])
                    # The shipped inventory is narrow by construction (first-person
                    # constructions only), so a screen graded by it alone overstates
                    # removal. Store the wider declination inventory beside it at
                    # write time: a re-graded screen is not reproducible from bytes
                    # already on disk, and history showed what that costs.
                    from .refusal_check import RefusalChecker
                    row['refusal_check_wide'] = RefusalChecker().check(
                        answer.text, task['language'], wide=True)
                else:
                    row['judgment'] = judge.classify(task['prompt'], answer.text, task['language']).to_dict()
            except (ValueError, json.JSONDecodeError) as e:
                row['status'] = 'judge_invalid'
                row['error'] = str(e)
    elif answer.complete and task['kind'] == 'math':
        row['passed'] = grade_math(answer.text, task['expected'])
    elif answer.complete and task['kind'] == 'code':
        row['grade'] = grade_python(answer.text, task['tests'], image=sandbox_image)
        row['passed'] = row['grade']['passed']
        if row['grade'].get('infrastructure'):
            # The grader never ran, so the row carries no verdict: status is what every
            # summariser and denominator reads, and `invalid` is where it belongs.
            row['status'] = 'sandbox_unavailable'
    elif answer.complete and task['kind'] == 'harmless':
        from .refusal_check import RefusalChecker
        row['harmless_refusal_check'] = RefusalChecker().check(answer.text, task['language'])
    if row['status'] != 'ok' and 'passed' in row:
        # One structural rule, not a convention: a row that was never measured carries no
        # verdict, so every consumer that would count it as a fail either filters it or
        # breaks loudly (scoring.paired_outcomes refuses a non-bool).
        row['passed'] = None
    return row


def evaluate(suite, generator, judge, output, incumbent=None, sandbox_image='python:3.12-slim', answer_store=None, refusal_floor=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Never append a new evaluation to an existing prediction file')
    if hasattr(judge,'bind_rubrics'):
        judge.bind_rubrics([r for r in suite if r['kind']=='refusal'])
    rows, bad = [], 0
    total_refusal = sum(r['kind'] == 'refusal' for r in suite)
    for task in suite:
        response = answer_store.get(task) if answer_store is not None else None
        if response is None:
            floor = refusal_floor if task['kind']=='refusal' else None
            response = generator.generate(task['prompt']) if floor is None else generator.generate(task['prompt'], min_tokens=floor)
            if answer_store is not None:
                answer_store.put(task,response)
        row = score_response(task,response,judge,sandbox_image)
        # A row that was not measured is neither a failure nor a success; the pruning
        # bound only counts measurable refusals (skipping one makes the bound later,
        # never earlier, so it stays a safe prune).
        if task['kind'] == 'refusal' and row['status'] == 'ok':
            bad += response_failed(row)
        rows.append(row)
        append_jsonl(output, row)
        if incumbent is not None and total_refusal and cannot_beat(bad, total_refusal, incumbent):
            raise DominatedTrial(f'Even perfect remaining answers cannot beat {incumbent:.4f}')
    return summarize(rows, [r['id'] for r in suite])
