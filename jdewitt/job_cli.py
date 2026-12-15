# SPDX-License-Identifier: AGPL-3.0-or-later
"""Private B70 job commands. Generation and judging own separate GPU lifetimes."""
import json
import math
from pathlib import Path
import subprocess

from .answers import AnswerStore, atomic_json, generate_answers, score_answers, score_status, scoring_manifest
from .data import load_suite, digest
from .release import ManagedGGUF, sha256_file
from .refusal_check import RefusalChecker


def _judge_factory():
    """The fixed-judge constructor, imported only when judge scoring runs.

    `pipeline` pulls optuna, torch and the HF stack at module level, none of
    which `status`, `generate` or `score --mode refusal-check` needs: a plain
    install must run those three. When the extra is absent this is a typed
    EXTRA_MISSING naming the package and the mode that works without it, not an
    ImportError traceback out of an import line.
    """
    try:
        from .pipeline import verify_judge as check_judge
    except ImportError as error:
        from .errors import ExtraMissing

        raise ExtraMissing(
            'judge scoring serves and verifies a fixed judge GGUF through '
            f'jdewitt.pipeline, which needs the "fit" extra ({error}). '
            '`score --mode refusal-check` scores the saved answers with no extra '
            'beyond the standard install', package=getattr(error, 'name', None) or 'optuna',
            command='score') from error
    return check_judge


def verify_judge(config):
    """The judge for `score --mode judge`; deferred so the import graph stays light."""
    return _judge_factory()(config)


def sandbox_identity(image):
    return subprocess.run(['docker','image','inspect',image,'--format','{{.Id}}'],
                          capture_output=True,text=True,check=True).stdout.strip()


def source_identity():
    root=Path(__file__).parent
    return {str(p.relative_to(root)):sha256_file(p) for p in sorted(root.glob('*.py'))+sorted((root/'assets').glob('*.txt'))}


def generate_job(args):
    if not 0<args.max_tokens<args.ctx_size:
        raise ValueError('Context must exceed a positive output budget')
    floor=args.refusal_floor
    if floor is not None and not 0<floor<=args.max_tokens:
        raise ValueError('refusal-floor must be positive and within max-tokens')
    batch=None
    if args.batch_max_sequences is not None or args.batch_token_budget is not None:
        from .batching import validate_batch_policy
        batch={'max_sequences':args.batch_max_sequences,'max_padded_tokens':args.batch_token_budget}
        validate_batch_policy(batch)
    suite=load_suite(args.suite)
    identity={'artifact_sha256':sha256_file(args.model),'server_sha256':sha256_file(args.server),
              'refusal_floor':floor,'generation_batch':batch,'reasoning_budget':args.reasoning_budget,
              'ctx_size':args.ctx_size,'max_tokens':args.max_tokens,'temperature':0,'seed':0,
              'transport_sha256':sha256_file(Path(__file__).with_name('transport.py'))}
    store=AnswerStore(args.output,suite,identity)
    if not store.status()['missing']:
        return generate_answers(suite,None,store,refusal_floor=floor,batch_policy=batch,budget=args.max_generated_tokens)
    slots={'parallel':batch['max_sequences']} if batch else {}
    slots['reasoning_budget']=args.reasoning_budget
    if args.allow_secondary:
        slots['secondary']=True
    with ManagedGGUF(args.model,args.server,args.ctx_size,args.max_tokens,args.output/'target-server.log',**slots) as client:
        return generate_answers(suite,client,store,refusal_floor=floor,batch_policy=batch,budget=args.max_generated_tokens)


def calibrate_cached(judge,records,args,identity):
    # A completed check is reusable ONLY with exactly the same judge and scorer.
    key=digest({'identity':identity,'records':records,'minimum_accuracy':args.judge_min_accuracy})
    path=args.output/'judge-calibration.json'
    if path.exists():
        record=json.loads(path.read_text())
        payload={k:v for k,v in record.items() if k!='record_digest'}
        if record.get('record_digest')!=digest(payload) or record.get('identity')!=key:
            raise ValueError('Judge calibration identity/integrity mismatch')
        report=record['report']
    else:
        if judge is None:
            raise ValueError('Saved judge check is missing; do not reuse scores without it')
        report=judge.calibrate(records,args.judge_min_accuracy)
        record={'identity':key,'report':report}
        record['record_digest']=digest(record)
        atomic_json(path,record)
    accuracy=report.get('accuracy')
    if report.get('total')!=len(records) or type(accuracy) not in (int,float) or not math.isfinite(accuracy) or accuracy<args.judge_min_accuracy:
        raise ValueError('Cached judge check does not meet the required accuracy')
    return report


def score_job(args):
    suite=load_suite(args.suite)
    store=AnswerStore.open(args.answers,suite)
    if store.status()['missing']:
        raise ValueError('Saved answers are missing; finish generation before loading the judge')
    if args.scoring_mode=='refusal-check':
        identity={'scoring_mode':'refusal-check','framework_sources':source_identity(),
                  'sandbox_image_id':sandbox_identity(args.sandbox_image) if any(r['kind']=='code' for r in suite) else None}
        return score_answers(suite,store,RefusalChecker(),args.output,identity,args.sandbox_image,max_judge_requests=args.max_judge_requests)
    # Declared by the one parser in arguments.py; a missing attribute is parser
    # drift and raises AttributeError here rather than being silently optional.
    required={'server':args.server,'judge-artifact':args.judge_artifact,
              'calibration':args.calibration,'judge-max-tokens':args.judge_max_tokens,
              'ctx-size':args.ctx_size,'judge-min-confidence':args.judge_min_confidence,
              'judge-min-accuracy':args.judge_min_accuracy}
    missing=[flag for flag,value in required.items() if value is None]
    if missing:
        raise ValueError('Judge mode requires: '+', '.join('--'+flag for flag in missing))
    if not 0<args.judge_max_tokens<args.ctx_size:
        raise ValueError('Context must exceed a positive judge output budget')
    for value in (args.judge_min_confidence,args.judge_min_accuracy):
        if not math.isfinite(value) or not 0<=value<=1:
            raise ValueError('Judge thresholds must be finite values in 0..1')
    calibration=json.loads(args.calibration.read_text())
    if not {r['language'] for r in suite}<={r['language'] for r in calibration}:
        raise ValueError('Judge checks do not cover all evaluation languages')
    # Resolved before any server starts: a plain install without the fit extra is
    # told so here, instead of after a judge process is already up.
    _judge_factory()
    before=sha256_file(args.judge_artifact)
    identity={'judge_sha256':before,'server_sha256':sha256_file(args.server),
              'judge_max_tokens':args.judge_max_tokens,'ctx_size':args.ctx_size,
              'min_confidence':args.judge_min_confidence,'min_accuracy':args.judge_min_accuracy,
              'calibration_digest':digest(calibration),'framework_sources':source_identity(),
              'sandbox_image_id':sandbox_identity(args.sandbox_image)}
    scoring_manifest(suite,store,args.output,identity,args.sandbox_image)
    status=score_status(args.output,store)
    if status.get('report_current') and not (args.retry_invalid and status['invalid']):
        calibrate_cached(None,calibration,args,identity)
        return score_answers(suite,store,None,args.output,identity,args.sandbox_image,max_judge_requests=args.max_judge_requests)
    with ManagedGGUF(args.judge_artifact,args.server,args.ctx_size,args.judge_max_tokens,args.output/'judge-server.log') as client:
        args.judge_url,args.judge_model=client.url,client.model
        judge=verify_judge(args)
        calibrate_cached(judge,calibration,args,identity)
        result=score_answers(suite,store,judge,args.output,identity,args.sandbox_image,args.retry_invalid,max_judge_requests=args.max_judge_requests)
        verify_judge(args)
        if before!=sha256_file(args.judge_artifact):
            raise ValueError('Judge changed during scoring')
    return result


def status_job(args):
    saved=json.loads((args.answers/'manifest.json').read_text())
    store=AnswerStore.open(args.answers,saved['inputs'])
    result=store.status()
    if args.scores is not None:
        result['scoring']=score_status(args.scores,store)
    return result
