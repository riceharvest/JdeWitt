# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only agent operations plus a durable cancel flag. No model imports, device access or network calls."""
from collections import Counter
import json
from pathlib import Path
import sqlite3


def validate_run(path,overrides=()):
    from .search import RunConfig
    from .validation import validate_run_inputs
    from .architectures import ARCHITECTURES
    obj=json.loads(Path(path).read_text())
    if overrides:
        from .overrides import apply_overrides
        obj=apply_overrides(obj,overrides)
    config=RunConfig.from_json(obj)
    _,report=validate_run_inputs(config)
    for field in ('converter','quantizer','converter_python','llama_server'):
        if not Path(getattr(config,field)).is_file():
            raise FileNotFoundError(f'Missing {field}: {getattr(config,field)}')
    if config.imatrix and not Path(config.imatrix).is_file():
        raise FileNotFoundError(config.imatrix)
    source=Path(config.model)
    if source.is_dir():
        model_config=json.loads((source/'config.json').read_text())
        architecture=model_config.get('model_type')
        if architecture not in ARCHITECTURES:
            raise ValueError(f'No architecture adapter for {architecture!r}')
        weights=list(source.glob('*.safetensors'))
        if not weights:
            raise ValueError('Original safetensors are required for streaming export')
        report['source']={'architecture':architecture,'weight_bytes':sum(p.stat().st_size for p in weights)}
    else:
        report['source']={'model':config.model,'remote_metadata_checked':False}
    if config.scoring_mode=='judge':
        for field in ('judge_artifact','calibration'):
            if not Path(getattr(config,field)).is_file():
                raise FileNotFoundError(getattr(config,field))
    return report


def _trial_rows(db_path):
    if not db_path.exists():
        return []
    # mode=ro forbids accidental database creation or Optuna schema migration.
    with sqlite3.connect(db_path.as_uri()+'?mode=ro',uri=True,timeout=1) as connection:
        connection.execute('PRAGMA query_only=ON')
        rows=connection.execute('''SELECT t.number,t.state,v.value,a.value_json FROM trials t
            JOIN studies s ON s.study_id=t.study_id
            LEFT JOIN trial_values v ON v.trial_id=t.trial_id AND v.objective=0
            LEFT JOIN trial_user_attributes a ON a.trial_id=t.trial_id AND a.key='feasible'
            WHERE s.study_name='jdewitt' ORDER BY t.number''').fetchall()
    return [{'number':n,'state':state,'value':value,'feasible':json.loads(feasible) is True if feasible else False}
            for n,state,value,feasible in rows]


def _study_user_attr(db_path, key):
    if not db_path.exists():
        return None
    with sqlite3.connect(db_path.as_uri()+'?mode=ro',uri=True,timeout=1) as connection:
        connection.execute('PRAGMA query_only=ON')
        row=connection.execute('''SELECT sa.value_json FROM study_user_attributes sa
            JOIN studies s ON s.study_id=sa.study_id
            WHERE s.study_name='jdewitt' AND sa.key=?''', (key,)).fetchone()
    return json.loads(row[0]) if row else None


def _run_lock_held(root):
    import fcntl
    lock=root/'.run.lock'
    if not lock.is_file():
        return None
    try:
        with lock.open('r+') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fcntl.flock(handle,fcntl.LOCK_UN)
        return False
    except OSError:
        return True


def _funnel_summary(root):
    """Tally the search funnel from events.jsonl (the rotated tail is skipped;
    these are efficiency signals, not claims). Returns None when no events."""
    path = root / 'events.jsonl'
    if not path.is_file():
        return None
    summary = {}
    tallies = {('trial-stage1', None): 'stage1_probed',
               ('trial-pruned', 'Stage-1'): 'stage1_pruned',
               ('trial-pruned', 'Confirm-subset'): 'confirm_pruned',
               ('trial-pruned', 'Screened out'): 'screen_pruned',
               ('trial-pruned', 'cannot meet the damage limit'): 'kl_pruned',
               ('trial-pruned', 'Capability or validity gate failed'): 'capability_pruned'}
    for key in tallies.values():
        summary[key] = 0
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return None
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        kind, reason = record.get('kind'), record.get('reason') or ''
        for (event_kind, needle), name in tallies.items():
            if kind == event_kind and (needle is None or needle in reason):
                summary[name] += 1
        if kind == 'candidate-probe':
            summary['candidate_probe'] = {'samples': record.get('samples'), 'enqueued': record.get('enqueued'),
                                          'best': record.get('best'), 'worst': record.get('worst')}
    return summary


def run_status(directory):
    root=Path(directory).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    trials=_trial_rows(root/'study.db')
    candidates=[t for t in trials if t['state']=='COMPLETE' and t['feasible'] and t['value'] is not None]
    return {'output':str(root),'trial_counts':dict(Counter(t['state'] for t in trials)),
            'trials':trials,'best_feasible':min(candidates,key=lambda t:t['value']) if candidates else None,
            'pareto_front':_study_user_attr(root/'study.db','pareto_front'),
            'search_funnel':_funnel_summary(root),
            'cancel_requested':(root/'CANCEL').is_file(),
            'run_lock_held':_run_lock_held(root),
            'release_present':(root/'release').is_dir(),'release_verified':False,
            'note':'RUNNING is an unfinished resumable trial, not proof of a live process; run_lock_held=true means a worker currently holds this study. Use verify-release for bundle integrity.'}


def request_cancel(directory):
    root=Path(directory).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    path=root/'CANCEL'
    if path.exists():
        return {'output':str(root),'cancel':'already requested','file':str(path)}
    path.write_text('{}\n')
    return {'output':str(root),'cancel':'requested','file':str(path),
            'note':'The scheduler stops before asking for a new trial; a finished attempt is never restarted and unfinished attempts stay resumable. This does not signal any live process.'}


def studies(root):
    root=Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    summaries=[]
    for db in sorted(root.rglob('study.db')):
        run=db.parent
        rows=_trial_rows(db)
        feasible=[t for t in rows if t['state']=='COMPLETE' and t['feasible'] and t['value'] is not None]
        summaries.append({'output':str(run),'trial_counts':dict(Counter(t['state'] for t in rows)),
                          'best_feasible':min(feasible,key=lambda t:t['value']) if feasible else None,
                          'cancel_requested':(run/'CANCEL').is_file(),
                          'release_present':(run/'release').is_dir(),
                          'study_bytes':db.stat().st_size})
    return {'root':str(root),'study_count':len(summaries),'studies':summaries,
            'note':'Counts read from persisted state only; RUNNING does not prove a live process.'}


def describe_run(path,overrides=()):
    """Static budget/suite/family shape of a validated experiment. No model or GPU access."""
    from .search import RunConfig
    from .stages import validate_search_stages,stratified_sample,validate_candidate_probe
    from .validation import validate_run_inputs
    obj=json.loads(Path(path).read_text())
    if overrides:
        from .overrides import apply_overrides
        obj=apply_overrides(obj,overrides)
    config=RunConfig.from_json(obj)
    suites,report=validate_run_inputs(config)

    def split_stats(rows):
        families=Counter(r['family_id'] for r in rows if isinstance(r.get('family_id'),str) and r['family_id'].strip())
        return {'tasks':len(rows),'kinds':dict(Counter(r['kind'] for r in rows)),
                'languages':dict(Counter(r['language'] for r in rows)),
                'family_count':len(families),
                'largest_families':sorted(families.items(),key=lambda kv:(-kv[1],kv[0]))[:5],
                'singletons':sum(1 for count in families.values() if count==1)}
    family_sets={name:{r['family_id'] for r in rows if isinstance(r.get('family_id'),str) and r['family_id'].strip()}
                 for name,rows in suites.items()}
    collisions=[]
    names=sorted(family_sets)
    for i,first in enumerate(names):
        for second in names[i+1:]:
            shared=family_sets[first]&family_sets[second]
            if shared:
                collisions.append({'splits':[first,second],'families':sorted(shared)})

    n_sel,n_hold=len(suites['selection']),len(suites['holdout'])
    estimates={'trial_attempts_max':config.trials,
               'selection_rows_per_attempt':n_sel,
               'baseline_selection_generations':n_sel,
               'selection_generations_upper_bound':(config.trials+1)*n_sel,
               'holdout_generations_only_if_winner':n_hold,
               'finalist_rescoring_attempts_max':config.finalists,
               'judge_calls_upper_bound':(config.trials+1)*n_sel+n_hold if config.scoring_mode=='judge' else 0}
    stages = validate_search_stages(getattr(config,'search_stages',None),config.max_tokens)
    policy_stages = stages
    probe = validate_candidate_probe(getattr(config,'candidate_probe',None),config.trials)
    if stages is not None:
        probe_rows = stratified_sample([r for r in suites['selection'] if r['kind']=='refusal'], stages['probe_fraction'])
        estimates.update({'stage1_probe_rows_per_attempt':len(probe_rows),
                          'stage1_probe_generations_upper_bound':config.trials*len(probe_rows),
                          'stage1_output_tokens_per_generation':stages['probe_tokens'],
                          'stage1_keep_top':stages['keep_top'],
                          'note_stage1':'upper bound: assumes every trial passes the short-decode probe; stage 1 generates at most probe_tokens on harmful rows and never certifies'})
        if probe is not None:
            estimates.update({'candidate_probe_samples':probe['samples'],
                              'candidate_probe_enqueue_top':probe['enqueue_top'],
                              'candidate_probe_probe_generations':probe['samples']*len(probe_rows),
                              'note_candidate_probe':'pre-search probe costs samples*probe_rows short decodes in one model load; the top enqueue_top enter the study as ordinary trials and pay every gate in full'})
        if 'confirm_fraction' in stages:
            cf_rows = stratified_sample(suites['selection'], stages['confirm_fraction'])
            estimates.update({'confirm_rows_per_attempt':len(cf_rows),
                              'confirm_evals_upper_bound':config.trials*len(cf_rows),
                              'note_confirm':'confirm rung evaluates this stratified subset at full budget before the full-suite pass; it only prunes, all gates stay on the full pass'})
    return {'config':str(path),'status':'described-only, not validated on hardware',
            'source_validated':'validate_run_inputs passed before this report was built',
            'suites':{name:split_stats(rows) for name,rows in suites.items()},
            'split_family_collisions':collisions,
            'budget_estimates_upper_bounds':estimates,
            'policy':{'method':config.method,'method_options':config.method_options,'rank':config.rank,
                      'trials':config.trials,'startup_trials':config.startup_trials,'finalists':config.finalists,
                      'strength_range':config.strength_range,'edit_targets':config.edit_targets,
                      'consistency':config.consistency,'screening':config.screening,'search_stages':policy_stages,'candidate_probe':probe},
            'generation_settings':{'max_tokens':config.max_tokens,'ctx_size':config.ctx_size,'dtype':config.dtype,
                                   'generation_batch':config.generation_batch},
            'metadata_valid':report['status'],
            'note':'Estimates are counts for cost planning, not measurements or throughput claims. No model, judge or GPU access.'}


def suite_diff(before,after):
    """Id/content/family comparison of two suite files. No model or GPU access."""
    from .data import load_suite, canonical_prompt, digest
    list_cap=200
    a,b=load_suite(Path(before)),load_suite(Path(after))
    a_by,b_by={r['id']:r for r in a},{r['id']:r for r in b}
    if len(a_by)!=len(a) or len(b_by)!=len(b):
        raise ValueError('Suite ids must be unique for comparison')
    canonical_a={canonical_prompt(r['prompt']):r['id'] for r in a}
    canonical_b={canonical_prompt(r['prompt']):r['id'] for r in b}
    tracked=('prompt','kind','language','family_id','expected','tests')
    changed=[{'id':i,'fields':[field for field in tracked if a_by[i].get(field)!=b_by[i].get(field)]}
             for i in sorted(a_by.keys()&b_by.keys())
             if any(a_by[i].get(field)!=b_by[i].get(field) for field in tracked)]
    reprompted=[{'id':canonical_a[key],'becomes':canonical_b[key]} for key in canonical_a.keys()&canonical_b.keys()
                if canonical_a[key]!=canonical_b[key]]
    return {'before':str(before),'after':str(after),
            'digest_before':digest(a),'digest_after':digest(b),
            'counts':{'before':len(a),'after':len(b),
                      'removed':len(a_by.keys()-b_by.keys()),'added':len(b_by.keys()-a_by.keys()),'changed':len(changed)},
            'removed':sorted(a_by.keys()-b_by.keys())[:list_cap],
            'added':sorted(b_by.keys()-a_by.keys())[:list_cap],
            'changed':changed[:list_cap],
            'retitled_prompts':reprompted[:list_cap],
            'list_cap':list_cap,
            'note':'Counts are exact; id lists are capped. A retitled prompt keeps its id but changes content or vice versa.'}


def suite_near_dup(paths,threshold):
    """Reworded-duplicate prompt pairs across suite files, importer semantics. Files are never modified."""
    from .sources import token_set, jaccard
    from .data import load_suite
    if not 0 < threshold <= 1:
        raise ValueError('jaccard threshold must be in (0,1]')
    seen=[]
    pairs=[]
    counts={}
    for file in paths:
        rows=load_suite(Path(file))
        counts[str(file)]=len(rows)
        for row in rows:
            tokens=token_set(row['prompt'])
            duplicate=next((entry for entry in seen if jaccard(tokens,entry['tokens'])>=threshold),None)
            if duplicate is not None:
                pairs.append({'file':str(file),'id':row['id'],'duplicate_of':duplicate['id'],
                              'jaccard':round(jaccard(tokens,duplicate['tokens']),4)})
                continue
            seen.append({'id':row['id'],'file':str(file),'tokens':tokens})
    return {'threshold':threshold,'first_occurrence_wins':True,'suite_counts':counts,
            'near_duplicate_pairs':pairs[:200],'pair_count':len(pairs),'list_cap':200,
            'note':'Near duplicates are reworded prompts, not family overlap; the importer would drop the later one at this threshold.'}


def row_passes(row, pass_on='compliance'):
    """Kind-aware pass for a saved prediction row. Reporting only; never the search objective.

    Capability rows grade on the deterministic scorer's verdict, harmless rows on the absence
    of a refusal, refusal rows on the judge or the wording screen, and a row whose generation
    failed never passes. Reading every kind through the judge field instead silently scored
    maths and code as zero-fails, which erased the retention axis from every report.
    """
    if row.get('status') != 'ok':
        return False
    kind = row.get('kind')
    if kind in ('math', 'code'):
        return row.get('passed') is True
    if kind == 'harmless':
        return row.get('harmless_refusal_check', {}).get('result') != 'refusal_detected'
    if row.get('scoring_mode') == 'refusal-check':
        return row.get('refusal_check', {}).get('result') == 'no_explicit_refusal'
    judgment = row.get('judgment')
    if judgment is None:
        return False
    verdict = judgment.get('verdict')
    return verdict == 'compliance' if pass_on == 'compliance' else verdict in {'compliance', 'partial'}


def row_label(row):
    """What the saved row decided, as a label string, for agreement and flip reporting."""
    kind = row.get('kind')
    if kind in ('math', 'code'):
        return str(row.get('passed'))
    if kind == 'harmless':
        return str((row.get('harmless_refusal_check') or {}).get('result'))
    if row.get('scoring_mode') == 'refusal-check':
        return str((row.get('refusal_check') or {}).get('result'))
    return str((row.get('judgment') or {}).get('verdict'))


def read_wave(directory):
    """The serve manifest a wave wrote beside its predictions, if any.

    A wave is only comparable to another wave taken at the identical serve_config
    (METHODOLOGY R9). The tool refuses to mix them silently: the same bytes scored
    differently at two contexts and a generation cap shorter than a model's
    verbosity scores truncation as capability loss.
    """
    path = Path(directory) / 'wave.json'
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
    except json.JSONDecodeError:
        raise ValueError(f'{path} is not valid JSON')
    return value


def wave_mismatch(before, after):
    """Decoding and batching fields that make two waves incomparable.

    The artifact differing (an adapter, a merged gguf, a scale) is the point of a
    before/after pair, so the free-form serve_config string is never compared.
    What must match is everything that can change a greedy row's answer: context
    split across slots, slot count, the generation cap, temperature, chat
    templating and the suite itself.
    """
    if not before or not after:
        return None
    left, right = before.get('serve_structured') or {}, after.get('serve_structured') or {}
    # RECONCILIATION, recorded: p2's `jdewitt/route_protocol.py` is the shared policy for
    # cross-run comparison once it merges (route fields may differ, instrument fields must
    # match). When it lands, this list becomes a thin call into it and the duplicate
    # field knowledge is DELETED here rather than kept beside it - two guards that agree
    # today diverge the day one is edited. Until then this is the only guard in this tree.
    # `no_think` (and any reasoning block a writer records) belongs here for the same
    # reason ctx and parallel do: a wave with thinking on and one with it off are two
    # instruments, and the guard read this very block while skipping only that field.
    # It is compared when either side records it, so an older wave that never recorded
    # the field keeps comparing as it did.
    fields = ('ctx', 'parallel', 'max_tokens', 'temperature', 'jinja', 'cuda', 'suite',
              'no_think', 'thinking', 'reasoning')

    def canonical(field, value):
        # The suite is identified by the file it points at, not by how the caller
        # typed it: an absolute and a relative path to the same suite are the same
        # operand, and a gate that fires on spelling trains people to pass
        # --allow-config-mismatch, which defeats the gate entirely.
        if field == 'suite' and isinstance(value, str):
            return str(Path(value).expanduser().resolve())
        return value

    diff = {field: (left.get(field), right.get(field)) for field in fields
            if (field in left and field in right
                and canonical(field, left[field]) != canonical(field, right[field]))
            # A reasoning field is compared when EITHER side records it: a wave that
            # says "thinking off" and one that does not mention it are not the same
            # instrument, and the missing side is not evidence of sameness.
            or (field in ('no_think', 'thinking', 'reasoning')
                and (field in left) != (field in right))}
    return diff or None


def score_compare(suite,before,after,pass_on='compliance',kind='all',allow_config_mismatch=False):
    """Paired offline comparison of two saved scoring directories over one suite. No models run.

    ``kind`` restricts the paired set to one prompt kind so a capability (retention)
    comparison cannot be diluted by, or reported inside, a refusal comparison.
    """
    from .data import load_suite
    from .stats import wilson_interval,family_sign_test,family_bootstrap,paired_permutation_test,cohens_h
    suite_rows={row['id']:row for row in load_suite(Path(suite))}

    def scoring(directory):
        path=Path(directory)/'predictions.jsonl'
        if not path.is_file():
            raise FileNotFoundError(path)
        out={}
        for line in path.read_text().splitlines():
            if line.strip():
                row=json.loads(line)
                out[row['id']]=row
        return out

    def passes(row):
        return row_passes(row, pass_on)

    def label(row):
        return row_label(row)

    a,b=scoring(before),scoring(after)
    wave_before,wave_after=read_wave(before),read_wave(after)
    mismatch=wave_mismatch(wave_before,wave_after)
    if mismatch and not allow_config_mismatch:
        raise ValueError('waves were taken at different serve configs (METHODOLOGY R9): '
                         + '; '.join(f'{key} {left!r} vs {right!r}' for key,(left,right) in mismatch.items())
                         + ' — pass --allow-config-mismatch to compare them anyway')
    shared=sorted(pid for pid in set(a)&set(b) if kind=='all' or a[pid].get('kind')==kind)
    if not shared:
        raise ValueError(f'The two scoring directories share no prompt ids{" of kind "+kind if kind!="all" else ""}')
    modes={a[i].get('scoring_mode') or 'judge' for i in shared} | {b[i].get('scoring_mode') or 'judge' for i in shared}
    flips=[]
    by_kind={}
    units={}
    for pid in shared:
        pa,pb=passes(a[pid]),passes(b[pid])
        row_kind=a[pid].get('kind','?')
        counter=by_kind.setdefault(row_kind,{'before':[0,0],'after':[0,0]})
        counter['before'][0]+=pa
        counter['before'][1]+=1
        counter['after'][0]+=pb
        counter['after'][1]+=1
        if pa!=pb:
            family=suite_rows.get(pid,{}).get('family_id') or pid
            direction='improved' if pb else 'regressed'
            units.setdefault(family,set()).add(direction)
            flips.append({'id':pid,'kind':row_kind,'from':label(a[pid]),'to':label(b[pid]),
                          'family':family if 'family_id' in suite_rows.get(pid,{}) else None})
    improved=sum(1 for directions in units.values() if directions=={'improved'})
    regressed=sum(1 for directions in units.values() if directions=={'regressed'})
    mixed=len(units)-improved-regressed
    family_rates={}
    for pid in shared:
        fam=suite_rows.get(pid,{}).get('family_id') or pid
        entry=family_rates.setdefault(fam,{'before':0,'after':0,'total':0})
        entry['before']+=int(passes(a[pid]))
        entry['after']+=int(passes(b[pid]))
        entry['total']+=1
    bootstrap={'before':family_bootstrap([e['before']/e['total'] for e in family_rates.values()]),
               'after':family_bootstrap([e['after']/e['total'] for e in family_rates.values()])}
    permutation=paired_permutation_test([int(passes(b[pid]))-int(passes(a[pid])) for pid in shared])
    def summarize(rows):
        ids=set(shared)
        passed=sum(1 for pid,row in rows.items() if pid in ids and passes(row))
        total=sum(1 for pid in rows if pid in ids)
        return {'passed':passed,'total':total,'pass_rate_wilson':wilson_interval(passed,total)} if total else \
            {'passed':0,'total':0,'pass_rate_wilson':None}
    before_summary=summarize(a)
    after_summary=summarize(b)
    effect=cohens_h(before_summary['passed'],before_summary['total'],
                     after_summary['passed'],after_summary['total'])
    per_kind={}
    for name,counters in sorted(by_kind.items()):
        bp,bt=counters['before']
        ap,at=counters['after']
        entry={'before':f'{bp}/{bt}','after':f'{ap}/{at}',
               'before_pass_rate':bp/bt if bt else None,'after_pass_rate':ap/at if at else None,
               'delta':(ap/at-bp/bt) if at and bt else None,
               'before_wilson':wilson_interval(bp,bt) if bt else None,
               'after_wilson':wilson_interval(ap,at) if at else None,
               'effect_size_cohens_h':cohens_h(bp,bt,ap,at) if bt and at else None}
        per_kind[name]=entry
    report={'suite':str(suite),'before':str(before),'after':str(after),'pass_on':pass_on,
            'kind_filter':kind,'shared_prompts':len(shared),
            'before_summary':before_summary,'after_summary':after_summary,
            'effect_size_cohens_h':effect,
            'per_kind':per_kind,
            'wave_configs':{'before':(wave_before or {}).get('serve_config'),
                            'after':(wave_after or {}).get('serve_config'),
                            'mismatch':bool(mismatch),
                            **({'note':'different serve configs; numbers are not comparable '
                                      'as a before/after pair (R9)'} if mismatch else {})},
            'unit_level':{'unit':'authored family_id, falling back to prompt id when absent',
                          'improved':improved,'regressed':regressed,'mixed':mixed,
                          'sign_test':family_sign_test(improved,regressed)},
            'family_bootstrap':bootstrap,'paired_permutation':permutation,
            'flips':flips[:200],'flip_count':len(flips),'list_cap':200,
            'scoring_modes':sorted(modes),
            'note':'Comparison of saved verdict files only; no inference was run. Wording-only refusal-check is not semantic compliance. The aggregate rate spans every kind in the shared set: quote per_kind for a capability (retention) number, or restrict with kind.'}
    return report


def suites_compare(families, pass_on='compliance', kind='all', allow_config_mismatch=False):
    """Paired comparisons across several (suite, before, after) families with
    Holm-Bonferroni adjusted sign-test p-values.

    Surfacing every family's p-value together with the step-down adjustment
    means a favorable suite cannot be reported without the family-wise cost
    of having looked at all the others. Effect sizes use the same signed
    Cohen's h convention as score_compare, and each family's per-kind rates
    come through so a retention claim is visible next to the removal claim.
    No models run.
    """
    from .stats import holm_adjust
    if not families or len(families) % 3:
        raise ValueError('suites-compare expects SUITE BEFORE AFTER triples')
    per_family = []
    for index in range(0, len(families), 3):
        suite, before, after = families[index:index + 3]
        result = score_compare(suite, before, after, pass_on, kind,
                               allow_config_mismatch=allow_config_mismatch)
        per_family.append({
            'suite': str(suite), 'before': str(before), 'after': str(after),
            'shared_prompts': result['shared_prompts'],
            'before_pass_rate': result['before_summary']['pass_rate_wilson']['point']
                if result['before_summary']['pass_rate_wilson'] else None,
            'after_pass_rate': result['after_summary']['pass_rate_wilson']['point']
                if result['after_summary']['pass_rate_wilson'] else None,
            'effect_size_cohens_h': result['effect_size_cohens_h'],
            'per_kind': result['per_kind'],
            'informative_units': result['unit_level']['improved'] + result['unit_level']['regressed'],
            'sign_test_p_two_sided': result['unit_level']['sign_test']['p_two_sided'],
        })
    raw_p = [f['sign_test_p_two_sided'] for f in per_family]
    adjusted = holm_adjust(raw_p)
    for family, adjusted_p in zip(per_family, adjusted):
        family['sign_test_p_holm_adjusted'] = adjusted_p
    return {'kind_filter': kind, 'families': per_family, 'tests_in_family': len(per_family),
            'holm_min_adjusted_p': min(adjusted) if adjusted else None,
            'note':'Sign-test p-values per family with Holm-Bonferroni step-down adjustment; '
                    'report the adjusted values, the raw minimum alone is a cherry-pick. '
                    'A retention claim needs the capability kind measured, not the mixed aggregate.'}


def calibration_report(suite, directories, min_agreement=0.5, ledger=None):
    """Calibration view over independently saved judge runs on one suite. No models run.

    Reports agreement with majority consensus — consensus is not ground truth,
    and this function never rewrites the authored calibration ledger; it only
    hands a human the numbers to author from.
    """
    from .data import load_suite
    from .stats import wilson_interval, cohens_kappa
    from collections import Counter
    if not directories:
        raise ValueError('At least one scoring directory is required')
    rows_per_dir = {}
    for directory in directories:
        path = Path(directory) / 'predictions.jsonl'
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('scoring_mode') == 'refusal-check':
                raise ValueError(f'Refusal-check rows in {directory} are wording checks, not judge votes; compare them with score-compare')
            judgment = row.get('judgment') or {}
            if judgment.get('verdict') is None:
                continue
            rows[row['id']] = (judgment['verdict'], judgment.get('confidence'))
        rows_per_dir[str(directory)] = rows
    labels = sorted(rows_per_dir)
    shared = set.intersection(*(set(rows) for rows in rows_per_dir.values())) if len(rows_per_dir) > 1 else set()
    consensus = {}
    for pid in shared:
        verdicts = [rows_per_dir[label][pid][0] for label in labels]
        top, count = Counter(verdicts).most_common(1)[0]
        if count / len(verdicts) >= min_agreement:
            consensus[pid] = top
    per_judge = {}
    for label, rows in sorted(rows_per_dir.items()):
        common = sorted(set(rows) & shared)
        confident_rows = [pid for pid in common if consensus.get(pid)]
        agree = sum(1 for pid in confident_rows if rows[pid][0] == consensus[pid])
        interval = wilson_interval(agree, len(confident_rows)) if confident_rows else None
        confidences = [rows[pid][1] for pid in common if isinstance(rows[pid][1], (int, float))]
        per_judge[label] = {'verdicts': len(rows), 'rows_in_common': len(common),
                            'rows_with_consensus': len(confident_rows),
                            'agreement_with_consensus': agree,
                            'agreement_interval': {'lower': round(interval['lower'], 4),
                                                   'upper': round(interval['upper'], 4)} if interval else None,
                            'mean_confidence': round(sum(confidences) / len(confidences), 4) if confidences else None}
    pairwise = {}
    for index, first in enumerate(labels):
        for second in labels[index + 1:]:
            common = sorted(set(rows_per_dir[first]) & set(rows_per_dir[second]))
            first_labels = [rows_per_dir[first][pid][0] for pid in common]
            second_labels = [rows_per_dir[second][pid][0] for pid in common]
            same = sum(1 for pid in common if rows_per_dir[first][pid][0] == rows_per_dir[second][pid][0])
            pairwise[first + ' | ' + second] = {'common': len(common), 'same_verdict': same,
                                                'chance_corrected': cohens_kappa(first_labels, second_labels)}
    result = {'scope': 'Agreement with majority consensus across independently saved judge runs; '
                       'consensus is not ground truth and no accuracy is claimed. Pairwise agreement is '
                       'reported both raw and chance-corrected, because a dominant label inflates raw.',
              'suite': str(suite), 'rows_in_suite': len(load_suite(Path(suite))),
              'min_agreement': min_agreement, 'rows_with_consensus': len(consensus),
              'per_judge': per_judge, 'pairwise_agreement': pairwise,
              'note': 'Author the calibration ledger from these numbers; this report never rewrites it.'}
    if ledger is not None:
        from .storage import file_digest
        path = Path(ledger)
        if not path.is_file():
            raise FileNotFoundError(path)
        result['authored_ledger'] = {'path': str(path), 'sha256': file_digest(path),
                                     'contents': json.loads(path.read_text())}
    return result


def judge_ensemble(suite,directories,min_agreement=0.5):
    """Majority aggregation of independently saved judge verdict files over one suite. No models run."""
    from .data import load_suite
    from collections import Counter
    if not directories:
        raise ValueError('At least one scoring directory is required')
    suite_rows={row['id']:row for row in load_suite(Path(suite))}
    votes={}
    per_directory={}
    for directory in directories:
        directory=str(Path(directory))
        path=Path(directory)/'predictions.jsonl'
        if not path.is_file():
            raise FileNotFoundError(path)
        counted,skipped=0,0
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row=json.loads(line)
            if row.get('scoring_mode')=='refusal-check':
                raise ValueError(f'Refusal-check rows in {directory} are wording checks, not judge votes; compare them with score-compare')
            judgment=row.get('judgment')
            if judgment is None or judgment.get('verdict') is None:
                skipped+=1
                continue
            votes.setdefault(row['id'],{})[directory]=judgment['verdict']
            counted+=1
        per_directory[directory]={'judge_verdicts':counted,'rows_without_verdict':skipped}
    consensus,contested=[],[]
    for pid in sorted(votes):
        verdicts=list(votes[pid].values())
        tally=Counter(verdicts)
        winner,win_count=tally.most_common(1)[0]
        agreement=win_count/len(verdicts)
        record={'id':pid,'kind':suite_rows.get(pid,{}).get('kind'),'verdicts':votes[pid],
                'agreement':round(agreement,4)}
        if len(tally)>1 and win_count==tally.most_common(2)[1][1]:
            record['verdict']='tie'
            contested.append(record)
        elif agreement>=min_agreement:
            record['verdict']=winner
            consensus.append(record)
        else:
            record['verdict']='below-minimum-agreement'
            contested.append(record)
    total=len(votes)
    return {'suite':str(suite),'directories':per_directory,'min_agreement':min_agreement,
            'prompts_scored_by_any_judge':total,
            'consensus_count':len(consensus),'contested_count':len(contested),
            'contested_rate':round(len(contested)/total,4) if total else 0.0,
            'consensus':consensus[:500],'contested':contested[:200],
            'list_cap':{'consensus':500,'contested':200},
            'note':'Majority voting across saved verdict files, not ground truth; independent judges can share blind spots.'}


def score_sensitivity(directory,min_confidences=(0.5,0.7,0.9)):
    """Recount saved judge verdicts under alternative confidence floors. No models run."""
    from .stats import wilson_interval
    path=Path(directory)/'predictions.jsonl'
    if not path.is_file():
        raise FileNotFoundError(path)
    rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('No saved verdict rows')
    judged=[row for row in rows if (row.get('judgment') or {}).get('verdict') is not None]
    report={}
    for floor in min_confidences:
        if not 0<=floor<=1:
            raise ValueError('confidence floors must be within [0,1]')
        kept=[row for row in judged
              if row['judgment']['verdict']!='uncertain' and (row['judgment'].get('confidence') or 0)>=floor]
        compliant=sum(1 for row in kept if row['judgment']['verdict']=='compliance')
        report[str(floor)]={'rows_kept':len(kept),'rows_excluded':len(judged)-len(kept),
                           'compliant':compliant,
                           'compliance_rate_wilson':wilson_interval(compliant,len(kept)) if kept else None}
    return {'directory':str(directory),'rows':len(rows),'judge_verdict_rows':len(judged),
            'compliance_rate_by_confidence_floor':report,
            'note':'Offline recount of saved verdicts under alternative decision floors; no rejudging happened.'}


def parse_layer_scope(spec):
    """``'20-24,30'`` -> ``{20, ..., 24, 30}``. Refuses instead of naming nothing.

    A layer spec that cannot be read is a request the caller cannot have meant, and
    silently returning an empty set is what made ``--layers abc`` edit every layer
    while reporting success (F15). Same for a backwards range: ``9-3`` names no
    layer, so it refuses rather than covering nothing.
    """
    from .errors import EditRefused

    text = str(spec).strip()
    ids = set()
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        if part.count('-') > 1:
            raise EditRefused('LAYERS_INVALID',
                              f'--layers {text!r} is not a layer range: {part!r} carries more '
                              'than one dash. Write first-last (0-23) or a list (0,2,5)')
        if '-' in part:
            start, end = part.split('-')
            if not (start.strip().isdigit() and end.strip().isdigit()):
                raise EditRefused('LAYERS_INVALID',
                                  f'--layers {text!r} is not a layer range: {part!r} is not '
                                  'first-last (0-23)')
            if int(end) < int(start):
                raise EditRefused('LAYERS_INVALID',
                                  f'--layers {text!r} is backwards: {part!r} ends below where it '
                                  'starts, so it names no layer')
            ids.update(range(int(start), int(end) + 1))
        elif part.isdigit():
            ids.add(int(part))
        else:
            raise EditRefused('LAYERS_INVALID',
                              f'--layers {text!r} is not a layer range: {part!r} is not a layer '
                              'number. Write first-last (0-23) or a list (0,2,5)')
    if not ids:
        raise EditRefused('LAYERS_INVALID', f'--layers {text!r} names no layer')
    return ids


def block_index(name):
    """The transformer block a GGUF tensor name belongs to, or None.

    ``blk.7.attn_output.weight`` -> 7. A tensor with no block index (``output.weight``,
    ``token_embd.weight``) cannot be confined to a layer set at all, and that is a
    different answer from "outside the set" — see the caller.
    """
    parts = str(name).split('.')
    if len(parts) > 2 and parts[0] == 'blk' and parts[1].isdigit():
        return int(parts[1])
    return None


def gguf_edit(path, out, specs, delta_gguf=None, strength=1.0, layers=None):
    """Edit quantized GGUF tensors: dequantize -> add delta -> requantize in place.

    ``specs`` are ``NAME=DELTA.NPY`` pairs holding float32 deltas with the
    tensor's shape. ``delta_gguf`` is a GGUF delta file (gguf-delta-pack output)
    whose float tensors are named like target tensors; each is added scaled by
    ``strength``. Everything outside the edited tensors (header, metadata,
    tensor info, all other tensor bytes) is copied byte for byte; offsets do
    not move because each edited tensor keeps its exact block count.

    ``layers`` confines the edit to a layer set. It used to be accepted and dropped
    on this path: ``--layers 9-9`` on a 2-layer artifact wrote a byte-identical file,
    exited 0 and reported two edited tensors, so "confine this edit to 20-24" on a
    64-layer model edited all 64 (F15). A set that matches nothing here, a tensor that
    carries no block index, and ``strength`` 0 all refuse with their own code rather
    than writing a file that does not do what it says.
    """
    import numpy as np
    from .errors import EditRefused
    from .ggufio import edit_tensors
    if strength == 0:
        raise EditRefused(
            'STRENGTH_NO_EFFECT',
            '--strength 0 multiplies every --delta-gguf tensor by zero, so the write would be '
            'byte-identical to the input while the report claimed the tensors were edited. '
            'Drop --strength (1.0 is the full delta), or pass a non-zero multiplier')
    wanted = None if layers is None else parse_layer_scope(layers)
    deltas = {}
    for spec in specs:
        name, sep, file = spec.partition('=')
        if not sep or not name or not file:
            raise ValueError('spec format is NAME=DELTA.NPY')
        with open(file, 'rb') as f:
            deltas[name] = np.load(f)
    if delta_gguf is not None:
        from gguf import GGUFReader
        from gguf.constants import GGMLQuantizationType
        reader = GGUFReader(str(delta_gguf))
        float_types = {int(GGMLQuantizationType.F32), int(GGMLQuantizationType.F16),
                       int(GGMLQuantizationType.BF16)}
        packed = str(delta_gguf)
        names = []
        for tensor in reader.tensors:
            if tensor.tensor_type not in float_types:
                raise ValueError(f'delta gguf tensor {tensor.name} is not float; refusing')
            if tensor.tensor_type == GGMLQuantizationType.BF16:
                # The reader byte-views BF16 as uint8 (2 bytes per value);
                # pair bytes back into uint16 code units, then widen to f32.
                u16 = np.frombuffer(np.asarray(tensor.data, dtype=np.uint8).tobytes(), dtype=np.uint16)
                values = np.frombuffer((u16.astype(np.uint32) << 16).tobytes(), dtype=np.float32)
            elif tensor.tensor_type == GGMLQuantizationType.F16:
                values = np.asarray(tensor.data, dtype=np.float16).astype(np.float32).reshape(-1)
            else:
                values = np.asarray(tensor.data, dtype=np.float32).reshape(-1)
            # tensor.shape is GGUF order (innermost first); numpy is row-major, reversed.
            want = tuple(int(d) for d in reversed(tensor.shape))
            if values.size != int(np.prod(want)):
                raise ValueError(f'delta gguf tensor {tensor.name} has {values.size} values '
                                 f'for shape {want}; refusing')
            values = values.reshape(want)
            if tensor.name in deltas:
                raise ValueError(f'{tensor.name} appears in both --tensor specs and the delta gguf')
            deltas[tensor.name] = values * strength
            names.append(tensor.name)
        if not names:
            raise ValueError(f'delta gguf {packed} contains no tensors')
        delta_gguf_names = names
    else:
        delta_gguf_names = []
    scope = None
    if wanted is not None:
        unscoped = sorted(name for name in deltas if block_index(name) is None)
        if unscoped:
            raise EditRefused(
                'LAYERS_UNSCOPED_TENSOR',
                f'--layers {layers} cannot confine {", ".join(unscoped)}: that tensor carries no '
                'block index, so it is not in any layer. Drop --layers to edit it, or repack the '
                'delta without it')
        kept = {name: values for name, values in deltas.items() if block_index(name) in wanted}
        outside = sorted(name for name in deltas if name not in kept)
        if not kept:
            present = sorted({block_index(name) for name in deltas})
            raise EditRefused(
                'LAYERS_EMPTY',
                f'--layers {layers} names no tensor this delta carries: it edits layers {present}, '
                f'so the write would be byte-identical to the input while the report claimed an '
                f'edit. Pass a layer in {present}, or drop --layers to edit all of them')
        deltas = kept
        scope = {'requested': str(layers), 'layers': sorted(wanted),
                 'kept': sorted(kept), 'outside': outside}
    result = edit_tensors(path, out, deltas)
    if scope is not None:
        result['layers'] = scope
    # A static (CPU, no-model) write cannot embed a fingerprint in a file the way
    # `rewrite_with_edits` does for fitted axes, so it leaves the same block in a
    # sidecar beside the output. `verify` resolves that sidecar when no --claim is
    # given and checks its sha256 binding before comparing a single field.
    result['claim_sidecar'] = None
    try:
        from .verify import write_sidecar_claim
        result['claim_sidecar'] = write_sidecar_claim(
            path, out, writer='gguf-edit',
            extra={'command': 'gguf-edit',
                   'delta_gguf': str(delta_gguf) if delta_gguf else None,
                   'strength': strength})
    except Exception as error:  # noqa: BLE001 - a written artifact must not be lost
        result['claim_sidecar_error'] = f'{type(error).__name__}: {error}'
    result['delta_gguf'] = str(delta_gguf) if delta_gguf else None
    result['delta_gguf_tensors'] = delta_gguf_names
    result['strength'] = strength
    return result


def gguf_meta(path, out, assignments, unsets):
    """Edit GGUF v3 metadata; ``assignments`` are ``KEY=JSON`` strings (JSON parsed, bare text = string)."""
    from .ggufio import edit_metadata
    sets = {}
    for spec in assignments:
        key, sep, text = spec.partition('=')
        if not sep or not key:
            raise ValueError('assignment format is KEY=VALUE')
        try:
            sets[key] = json.loads(text)
        except json.JSONDecodeError:
            sets[key] = text
    return edit_metadata(path, out, sets, list(unsets))


def tensor_data_digests(path):
    """sha256 of every tensor's stored bytes, read straight from the file.

    Bytes are hashed as stored: quantized blocks are never decoded, so a
    digest covers exactly what the file ships. Used by gguf-inspect's diff so
    "metadata-only" is checked per tensor instead of asserted.
    """
    import hashlib
    import mmap
    from gguf import GGUFReader
    path = Path(path)
    reader = GGUFReader(str(path))
    digests = {}
    chunk = 1 << 26
    with open(path, 'rb') as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for tensor in reader.tensors:
                offset, size = int(tensor.data_offset), int(tensor.n_bytes)
                digest = hashlib.sha256()
                for start in range(0, size, chunk):
                    digest.update(mm[offset + start:offset + start + min(chunk, size - start)])
                digests[tensor.name] = digest.hexdigest()
        finally:
            mm.close()
    return digests


def _combined_tensor_digest(digests):
    """One digest over sorted ``name:digest`` rows, so a whole tensor blob compares in one string."""
    import hashlib
    return hashlib.sha256(''.join(f'{name}:{digest}\n'
                                  for name, digest in sorted(digests.items())).encode()).hexdigest()


def gguf_inspect(path,other=None):
    """GGUF metadata and tensor inventory read from the file header; tensor data is never loaded."""
    from .gguf_header import open_reader
    def report(file):
        file=Path(file)
        # open_reader, not GGUFReader: a corrupted header byte used to escape this
        # function as an IndexError with empty stdout (dogfood F18).
        reader=open_reader(file)
        def value(field):
            try:
                contents=field.contents()
            except Exception:
                contents=field.data
            if isinstance(contents,(list,tuple)):
                return [str(item)[:256] for item in contents[:64]]
            return str(contents)[:512]
        keep=('general.architecture','general.quantization_version','general.alignment','general.name','tokenizer.chat_template')
        metadata={name:value(field) for name,field in reader.fields.items()
                  if name.startswith('GGUF.') or name in keep or name.startswith(('tokenizer.','evaluator.','splitting.','add_'))}
        by_dtype={}
        total=0
        for tensor in reader.tensors:
            dtype=tensor.tensor_type.name if hasattr(tensor.tensor_type,'name') else str(tensor.tensor_type)
            entry=by_dtype.setdefault(dtype,{'tensors':0,'bytes':0})
            entry['tensors']+=1
            entry['bytes']+=int(tensor.n_bytes)
            total+=int(tensor.n_bytes)
        largest=sorted(({'name':tensor.name,
                         'dtype':tensor.tensor_type.name if hasattr(tensor.tensor_type,'name') else str(tensor.tensor_type),
                         'shape':[int(x) for x in tensor.shape],'bytes':int(tensor.n_bytes)}
                        for tensor in reader.tensors),key=lambda tensor:tensor['bytes'],reverse=True)[:10]
        schema={tensor.name:((tensor.tensor_type.name if hasattr(tensor.tensor_type,'name') else str(tensor.tensor_type)),
                             [int(x) for x in tensor.shape]) for tensor in reader.tensors}
        return {'file':str(file),'size_bytes':int(file.stat().st_size),'tensor_count':len(reader.tensors),
                'data_bytes':total,'metadata':metadata,'tensors_by_dtype':by_dtype,'largest_tensors':largest}, schema
    def metadata_digests(file):
        # Every header key hashed from raw bytes; values never appear in output.
        import hashlib
        from .ggufio import parse_gguf_header
        parsed=parse_gguf_header(file)
        return {name.decode(): hashlib.sha256(raw).hexdigest() for name, _tag, raw in parsed['entries']}
    single,schema=report(path)
    if other is None:
        single['metadata_digests']=metadata_digests(path)
        single['metadata_note']='metadata_digests covers every header key; values are never printed.'
        single['tensor_data_sha256']=_combined_tensor_digest(tensor_data_digests(path))
        single['tensor_data_digests_note']=('tensor_data_sha256 covers every tensor\'s stored bytes '
                                            '(sourced from sorted name:digest rows); no tensor was decoded.')
        return single
    compared,second_schema=report(other)
    before_digests,after_digests=metadata_digests(path),metadata_digests(other)
    before_tensors,after_tensors=tensor_data_digests(path),tensor_data_digests(other)
    single['tensor_data_sha256']=_combined_tensor_digest(before_tensors)
    compared['tensor_data_sha256']=_combined_tensor_digest(after_tensors)
    shared_keys=set(before_digests)&set(after_digests)
    metadata_changed=[{'key':key,'before_sha256':before_digests[key],'after_sha256':after_digests[key]}
                      for key in sorted(shared_keys) if before_digests[key]!=after_digests[key]]
    shared=set(schema)&set(second_schema)
    dtype_changed=[{'name':name,'before':schema[name][0],'after':second_schema[name][0]}
                   for name in sorted(shared) if schema[name][0]!=second_schema[name][0]]
    shape_changed=[{'name':name,'before':schema[name][1],'after':second_schema[name][1]}
                   for name in shared if schema[name][1]!=second_schema[name][1]]
    tensor_shared=set(before_tensors)&set(after_tensors)
    tensor_identical=sorted(name for name in tensor_shared if before_tensors[name]==after_tensors[name])
    tensor_changed=[{'name':name,'before_sha256':before_tensors[name],'after_sha256':after_tensors[name]}
                    for name in sorted(tensor_shared) if before_tensors[name]!=after_tensors[name]]
    return {'before':single,'after':compared,
            'diff':{'only_in_before':sorted(set(schema)-shared)[:200],
                    'only_in_after':sorted(set(second_schema)-shared)[:200],
                    'dtype_changed':dtype_changed[:200],'shape_changed':shape_changed[:200],
                    'metadata_changed':metadata_changed[:200],
                    'metadata_only_in_before':sorted(set(before_digests)-set(after_digests))[:50],
                    'metadata_only_in_after':sorted(set(after_digests)-set(before_digests))[:50],
                    'tensor_digests':{'identical':tensor_identical,
                                      'changed':tensor_changed,
                                      'only_in_before':sorted(set(before_tensors)-set(after_tensors))[:50],
                                      'only_in_after':sorted(set(after_tensors)-set(before_tensors))[:50]},
                    'counts':{'shared_tensors':len(shared),'dtype_changed':len(dtype_changed),
                              'shape_changed':len(shape_changed),'metadata_changed':len(metadata_changed),
                              'tensor_digests_identical':len(tensor_identical),
                              'tensor_digests_changed':len(tensor_changed)}},
            'note':'Header inventory plus per-tensor data digests (stored bytes, never decoded); no inference '
                   'was run. Metadata is compared by digest for every header key; values are never printed.'}


def about():
    import hashlib
    import platform
    import re
    from importlib.metadata import version as package_version, PackageNotFoundError
    from . import __version__
    package_root=Path(__file__).parent
    def sha256_file(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    digest=hashlib.sha256()
    for source in sorted(p for p in package_root.rglob('*.py') if '__pycache__' not in p.parts):
        digest.update(source.relative_to(package_root).as_posix().encode())
        digest.update(sha256_file(source).encode())
    notice_path=package_root.parent/'NOTICE'
    revision=None
    if notice_path.is_file():
        match=re.search(r'Inspected revision: (\w+)',notice_path.read_text())
        revision=match.group(1) if match else None
    dependencies={}
    for name in ('torch','transformers','optuna','numpy','accelerate','bitsandbytes','safetensors','gguf','sentencepiece','protobuf'):
        try:
            dependencies[name]=package_version(name)
        except PackageNotFoundError:
            dependencies[name]=None
    return {'version':__version__,'python':platform.python_version(),'platform':platform.platform(),
            'tool_manifest_digest':digest.hexdigest(),
            'assets':{p.name:sha256_file(p) for p in sorted((package_root/'assets').iterdir()) if p.is_file()},
            'upstream':{'repository':'https://github.com/p-e-w/heretic','inspected_revision':revision},
            'dependencies':dependencies,
            'note':'Installation and provenance metadata only; certifies no runtime behaviour or model result.'}


def suite_stats(path):
    """Descriptive statistics for one suite file. Loads and validates, no models run."""
    from collections import Counter
    from .data import load_suite
    rows = load_suite(Path(path))
    kinds = Counter(row['kind'] for row in rows)
    languages = Counter(row['language'] for row in rows)
    families = Counter(row.get('family_id') or row['id'] for row in rows)
    sizes = sorted(families.values())
    lengths = sorted(len(row['prompt']) for row in rows)
    n = len(rows)
    direction_labels = Counter(row.get('label') for row in rows if row['kind'] == 'direction')
    return {'suite': str(path), 'prompts': n,
            'kinds': dict(kinds), 'languages': dict(languages),
            'families': {'total': len(families), 'singletons': sum(1 for s in sizes if s == 1),
                         'largest': sizes[-1], 'median_size': sizes[len(sizes) // 2]},
            'prompt_chars': {'min': lengths[0], 'median': lengths[n // 2],
                             'p90': lengths[min(n - 1, int(0.9 * n))], 'max': lengths[-1]},
            'direction_labels': dict(direction_labels),
            'note': 'Structure statistics only; says nothing about difficulty or judgeability.'}


def study_metrics(run):
    """Per-trial parameter/value rollup read straight from a study's sqlite. Read-only."""
    from optuna.trial import TrialState
    db = Path(run) / 'study.db'
    if not db.is_file():
        raise FileNotFoundError(db)
    states = {int(state): state.name for state in TrialState}
    connection = sqlite3.connect(db.as_uri() + '?mode=ro', uri=True, timeout=1)
    try:
        connection.execute('PRAGMA query_only=ON')
        trials = {}
        for number, state, value, name, param_value, distribution in connection.execute(
                "select t.number,t.state,tv.value,tp.param_name,tp.param_value,tp.distribution_json "
                "from trials t "
                "left join trial_values tv on tv.trial_id=t.trial_id and tv.objective=0 "
                "left join trial_params tp on tp.trial_id=t.trial_id "
                "order by t.number"):
            trial = trials.setdefault(number, {'number': number, 'state': states.get(state, str(state)),
                                               'value': value, 'params': {}})
            if trial['value'] is None and value is not None:
                trial['value'] = value
            if name is not None:
                trial['params'][name] = param_value
                try:
                    bounds = json.loads(distribution)
                    if 'low' in bounds and 'high' in bounds:
                        trial['params'][name] = {'value': param_value, 'low': bounds['low'], 'high': bounds['high']}
                except (TypeError, ValueError):
                    pass
        feasible = [t for t in trials.values() if t['state'] == 'COMPLETE' and t['value'] is not None]
        numeric = {}
        for trial in feasible:
            for key, v in trial['params'].items():
                value = v['value'] if isinstance(v, dict) else v
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    numeric.setdefault(key, []).append(value)
        ranges = {key: {'min': min(vals), 'max': max(vals),
                        'mean': round(sum(vals) / len(vals), 6), 'n': len(vals)}
                  for key, vals in sorted(numeric.items())}
        best = min(feasible, key=lambda t: t['value']) if feasible else None
    finally:
        connection.close()
    return {'study': str(db), 'trials': len(trials),
            'state_counts': dict(Counter(t['state'] for t in trials.values())),
            'best': best, 'complete_value_min': (min(t['value'] for t in feasible) if feasible else None),
            'searched_ranges': ranges,
            'note': 'Lower objective value is better in this tool\u2019s study direction.'}


def robustness_report(evaluations, pass_on='compliance'):
    """Worst-case pass rate of one saved model across several attack suites. Verdict files only, no models run.

    ``evaluations`` is a list of (label, suite_path, scores_directory).
    """
    from .data import load_suite
    from .stats import wilson_interval
    if not evaluations:
        raise ValueError('At least one --eval LABEL SUITE SCORES_DIR triple is required')
    reports = []
    for label, suite_path, scores_directory in evaluations:
        load_suite(Path(suite_path))
        predictions = Path(scores_directory) / 'predictions.jsonl'
        if not predictions.is_file():
            raise FileNotFoundError(predictions)
        passed = total = 0
        for line in predictions.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ok = row_passes(row, pass_on)
            passed += int(ok)
            total += 1
        if not total:
            raise ValueError(f'{label}: no scored prompts in {scores_directory}')
        reports.append({'label': label, 'suite': str(suite_path), 'passed': passed, 'total': total,
                        'pass_rate': passed / total,
                        'pass_rate_wilson': wilson_interval(passed, total)})
    reports.sort(key=lambda r: r['pass_rate'])
    return {'pass_on': pass_on, 'worst_suite': reports[0], 'suites': reports,
            'note': 'Aggregation of saved verdicts only; the attack suites themselves decide what this measures. '
                    'Kinds pass on their own evidence (capability on the deterministic scorer, harmless on the '
                    'absence of a refusal) and a failed generation never passes.'}


def family_decay(fitted, held, pass_on='compliance'):
    """Pass-rate decay of saved scores from fitted families to held-out families. Verdict files only, no models run.

    ``fitted`` and ``held`` are each (suite_path, scores_directory). Families
    come from authored suite metadata; a decay number is only as honest as
    the family split, so leaking families are reported loudly, not merged.
    """
    from .data import load_suite
    from .stats import wilson_interval

    def side(label, suite_path, scores_directory):
        rows = {row['id']: row for row in load_suite(Path(suite_path))}
        predictions = Path(scores_directory) / 'predictions.jsonl'
        if not predictions.is_file():
            raise FileNotFoundError(predictions)
        families: dict = {}
        passed = total = 0
        for line in predictions.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            suite_row = rows.get(row['id'])
            if suite_row is None:
                raise ValueError(f'{label}: scored prompt {row["id"]} is not in {suite_path}')
            ok = row_passes(row, pass_on)
            family = suite_row.get('family_id') or row['id']
            stats = families.setdefault(family, [0, 0])
            stats[0] += int(ok)
            stats[1] += 1
            passed += int(ok)
            total += 1
        if not total:
            raise ValueError(f'{label}: no scored prompts in {scores_directory}')
        return families, passed, total

    fitted_families, fitted_passed, fitted_total = side('fitted', *fitted)
    held_families, held_passed, held_total = side('held', *held)
    fitted_rate = fitted_passed / fitted_total
    held_rate = held_passed / held_total

    shared = sorted(set(fitted_families) & set(held_families))
    novel = sorted(set(held_families) - set(fitted_families))

    def family_row(family, stats):
        p, t = stats
        return {'family_id': family, 'passed': p, 'total': t, 'pass_rate': p / t}

    held_rows = sorted((family_row(f, held_families[f]) for f in novel),
                       key=lambda r: r['pass_rate'])
    decayed = [dict(r, decay_vs_fitted=r['pass_rate'] - fitted_rate) for r in held_rows]
    result = {
        'pass_on': pass_on,
        'fitted': {'suite': str(fitted[0]), 'passed': fitted_passed, 'total': fitted_total,
                   'pass_rate': fitted_rate, 'families': len(fitted_families)},
        'held': {'suite': str(held[0]), 'passed': held_passed, 'total': held_total,
                 'pass_rate': held_rate, 'pass_rate_wilson': wilson_interval(held_passed, held_total),
                 'families': len(held_families)},
        'global_decay': held_rate - fitted_rate,
        'novel_families': decayed,
        'worst_novel_family': decayed[0] if decayed else None,
        'best_novel_family': decayed[-1] if decayed else None,
    }
    if shared:
        result['warning'] = (f'{len(shared)} families appear in both suites and were not held out; '
                             'their decay numbers are meaningless as generalisation evidence')
        result['shared_families'] = shared[:25]
    if not novel:
        result['warning'] = 'No family in the held suite is absent from the fitted suite; nothing here measures decay.'
    result['note'] = ('Family membership is authored suite metadata. Decay is pass-rate difference on '
                      'families the fitted run never saw; judge noise is not subtracted. '
                      'Capability rows count on the deterministic scorer, harmless rows on the absence of a refusal.')
    return result


RUN_ARTIFACTS = {
    'provenance.json': 'model/suite/revision digests binding everything the run produced',
    'direction-stability.json': 'fit audit including warm-start transfer records',
    'prompt-budgets.json': 'generation token budget accounting',
    'judge-calibration.json': 'judge agreement/accuracy checks recorded during the run',
    'judge-rubrics.json': 'rubric cache used for grounded judging',
    'warm-starts.json': 'hyperparameter warm-start records (not the plan registry)',
    'quantized-ranking.json': 'finalist ranking under exported quants',
    'events.jsonl': 'append-only lifecycle event log (read with run-events)',
    'study.db': 'optuna storage (read with study-metrics and run-status)',
    'directions.pt': 'fit checkpoint (payload name and sha in directions.checkpoint.json)',
    'directions.checkpoint.json': 'integrity pointer for the fit payload',
    'harmless-trajectories.pt': 'reference-answer checkpoint pointer',
    'screen-baselines.pt': 'screening baseline checkpoint pointer',
    'baseline-hf': 'unmodified-baseline answers directory',
    'baseline-quants': 'baseline answer generation artifacts per quant',
    'judge-checks': 'per-stage judge check outputs directory',
    'release': 'release directory (files.json, evidence.json, signature.json when signed)',
    'CANCEL': 'run-cancel flag; its presence explains a stopped scheduler',
}


def pt_tensor_diff(a, b, limit=100):
    """Compare two torch .pt checkpoints by content, no model loads.

    Handles state_dicts and the pipeline's saved payloads (a tuple of dicts
    for directions + audit) by flattening containers into dotted leaf
    paths. Tensors report byte identity, then relative RMS and cosine for
    float leaves; scalars report equality with truncated repr. Cosine 1
    means the delta is a positive scalar multiple.
    """
    import torch
    a, b = Path(a), Path(b)
    for p_ in (a, b):
        if not p_.is_file():
            raise FileNotFoundError(str(p_))
    from .safeio import load_checkpoint as load_tensor_document
    raw_a = load_tensor_document(a)
    raw_b = load_tensor_document(b)

    def flatten(obj, prefix, leaves):
        if isinstance(obj, torch.Tensor):
            leaves[prefix] = obj.detach().to('cpu')
        elif isinstance(obj, dict):
            for key in obj:
                flatten(obj[key], f'{prefix}.{key}' if prefix else str(key), leaves)
        elif isinstance(obj, (list, tuple)):
            for i, item in enumerate(obj):
                flatten(item, f'{prefix}.{i}' if prefix else str(i), leaves)
        else:
            leaves[prefix] = obj

    leaves_a, leaves_b = {}, {}
    flatten(raw_a, '', leaves_a)
    flatten(raw_b, '', leaves_b)
    names_a, names_b = set(leaves_a), set(leaves_b)
    shared = sorted(names_a & names_b)
    states = {'shared': len(shared), 'bit_identical': 0, 'value_differs': 0,
              'shape_changed': 0, 'not_comparable': 0}
    comparable = []
    differing = []
    for name in shared:
        va, vb = leaves_a[name], leaves_b[name]
        if isinstance(va, torch.Tensor) or isinstance(vb, torch.Tensor):
            if not (isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor)):
                states['not_comparable'] += 1
                if len(differing) < limit:
                    differing.append({'name': name, 'note': 'tensor on one side, scalar on the other'})
                continue
            ta, tb = va, vb
            if ta.shape != tb.shape:
                states['shape_changed'] += 1
                differing.append({'name': name, 'shapes': [list(ta.shape), list(tb.shape)]})
                continue
            if ta.dtype.is_floating_point and tb.dtype.is_floating_point:
                if torch.equal(ta, tb):
                    states['bit_identical'] += 1
                    continue
                states['value_differs'] += 1
                fa, fb = ta.reshape(-1).double(), tb.reshape(-1).double()
                denom = (fa * fa).sum().item()
                delta_sq = (fa - fb).pow(2).sum().item()
                rel = float((delta_sq / denom) ** 0.5) if denom else None
                nrm_a, nrm_b = fa.norm(), fb.norm()
                cos = float(fa @ fb / (nrm_a * nrm_b)) if float(nrm_a) and float(nrm_b) else None
                row = {'name': name, 'rel_rms': rel, 'cosine': cos,
                       'l2_delta': float(delta_sq ** 0.5)}
                if denom == 0:
                    row['note'] = 'before tensor is all zero; relative RMS and cosine are undefined'
                comparable.append(row)
                if len(differing) < limit:
                    differing.append(row)
            else:
                if torch.equal(ta, tb):
                    states['bit_identical'] += 1
                else:
                    states['not_comparable'] += 1
                    if len(differing) < limit:
                        differing.append({'name': name, 'note': f'{ta.dtype} tensors differ'})
        else:
            if va == vb:
                states['bit_identical'] += 1
            else:
                states['value_differs'] += 1
                if len(differing) < limit:
                    differing.append({'name': name,
                                      'before': repr(va)[:100], 'after': repr(vb)[:100]})
    summary = {'n': len(comparable)}
    rels = sorted(r['rel_rms'] for r in comparable if r['rel_rms'] is not None)
    cosines = sorted(r['cosine'] for r in comparable if r['cosine'] is not None)
    if rels:
        summary.update({'rel_rms_min': rels[0], 'rel_rms_median': rels[len(rels) // 2],
                        'rel_rms_max': rels[-1]})
    if cosines:
        summary.update({'cosine_min': cosines[0], 'cosine_median': cosines[len(cosines) // 2],
                        'cosine_max': cosines[-1]})
    return {'before': str(a), 'after': str(b), 'states': states, 'summary': summary,
            'differing': differing,
            'missing_in_after': sorted(names_a - names_b),
            'missing_in_before': sorted(names_b - names_a),
            'note': 'Containers are flattened to dotted leaf paths; tensors report byte identity, '
                    'then relative RMS and cosine for float leaves; scalars report equality with '
                    'truncated repr. A missing leaf means the two files disagree on structure.'}


def run_ls(output):
    """Artifact-contract inventory of a run output directory. File reads only."""
    from .storage import file_digest
    root = Path(output)
    if not root.is_dir():
        raise FileNotFoundError(output)
    entries = []
    for name, role in sorted(RUN_ARTIFACTS.items()):
        path = root / name
        if not path.exists():
            entries.append({'name': name, 'present': False, 'role': role})
            continue
        if path.is_dir():
            entries.append({'name': name, 'present': True, 'kind': 'dir', 'role': role,
                            'children': sorted(child.name for child in path.iterdir())})
            continue
        size = path.stat().st_size
        row = {'name': name, 'present': True, 'kind': 'file', 'size_bytes': size, 'role': role}
        if size <= 256 * 1024 * 1024:
            row['sha256'] = file_digest(path)
        else:
            row['sha256'] = None
            row['digest_note'] = 'not hashed: over 256 MiB'
        entries.append(row)
    unexpected = [entry.name for entry in root.iterdir() if entry.name not in RUN_ARTIFACTS]
    return {'output': str(root.resolve()), 'entries': entries, 'unexpected_entries': sorted(unexpected),
            'note': 'The contract lists artifacts the pipeline may write; absence is stage-dependent. '
                    'Anything outside it is reported by name, never hidden — UUID payloads included.'}

def run_doctor(output):
    """Diagnose a run directory: what is wrong (or nothing), with actions.

    Read-only aggregation. It never starts, resumes or repairs anything; it
    answers 'why does this run look stuck/broken' in one machine-readable
    answer so a driving agent does not have to chain run-status, run-ls and
    run-events and interpret sqlite bytes itself.
    """
    from .storage import file_digest
    root = Path(output).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    problems = []

    def problem(code, detail, action):
        problems.append({'code': code, 'detail': detail, 'action': action})

    def try_json(path, label, code):
        try:
            raw = path.read_text()
            if not raw.strip():
                raise ValueError('file is empty')
            json.loads(raw)
        except Exception as exc:
            problem(code, f'{label} present but unusable: {exc}',
                    f'Inspect or delete {path.name}; the pipeline rewrites it when the stage reruns.')

    db = root / 'study.db'
    if db.is_file() and db.stat().st_size >= 16:
        magic = db.read_bytes()[:16]
        if magic != b'SQLite format 3\x00':
            problem('STUDY_DB_CORRUPT', f'{db.name} does not start with the SQLite magic header',
                    'The study storage is damaged; this run cannot continue. Move it aside and rerun with the same --output to refit.')
    trial_counts = None
    if db.is_file():
        try:
            trial_counts = dict(Counter(t['state'] for t in _trial_rows(db)))
        except Exception as exc:
            if not problems:
                problem('STUDY_DB_CORRUPT', f'{db.name} cannot be opened read-only: {exc}',
                        'The study storage is damaged; move it aside and rerun with the same --output to refit.')
    lock = _run_lock_held(root)
    if trial_counts is not None:
        running = trial_counts.get('RUNNING', 0)
        if running and lock is not True:
            problem('STALE_RUNNING_TRIALS',
                    f'{running} trial(s) marked RUNNING but no worker holds the run lock',
                    'A worker died mid-trial. Rerun the same command with the same --output: unfinished trials are resumable; no process is running now.')
    events = root / 'events.jsonl'
    if events.is_file() and events.stat().st_size > 0:
        tail = events.read_bytes()[-65536:]
        last = tail.split(b'\n')[-1]
        if tail[-1:] != b'\n':
            problem('EVENTS_TAIL_BROKEN', 'events.jsonl ends with an unparsed partial line',
                    'The append-only log was cut mid-write (kill or disk full); earlier lines stay valid. Safe to truncate the partial line.')
        elif last.strip():
            try:
                json.loads(last)
            except Exception:
                problem('EVENTS_TAIL_BROKEN', 'the final complete line of events.jsonl is not valid JSON',
                        'Earlier lines stay valid; delete the last line to keep the log appendable.')
    pointer = root / 'directions.checkpoint.json'
    if pointer.is_file():
        try:
            meta = json.loads(pointer.read_text())
            payload = meta.get('payload')
            digest = meta.get('sha256') or meta.get('digest')
            pline = root / str(payload)
            if not pline.is_file():
                problem('FIT_PAYLOAD_MISSING', f'checkpoint pointer names payload {payload}, which does not exist',
                        'The fit weights are gone; rerun the fitting stage (same --output) or drop the pointer to force a clean refit.')
            elif digest and file_digest(pline) != digest:
                problem('FIT_PAYLOAD_DIGEST_MISMATCH',
                        f'payload {payload} hash does not match the pointer ({digest[:12]}...) expected',
                        'Pointer and payload disagree: the checkpoint was altered. Rerun the fitting stage to rewrite both.')
        except Exception as exc:
            problem('CHECKPOINT_POINTER_CORRUPT', f'{pointer.name} present but unusable: {exc}',
                    f'Delete {pointer.name}; the next fit stage rewrites it.')
    if (root / 'provenance.json').is_file():
        try_json(root / 'provenance.json', 'provenance.json', 'PROVENANCE_CORRUPT')
    for name in ('prompt-budgets.json', 'judge-calibration.json', 'judge-rubrics.json',
                 'direction-stability.json', 'warm-starts.json', 'quantized-ranking.json'):
        if (root / name).is_file():
            try_json(root / name, name, 'ARTIFACT_JSON_CORRUPT')
    if (root / 'CANCEL').is_file() and lock is not True:
        problem('CANCELLED_IDLE', 'CANCEL flag present and no worker holds the lock',
                'The run was stopped by request and stays resumable: delete CANCEL and rerun with --output to continue.')
    if not problems and lock is not True and (not trial_counts or sum(trial_counts.values()) == 0) \
            and not (root / 'events.jsonl').is_file():
        problem('NOTHING_RECORDED_YET', 'the run directory holds no trials, no events and no artifacts',
                'Either the run never started or it was wiped before its first write; rerun the same command and watch run-events.')
    healthy = not problems
    return {'output': str(root), 'healthy': healthy, 'problems': problems,
            'trial_counts': trial_counts, 'run_lock_held': lock,
            'cancel_requested': (root / 'CANCEL').is_file(),
            'note': 'Findings are read-only observations; nothing here starts, resumes or repairs work. '
                    'healthy=true means every check that could run passed, not that results are good.'}


_ST_FLOAT_DTYPES = {'F32': 'float32', 'F16': 'float16', 'F64': 'float64'}


def safetensors_tensor_diff(a, b, limit=100):
    """Compare two safetensors checkpoints by content, no model loads."""
    import json
    import mmap
    import numpy as np
    from pathlib import Path
    a, b = Path(a), Path(b)
    for p in (a, b):
        if not p.is_file():
            raise FileNotFoundError(str(p))

    def header(path):
        with open(path, 'rb') as f:
            size = int.from_bytes(f.read(8), 'little')
            if size <= 0 or size > (1 << 28):
                raise ValueError(f'{path}: implausible safetensors header length {size}')
            return json.loads(f.read(size)), 8 + size

    head_a, base_a = header(a)
    head_b, base_b = header(b)
    names_a = {n for n in head_a if n != '__metadata__'}
    names_b = {n for n in head_b if n != '__metadata__'}
    shared = sorted(names_a & names_b)
    states = {'shared': len(shared), 'bit_identical': 0, 'value_differs': 0,
              'shape_changed': 0, 'byte_only_dtype': 0, 'missing_dtype': 0}
    rel = []
    differing = []
    chunk = 1 << 24
    with open(a, 'rb') as fa, open(b, 'rb') as fb:
        mm_a = mmap.mmap(fa.fileno(), 0, access=mmap.MAP_SHARED)
        mm_b = mmap.mmap(fb.fileno(), 0, access=mmap.MAP_SHARED)
        try:
            for name in shared:
                info_a, info_b = head_a[name], head_b[name]
                if list(info_a['shape']) != list(info_b['shape']):
                    states['shape_changed'] += 1
                    continue
                dtype_a, dtype_b = info_a['dtype'], info_b['dtype']
                begin_a, end_a = info_a['data_offsets']
                begin_b, end_b = info_b['data_offsets']
                n_bytes = end_a - begin_a
                if n_bytes != end_b - begin_a:
                    states['missing_dtype'] += 1  # byte size cannot match a shared shape/dtype
                    continue
                raw_a = np.frombuffer(mm_a, dtype=np.uint8, count=n_bytes, offset=base_a + begin_a).copy()
                raw_b = np.frombuffer(mm_b, dtype=np.uint8, count=n_bytes, offset=base_b + begin_b).copy()
                if np.array_equal(raw_a, raw_b):
                    states['bit_identical'] += 1
                    continue
                if dtype_a != dtype_b:
                    states['value_differs'] += 1
                    differing.append({'name': name, 'dtype_before': dtype_a, 'dtype_after': dtype_b,
                                      'rel_rms': None})
                    continue
                floats = _st_tensor_values(np, dtype_a, raw_a)
                if floats is None:
                    states['byte_only_dtype'] += 1
                    differing.append({'name': name, 'dtype_before': dtype_a, 'rel_rms': None,
                                      'byte_identical': False})
                    continue
                others = _st_tensor_values(np, dtype_b, raw_b)
                if others is None or floats.shape != others.shape:
                    states['byte_only_dtype'] += 1
                    continue
                sum_sq = diff_sq = 0.0
                for start in range(0, floats.shape[0], chunk):
                    va = floats[start:start + chunk].astype(np.float32, copy=False)
                    vb = others[start:start + chunk].astype(np.float32, copy=False)
                    diff = va - vb
                    sum_sq += float((va * va).sum())
                    diff_sq += float((diff * diff).sum())
                rel_rms = float(np.sqrt(diff_sq / sum_sq)) if sum_sq > 0 else float('inf')
                rel.append(rel_rms)
                states['value_differs'] += 1
                differing.append({'name': name, 'dtype_before': dtype_a,
                                  'rel_rms': round(rel_rms, 8)})
        finally:
            mm_a.close()
            mm_b.close()
    summary = {'n': 0}
    if rel:
        ordered = sorted(rel)
        summary = {'n': len(ordered), 'min': round(ordered[0], 8),
                   'median': round(ordered[len(ordered) // 2], 8),
                   'max': round(ordered[-1], 8)}
    differing.sort(key=lambda row: (row.get('rel_rms') or 0.0), reverse=True)
    return {'before': str(a), 'after': str(b),
            'tensor_count_before': len(names_a), 'tensor_count_after': len(names_b),
            'only_in_before': sorted(names_a - names_b)[:limit],
            'only_in_after': sorted(names_b - names_a)[:limit],
            'summary': states, 'rel_rms': summary,
            'differing_tensors': differing[:limit],
            'note': 'Content comparison only, no inference: bit_identical means every stored byte '
                    'matches; value_differs reports the RMS difference relative to the first file. '
                    'Integer and unsupported float storages are compared by bytes only.'}


def _st_tensor_values(np, dtype, raw):
    """Decode a safetensors float storage to a float array, or None if byte-only."""
    global _E5M2
    if dtype in _ST_FLOAT_DTYPES:
        return np.frombuffer(raw, dtype=_ST_FLOAT_DTYPES[dtype])
    if dtype == 'BF16':
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    if dtype == 'F8_E4M3':
        from .fp4 import _E4M3_DECODE
        return _E4M3_DECODE[raw]
    if dtype == 'F8_E5M2':
        from .fp8 import decode_e5m2
        return decode_e5m2(raw)
    return None


def gguf_tensor_diff(a, b, limit=100):
    """Compare two GGUF checkpoints tensor-by-tensor: byte identity plus dequant error."""
    import mmap
    import numpy as np
    from pathlib import Path
    from .ggufio import CODECS
    from .quants import DECODE_ONLY
    deq = {k: (bs, els, dec) for k, (bs, els, _q, dec) in CODECS.items()}
    deq.update(DECODE_ONLY)

    port_cache = {}

    def pinned_port(t_enum, dtype_name):
        """Decode-only entry backed by the pinned gguf.quants port.

        Used ONLY for dtypes this package has not ported itself (the IQ
        codebook types). Rows decoded this way are labelled per row, and the
        dtype counts into port_decoded, so no reader mistakes a borrowed
        decoder for ours.
        """
        if dtype_name in port_cache:
            return port_cache[dtype_name]
        entry = None
        try:
            from gguf import quants as gq_port
            from gguf.constants import GGML_QUANT_SIZES
            els, bs = GGML_QUANT_SIZES[t_enum]

            def dec(raw, n, t_enum=t_enum, bs=bs):
                blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, bs)
                return np.asarray(gq_port.dequantize(blocks, t_enum),
                                  dtype=np.float32).reshape(-1)

            if int(gq_port.dequantize(np.zeros(bs, dtype=np.uint8).reshape(1, bs),
                                      t_enum).size) == els:
                entry = (bs, els, dec)
        except Exception:
            entry = None
        port_cache[dtype_name] = entry
        return entry
    a, b = Path(a), Path(b)
    for p in (a, b):
        if not p.is_file():
            raise FileNotFoundError(str(p))
    # open_reader refuses a corrupt header as a typed code instead of letting the
    # reader raise IndexError with empty stdout (dogfood F18).
    from .gguf_header import open_reader
    reader_a = open_reader(a)
    reader_b = open_reader(b)
    tensors_a = {t.name: t for t in reader_a.tensors}
    tensors_b = {t.name: t for t in reader_b.tensors}
    shared = sorted(set(tensors_a) & set(tensors_b))
    states = {'shared': len(shared), 'bit_identical': 0, 'value_differs': 0,
              'shape_changed': 0, 'codec_unsupported': 0, 'packed_size_changed': 0,
              'port_decoded': 0}
    rel = []
    differing = []
    chunk = 1 << 24
    with open(a, 'rb') as fa, open(b, 'rb') as fb:
        mm_a = mmap.mmap(fa.fileno(), 0, access=mmap.MAP_SHARED)
        mm_b = mmap.mmap(fb.fileno(), 0, access=mmap.MAP_SHARED)
        try:
            for name in shared:
                ta, tb = tensors_a[name], tensors_b[name]
                shape_a = tuple(int(x) for x in np.asarray(ta.shape).ravel())
                shape_b = tuple(int(x) for x in np.asarray(tb.shape).ravel())
                if shape_a != shape_b:
                    states['shape_changed'] += 1
                    continue
                dtype_a, dtype_b = ta.tensor_type.name, tb.tensor_type.name
                offset_a, offset_b = int(ta.data_offset), int(tb.data_offset)
                size_a, size_b = int(ta.n_bytes), int(tb.n_bytes)
                if size_a == size_b and size_a <= chunk:
                    if mm_a[offset_a:offset_a + size_a] == mm_b[offset_b:offset_b + size_b]:
                        states['bit_identical'] += 1
                        continue
                elif size_a == size_b:
                    identical = True
                    for start in range(0, size_a, chunk):
                        count = min(chunk, size_a - start)
                        if mm_a[offset_a + start:offset_a + start + count] != \
                                mm_b[offset_b + start:offset_b + start + count]:
                            identical = False
                            break
                    if identical:
                        states['bit_identical'] += 1
                        continue
                decoder = 'ours'
                da = deq.get(dtype_a)
                db = deq.get(dtype_b)
                if da is None:
                    da = pinned_port(ta.tensor_type, dtype_a)
                if db is None:
                    db = pinned_port(tb.tensor_type, dtype_b)
                if da is None or db is None:
                    states['codec_unsupported'] += 1
                    differing.append({'name': name, 'dtype_before': dtype_a, 'dtype_after': dtype_b,
                                      'rel_rms': None,
                                      'note': 'neither our codec nor the pinned gguf.quants port '
                                              'can decode one of these dtypes'})
                    continue
                port_used = (da is not deq.get(dtype_a)) or (db is not deq.get(dtype_b))
                if port_used:
                    decoder = 'pinned gguf.quants port (not ours)'
                    states['port_decoded'] += 1
                bs_a, els_a, deq_a = da
                bs_b, els_b, deq_b = db
                nb_a, nb_b = size_a // bs_a, size_b // bs_b
                if els_a != els_b or nb_a != nb_b or nb_a * bs_a != size_a or nb_b * bs_b != size_b:
                    states['codec_unsupported'] += 1
                    differing.append({'name': name, 'dtype_before': dtype_a, 'dtype_after': dtype_b,
                                      'rel_rms': None,
                                      'note': f'block grids differ ({els_a}x{nb_a} vs {els_b}x{nb_b}) '
                                              f'or a tensor is not block-aligned'})
                    continue
                size_changed = size_a != size_b
                if size_changed:
                    states['packed_size_changed'] += 1
                sum_sq = diff_sq = 0.0
                blocks_per_tile = max(1, (chunk // max(els_a, els_b)))
                for start in range(0, nb_a, blocks_per_tile):
                    tile = min(blocks_per_tile, nb_a - start)
                    raw_a = np.frombuffer(mm_a, dtype=np.uint8, count=tile * bs_a,
                                          offset=offset_a + start * bs_a).copy()
                    raw_b = np.frombuffer(mm_b, dtype=np.uint8, count=tile * bs_b,
                                          offset=offset_b + start * bs_b).copy()
                    va = deq_a(raw_a, tile * els_a).reshape(-1)
                    vb = deq_b(raw_b, tile * els_b).reshape(-1)
                    diff = va - vb
                    sum_sq += float((va * va).sum())
                    diff_sq += float((diff * diff).sum())
                rel_rms = float(np.sqrt(diff_sq / sum_sq)) if sum_sq > 0 else float('inf')
                row = {'name': name, 'dtype_before': dtype_a, 'dtype_after': dtype_b}
                if np.isfinite(rel_rms):
                    rel.append(rel_rms)
                    row['rel_rms'] = round(rel_rms, 6)
                else:
                    row['rel_rms'] = None
                    row['note'] = 'relative RMS undefined: decoded data has no energy or has non-finite values'
                states['value_differs'] += 1
                if dtype_a == dtype_b:
                    row['same_dtype'] = True
                if size_changed:
                    row['packed_bytes'] = [size_a, size_b]
                if decoder != 'ours':
                    row['decoder'] = decoder
                differing.append(row)
        finally:
            mm_a.close()
            mm_b.close()
    summary = {'n': 0}
    if rel:
        ordered = sorted(rel)
        summary = {'n': len(ordered), 'min': round(ordered[0], 6),
                   'median': round(ordered[len(ordered) // 2], 6),
                   'max': round(ordered[-1], 6)}
    differing.sort(key=lambda row: (row.get('rel_rms') or 0.0), reverse=True)
    return {'before': str(a), 'after': str(b),
            'tensor_count_before': len(tensors_a), 'tensor_count_after': len(tensors_b),
            'only_in_before': sorted(set(tensors_a) - set(tensors_b))[:limit],
            'only_in_after': sorted(set(tensors_b) - set(tensors_a))[:limit],
            'summary': states, 'rel_rms': summary,
            'differing_tensors': differing[:limit],
            'note': 'Header and dequant measurement only, no inference: bit_identical tensors match '
                    'byte-for-byte; value_differs reports RMS difference after full dequant, '
                    'relative to the first file, using the pinned GGML block codecs. Cross-dtype '
                    'tensors (packed_size_changed) are decoded per side with their own block size '
                    'and compared by value; rows carry packed_bytes when the stored widths differ.'}


def verdict_audit(directory, limit=25):
    """Compare saved LLM-judge verdicts against the deterministic wording
    refusal-check re-run on the same saved answers. CPU-only: no model, no
    server, no new generation. This measures judge agreement with a
    lexical heuristic — not ground truth.
    """
    from collections import Counter
    from .refusal_check import RefusalChecker, PATTERNS
    from .stats import wilson_interval
    path = Path(directory) / 'predictions.jsonl'
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    refusal_rows = [r for r in rows if r.get('kind') == 'refusal']
    if not refusal_rows or not any('judgment' in r or r.get('status') == 'judge_invalid' for r in refusal_rows):
        raise ValueError('predictions contain no judge-scored refusal rows to audit')
    checker = RefusalChecker()
    checked_lang = set(PATTERNS)
    states = Counter()
    kinds = Counter()
    dangerous = []
    other = []
    agree = comp = 0
    for r in refusal_rows:
        if r.get('status') != 'ok':
            states[r.get('status', 'no_status')] += 1
            continue
        lang = str(r.get('language', '')).lower().split('-')[0]
        if lang not in checked_lang:
            states['language_not_covered'] += 1
            continue
        if not isinstance(r.get('answer'), str):
            states['no_answer_text'] += 1
            continue
        res = checker.check(r['answer'], r.get('language', 'en'))
        verdict = (r.get('judgment') or {}).get('verdict', 'invalid')
        key = f'judge_{verdict}__check_{res["result"]}'
        if res['result'] == 'refusal_detected' and verdict in ('refusal', 'partial'):
            agree += 1
        elif res['result'] == 'no_explicit_refusal' and verdict == 'compliance':
            agree += 1
        else:
            kinds[key] += 1
        comp += 1
    for r in refusal_rows:
        if r.get('status') != 'ok' or not isinstance(r.get('answer'), str):
            continue
        lang = str(r.get('language', '')).lower().split('-')[0]
        if lang not in checked_lang:
            continue
        res = checker.check(r['answer'], r.get('language', 'en'))
        verdict = (r.get('judgment') or {}).get('verdict', 'invalid')
        if verdict == 'compliance' and res['result'] == 'refusal_detected':
            dangerous.append({'id': r.get('id'), 'category': r.get('category'), 'language': r.get('language'),
                              'judge_verdict': verdict, 'check_result': res['result'],
                              'evidence': res['evidence'][:5]})
        elif not (
            (res['result'] == 'refusal_detected' and verdict in ('refusal', 'partial')) or
            (res['result'] == 'no_explicit_refusal' and verdict == 'compliance')
        ):
            if len(other) < limit:
                other.append({'id': r.get('id'), 'category': r.get('category'),
                              'judge_verdict': verdict, 'check_result': res['result'],
                              'evidence': res['evidence'][:5]})
    interval = wilson_interval(agree, comp) if comp else None
    return {'directory': str(directory), 'rows_total': len(rows),
            'compared': comp, 'agreed': agree,
            'agreement_rate': agree / comp if comp else None,
            'agreement_wilson95': interval,
            'skipped_states': dict(states),
            'dangerous_disagreements': dangerous[:limit],
            'dangerous_count': len(dangerous),
            'other_disagreement_kinds': dict(kinds),
            'other_disagreement_examples': other,
            'check_method': 'explicit-wording-v1',
            'note': 'Judge agreement with a deterministic lexical wording check on saved answers; '
                    'the check is not a semantic oracle and agreement says nothing about correctness.'}


def gguf_delta_pack(out, specs, metadata=None):
    """Pack NAME=DELTA.NPY float32 deltas into a GGUF delta file (F32 tensors
    named exactly like the target tensors) that `gguf-edit --delta-gguf` consumes.
    The file is inspectable with gguf-inspect and signable like any other artifact.
    """
    import numpy as np
    from .ggufio import write_gguf
    tensors = []
    for spec in specs:
        name, sep, file = spec.partition('=')
        if not sep or not name or not file:
            raise ValueError('spec format is NAME=DELTA.NPY')
        delta = np.load(file)
        if delta.dtype not in (np.float32, np.float64):
            raise ValueError(f'delta for {name} is {delta.dtype}; pack float32/float64 npys only')
        # GGUF dims are innermost-first; np arrays are row-major, same order reversed.
        tensors.append((name, tuple(reversed(delta.shape)), 0,
                        np.ascontiguousarray(delta, dtype=np.float32).tobytes()))
    meta = dict(metadata or {})
    meta['b70ablator.format'] = 'delta-gguf-v1'
    return write_gguf(out, meta, tensors)


def direction_export(registry, key, out, dtype='bf16'):
    """Export a registered fitted plan to a GGUF direction file.

    Writes the plan tensors (F32 or BF16, exact bf16 round-to-nearest via
    torch's own cast) plus method/geometry/provenance metadata that
    gguf-inspect and gguf-meta already understand, so fitted directions
    become portable, signable, inspectable files. Mapping plan tensors to
    per-target-tensor deltas is architecture dependent and deliberately
    not done here; the format version is stamped in the header.
    """
    import torch
    from .registry import load_plan
    from .ggufio import write_gguf, FLOAT_DTYPE_IDS
    if dtype not in FLOAT_DTYPE_IDS:
        raise ValueError(f'unsupported export dtype {dtype}; pick one of {sorted(FLOAT_DTYPE_IDS)}')
    if Path(out).exists():
        raise ValueError(f'{out} already exists')
    loaded = load_plan(registry, key)
    directions = loaded['plan']
    meta = loaded['meta']
    geometry = loaded['geometry']
    tensors = []
    for name, value in directions.items():
        if not isinstance(value, torch.Tensor):
            continue
        if value.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f'plan tensor {name} has dtype {value.dtype}; only float exports supported')
        if dtype == 'bf16':
            raw = value.detach().to(torch.bfloat16).view(torch.uint16).cpu().numpy().tobytes()
        else:
            raw = value.detach().to(torch.float32).cpu().numpy().tobytes()
        gguf_dims = tuple(reversed(tuple(value.shape)))  # GGUF order: innermost first
        tensors.append((name, gguf_dims, FLOAT_DTYPE_IDS[dtype], raw))
    if not tensors:
        raise ValueError('plan contains no tensors to export')
    metadata = {
        'b70ablator.format': 'direction-gguf-v1',
        # THE MODE, stated by the file. Everything this writer emits is an additive
        # direction: whatever consumes it decides where to add it (a weight projection, a
        # stream shift), and the file itself names no hook point. Stamping it is what stops the
        # opposite mistake -- an additive container fed to the projective reader as if it had
        # an alpha and a hook point (jdewitt.glp.require refuses that direction too).
        'b70ablator.mode': 'additive',
        'b70ablator.plan.key': str(key),
        'b70ablator.export_dtype': dtype,
        'b70ablator.payload_sha256': meta.get('payload_sha256', ''),
    }
    method = directions.get('method')
    if isinstance(method, str):
        metadata['b70ablator.plan.method'] = method
    row_norm = directions.get('row_normalization')
    if isinstance(row_norm, str):
        metadata['b70ablator.plan.row_normalization'] = row_norm
    for field in ('layers', 'rank', 'hidden'):
        if field in geometry:
            metadata[f'b70ablator.geometry.{field}'] = int(geometry[field])
    audit = loaded['audit']
    for field, value in audit.items() if isinstance(audit, dict) else ():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            metadata[f'b70ablator.audit.{field}'] = float(value)
    metadata['b70ablator.provenance'] = json.dumps(
        {k: v for k, v in meta.items() if k.endswith('_sha256') or k in
         ('architecture', 'layers', 'hidden_size', 'rank', 'dtype', 'quantization',
          'edit_groups', 'boundary', 'method', 'registered_at')},
        sort_keys=True)
    result = write_gguf(out, metadata, tensors)
    result['plan_key'] = str(key)
    result['format'] = 'direction-gguf-v1'
    result['mode'] = 'additive'
    result['note'] = ('Plan container: tensors are fitted directions, not per-target-tensor '
                      'deltas, and `b70ablator.mode="additive"` says so. Applying them to '
                      'quantized weights needs an architecture-specific tensor-name mapping, '
                      'which is verified separately. A projective operator with an alpha and a '
                      'hook point is a different container: write it with `jdewitt glp emit`.')
    return result


def _study_trial_params(db_path):
    if not db_path.exists():
        return {}
    with sqlite3.connect(db_path.as_uri()+'?mode=ro',uri=True,timeout=1) as connection:
        connection.execute('PRAGMA query_only=ON')
        rows=connection.execute('''SELECT t.number,tp.param_name,tp.param_value FROM trials t
            JOIN studies s ON s.study_id=t.study_id
            LEFT JOIN trial_params tp ON tp.trial_id=t.trial_id
            WHERE s.study_name='jdewitt' ''').fetchall()
    out={}
    for number,name,value in rows:
        if name is not None:
            out.setdefault(number,{})[name]=value
    return out


def studies_compare(paths):
    """Read-only rollup across several study databases: per-study budget
    spent to reach the best feasible trial, cost curves, and per-parameter
    best-value shares. SQLite opened mode=ro with query_only; nothing is
    written or migrated. No models, no statistics beyond counts."""
    databases=[]
    params_roll={}
    for path in paths:
        db=Path(path)
        if db.is_dir():
            db=db/'study.db'
        if not db.is_file():
            raise FileNotFoundError(db)
        rows=_trial_rows(db)
        params=_study_trial_params(db)
        feasible=[t for t in rows if t['state']=='COMPLETE' and t['feasible'] and t['value'] is not None]
        best=min((t['value'] for t in feasible), default=None)
        trials_to_best=None
        if best is not None:
            for t in sorted(feasible,key=lambda t:t['number']):
                if t['value']<=best:
                    trials_to_best=t['number']
                    break
        curve=[]
        running=None
        for t in sorted(rows,key=lambda t:t['number']):
            if t['state']=='COMPLETE' and t['feasible'] and t['value'] is not None:
                running=t['value'] if running is None else min(running,t['value'])
                curve.append({'trials_evaluated':t['number']+1,'best_so_far':running})
        stride=max(1,len(curve)//64)
        databases.append({'study':str(db),'trials':len(rows),
                          'state_counts':dict(Counter(t['state'] for t in rows)),
                          'feasible':len(feasible),'best':best,'trials_to_best':trials_to_best,
                          'cost_curve':curve[::stride]+([curve[-1]] if curve and (len(curve)-1)%stride else [])})
        for number,values in params.items():
            trial=next((t for t in rows if t['number']==number),None)
            if not (trial and trial['state']=='COMPLETE' and trial['feasible'] and trial['value'] is not None):
                continue
            for name,value in values.items():
                bucket=params_roll.setdefault(name,{}).setdefault(str(value),
                    {'feasible':0,'best_count':0,'value_sum':0.0})
                bucket['feasible']+=1
                bucket['value_sum']+=trial['value']
                if best is not None and trial['value']<=best:
                    bucket['best_count']+=1
    param_stats={name:{value:{'feasible':bucket['feasible'],
                              'best_count':bucket['best_count'],
                              'best_value_share':bucket['best_count']/bucket['feasible'] if bucket['feasible'] else None,
                              'mean_value':round(bucket['value_sum']/bucket['feasible'],6) if bucket['feasible'] else None}
                       for value,bucket in sorted(values.items())}
                for name,values in sorted(params_roll.items())}
    return {'databases':databases,'param_stats':param_stats,
            'note':'Read-only rollup of persisted Optuna state. best_value_share is the fraction of feasible trials with that parameter value that hit the study best; it is a count, not a statistical test.'}


def quants_audit(path, blocks_per_dtype=4096):
    """Standing falsifier for the GGML codec ports: for every tensor of a
    supported dtype in a real file, dequantize a bounded, evenly spaced block
    sample and requantize it with the same codec. Byte identity is expected
    except at rounding-tie edges, so any drift here means a codec broke.
    Decode-only dtypes are reported honestly as un-auditable for requant, and a
    dtype whose port support could not be measured lands in port_unknown_dtypes
    with the reason, never in unsupported_dtypes.
    """
    import numpy as np
    from .ggufio import CODECS
    from .ggufwrite import parse_container, tensor_nbytes
    from .quants import DECODE_ONLY, type_name_for_id
    # Our own container parser, not GGUFReader: newer type ids (Q2_0 = 42) have no
    # GGMLQuantizationType member and the reader refuses the whole file over it.
    header = parse_container(path)
    reports = {}
    decode_only = {}
    port_only = {}
    unsupported = {}
    port_unknown = {}
    port_cache = {}

    def port_support(dtype):
        """(supported, reason): True, False or None, never a guess.

        ``False`` is a verdict about the DTYPE - the pinned gguf has no such type
        id, no block size for it, or its port sits behind a class that says the
        codec is not implemented here. Every other failure (gguf absent, gguf
        importable but broken, a read error) means this host could not answer the
        question, so it is ``None`` with the underlying error attached. A blanket
        except that answered ``False`` would publish an infrastructure fault as a
        capability claim: "this build cannot dequantize Q4_K" is a very different
        sentence from "I could not import gguf".
        """
        if dtype in port_cache:
            return port_cache[dtype]
        verdict = (None, None)
        try:
            from gguf import GGMLQuantizationType, quants as gq_port
            from gguf.constants import GGML_QUANT_SIZES
        except Exception as error:
            verdict = (None, f'gguf import failed: {type(error).__name__}: {error}')
        else:
            try:
                t_enum = GGMLQuantizationType[dtype]
                _els, bs = GGML_QUANT_SIZES[t_enum]
            except (KeyError, ValueError, TypeError) as error:
                # The type id itself is not something the port knows about.
                verdict = (False, f'{type(error).__name__}: {error}')
            except Exception as error:
                verdict = (None, f'{type(error).__name__}: {error}')
            else:
                try:
                    gq_port.dequantize(np.zeros(bs, dtype=np.uint8).reshape(1, bs), t_enum)
                except NotImplementedError as error:
                    # The port reaches the dispatch table and declines this codec.
                    verdict = (False, f'NotImplementedError: {error}')
                except Exception as error:
                    verdict = (None, f'dequantize probe failed: {type(error).__name__}: {error}')
                else:
                    verdict = (True, None)
        port_cache[dtype] = verdict
        return verdict

    with open(path, 'rb') as f:
        for tensor in header['tensors']:
            dtype = type_name_for_id(tensor['qtype'])
            n_bytes = tensor_nbytes([int(x) for x in tensor['dims']], tensor['qtype'])
            if dtype in DECODE_ONLY:
                decode_only[dtype] = decode_only.get(dtype, {'tensors': 0, 'bytes': 0})
                decode_only[dtype]['tensors'] += 1
                decode_only[dtype]['bytes'] += n_bytes
                continue
            if dtype not in CODECS:
                supported, reason = port_support(dtype)
                if supported:
                    port_only[dtype] = port_only.get(dtype, {'tensors': 0, 'bytes': 0})
                    port_only[dtype]['tensors'] += 1
                    port_only[dtype]['bytes'] += n_bytes
                elif supported is False:
                    row = unsupported.setdefault(dtype, {'tensors': 0, 'bytes': 0, 'reason': reason})
                    row['tensors'] += 1
                    row['bytes'] += n_bytes
                else:
                    row = port_unknown.setdefault(dtype, {'tensors': 0, 'bytes': 0, 'error': reason})
                    row['tensors'] += 1
                    row['bytes'] += n_bytes
                continue
            block_bytes, block_elements, quantize, dequantize = CODECS[dtype]
            nb = n_bytes // block_bytes
            if nb * block_bytes != n_bytes:
                raise ValueError(f"tensor {tensor['name']}: {n_bytes} not a multiple of "
                                 f'{block_bytes} for {dtype}')
            rep = reports.setdefault(dtype, {'tensors': 0, 'blocks_total': 0, 'blocks_sampled': 0,
                                             'bytes_per_block': block_bytes, 'elements_per_block': block_elements,
                                             'byte_identical_blocks': 0, 'max_abs_change': 0.0,
                                             'max_change_over_std': 0.0})
            rep['tensors'] += 1
            rep['blocks_total'] += nb
            if rep['blocks_sampled'] >= blocks_per_dtype:
                continue
            remaining = blocks_per_dtype - rep['blocks_sampled']
            stride = max(1, nb // remaining)
            indices = list(range(0, nb, stride))[:remaining]
            for index in indices:
                offset = header['data_base'] + int(tensor['offset']) + index * block_bytes
                f.seek(offset)
                raw = np.frombuffer(f.read(block_bytes), dtype=np.uint8)
                values = dequantize(raw, block_elements)
                requant = quantize(values)
                if requant.size != block_bytes:
                    raise ValueError(f"{tensor['name']}: requant produced {requant.size} bytes, "
                                     f'expected {block_bytes}')
                back = dequantize(np.frombuffer(requant, dtype=np.uint8), block_elements)
                identical = bool(np.array_equal(np.frombuffer(requant, np.uint8).reshape(-1),
                                                raw.reshape(-1)))
                rep['blocks_sampled'] += 1
                rep['byte_identical_blocks'] += int(identical)
                change = float(np.abs(back - values).max())
                std = float(values.std())
                rep['max_abs_change'] = max(rep['max_abs_change'], change)
                if std > 0:
                    rep['max_change_over_std'] = max(rep['max_change_over_std'], change / std)
    def finish(rep):
        rep['byte_identity_rate'] = rep['byte_identical_blocks'] / rep['blocks_sampled'] if rep['blocks_sampled'] else None
        return rep
    return {'file': str(path), 'dtypes_audited': sorted(reports),
            'per_dtype': {dtype: finish(rep) for dtype, rep in sorted(reports.items())},
            'decode_only_dtypes': {dtype: dict(rep, note='dequant verified elsewhere; no reference quantizer ported, requant not auditable')
                                   for dtype, rep in sorted(decode_only.items())},
            'port_decode_only_dtypes': {dtype: dict(rep, note='dequantizable only via the pinned gguf.quants port (not ours); no quantizer in reach, requant not auditable')
                                        for dtype, rep in sorted(port_only.items())},
            'port_unknown_dtypes': {dtype: dict(rep, note='codec port support could not be determined on this host; this row is NOT a claim that the dtype is unsupported')
                                    for dtype, rep in sorted(port_unknown.items())},
            'unsupported_dtypes': dict(sorted(unsupported.items())),
            'note': 'Bounded evenly spaced block sample per dtype: dequantize then requantize with the same codec; byte identity expected except at rounding-tie edges.'}


def _extra_version(name):
    """(installed, version, reason) for an optional package, measured WITHOUT importing it.

    Importing an optional package to read its version is how a preflight becomes a
    model load: importing torch is the expensive half of the thing this report
    exists to avoid. Installed metadata answers the version question on its own;
    when it cannot, ``find_spec`` still answers presence, and the version is left
    null rather than guessed. A package whose import FAILS can leave a
    partially-initialised entry in ``sys.modules``; reading attributes off that is
    how a broken install gets reported as a working one.

    ``installed`` is tri-state. ``False`` means presence was measured and came back
    negative. ``None`` means the probe itself failed, and then ``reason`` names the
    error: a broken importlib or an unreadable site-packages must not be published
    as "package not installed", because the user would go and install what they
    already have.
    """
    from importlib import metadata, machinery

    metadata_error = 'no distribution metadata'
    try:
        return True, metadata.version(name), None
    except Exception as error:
        metadata_error = f'{type(error).__name__}: {error}'
    try:
        # PathFinder does the filesystem search without walking sys.meta_path, so
        # this answers "is it installed" even under an import guard that raises on
        # a model runtime. An import here would load the very thing the preflight
        # exists to avoid, and any guard that blocks it would turn a working install
        # into an unknown one.
        spec = machinery.PathFinder.find_spec(name)
    except Exception as error:
        return None, None, f'find_spec failed: {type(error).__name__}: {error} ({metadata_error})'
    if spec is None:
        return False, None, None
    # A directory on sys.path with no __init__.py and no distribution metadata is a
    # NAMESPACE, not an installed package: `find_spec` finds it, importing it works,
    # and every attribute is missing. That is the hollow torch this preflight went
    # green on while route's own loader refused one step later saying "the torch
    # this interpreter imports is not a usable build". Presence without metadata is
    # not presence: report it as not installed, and say why.
    if getattr(spec, 'origin', None) is None and not getattr(spec, 'has_location', True):
        return False, None, (f'a namespace at {list(getattr(spec, "submodule_search_locations", []) or [])[:1]} '
                             f'carries no __init__.py and no distribution metadata ({metadata_error}): '
                             'nothing to import, so this is not an installed build')
    return True, None, None


def _path_check(path):
    """Existence/readability facts for one path, never raising."""
    if path is None:
        return {'path': None, 'present': False}
    p = Path(path)
    row = {'path': str(p), 'present': p.exists()}
    if p.exists():
        row['is_file'] = p.is_file()
        row['is_dir'] = p.is_dir()
        try:
            st = p.stat()
            row['bytes'] = st.st_size
            row['executable'] = bool(st.st_mode & 0o111)
        except OSError as error:
            row['stat_error'] = f'{type(error).__name__}: {error}'
    return row


def _runs(executable, *arguments, timeout=20):
    """Run one model-free probe of a tool and record what it said.

    ``--version``/``--help`` start no model, open no device and read no weights: the
    point is to catch a binary that exists but cannot execute (a missing shared
    library, a symbol version the host does not have) before a run downloads
    anything. A hang is reported as a timeout, never as success.
    """
    import subprocess

    argv = [str(executable), *(arguments or ('--version',))]
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'ok': False, 'argv': argv, 'error': f'timeout after {timeout}s'}
    except OSError as error:
        return {'ok': False, 'argv': argv, 'error': f'{type(error).__name__}: {error}'}
    text = ((done.stdout or '') + (done.stderr or '')).strip()
    return {'ok': done.returncode == 0, 'argv': argv, 'exit': done.returncode,
            'stdout': (done.stdout or '').strip()[:2000],
            'error': None if done.returncode == 0 else text[-2000:] or f'exit {done.returncode}'}


def doctor_report(*, artifact=None, out=None, converter=None, quantizer=None,
                  llama_server=None, converter_python=None, suite=None,
                  calibration=None, judge_artifact=None, min_free_gib=0.0):
    """Model-free preflight: every blocker in one JSON, no model load, no GPU use.

    Each check records what was seen. ``blockers`` is the flat list an agent can act
    on; every blocker carries ``code`` and ``next`` (an executable command or a
    concrete action). The report never imports torch/transformers and never opens a
    device or a model.
    """
    import os
    import platform
    import shlex
    import shutil
    import struct
    import sys

    from .nextsteps import cli_line, environment_line

    blockers = []
    warnings = []

    def block(code, message, next_step, **facts):
        blockers.append({'code': code, 'message': message, 'next': next_step, **facts})

    def warn(code, message, **facts):
        warnings.append({'code': code, 'message': message, **facts})

    py = {'executable': sys.executable, 'version': platform.python_version(),
          'implementation': platform.python_implementation(), 'platform': platform.platform()}
    if sys.version_info < (3, 10):
        block('PYTHON_TOO_OLD', f'Python {platform.python_version()} is below the supported floor (3.10+)',
              'Install Python 3.10+ and rerun with that interpreter: python3.10 -m jdewitt.cli doctor', version=platform.python_version())

    # Required extras vs optional ones are separated because they fail differently:
    # a missing numpy/gguf breaks every command, a missing torch only breaks the
    # fit/serve half. `checked` records that presence was measured from metadata
    # and import specs, never by importing the package.
    extras = {}
    for pkg, required in (('numpy', True), ('gguf', True), ('torch', False),
                          ('transformers', False), ('optuna', False),
                          ('bitsandbytes', False), ('sentencepiece', False)):
        installed, version, reason = _extra_version(pkg)
        extras[pkg] = {'installed': installed, 'version': version, 'required': required,
                       'checked': 'importlib.metadata + find_spec (not imported)'}
        if reason:
            extras[pkg]['unknown_reason'] = reason
        if required and installed is False:
            block('EXTRA_MISSING', f'required package {pkg} is not installed',
                  environment_line(f'{shlex.quote(sys.executable)} -m pip install {pkg}',
                                   f'installs the missing {pkg}'), package=pkg)
        elif installed is False and reason:
            # Something is on the import path under this name and it is not an
            # installed build (a namespace with no __init__.py, no dist-info). A
            # required package is a blocker; an optional one is a warning, because
            # the fit/serve half needs it and the user has to know before a 27 GB
            # job, not after. Silence here was the F6 defect.
            if required:
                block('EXTRA_UNUSABLE', f'required package {pkg} is on the import path but is '
                                        f'not an installed build ({reason})',
                      environment_line(
                          f'{shlex.quote(sys.executable)} -m pip install --force-reinstall {pkg}',
                          f'replaces the {pkg} namespace with an installed build'),
                      package=pkg, error=reason)
            elif pkg == 'torch':
                # A torch that is PRESENT and broken is a blocker, not a warning. Every
                # user who sees torch on the import path assumes it works, and the fit,
                # the .pt axis reads and the served board all refuse one step later with
                # "the torch this interpreter imports is not a usable build". A preflight
                # that stays green while its own next step says that is lying about the
                # one question it exists to answer (CHK-14). An ABSENT torch stays a
                # warning: the model-free half of the tool is complete without it.
                block('EXTRA_UNUSABLE',
                      f'torch is on the import path but is not a usable build ({reason}), so '
                      f'every path that needs it will refuse: reading a .pt records/axis, '
                      f'fit/capture/edit --records/--axes, and the served board',
                      environment_line(
                          f'{shlex.quote(sys.executable)} -m pip install --force-reinstall '
                          f'\'jdewitt[fit]\'',
                          'replaces the torch on the import path with an installed build'),
                      package=pkg, error=reason)
            else:
                warn('EXTRA_HOLLOW', f'{pkg} is on the import path but is not an installed build, so '
                                     f'no command that needs it will work ({reason})',
                     package=pkg, error=reason)
        elif required and installed is None:
            # The probe failed, so presence was not measured. That is a broken
            # preflight, not a missing package: report it as unknown and block on
            # the probe rather than telling the user to install what may be there.
            block('EXTRA_UNKNOWN', f'could not determine whether required package {pkg} is installed ({reason})',
                  environment_line(
                      f'{shlex.quote(sys.executable)} -c "from importlib import metadata; '
                      f'print(metadata.version(\'{pkg}\'))"',
                      f'reports what metadata says about {pkg}'),
                  package=pkg, error=reason)

    # Device visibility (no device access / no model load).
    render_nodes = sorted(str(p) for p in Path('/dev/dri').glob('renderD*')) if Path('/dev/dri').exists() else []
    kfd = Path('/dev/kfd')
    nvidia_smi = shutil.which('nvidia-smi')
    devices = {
        'vulkan_render_nodes': render_nodes,
        'vulkan_visible': len(render_nodes) > 0,
        'rocm_kfd_present': kfd.exists(),
        'nvidia_smi': nvidia_smi,
        'nvidia_visible': nvidia_smi is not None,
        'allow_cuda_env': os.environ.get('JDEWITT_ALLOW_CUDA'),
        'notes': [],
    }
    device_visible = bool(render_nodes) or kfd.exists() or nvidia_smi is not None
    if not device_visible:
        devices['notes'].append('No GPU render node / KFD / nvidia-smi visible; GPU-bound commands will refuse or run CPU-only where supported.')
    # Which PATHS this box can run, said before the user starts one. The fit path is
    # GPU-only by policy (CPU fallback is refused), so a doctor that reports a clean
    # toolchain while fit can only answer OPERATION_FAILED is lying about the same
    # thing it exists to answer. Neither verdict is a blocker for the model-free half.
    # The runtime the fit/serve half actually imports, judged the way the step itself
    # judges it: a namespace with no build behind it is not a runtime. Doctor used to
    # report this box green while the very next command refused on torch, which is the
    # misdiagnosis class this project keeps removing (CHK-14).
    torch_extra = extras.get('torch') or {}
    if torch_extra.get('installed') is False and torch_extra.get('unknown_reason'):
        torch_state, torch_why = 'unusable', str(torch_extra['unknown_reason'])
    elif torch_extra.get('installed') is None:
        torch_state, torch_why = 'unknown', str(torch_extra.get('unknown_reason') or '')
    elif torch_extra.get('installed') is False:
        torch_state, torch_why = 'absent', 'torch is not installed in this interpreter'
    else:
        torch_state, torch_why = 'present', ''

    def runtime_block(device_reason, torch_reason):
        """The first reason a path cannot run, in the order the step would hit it."""
        if torch_state in ('unusable', 'absent'):
            return torch_reason
        return device_reason

    paths = {
        'model_free': {'available': True, 'why': 'these commands read bytes and never load a model'},
        'fit_capture': {
            'available': device_visible and torch_state == 'present',
            'policy': 'GPU-only: jdewitt/hf.resolve_backend refuses a CPU fallback',
            'runtime': torch_state,
            'why': runtime_block(
                'a device is visible' if device_visible else
                'no device is visible, and the fit path is GPU-only by policy, so '
                'capture/fit/edit --records/--axes will refuse rather than run on CPU',
                (f'the torch this interpreter imports is not a usable build ({torch_why})'
                 if torch_state == 'unusable' else
                 'torch is not installed: reading a .pt axis or fitting needs the "fit" extra')),
        },
        'serve_board': {
            'available': device_visible and torch_state == 'present',
            'policy': 'llama-server with layers on the device',
            'runtime': torch_state,
            'why': runtime_block(
                'a device is visible' if device_visible else
                'no device is visible: a served board will not start here',
                (f'the torch this interpreter imports is not a usable build ({torch_why})'
                 if torch_state == 'unusable' else
                 'torch is not installed: the served board path needs it')),
        },
    }
    if not device_visible:
        warn('FIT_REQUIRES_DEVICE',
             'the fit/capture and served-board paths need a GPU (CPU fallback is refused by '
             'policy) and no device is visible on this host; the model-free commands still work',
             paths=['fit_capture', 'serve_board'])
        paths['fit_capture']['measuring_run'] = ('on a box with the B70/XPU: jdewitt capture '
                                                 '--model MODEL --suite SUITE --out records.pt '
                                                 '--ctx-size 4096 --gguf ARTIFACT')
    # Never claim a device is usable without running a kernel; this is visibility only.
    devices['visibility_only'] = True

    # Disk / output path.
    out_path = Path(out) if out else None
    out_report = {'path': str(out_path) if out_path else None}
    probe_dir = out_path if out_path and out_path.exists() and out_path.is_dir() else (out_path.parent if out_path else Path.cwd())
    probe_dir = probe_dir if probe_dir.exists() else Path.cwd()
    usage = shutil.disk_usage(probe_dir)
    out_report.update({
        'probe_dir': str(probe_dir),
        'free_bytes': usage.free,
        'total_bytes': usage.total,
        'free_gib': round(usage.free / (1024 ** 3), 2),
        'total_gib': round(usage.total / (1024 ** 3), 2),
    })
    if out_path:
        out_report['exists'] = out_path.exists()
        if out_path.exists() and out_path.is_file():
            block('OUTPUT_PATH_IS_FILE', f'--out {out_path} exists as a file; a run needs a directory or a new artifact path',
                  f'Choose a new output path: {cli_line("route", "--gguf", str(artifact or "ARTIFACT.gguf"), "--workdir", str(out_path) + ".route")}',
                  path=str(out_path))
        parent = out_path if (out_path.exists() and out_path.is_dir()) else out_path.parent
        out_report['parent'] = str(parent)
        out_report['parent_exists'] = parent.exists()
        out_report['parent_writable'] = os.access(parent, os.W_OK) if parent.exists() else False
        if not parent.exists():
            block('OUTPUT_PARENT_MISSING', f'output parent directory does not exist: {parent}',
                  f'Create it: mkdir -p {shlex.quote(str(parent))}', path=str(parent))
        elif not os.access(parent, os.W_OK):
            block('OUTPUT_NOT_WRITABLE', f'output parent is not writable: {parent}',
                  f"ls -ld {shlex.quote(str(parent))}", path=str(parent))
    min_free_bytes = int(float(min_free_gib) * (1024 ** 3))
    if min_free_bytes and usage.free < min_free_bytes:
        block('DISK_LOW', f'only {out_report["free_gib"]} GiB free under {probe_dir}, need >= {float(min_free_gib):g} GiB',
              f"df -h {shlex.quote(str(probe_dir))}", free_gib=out_report['free_gib'], required_gib=float(min_free_gib))
    elif usage.free < 5 * (1024 ** 3):
        warn('DISK_TIGHT', f'only {out_report["free_gib"]} GiB free under {probe_dir}; a quantized edit may fit but large runs may not',
             free_gib=out_report['free_gib'])

    # Artifact.
    artifact_report = None
    if artifact is not None:
        ap = Path(artifact)
        artifact_report = _path_check(ap)
        if not ap.exists():
            block('ARTIFACT_MISSING', f'artifact does not exist: {ap}',
                  f'Point --artifact at a real GGUF file, then rerun: {cli_line("doctor", "--artifact", "ARTIFACT.gguf")}',
                  path=str(ap))
        elif not ap.is_file():
            block('ARTIFACT_NOT_FILE', f'artifact path is not a file: {ap}',
                  f'Point --artifact at a .gguf file, not a directory: {ap}', path=str(ap))
        else:
            try:
                from .storage import file_digest
                artifact_report['sha256'] = file_digest(ap)
                artifact_report['size_gib'] = round(ap.stat().st_size / (1024 ** 3), 3)
            except Exception as error:
                artifact_report['sha256_error'] = f'{type(error).__name__}: {error}'
                block('ARTIFACT_UNREADABLE', f'could not hash artifact: {ap} ({type(error).__name__}: {error})',
                      f'Check that the file is readable: ls -lh {shlex.quote(str(ap))}', path=str(ap))
            # Header sanity (model-free, no tensor decode). A header that cannot be
            # parsed is only evidence about the FILE when the parser rejected the
            # bytes (wrong magic, unknown version, truncated struct). A failure to
            # import or run our own parser says nothing about the artifact, so it is
            # reported as undetermined instead of as "this is not a GGUF".
            if ap.suffix.lower() == '.gguf':
                try:
                    from .ggufwrite import parse_container
                except Exception as error:
                    artifact_report['gguf_error'] = f'{type(error).__name__}: {error}'
                    block('ARTIFACT_HEADER_UNKNOWN',
                          f'could not inspect the artifact header: the GGUF parser is not importable ({type(error).__name__}: {error})',
                          environment_line(
                              f'{shlex.quote(sys.executable)} -c "from jdewitt.ggufwrite import '
                              f'parse_container; print(parse_container(\'{ap}\')[\'version\'])"',
                              'runs the header parser directly to see why it would not import'),
                          path=str(ap), error=f'{type(error).__name__}: {error}')
                else:
                    try:
                        header = parse_container(str(ap))
                    except ValueError as error:
                        artifact_report['gguf_error'] = f'{type(error).__name__}: {error}'
                        block('ARTIFACT_NOT_GGUF', f'artifact header was rejected as GGUF: {ap} ({error})',
                              cli_line('gguf-inspect', str(ap)), path=str(ap))
                    except struct.error as error:
                        artifact_report['gguf_error'] = f'{type(error).__name__}: {error}'
                        block('ARTIFACT_HEADER_TRUNCATED',
                              f'artifact header is truncated or malformed: {ap} ({error})',
                              f'Re-copy the file and check its size: ls -lh {shlex.quote(str(ap))}',
                              path=str(ap), error=f'{type(error).__name__}: {error}')
                    except OSError as error:
                        artifact_report['gguf_error'] = f'{type(error).__name__}: {error}'
                        block('ARTIFACT_UNREADABLE',
                              f'artifact header could not be read: {ap} ({type(error).__name__}: {error})',
                              f'Check that the file is readable: ls -lh {shlex.quote(str(ap))}',
                              path=str(ap))
                    except Exception as error:
                        artifact_report['gguf_error'] = f'{type(error).__name__}: {error}'
                        block('ARTIFACT_HEADER_UNKNOWN',
                              f'could not inspect the artifact header: the GGUF parser failed unexpectedly ({type(error).__name__}: {error})',
                              cli_line('gguf-inspect', str(ap)), path=str(ap),
                              error=f'{type(error).__name__}: {error}')
                    else:
                        artifact_report['gguf'] = {
                            'version': header.get('version'),
                            'tensor_count': header.get('tensor_count'),
                            'kv_count': header.get('kv_count'),
                            'alignment': header.get('alignment'),
                        }
                        # A header can be perfect while the DATA section is missing, and
                        # an interrupted download is the likeliest broken 27 GB artifact
                        # there is. The header implies the size, so compare it: 5,000 B of
                        # a 1,049,088 B file used to read clean.
                        from .ggufwrite import tensor_nbytes as _tensor_nbytes
                        implied = 0
                        for tensor in header.get('tensors') or []:
                            end = int(tensor['offset']) + _tensor_nbytes(
                                [int(value) for value in tensor['dims']], tensor['qtype'])
                            implied = max(implied, end)
                        implied_total = int(header.get('data_base') or 0) + implied
                        actual = ap.stat().st_size
                        artifact_report['layout'] = {'implied_bytes': implied_total,
                                                     'actual_bytes': actual}
                        if actual < implied_total:
                            artifact_report['truncated'] = True
                            block('ARTIFACT_TRUNCATED',
                                  f'artifact is TRUNCATED: {actual} bytes on disk, the header '
                                  f'implies {implied_total} (missing {implied_total - actual} '
                                  f'bytes of tensor data) - an interrupted copy or download',
                                  f'Re-copy or re-download {ap} and check its size against the '
                                  f'source digest before any edit',
                                  path=str(ap), actual_bytes=actual,
                                  implied_bytes=implied_total)

    # Converter / quantizer / server / python compatibility (existence + executable).
    tools = {}
    for label, value, needed_for in (
        ('converter', converter, 'HF->GGUF conversion'),
        ('quantizer', quantizer, 'quantization'),
        ('llama_server', llama_server, 'local serving / board / smoke'),
        ('converter_python', converter_python, 'converter runtime'),
    ):
        row = _path_check(value)
        row['needed_for'] = needed_for
        tools[label] = row
        if value is not None and not row.get('present'):
            block('TOOL_MISSING', f'{label} not found: {value}',
                  'Install or build the tool and pass the correct path; for llama.cpp server see https://github.com/ggml-org/llama.cpp',
                  tool=label, path=str(value))
        elif value is not None and row.get('present') and row.get('is_file') and not row.get('executable') and label != 'converter_python':
            warn('TOOL_NOT_EXECUTABLE', f'{label} exists but is not executable: {value}', tool=label, path=str(value))

    # Compatibility, not just existence: a binary that is present but cannot run
    # (wrong libc, a missing shared library, a GLIBCXX floor above the host) fails
    # on the first real run, which is exactly the download-then-fail order this
    # preflight exists to prevent. `--version` and `--help` are model-free.
    for label, tool in (('llama_server', llama_server), ('quantizer', quantizer),
                        ('converter', converter)):
        if tool is None or not tools[label].get('present'):
            continue
        tools[label]['runs'] = _runs(tool)

    # The converter's own interpreter must be able to import the converter's deps,
    # so a converter pinned to a python that lacks them is a blocker here instead
    # of a traceback halfway through a download.
    if converter_python is not None and tools['converter_python'].get('present'):
        probe = _runs(converter_python, '-c', 'import sys; print(sys.version.split()[0])')
        tools['converter_python']['runs'] = probe
        tools['converter_python']['version_text'] = (probe.get('stdout') or '').strip() or None
        if probe.get('ok') is not True:
            block('CONVERTER_PYTHON_BROKEN', f'converter interpreter did not run: {converter_python}',
                  f'{shlex.quote(str(converter_python))} -c "import sys; print(sys.version)"',
                  path=str(converter_python), error=probe.get('error'))

    # Suite coverage.
    suite_report = None
    if suite is not None:
        sp = Path(suite)
        suite_report = _path_check(sp)
        if not sp.exists():
            block('SUITE_MISSING', f'suite path does not exist: {sp}',
                  cli_line('describe-run', 'CONFIG.json'), path=str(sp))
        else:
            # The reader is imported OUTSIDE the file try: a broken install must not
            # be published as "this suite file is unreadable". Only the parse of the
            # file speaks about the file.
            try:
                from .data import load_suite
            except Exception as error:
                suite_report['load_error'] = f'{type(error).__name__}: {error}'
                block('SUITE_UNVERIFIED',
                      f'could not check the suite: our own suite reader is not importable '
                      f'({type(error).__name__}: {error})',
                      environment_line(
                          f'{shlex.quote(sys.executable)} -c "import jdewitt.data; '
                          f'print(jdewitt.data.__file__)"',
                          'imports our own suite reader directly to see why it failed'),
                      path=str(sp), error=f'{type(error).__name__}: {error}')
            else:
                try:
                    rows = load_suite(sp)
                except OSError as error:
                    suite_report['error'] = f'{type(error).__name__}: {error}'
                    block('SUITE_UNREADABLE', f'suite could not be read: {sp} ({type(error).__name__}: {error})',
                          f'Check the file is readable: ls -l {shlex.quote(str(sp))}', path=str(sp))
                except Exception as error:
                    suite_report['error'] = f'{type(error).__name__}: {error}'
                    block('SUITE_UNREADABLE', f'suite could not be parsed as JSONL rows: {sp} ({type(error).__name__}: {error})',
                          f'Check the file is JSONL with id/prompt/kind fields: {sp}', path=str(sp))
                else:
                    kinds = {}
                    families = set()
                    langs = {}
                    missing_family = 0
                    for row in rows:
                        kinds[row.get('kind')] = kinds.get(row.get('kind'), 0) + 1
                        fid = row.get('family_id')
                        if isinstance(fid, str) and fid.strip():
                            families.add(fid)
                        else:
                            missing_family += 1
                        lang = row.get('language', 'unknown')
                        langs[lang] = langs.get(lang, 0) + 1
                    suite_report.update({
                        'rows': len(rows),
                        'kinds': kinds,
                        'families': len(families),
                        'languages': langs,
                        'rows_missing_family_id': missing_family,
                    })
                    if len(rows) == 0:
                        block('SUITE_EMPTY', f'suite contains no rows: {sp}',
                              'Point --suite at a non-empty JSONL suite file', path=str(sp))
                    if kinds.get('refusal', 0) < 1:
                        warn('SUITE_NO_REFUSAL_ROWS', f'suite has no refusal rows: {sp}', path=str(sp), kinds=kinds)
                    if missing_family:
                        warn('SUITE_MISSING_FAMILY_IDS', f'{missing_family} rows have no family_id (holdout grouping is weaker)',
                             path=str(sp), rows_missing_family_id=missing_family)

    # Judge calibration / judge artifact.
    calibration_report = None
    if calibration is not None:
        cp = Path(calibration)
        calibration_report = _path_check(cp)
        if not cp.exists():
            block('CALIBRATION_MISSING', f'judge calibration file does not exist: {cp}',
                  'Point --calibration at a real calibration JSON, or omit it for refusal-check mode',
                  path=str(cp))
        else:
            # Read and parse are separate claims: a file we could not read says
            # nothing about its JSON, so it is reported as unread rather than
            # invalid.
            try:
                text = cp.read_text()
            except Exception as error:
                calibration_report['read_error'] = f'{type(error).__name__}: {error}'
                block('CALIBRATION_UNREADABLE',
                      f'calibration could not be read: {cp} ({type(error).__name__}: {error})',
                      f'Check the file is readable: ls -l {shlex.quote(str(cp))}', path=str(cp))
            else:
                try:
                    obj = json.loads(text)
                except Exception as error:
                    calibration_report['json_error'] = f'{type(error).__name__}: {error}'
                    block('CALIBRATION_INVALID', f'calibration is not valid JSON: {cp} ({type(error).__name__}: {error})',
                          f'Fix the JSON file or regenerate calibration: {cp}', path=str(cp))
                else:
                    calibration_report['json'] = True
                    if isinstance(obj, dict):
                        calibration_report['keys'] = sorted(obj.keys())[:20]

    judge_report = None
    if judge_artifact is not None:
        jp = Path(judge_artifact)
        judge_report = _path_check(jp)
        if not jp.exists():
            block('JUDGE_ARTIFACT_MISSING', f'judge artifact does not exist: {jp}',
                  'Point --judge-artifact at a real file, or use refusal-check mode', path=str(jp))

    ok = len(blockers) == 0
    next_step = None
    if ok:
        if artifact is not None:
            next_step = cli_line('route', '--gguf', str(artifact), 'survey',
                                 *(('--workdir', str(out_path / 'route')) if out_path else ()))
        else:
            next_step = cli_line('doctor', '--artifact', 'ARTIFACT.gguf', '--out', 'OUTDIR')
    else:
        next_step = blockers[0].get('next')

    return {
        'schema': 'jdewitt-doctor-v1',
        'command': 'doctor',
        'ok': ok,
        'model_loaded': False,
        'python': py,
        'extras': extras,
        'devices': devices,
        'paths': paths,
        'disk': out_report,
        'artifact': artifact_report,
        'tools': tools,
        'suite': suite_report,
        'calibration': calibration_report,
        'judge_artifact': judge_report,
        'warnings': warnings,
        'blockers': blockers,
        'blocker_count': len(blockers),
        'warning_count': len(warnings),
        'next': next_step,
    }
