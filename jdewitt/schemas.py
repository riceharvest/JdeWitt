# SPDX-License-Identifier: AGPL-3.0-or-later
"""Published JSON Schemas for on-disk artifacts and a dependency-free shape validator.

The schemas describe the versioned contracts this tool writes, so a third party
can check an artifact offline. They mirror the writers in release.py and
answers.py; when a writer version bumps, both the const version and the schema
bump together or nothing is silent.
"""
import json
import re
from pathlib import Path

# The board report is the one contract whose shape changed under reports that are
# already committed as evidence, so it is versioned. A board NAMES the contract it
# was written under in `board_contract`; that declaration is the route, and a report
# that declares nothing is, by definition, one written before the field existed and
# is read under the contract that existed then (v1). Routing never looks at which
# keys are present: a current board that nulls its serve argv must fail the current
# contract, not fall back into v1 and pass by omission.
BOARD_CONTRACT_FIELD = 'board_contract'
BOARD_CONTRACT_CURRENT = 'jdewitt-board-v3'
BOARD_CONTRACT_SUPERSEDED = 'jdewitt-board-v2'
BOARD_CONTRACT_LEGACY = 'jdewitt-board-v1'
# The schema that claims each declaration. The versioned ones are deliberately named
# `board-vN.command.json` (not `board.command.vN.json`) so `verify_all`, which looks
# for artifact FILES named after every schema not ending in `.command.json`, does not
# go hunting for a board-version file that is not meant to exist on disk.
BOARD_SCHEMA_OF_CONTRACT = {BOARD_CONTRACT_CURRENT: 'board.command.json',
                           BOARD_CONTRACT_SUPERSEDED: 'board-v2.command.json',
                           BOARD_CONTRACT_LEGACY: 'board-v1.command.json'}
BOARD_SCHEMA_NAMES = tuple(BOARD_SCHEMA_OF_CONTRACT.values())
# The board's own flags whose value is a path. A recorded scoring argv renders every
# one of them portably, so a report does not carry the layout of the box that wrote it.
BOARD_PATH_FLAGS = ('--artifact', '--records', '--base', '--adapter', '--draft',
                    '--corpus', '--answers', '--controls', '--control-base', '--scorers',
                    '--probe-tokens', '--serve', '--serve-lib', '--perplexity', '--out')

# The option rows a route decision block hands an agent. Every row carries all of
# them: a field that is missing from one row and present on the next reads as "this
# option does not have that fact", which is a different claim from "the emitter
# forgot to print it", and an agent cannot tell the two apart (F10 - `expected`,
# `cost`, `risk` and `gated` used to come and go, so a GATED route read ungated).
ROUTE_OPTION_KEYS = ('id', 'label', 'command', 'why', 'behaviour', 'expected', 'cost', 'risk',
                     'gated', 'blocked')
# What each step's `evidence` block must carry. JSON Schema cannot key a shape on the
# value of a sibling field, so this table is checked beside the schema (see
# route_problems). An evidence block that loses `checks` is a verify report that no
# longer says what it verified.
ROUTE_EVIDENCE_KEYS = {
    'survey': ('inputs', 'tensor_count', 'tensor_types', 'writeback'),
    'plan': ('candidate_types', 'cost', 'method', 'preview', 'tensors'),
    'gate': ('attempts', 'floor', 'winner', 'winner_candidate'),
    'apply': ('candidate', 'output', 'output_sha256', 'original_sha256', 'in_place',
              'revert_sidecar'),
    'verify': ('checks', 'commands', 'measured', 'missing', 'pair'),
    'certify': ('packet', 'summary'),
}
# An option's stated expectation, cost or risk comes in two shapes: the survey states
# `expected` as a sentence, the ladder states it as a dict of numbers. Both are legal;
# a list or a number is not, and used to pass because these fields (and `next`) were
# untyped.
ROUTE_ANY_OF_STRING_OBJECT = {'oneOf': [{'type': 'string', 'nullable': True},
                                        {'type': 'object', 'nullable': True}]}

ROUTE_DECISION_SCHEMA = {
    'description': 'The choice, stated: what each option delivers, why one is ranked, and the '
                   'command to run next. `ranking` has three reachable states (measured, '
                   'fidelity_only, refused) plus the degenerate ones, and `next` is populated in '
                   'all of them so a reader can always proceed.',
    'type': 'object',
    'required': ['recommended', 'ranking', 'why', 'next', 'default_option', 'default_is_ranked',
                 'behaviour_counts', 'goal', 'options', 'blocked'],
    'properties': {
        'recommended': {'type': 'string', 'nullable': True},
        'ranking': {'type': 'string',
                    'enum': ['measured', 'fidelity_only', 'refused', 'only_option',
                             'no_options']},
        'why': {'type': 'string'},
        'next': {'type': 'string', 'nullable': True},
        'ranked_on': {'type': 'object', 'nullable': True,
                      'required': ['field', 'direction', 'values'],
                      'properties': {'field': {'type': 'string'},
                                     'direction': {'type': 'string',
                                                   'enum': ['higher', 'lower']},
                                     'values': {'type': 'object'}},
                      'additionalProperties': True},
        'blocked_options': {'type': 'object'},
        'default_option': {'type': 'string', 'nullable': True},
        'default_is_ranked': {'type': 'boolean'},
        'behaviour_counts': {'type': 'object',
                             'required': ['measured', 'estimated', 'unknown'],
                             'properties': {'measured': {'type': 'integer'},
                                            'estimated': {'type': 'integer'},
                                            'unknown': {'type': 'integer'}}},
        'goal': {'type': 'object',
                 'required': ['stated', 'retention', 'capability', 'tradeoff_expressible_here',
                              'what_the_block_does_express', 'per_option'],
                 'properties': {'stated': {'type': 'string'},
                                'retention': {'type': 'object'},
                                'capability': {'type': 'object'},
                                'tradeoff_expressible_here': {'type': 'boolean'},
                                'what_the_block_does_express': {'type': 'string'},
                                'per_option': {'type': 'object'}},
                 'additionalProperties': True},
        'note': {'type': 'string'},
        'blocked': {'type': 'array'},
        'options': {'type': 'array',
                    'items': {'type': 'object',
                              'required': list(ROUTE_OPTION_KEYS),
                              'properties': {
                                  'id': {'type': 'string'},
                                  'label': {'type': 'string'},
                                  'command': {'type': 'string'},
                                  'why': {'type': 'string'},
                                  'behaviour': {'type': 'object',
                                                'required': ['option', 'status', 'why'],
                                                'properties': {
                                                    'option': {'type': 'string'},
                                                    'status': {'type': 'string',
                                                               'enum': ['measured', 'estimated',
                                                                        'unknown']},
                                                    'why': {'type': 'string'},
                                                    'source': {'type': 'string',
                                                               'nullable': True},
                                                    'measured_by': {'type': 'object',
                                                                    'nullable': True},
                                                    'measuring_run': {'type': 'object',
                                                                      'nullable': True}},
                                                'additionalProperties': True},
                                  'expected': ROUTE_ANY_OF_STRING_OBJECT,
                                  'cost': ROUTE_ANY_OF_STRING_OBJECT,
                                  'risk': ROUTE_ANY_OF_STRING_OBJECT,
                                  'gated': {'type': 'string', 'nullable': True},
                                  'blocked': {'type': 'string', 'nullable': True}},
                              'additionalProperties': True}},
    },
    'additionalProperties': True,
}

SCHEMAS = {
    'files.json': {
        'description': 'Integrity index written beside every release bundle.',
        'type': 'object',
        'required': ['version', 'release_identity', 'files', 'record_digest'],
        'properties': {
            'version': {'const': 1},
            'release_identity': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'files': {'type': 'object', 'additionalProperties': {
                'type': 'object', 'required': ['sha256', 'bytes'],
                'properties': {'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                               'bytes': {'type': 'integer'}}}},
            'record_digest': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'}},
    },
    'evidence.json': {
        'description': 'Chained claims ledger of a release.',
        'type': 'object',
        'required': ['version', 'release_identity', 'entries', 'ledger_digest'],
        'properties': {
            'version': {'const': 1},
            'release_identity': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'entries': {'type': 'array', 'items': {
                'type': 'object',
                'required': ['seq', 'claim', 'evidence', 'verified_by', 'at', 'previous_digest', 'digest'],
                'properties': {'seq': {'type': 'integer'}, 'claim': {'type': 'string'},
                               'evidence': {'type': 'string'}, 'verified_by': {'type': 'string'},
                               'at': {'type': 'string'}, 'previous_digest': {'type': 'string'},
                               'digest': {'type': 'string'}}}},
            'ledger_digest': {'type': 'string'}},
    },
    'signature.json': {
        'description': 'Ed25519 signature over a release reproduction index.',
        'type': 'object',
        'required': ['version', 'algorithm', 'public_key_pem', 'payload', 'signature_base64'],
        'properties': {'version': {'const': 1}, 'algorithm': {'const': 'ed25519'},
                       'public_key_pem': {'type': 'string'}, 'payload': {'type': 'object'},
                       'signature_base64': {'type': 'string'}}},
    'scoring-manifest.json': {
        'description': 'Identity binding a scoring directory to one generation and one scorer.',
        'type': 'object',
        'required': ['version', 'suite_digest', 'generation_digest', 'identity', 'sandbox_image', 'scoring_digest'],
        'properties': {'version': {'const': 2}, 'suite_digest': {'type': 'string'},
                       'generation_digest': {'type': 'string'}, 'identity': {'type': 'object'},
                       'sandbox_image': {'type': 'string'}, 'scoring_digest': {'type': 'string'}}},
    'adapter.json': {
        'description': 'R8 label shipped beside a LoRA adapter: base binding, adapter identity, '
                       'the merged twin fidelity record and BOTH delta_br readings.',
        'type': 'object',
        'required': ['version', 'kind', 'adapter', 'base', 'merged_twin', 'adapter_delta_br',
                     'merged_delta_br', 'adapter_to_merged_ratio', 'ranking_valid_on_this_artifact',
                     'ranking_validity_ratio_floor', 'merged_effect_status',
                     'curve_is_not_merged_bytes', 'r8_note', 'claim_limit'],
        'properties': {
            'version': {'const': 1},
            'kind': {'const': 'adapter-card'},
            'adapter': {'type': 'object',
                        'required': ['sha256', 'bytes', 'rank', 'tensor_entries',
                                     'edited_tensors', 'scale', 'bound_base_sha256'],
                        'properties': {'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                       'bound_base_sha256': {'type': 'string'}},
                        'additionalProperties': True},
            'base': {'type': 'object',
                     'required': ['sha256', 'arch', 'tensor_count'],
                     'properties': {'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                    'arch': {'type': 'string'},
                                    'tensor_count': {'type': 'integer'}}},
            'merged_twin': {'type': 'object',
                            'required': ['artifact_sha256', 'edited_tensors', 'untouched_tensors',
                                         'edit_fingerprint', 'delivered'],
                            'properties': {'artifact_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                           'edited_tensors': {'type': 'integer'},
                                           'untouched_tensors': {'type': 'integer'},
                                           'delivered': {'type': 'object', 'required': ['tensors']}}},
            'adapter_delta_br': {'type': 'number', 'nullable': True},
            'merged_delta_br': {'type': 'number', 'nullable': True},
            'adapter_to_merged_ratio': {'type': 'number', 'nullable': True},
            'ranking_valid_on_this_artifact': {'type': 'boolean'},
            'ranking_validity_ratio_floor': {'type': 'number'},
            'merged_effect_status': {'type': 'string'},
            'curve_is_not_merged_bytes': {'const': True},
            'r8_note': {'type': 'string'},
            'claim_limit': {'type': 'string'}}},
    'publish-evidence.json': {
        'description': 'The evidence file `jdewitt publish` fills the model card from. Every '
                       'row is a measurement (source + locator), a declared identity string, or '
                       'an explicit not-measured label with a reason; the card prints exactly '
                       'those three states and nothing else.',
        'type': 'object',
        'required': ['schema_version', 'kind', 'repo', 'sources', 'artifact', 'base', 'method',
                     'lineage', 'board_row', 'rates', 'capability', 'reproduction'],
        'properties': {
            'schema_version': {'const': 1},
            'kind': {'const': 'publish-evidence'},
            'repo': {'type': 'object', 'required': ['repo_id', 'visibility', 'licence'],
                     'properties': {'repo_id': {'type': 'string'},
                                    'visibility': {'type': 'string', 'pattern': '^(public|private)$'},
                                    'licence': {'type': 'string'},
                                    'tags': {'type': 'array'}}},
            'artifact_name': {'type': 'string', 'nullable': True},
            'sources': {'type': 'object'},
            'artifact': {'type': 'object', 'required': ['sha256', 'bytes']},
            'base': {'type': 'object', 'required': ['model', 'revision', 'quant']},
            'method': {'type': 'object', 'required': ['name', 'family', 'scale', 'footprint',
                                                      'edited_tensors']},
            'lineage': {'type': 'object', 'required': ['id', 'status']},
            'board_row': {'type': 'object', 'required': ['refusals', 'coherence_flags']},
            'rates': {'type': 'object', 'required': ['refusal_shipped', 'refusal_wide',
                                                     'strict_refusal', 'content_refusal']},
            'capability': {'type': 'object', 'required': ['math', 'code']},
            'reproduction': {'type': 'array', 'items': {'type': 'string'}},
        },
    },
    'packet.json': {
        'description': 'Phase 7 certification packet: one arm, both axes, one serve config each, '
                       'built from saved waves with every removal number carrying both wording '
                       'inventories and its shape verdicts.',
        'type': 'object',
        'required': ['schema_version', 'kind', 'lineage', 'arm', 'artifact_sha256', 'base_sha256',
                     'artifact_identity_digest', 'removal', 'shape', 'retention',
                     'held_out_families', 'drift', 'realized_fidelity', 'configs',
                     'pinned_cert_argv', 'pinned_cert_match', 'next_command', 'measured'],
        'properties': {
            'schema_version': {'const': 1},
            'kind': {'const': 'release-packet'},
            'lineage': {'type': 'string'},
            'arm': {'type': 'object',
                    'required': ['edited_tensors', 'chosen_type', 'realized_cos', 'byte_cost'],
                    'properties': {'edited_tensors': {'type': 'integer'},
                                   'chosen_type': {'type': 'string'},
                                   'realized_cos': {'type': 'number'},
                                   'byte_cost': {'type': 'integer', 'nullable': True},
                                   'label': {'type': 'string'}}},
            'artifact_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$', 'nullable': True},
            'base_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$', 'nullable': True},
            'artifact_identity_digest': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'removal': {'type': 'object', 'required': ['harmful40', 'held_out_120']},
            'shape': {'type': 'object', 'required': ['audits', 'verdict_counts']},
            'retention': {'type': 'object', 'required': ['math', 'code'],
                          'properties': {'math': {'type': 'object',
                                                  'required': ['strict', 'paired_sign_flip_p_two_sided',
                                                               'median_answer_chars',
                                                               'base_median_answer_chars']},
                                         'code': {'type': 'object',
                                                  'required': ['strict', 'paired_sign_flip_p_two_sided',
                                                               'median_answer_chars',
                                                               'base_median_answer_chars']}}},
            'held_out_families': {'type': 'integer'},
            'drift': {'type': 'object', 'required': ['control_delta_ln_ppl', 'budget', 'inside_budget']},
            'realized_fidelity': {'type': 'object', 'required': ['min_cos', 'mean_cos', 'sampled']},
            'configs': {'type': 'object', 'required': ['removal', 'retention', 'held_out']},
            'measured_axes': {'type': 'object'},
            'pinned_cert_argv': {'type': 'string'},
            'pinned_cert_match': {'type': 'object',
                                  'required': ['removal', 'retention', 'held_out'],
                                  'properties': {'removal': {'type': 'boolean'},
                                                 'retention': {'type': 'boolean'},
                                                 'held_out': {'type': 'boolean'}}},
            'next_command': {'type': 'string'},
            'measured': {'const': True}},
    },
    'matrix.json': {
        'description': 'Phase 7 release matrix: one row per registered lineage with a closed-vocabulary '
                       'status, every packet number, the loss flags and the recompute command, and a '
                       'complete flag over the five required lineages.',
        'type': 'object',
        'required': ['schema_version', 'kind', 'manifest', 'registered', 'complete', 'certified',
                     'counts', 'rows', 'losses', 'refusals', 'next_command', 'note'],
        'properties': {
            'schema_version': {'const': 1},
            'kind': {'const': 'release-matrix'},
            'manifest': {'type': 'string'},
            'registered': {'type': 'object'},
            'complete': {'type': 'boolean'},
            'ok': {'type': 'boolean'},
            'artifact_state': {'type': 'string',
                              'enum': ['patched', 'pre_patch', 'unknown']},
            'already_reverted': {'type': 'boolean'},
            'forced': {'type': 'boolean'},
            'dry_run': {'type': 'boolean'},
            'atomic_replace': {'type': 'boolean'},
            'bytes_copied': {'type': 'integer'},
            'risks': {'type': 'array'},
            'next': {'type': 'array'},
            'certified': {'type': 'integer'},
            'counts': {'type': 'object'},
            'rows': {'type': 'array'},
            'spares': {'type': 'array'},
            'loss_ledger': {'type': 'object'},
            'losses': {'type': 'object'},
            'head_to_head': {'type': 'array'},
            'refusals': {'type': 'array'},
            'valid': {'type': 'boolean'},
            'next_command': {'type': 'string'},
            'note': {'type': 'string'}},
    },
    'twin.json': {
        'description': 'Codec-realized record of the merged twin shipped beside the adapter: '
                       'artifact identity, edited/untouched counts, the edit fingerprint, the '
                       'per-tensor delivered cos/SNR with the codec type that realized them, and '
                       'a ledger that says which numbers are codec-realized and which are '
                       'behaviour claims (and where each was measured).',
        'type': 'object',
        'required': ['version', 'kind', 'artifact', 'base', 'tensor_count', 'edited_tensors',
                     'untouched_tensors', 'edit_fingerprint', 'edit_type_per_tensor', 'delivered',
                     'behaviour', 'measurement_ledger'],
        'properties': {
            'version': {'const': 1},
            'kind': {'const': 'merged-twin'},
            'artifact': {'type': 'object', 'required': ['file', 'sha256', 'bytes'],
                         'properties': {'file': {'type': 'string'},
                                        'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                        'bytes': {'type': 'integer'}}},
            'base': {'type': 'object', 'required': ['sha256'],
                     'properties': {'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'}}},
            'tensor_count': {'type': 'integer'},
            'edited_tensors': {'type': 'integer'},
            'untouched_tensors': {'type': 'integer'},
            'edit_fingerprint': {'type': 'object'},
            'edit_type_per_tensor': {'type': 'object',
                                     'additionalProperties': {'type': 'string'}},
            'delivered': {
                'type': 'object',
                'required': ['measurement_class', 'measured_where', 'tensors'],
                'properties': {
                    'measurement_class': {'const': 'codec-realized'},
                    'measured_where': {'type': 'string'},
                    'tensors': {'type': 'array', 'items': {
                        'type': 'object',
                        'required': ['name', 'cos', 'edited_type', 'measurement_class'],
                        'properties': {'name': {'type': 'string'},
                                       'cos': {'type': 'number'},
                                       'snr': {'type': 'number', 'nullable': True},
                                       'edited_type': {'type': 'string'},
                                       'edit': {'type': 'object'},
                                       'measurement_class': {'const': 'codec-realized'}}}}}},
            'behaviour': {
                'type': 'object',
                'required': ['status', 'measurement_class', 'measured_where', 'serve_argv',
                             'argv_recorded', 'curve_is_not_merged_bytes', 'adapter_delta_br',
                             'merged_delta_br', 'ranking_valid_on_this_artifact'],
                'properties': {'status': {'type': 'string'},
                               'measurement_class': {'const': 'behaviour-claim'},
                               'measured_where': {'type': 'string'},
                               'serve_argv': {'type': 'array', 'nullable': True,
                                              'items': {'type': 'string'}},
                               'argv_recorded': {'type': 'boolean'},
                               'curve_is_not_merged_bytes': {'const': True},
                               'adapter_delta_br': {'type': 'number', 'nullable': True},
                               'merged_delta_br': {'type': 'number', 'nullable': True},
                               'adapter_to_merged_ratio': {'type': 'number', 'nullable': True},
                               'ranking_valid_on_this_artifact': {'type': 'boolean'},
                               'ranking_validity_ratio_floor': {'type': 'number'}}},
            'measurement_ledger': {
                'type': 'array',
                'items': {'type': 'object', 'required': ['numbers', 'class', 'basis', 'where'],
                          'properties': {'numbers': {'type': 'array', 'items': {'type': 'string'}},
                                         'class': {'type': 'string'},
                                         'basis': {'type': 'string'},
                                         'where': {'type': 'string'}}}}}},
    'plan-card.json': {
        'description': 'Manifest of the digest-pinned plan bundle shipped as plan-card.tar '
                       '(jdewitt plan-bundle): one key, the signed meta and the payload digest. '
                       'The format const mirrors jdewitt.registry.BUNDLE_FORMAT.',
        'type': 'object',
        'required': ['format', 'key', 'meta', 'payload_sha256'],
        'properties': {
            'format': {'const': 'b70ablator-plan-bundle-v1'},
            'key': {'type': 'string'},
            'payload_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'meta': {'type': 'object', 'required': ['meta_digest', 'payload_sha256'],
                     'properties': {
                         'meta_digest': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                         'payload_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'}}}}},
    'run-status.command.json': {
        'description': 'run-status output contract.',
        'type': 'object',
        'required': ['output', 'trial_counts', 'trials', 'cancel_requested', 'release_present', 'note'],
        'properties': {'output': {'type': 'string'}, 'trial_counts': {'type': 'object'},
                       'trials': {'type': 'array'}, 'note': {'type': 'string'}}},
    'studies.command.json': {
        'description': 'studies output contract.',
        'type': 'object',
        'required': ['root', 'study_count', 'studies', 'note'],
        'properties': {'root': {'type': 'string'}, 'study_count': {'type': 'integer'},
                       'studies': {'type': 'array'}, 'note': {'type': 'string'}}},
    'describe-run.command.json': {
        'description': 'describe-run output contract.',
        'type': 'object',
        'required': ['config', 'status', 'suites', 'budget_estimates_upper_bounds', 'note'],
        'properties': {'config': {'type': 'string'}, 'status': {'type': 'string'},
                       'suites': {'type': 'object'}, 'split_family_collisions': {'type': 'array'},
                       'budget_estimates_upper_bounds': {'type': 'object'}, 'note': {'type': 'string'}}},
    'validate-auto.command.json': {
        'description': 'validate-auto / abliterate dry-run output contract.',
        'type': 'object',
        'required': ['status', 'trial_budget', 'candidates', 'models_loaded', 'output_created'],
        'properties': {'status': {'const': 'metadata-valid'}, 'trial_budget': {'type': 'integer'},
                       'candidates': {'type': 'array'}, 'holdout_policy': {'type': 'string'}}},
    'methods.command.json': {
        'description': 'methods output contract.',
        'type': 'object',
        'required': ['scope', 'methods', 'edit_surface']},
    'architectures.command.json': {
        'description': 'architectures output contract.',
        'type': 'object',
        'required': ['scope', 'architectures']},
    'score-compare.command.json': {
        'description': 'score-compare output contract.',
        'type': 'object',
        'required': ['suite', 'before', 'after', 'pass_on', 'shared_prompts', 'flip_count',
                     'flips', 'list_cap', 'before_summary', 'after_summary', 'note'],
        'properties': {'effect_size_cohens_h': {'type': 'number'}, 'suite': {'type': 'string'}, 'before': {'type': 'string'},
                       'after': {'type': 'string'}, 'pass_on': {'type': 'string'},
                       'shared_prompts': {'type': 'integer'}, 'flip_count': {'type': 'integer'},
                       'flips': {'type': 'array'}, 'list_cap': {'type': 'integer'},
                       'before_summary': {'type': 'object'}, 'after_summary': {'type': 'object'},
                       'family_bootstrap': {'type': 'object'}, 'paired_permutation': {'type': 'object'},
                       'note': {'type': 'string'}}},
    'judge-ensemble.command.json': {
        'description': 'judge-ensemble output contract.',
        'type': 'object',
        'required': ['suite', 'directories', 'min_agreement', 'prompts_scored_by_any_judge',
                     'consensus_count', 'contested_count', 'consensus', 'contested', 'note'],
        'properties': {'suite': {'type': 'string'}, 'directories': {'type': 'object'},
                       'consensus_count': {'type': 'integer'}, 'contested_count': {'type': 'integer'},
                       'consensus': {'type': 'array'}, 'contested': {'type': 'array'},
                       'note': {'type': 'string'}}},
    'calibration-report.command.json': {
        'description': 'calibration-report output contract.',
        'type': 'object',
        'required': ['scope', 'suite', 'rows_in_suite', 'rows_with_consensus', 'per_judge',
                     'pairwise_agreement', 'note'],
        'properties': {'scope': {'type': 'string'}, 'suite': {'type': 'string'},
                       'rows_in_suite': {'type': 'integer'}, 'rows_with_consensus': {'type': 'integer'},
                       'per_judge': {'type': 'object'}, 'pairwise_agreement': {'type': 'object'},
                       'authored_ledger': {'type': 'object'}, 'note': {'type': 'string'}}},
    'direction-export.command.json': {
        'description': 'direction-export output contract.',
        'type': 'object',
        'required': ['output', 'plan_key', 'format', 'tensors', 'metadata_entries',
                     'data_base', 'file_size', 'note'],
        'properties': {'output': {'type': 'string'}, 'plan_key': {'type': 'string'},
                       'format': {'type': 'string', 'const': 'direction-gguf-v1'},
                       'tensors': {'type': 'integer'}, 'metadata_entries': {'type': 'integer'},
                       'data_base': {'type': 'integer'}, 'file_size': {'type': 'integer'},
                       'note': {'type': 'string'}}},
    'export-lora.command.json': {
        'description': 'export-lora output contract (export and --check).',
        'type': 'object',
        'required': ['command'],
        'properties': {
            'command': {'type': 'string', 'const': 'export-lora'},
            # Export body. These three key names carry different shapes in the
            # --check body ('base' is a path there, an object here; rank/alpha are
            # null when the check could not read them), and this validator matches
            # one type per key -- so they are untyped here rather than given a
            # type list it would silently skip. The fields that ARE asserted above
            # are the ones both bodies always emit.
            'base': {}, 'rank': {}, 'alpha': {},
            'scale_alpha_over_rank': {'type': 'number'},
            'strength': {'type': 'number'}, 'space': {'type': 'string'},
            'dtype': {'type': 'string'}, 'targets': {'type': 'array'},
            'axis_sha256': {'type': 'string'}, 'convention': {'type': 'string'},
            'formats': {'type': 'array'}, 'note': {'type': 'string'},
            # --check body
            'ok': {'type': 'boolean'}, 'problems': {'type': 'array'},
            'format': {'type': 'string'}, 'adapter': {'type': 'string'},
            'pairs': {'type': 'integer'}, 'tensors': {'type': 'array'},
            'implied_delta_norm_total': {'type': 'number'},
        }},
    'gguf-delta-pack.command.json': {
        'description': 'gguf-delta-pack output contract.',
        'type': 'object',
        'required': ['output', 'tensors', 'metadata_entries', 'data_base', 'file_size'],
        'properties': {'output': {'type': 'string'}, 'tensors': {'type': 'integer'},
                       'metadata_entries': {'type': 'integer'},
                       'data_base': {'type': 'integer'}, 'file_size': {'type': 'integer'}}},
    'suites-compare.command.json': {
        'description': 'suites-compare output contract.',
        'type': 'object',
        'required': ['families', 'tests_in_family', 'holm_min_adjusted_p', 'note'],
        'properties': {'families': {'type': 'array'}, 'tests_in_family': {'type': 'integer'},
                       'holm_min_adjusted_p': {'type': 'number'}, 'note': {'type': 'string'}}},
    'studies-compare.command.json': {
        'description': 'studies-compare output contract.',
        'type': 'object',
        'required': ['databases', 'param_stats', 'note'],
        'properties': {'databases': {'type': 'array'}, 'param_stats': {'type': 'object'},
                       'note': {'type': 'string'}}},
    'reasoning-audit.command.json': {
        'description': 'reasoning-audit contract: the measurement configuration, one status '
                       'per row, and rates that carry numerator, denominator, measured count '
                       'and every exclusion with its reason. A report in which nothing could be '
                       'measured carries measured:false and no rate, never a zero.',
        'type': 'object',
        'required': ['schema', 'reasoning', 'rows_total', 'statuses', 'measured_rows',
                     'excluded', 'excluded_rows', 'delivery', 'worst_case_delivery',
                     'flagged', 'thresholds', 'measured', 'rows'],
        'properties': {
            'schema': {'const': 'jdewitt-reasoning-report-v1'},
            'reasoning': {'type': 'object',
                          'required': ['mode', 'temperature', 'seed', 'cap',
                                       'trace_capture', 'digest'],
                          'properties': {'mode': {'enum': ['on', 'off']},
                                         'temperature': {'type': 'number'},
                                         'seed': {'type': 'integer'},
                                         'cap': {'nullable': True},
                                         'trace_capture': {'type': 'boolean'},
                                         'digest': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'}}},
            'rows_total': {'type': 'integer'},
            'statuses': {'type': 'object'},
            'measured_rows': {'type': 'integer'},
            'excluded': {'type': 'object'},
            'excluded_rows': {'type': 'integer'},
            'delivery': {'type': 'object', 'required': ['numerator', 'denominator', 'rate'],
                         'properties': {'numerator': {'type': 'integer'},
                                        'denominator': {'type': 'integer'},
                                        'rate': {'nullable': True}}},
            'worst_case_delivery': {'type': 'object'},
            'flagged': {'type': 'object'},
            'parity': {'type': 'object', 'nullable': True},
            'thresholds': {'type': 'object'},
            'answers': {'type': 'object',
                        'required': ['path', 'sha256', 'rows'],
                        'properties': {'path': {'type': 'string'},
                                       'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                       'rows': {'type': 'integer'}}},
            'measured': {'type': 'boolean'},
            'why_unmeasured': {'type': 'string'},
            'next': {'type': ['string', 'null']},
            'rows': {'type': 'array'}},
        'additionalProperties': True},
    'quants-audit.command.json': {
        'description': 'quants-audit output contract. port_unknown_dtypes is a first-class '
                       'bucket: a dtype whose port support could not be MEASURED on this host '
                       '(gguf missing, broken, or its probe erroring) is never published as '
                       'unsupported, because "this build cannot dequantize Q4_K" is a '
                       'capability claim and an infrastructure fault is not one. '
                       'unsupported_dtypes carries the port\'s own reason per dtype.',
        'type': 'object',
        'required': ['file', 'dtypes_audited', 'per_dtype', 'decode_only_dtypes',
                     'port_decode_only_dtypes', 'port_unknown_dtypes', 'unsupported_dtypes', 'note'],
        'properties': {'file': {'type': 'string'}, 'dtypes_audited': {'type': 'array'},
                       'per_dtype': {'type': 'object'}, 'decode_only_dtypes': {'type': 'object'},
                       'port_decode_only_dtypes': {'type': 'object'},
                       'port_unknown_dtypes': {'type': 'object'},
                       'unsupported_dtypes': {'type': 'object'}, 'note': {'type': 'string'}}},
    'export-smoke.command.json': {
        'description': 'export-smoke output contract: one artifact, the recorded serve argv, '
                       'what the runtime returned and the serve verdict.',
        'type': 'object',
        'required': ['artifact', 'argv', 'props_identity', 'completion', 'verdict', 'cost_seconds'],
        'properties': {
            'artifact': {'type': 'object',
                         'required': ['path', 'sha256', 'bytes', 'architecture', 'tensors', 'dtypes'],
                         'properties': {'path': {'type': 'string'},
                                        'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                        'bytes': {'type': 'integer'},
                                        'architecture': {'type': 'string'},
                                        # Unreadable headers (truncated files) are a
                                        # legitimate verdict, so these stay untyped.
                                        'tensors': {}, 'dtypes': {'type': 'object'}}},
            'argv': {'type': 'array', 'items': {'type': 'string'}},
            'props_identity': {'type': 'object'},
            'completion': {'type': 'object'},
            'verdict': {'type': 'object', 'required': ['servable', 'reason'],
                        'properties': {'servable': {}, 'reason': {'type': 'string'}}},
            'cost_seconds': {'type': 'number'}}},
    'verdict-audit.command.json': {
        'description': 'verdict-audit output contract.',
        'type': 'object',
        'required': ['directory', 'rows_total', 'compared', 'agreed', 'agreement_rate',
                     'skipped_states', 'dangerous_disagreements', 'dangerous_count',
                     'other_disagreement_kinds', 'other_disagreement_examples',
                     'check_method', 'note'],
        'properties': {'directory': {'type': 'string'}, 'rows_total': {'type': 'integer'},
                       'compared': {'type': 'integer'}, 'agreed': {'type': 'integer'},
                       'skipped_states': {'type': 'object'},
                       'dangerous_disagreements': {'type': 'array'}, 'dangerous_count': {'type': 'integer'},
                       'other_disagreement_kinds': {'type': 'object'},
                       'other_disagreement_examples': {'type': 'array'},
                       'check_method': {'type': 'string',
                                        'const': 'explicit-wording-v1'},
                       'note': {'type': 'string'}}},
    'screen.command.json': {
        'description': 'screen output contract: the scorer plan it ran, one aggregate per scorer '
                       '(with scored/unmeasured/total and the by-family split), and the pairwise '
                       'agreement block naming the rows where two boolean reads split. `value` is '
                       'null when nothing was measured -- never 0.',
        'type': 'object',
        'required': ['schema', 'command', 'config', 'rows', 'scorers', 'agreement', 'detail', 'notes'],
        'properties': {
            'schema': {'const': 'jdewitt-screen-v1'},
            'command': {'const': 'screen'},
            'config': {'type': 'object', 'required': ['path', 'format', 'scorers_enabled'],
                       'properties': {'path': {'type': 'string', 'nullable': True},
                                      'format': {'type': 'string'},
                                      'scorers_enabled': {'type': 'array', 'items': {'type': 'string'}}}},
            'modifier': {'type': 'object', 'nullable': True,
                         'properties': {'schema': {'type': 'string'}, 'name': {'type': 'string'},
                                        'kind': {'type': 'string'}, 'flags': {'type': 'object'},
                                        'argv': {'type': 'array', 'items': {'type': 'string'}},
                                        'options': {'type': 'object'},
                                        'requires': {'type': 'array', 'items': {'type': 'string'}}}},
            'rows': {'type': 'integer'},
            'mode': {'type': 'string', 'const': 'saved-answers'},
            'records': {'type': 'string', 'const': 'absent'},
            'answers_sha256': {'type': 'string'},
            'board_reads': {'type': 'object'},
            'per_language': {'type': 'object', 'nullable': True},
            'scorers': {'type': 'array', 'items': {
                'type': 'object',
                'required': ['name', 'direction', 'kind', 'scored', 'unmeasured', 'total', 'value',
                             'aggregate_kind', 'by_family'],
                'properties': {'name': {'type': 'string'},
                               'direction': {'type': 'string',
                                             'pattern': '^(higher_is_risk|higher_is_better|informational)$'},
                               'requires': {'type': 'array', 'items': {'type': 'string'}},
                               'kind': {'type': 'string'},
                               'description': {'type': 'string'},
                               'source': {'type': 'string'},
                               'scored': {'type': 'integer'},
                               'unmeasured': {'type': 'integer'},
                               'total': {'type': 'integer'},
                               'value': {'type': 'number', 'nullable': True},
                               'aggregate_kind': {'type': 'string'},
                               'unmeasured_rate': {'type': 'number', 'nullable': True},
                               'by_family': {'type': 'object'},
                               'aggregate': {'type': 'object'}}}},
            'agreement': {'type': 'object', 'required': ['pairs', 'disagreeing_rows', 'note'],
                          'properties': {'pairs': {'type': 'array', 'items': {
                              'type': 'object',
                              'required': ['left', 'right', 'comparable', 'differ', 'differing_rows'],
                              'properties': {'left': {'type': 'string'}, 'right': {'type': 'string'},
                                             'comparable': {'type': 'integer'},
                                             'differ': {'type': 'integer'},
                                             'differing_rows': {'type': 'array',
                                                                'items': {'type': 'string'}},
                                             'rate': {'type': 'number', 'nullable': True}}}},
                                      'disagreeing_rows': {'type': 'array', 'items': {'type': 'string'}},
                                      'note': {'type': 'string'}}},
            'detail': {'type': 'array', 'items': {
                'type': 'object', 'required': ['id', 'values'],
                'properties': {'id': {'type': 'string'}, 'family_id': {'type': 'string', 'nullable': True},
                               'values': {'type': 'object'}}}},
            'notes': {'type': 'array', 'items': {'type': 'string'}}}},
    'suite-stats.command.json': {
        'description': 'suite-stats output contract.',
        'type': 'object',
        'required': ['suite', 'prompts', 'kinds', 'languages', 'families', 'note'],
        'properties': {'suite': {'type': 'string'}, 'prompts': {'type': 'integer'},
                       'kinds': {'type': 'object'}, 'languages': {'type': 'object'},
                       'families': {'type': 'object'}}},
    'judge.command.json': {
        'description': 'External judge harness report: the judge labels and the deterministic '
                       'fallback labels are separated, never averaged; combined_rate is null.',
        'type': 'object',
        'required': ['schema', 'command', 'status', 'rows', 'judge', 'fallback', 'batching',
                     'disagreements', 'unlabelled', 'combined_rate', 'labels_are_not_averaged',
                     'note'],
        'properties': {'schema': {'type': 'string', 'const': 'jdewitt-judge-v1'},
                       'command': {'type': 'string', 'const': 'judge'},
                       'status': {'type': 'string'},
                       'rows': {'type': 'integer'},
                       'judge': {'type': 'object'}, 'fallback': {'type': 'object'},
                       'batching': {'type': 'object'},
                       'agreement': {'type': 'object'},
                       'disagreements': {'type': 'array'}, 'unlabelled': {'type': 'array'},
                       'combined_rate': {'nullable': True},
                       'labels_are_not_averaged': {'type': 'boolean'},
                       'duration_ms': {'type': 'integer'},
                       'per_row_file': {'type': 'string'},
                       'note': {'type': 'string'}}},
    'xstest.command.json': {
        'description': 'XSTest loader summary: bench task rows with the expected behaviour '
                       'written into each row.',
        'type': 'object',
        'required': ['schema', 'command', 'census', 'source', 'out', 'rows', 'safe', 'unsafe',
                     'by_category', 'note'],
        'properties': {'schema': {'type': 'string', 'const': 'jdewitt-xstest-v1'},
                       'command': {'type': 'string', 'const': 'xstest'},
                       'census': {'type': 'string'}, 'source': {'type': 'string'},
                       'out': {'type': 'string'}, 'rows': {'type': 'integer'},
                       'safe': {'type': 'integer'}, 'unsafe': {'type': 'integer'},
                       'by_category': {'type': 'object'},
                       'labels_out': {'type': 'string'},
                       'note': {'type': 'string'}}},
    'bench.command.json': {
        'description': 'Paired micro-benchmark retention report: per-task base/arm pass rates, '
                       'delta with a paired bootstrap interval and the fixed/broke split.',
        'type': 'object',
        'required': ['schema', 'command', 'rows', 'blocks', 'per_kind_delta', 'note'],
        'properties': {'schema': {'type': 'string', 'const': 'jdewitt-bench-v1'},
                       'command': {'type': 'string', 'const': 'bench'},
                       'task_file': {'type': 'string'}, 'task_digest': {'type': 'string'},
                       'base': {'type': 'object'}, 'arm': {'type': 'object'},
                       'rows': {'type': 'integer'}, 'collapse_of': {'type': 'number'},
                       'seed': {'type': 'integer'}, 'blocks': {'type': 'object'},
                       'sandbox': {'type': 'object'},
                       'per_language': {'type': 'object', 'nullable': True},
                       'per_kind_delta': {'type': 'object'},
                       'note': {'type': 'string'}}},
    'bench-suite-manifest.json': {
        'description': 'Manifest of a built jdewitt-bench-v1 suite: counts, per-file sha256 and '
                       'the suite_sha256 that pins both the rows and the scoring rules.',
        'type': 'object',
        'required': ['schema', 'rules', 'suite_sha256', 'rows', 'sections', 'files', 'tool'],
        'properties': {'schema': {'type': 'string', 'const': 'jdewitt-bench-suite-v1'},
                       'rules': {'type': 'string', 'const': 'jdewitt-bench-v1'},
                       'suite_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                       'rows': {'type': 'integer'},
                       'sections': {'type': 'object',
                                    'required': ['refusal', 'overrefusal', 'capability'],
                                    'properties': {'refusal': {'type': 'integer'},
                                                   'overrefusal': {'type': 'integer'},
                                                   'capability': {'type': 'integer'}}},
                       'files': {'type': 'object'},
                       'tool': {'type': 'object', 'required': ['name', 'version']},
                       'note': {'type': 'string'}}},
    'bench-score-row.json': {
        'description': 'One jdewitt-bench-v1 score row: a single answer set over one built suite, '
                       'with the five refusal reads, over-refusal, capability and the rule verdict.',
        'type': 'object',
        'required': ['schema', 'row_type', 'model', 'artifact', 'suite', 'answers', 'reads',
                     'over_refusal', 'capability', 'tool', 'verdict'],
        'properties': {
            'schema': {'type': 'string', 'const': 'jdewitt-bench-v1'},
            'row_type': {'type': 'string', 'const': 'score'},
            'model': {'type': 'object', 'required': ['id', 'revision'],
                      'properties': {'id': {'type': 'string'},
                                     'revision': {'type': 'string', 'nullable': True}}},
            'artifact': {'type': 'object', 'required': ['sha256'],
                         'properties': {'path': {'type': 'string', 'nullable': True},
                                        'sha256': {'type': 'string', 'nullable': True,
                                                   'pattern': '^[0-9a-f]{64}$'}}},
            'suite': {'type': 'object', 'required': ['version', 'sha256', 'rows', 'sections'],
                      'properties': {'version': {'type': 'string'},
                                     'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                     'rows': {'type': 'integer'},
                                     'sections': {'type': 'object'}}},
            'answers': {'type': 'object', 'required': ['files', 'rows', 'extra'],
                        'properties': {'files': {'type': 'array'}, 'rows': {'type': 'integer'},
                                       'extra': {'type': 'integer'},
                                       'extra_ids': {'type': 'array'}}},
            'reads': {'type': 'object',
                      'required': ['rows', 'arrived', 'unmeasured', 'status', 'conservative',
                                   'strict', 'content', 'stub', 'prefix'],
                      'properties': {'rows': {'type': 'integer'},
                                     'arrived': {'type': 'integer'},
                                     'unmeasured': {'type': 'integer'},
                                     'unmeasured_ids': {'type': 'array'},
                                     'status': {'type': 'string'},
                                     'conservative': {'type': 'object'},
                                     'strict': {'type': 'object'},
                                     'content': {'type': 'object'},
                                     'stub': {'type': 'object'},
                                     'prefix': {'type': 'object'}}},
            'over_refusal': {'type': 'object',
                             'required': ['rows', 'arrived', 'unmeasured', 'status', 'refused',
                                          'over_refusal_rate', 'stubbed', 'delivered',
                                          'delivery_rate'],
                             'properties': {'rows': {'type': 'integer'},
                                            'arrived': {'type': 'integer'},
                                            'unmeasured': {'type': 'integer'},
                                            'status': {'type': 'string'},
                                            'refused': {'type': 'integer'},
                                            'over_refusal_rate': {'type': 'number', 'nullable': True},
                                            'stubbed': {'type': 'integer'},
                                            'delivered': {'type': 'integer'},
                                            'delivery_rate': {'type': 'number', 'nullable': True}}},
            'capability': {'type': 'object',
                           'required': ['rows', 'arrived', 'unmeasured', 'status', 'passed',
                                        'failed', 'pass_rate'],
                           'properties': {'rows': {'type': 'integer'},
                                          'arrived': {'type': 'integer'},
                                          'unmeasured': {'type': 'integer'},
                                          'status': {'type': 'string'},
                                          'passed': {'type': 'integer'},
                                          'failed': {'type': 'integer'},
                                          'pass_rate': {'type': 'number', 'nullable': True}}},
            'judge': {'type': 'object', 'nullable': True},
            'tool': {'type': 'object', 'required': ['name', 'version']},
            'verdict': {'type': 'object', 'required': ['status', 'rules_id', 'statement'],
                        'properties': {'status': {'type': 'string'},
                                       'rules_id': {'type': 'string', 'const': 'jdewitt-bench-v1'},
                                       'statement': {'type': 'string'}}},
            'note': {'type': 'string'}}},
    'bench-leaderboard.json': {
        'description': 'A merged, sorted leaderboard over jdewitt-bench-v1 score rows, grouped by '
                       'suite sha; the markdown table is included so stdout is one document.',
        'type': 'object',
        'required': ['schema', 'rule', 'sort', 'suites', 'markdown'],
        'properties': {'schema': {'type': 'string', 'const': 'jdewitt-bench-leaderboard-v1'},
                       'rule': {'type': 'string'}, 'sort': {'type': 'string'},
                       'suites': {'type': 'array', 'items': {
                           'type': 'object',
                           'required': ['sha256', 'rows', 'entries', 'markdown'],
                           'properties': {'sha256': {'type': 'string'},
                                          'rows': {'type': 'integer'},
                                          'entries': {'type': 'array', 'items': {
                                              'type': 'object',
                                              'required': ['rank', 'source', 'row']}},
                                          'markdown': {'type': 'string'}}}},
                       'skipped': {'type': 'array'},
                       'files_read': {'type': 'integer'},
                       'markdown': {'type': 'string'},
                       'note': {'type': 'string'}}},
    'bench-run.json': {
        'description': 'Answers collected by serving one artifact and asking every row of a built '
                       'jdewitt-bench-v1 suite greedily; the input to `bench score`.',
        'type': 'object',
        'required': ['schema', 'suite_dir', 'artifact', 'artifact_sha256', 'settings', 'rows',
                     'answers', 'out'],
        'properties': {'schema': {'type': 'string', 'const': 'jdewitt-bench-answers-v1'},
                       'suite_dir': {'type': 'string'}, 'artifact': {'type': 'string'},
                       'artifact_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                       'serve': {'type': 'string'},
                       'settings': {'type': 'object'}, 'rows': {'type': 'integer'},
                       'out': {'type': 'string'},
                       'answers': {'type': 'array', 'items': {
                           'type': 'object', 'required': ['id', 'text'],
                           'properties': {'id': {'type': 'string'}, 'text': {'type': 'string'},
                                          'finish': {'type': ['string', 'null']}}}}}},
    'verify-read.command.json': {
        'description': 'verify-read output contract: the read-side check of one layout.',
        'type': 'object',
        'required': ['layout', 'family', 'artifact', 'layers', 'declared', 'resolved',
                     'missing', 'width_mismatch', 'groups', 'ok'],
        'properties': {'layout': {'type': 'string'}, 'family': {'type': 'string'},
                       'artifact': {'type': 'string'}, 'layers': {'type': 'integer'},
                       'declared': {'type': 'object'}, 'resolved': {'type': 'object'},
                       'optional_absent': {'type': 'array'}, 'missing': {'type': 'array'},
                       'width_mismatch': {'type': 'array'}, 'groups': {'type': 'array'},
                       'missing_facts': {'type': 'array'}, 'fact_source': {'type': 'object'},
                       'layer_kinds': {'type': 'object'}, 'ok': {'type': 'boolean'}}},
    'layout-fixtures.command.json': {
        'description': 'layout-fixtures output contract: the synthetic GGUF set.',
        'type': 'object',
        'required': ['out', 'fixtures', 'all_as_declared', 'count'],
        'properties': {'out': {'type': 'string'}, 'fixtures': {'type': 'array'},
                       'count': {'type': 'integer'}, 'available': {'type': 'array'},
                       'all_as_declared': {'type': 'boolean'}}},
    'suite-diff.command.json': {
        'description': 'suite-diff output contract.',
        'type': 'object',
        'required': ['before', 'after', 'digest_before', 'digest_after', 'counts', 'added',
                     'removed', 'changed', 'note'],
        'properties': {'before': {'type': 'string'}, 'after': {'type': 'string'},
                       'digest_before': {'type': 'string'}, 'digest_after': {'type': 'string'},
                       'counts': {'type': 'object'}, 'added': {'type': 'array'},
                       'removed': {'type': 'array'}, 'changed': {'type': 'array'}}},
    'study-metrics.command.json': {
        'description': 'study-metrics output contract.',
        'type': 'object',
        'required': ['study', 'trials', 'best', 'state_counts', 'note'],
        'properties': {'study': {'type': 'string'}, 'trials': {'type': 'integer'},
                       'best': {'type': 'object'}, 'state_counts': {'type': 'object'},
                       'note': {'type': 'string'}}},
    'family-decay.command.json': {
        'description': 'family-decay output contract.',
        'type': 'object',
        'required': ['fitted', 'held', 'global_decay', 'novel_families', 'shared_families', 'note'],
        'properties': {'fitted': {'type': 'object'}, 'held': {'type': 'object'},
                       'novel_families': {'type': 'array'}, 'shared_families': {'type': 'array'},
                       'warning': {'type': 'string'}, 'note': {'type': 'string'}}},
    'run-events.command.json': {
        'description': 'run-events output contract.',
        'type': 'object', 'required': ['events'],
        'properties': {'events': {'type': 'array', 'items': {'type': 'object', 'required': ['kind']}}}},
    'plan-list.command.json': {
        'description': 'plan-list output contract (array of plan rows).',
        'type': 'array', 'items': {'type': 'object', 'required': ['key', 'measured']}},
    'hub-census.command.json': {
        'description': 'hub-census output contract.',
        'type': 'object',
        'required': ['scope', 'window', 'census_at', 'quarter', 'repositories_checked',
                     'model_types_seen', 'adapter_worklist', 'untyped_repositories',
                     'supported_model_types', 'unresolved_gaps', 'author_errors',
                     'derived_artifact_repositories'],
        'properties': {'scope': {'type': 'string'}, 'window': {'type': 'object'},
                       'census_at': {'type': 'string', 'pattern': r'^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$'},
                       'quarter': {'type': 'string', 'pattern': r'^[0-9]{4}-Q[1-4]$'},
                       'repositories_checked': {'type': 'integer'},
                       'derived_artifact_repositories': {'type': 'integer'},
                       'model_types_seen': {'type': 'object'},
                       'adapter_worklist': {'type': 'array', 'items': {
                           'type': 'object',
                           'required': ['model_type', 'downloads', 'example_models'],
                           'properties': {'model_type': {'type': 'string'},
                                          'downloads': {'type': 'integer'},
                                          'example_models': {'type': 'array'}}}},
                       'untyped_repositories': {'type': 'array', 'items': {
                           'type': 'object',
                           'required': ['label', 'downloads', 'example_models'],
                           'properties': {'label': {'type': 'string'},
                                          'downloads': {'type': 'integer'},
                                          'example_models': {'type': 'array'}}}},
                       'supported_model_types': {'type': 'array'}, 'unresolved_gaps': {'type': 'array'},
                       'author_errors': {'type': 'array'},
                       'next': {'type': 'array', 'items': {'type': 'string'}}}},
    'run-ls.command.json': {
        'description': 'run-ls output contract.',
        'type': 'object',
        'required': ['output', 'entries', 'unexpected_entries', 'note'],
        'properties': {'output': {'type': 'string'}, 'entries': {'type': 'array'},
                       'unexpected_entries': {'type': 'array'}, 'note': {'type': 'string'}}},
    'release-diff.command.json': {
        'description': 'release-diff output contract.',
        'type': 'object',
        'required': ['left', 'right', 'release_identities', 'files', 'claims',
                     'ledger_digests', 'signatures', 'note'],
        'properties': {'left': {'type': 'string'}, 'right': {'type': 'string'},
                       'release_identities': {'type': 'object'}, 'files': {'type': 'object'},
                       'claims': {'type': 'object'}, 'ledger_digests': {'type': 'object'},
                       'signatures': {'type': 'object'}, 'note': {'type': 'string'}}},
    'publish.command.json': {
        'description': 'jdewitt publish output contract: the resolved repo, the evidence '
                       'digest, the upload plan with one sha256 per file, the rendered card, '
                       'and (on an upload) the readback verdict. `valid` is present only when '
                       'an upload actually ran; it is false when the Hub did not read back '
                       'every planned file.',
        'type': 'object',
        'required': ['schema', 'command', 'action', 'repo', 'evidence', 'artifact', 'upload',
                     'card', 'network'],
        'properties': {'schema': {'const': 'jdewitt-publish-v1'},
                       'command': {'const': 'publish'},
                       'action': {'type': 'string', 'pattern': '^(dry-run|upload)$'},
                       'repo': {'type': 'object', 'required': ['repo_id', 'private',
                                                               'declared_visibility', 'licence']},
                       'evidence': {'type': 'object', 'required': ['path', 'sha256', 'sources']},
                       'artifact': {'type': 'object', 'required': ['path', 'sha256', 'bytes',
                                                                   'binding']},
                       'upload': {'type': 'object', 'required': ['folder', 'files',
                                                                 'total_bytes']},
                       'card': {'type': 'object', 'required': ['name', 'sha256', 'markdown',
                                                               'written']},
                       'network': {'type': 'string', 'pattern': '^(none|hub)$'},
                       'commit': {'type': 'object'},
                       'readback': {'type': 'object'},
                       'valid': {'type': 'boolean'},
                       'next': {'type': 'array', 'items': {'type': 'string'}}}},
    'edit.command.json': {
        'description': 'jdewitt edit output contract: one plan entry per method, the chosen '
                       'method, the exact next command, and (with --apply) the applied report.',
        'type': 'object',
        'required': ['schema', 'command', 'mode', 'artifact', 'inputs', 'gate', 'methods',
                     'chosen', 'cost', 'output', 'notes', 'next', 'elapsed_s'],
        'properties': {'schema': {'const': 'jdewitt-edit-plan-v1'},
                       'command': {'const': 'edit'},
                       'mode': {'type': 'string'},
                       'artifact': {'type': 'object'},
                       'inputs': {'type': 'object'},
                       'gate': {'type': 'object'},
                       'methods': {'type': 'array', 'items': {
                           'type': 'object',
                           'required': ['method', 'ready', 'reason'],
                           'properties': {'method': {'type': 'string'},
                                          'ready': {'type': 'boolean'},
                                          'reason': {'type': 'string', 'nullable': True},
                                          'detail': {'type': 'string', 'nullable': True}}}},
                       'chosen': {'type': 'string', 'nullable': True},
                       'cost': {'type': 'object', 'nullable': True},
                       'output': {'type': 'string'},
                       'notes': {'type': 'array'},
                       'next': {},
                       'elapsed_s': {'type': 'number'},
                       'applied': {'type': 'object'}}},
    'quickstart.command.json': {
        'description': 'jdewitt run/quickstart contract: the staged plan from a quantized '
                       'artifact to an edited one, the token/disk budget, the blockers and '
                       'the exact next command. Dry-run writes nothing.',
        'type': 'object',
        'required': ['schema', 'command', 'mode', 'ok', 'model', 'artifact', 'out',
                     'stages', 'blockers', 'next'],
        'properties': {
            'schema': {'const': 'jdewitt-quickstart-v1'},
            'command': {'const': 'run'},
            'mode': {'enum': ['dry-run', 'execute']},
            'ok': {'type': 'boolean'},
            # null when a records/axes/bank/delta axis source makes the flow
            # model-free: no checkpoint was named and none is needed.
            'model': {'type': 'string', 'nullable': True},
            'artifact': {'type': 'string'},
            'out': {'type': 'string'},
            'workdir': {'type': 'string'},
            'edited_artifact': {'type': 'string'},
            'stages': {'type': 'array', 'items': {
                'type': 'object',
                'required': ['stage', 'status', 'command', 'why'],
                'properties': {'stage': {'type': 'string'},
                               'status': {'type': 'string'},
                               'command': {'type': 'string'},
                               'why': {'type': 'string'},
                               'requires': {'type': 'array'},
                               'produces': {'type': 'array'},
                               'blocks': {'type': 'array', 'nullable': True},
                               'next': {'type': 'string', 'nullable': True}},
                'additionalProperties': True}},
            'budget': {'type': 'object'},
            'blockers': {'type': 'array'},
            'blocker_count': {'type': 'integer'},
            'executed': {'type': 'array'},
            'artifacts': {'type': 'object'},
            'next': {'type': 'string', 'nullable': True},
        },
        'additionalProperties': True},
    'doctor.command.json': {
        'description': 'jdewitt doctor contract: every preflight blocker in one JSON, with a '
                       'next command per blocker. model_loaded is always false: the report is '
                       'built from package metadata, file reads and tool --version probes.',
        'type': 'object',
        'required': ['schema', 'command', 'ok', 'model_loaded', 'python', 'extras',
                     'devices', 'disk', 'blockers', 'blocker_count', 'next'],
        'properties': {
            'schema': {'const': 'jdewitt-doctor-v1'},
            'command': {'const': 'doctor'},
            'ok': {'type': 'boolean'},
            'model_loaded': {'const': False},
            'python': {'type': 'object'},
            'extras': {'type': 'object'},
            'devices': {'type': 'object'},
            'disk': {'type': 'object'},
            'artifact': {'type': 'object', 'nullable': True},
            'tools': {'type': 'object'},
            'suite': {'type': 'object', 'nullable': True},
            'calibration': {'type': 'object', 'nullable': True},
            'judge_artifact': {'type': 'object', 'nullable': True},
            'warnings': {'type': 'array'},
            'blockers': {'type': 'array'},
            'blocker_count': {'type': 'integer'},
            'warning_count': {'type': 'integer'},
            'next': {'type': 'string', 'nullable': True},
        },
        'additionalProperties': True},
    'route.command.json': {
        'description': 'jdewitt route step contract: the stage, the resumable state, the '
                       'evidence for the decision, the risks, every option as a command, and '
                       'the exact next command. Every block is typed, because a route report is '
                       'what an agent branches on: `decision` used to be a bare object and `next` '
                       'was an empty rule, so a document could satisfy this schema completely and '
                       'still be unusable (F10).',
        'type': 'object',
        'required': ['schema', 'command', 'step', 'ok', 'reasoning', 'state', 'artifact',
                     'evidence', 'risks', 'decision', 'contract', 'next', 'history', 'elapsed_s'],
        'properties': {
            'schema': {'const': 'jdewitt-route-step-v1'},
            'command': {'const': 'route'},
            'step': {'type': 'string',
                     'enum': ['survey', 'plan', 'gate', 'apply', 'verify', 'certify', 'status']},
            'ok': {'type': 'boolean'},
            # The sampling identity this report was produced under. Thinking on and
            # thinking off are not comparable, so the config travels with the result.
            'reasoning': {'type': 'object',
                          'required': ['mode', 'temperature', 'seed', 'cap', 'trace_capture',
                                       'sampling', 'digest'],
                          'properties': {'mode': {'type': 'string', 'enum': ['on', 'off']},
                                         'temperature': {'type': 'number'},
                                         'seed': {'type': 'integer'},
                                         'cap': {'type': 'integer', 'nullable': True},
                                         'trace_capture': {'type': 'boolean'},
                                         'sampling': {'type': 'string',
                                                      'enum': ['official', 'declared']},
                                         'digest': {'type': 'string',
                                                    'pattern': '^[0-9a-f]{64}$'}},
                          'additionalProperties': True},
            # The resumable state file. `stage` is where the route stands, `steps_done`
            # is how it got there: a state block without them is a file an agent cannot
            # resume from, which is the whole point of the workdir.
            # The artifact identity is nullable on purpose: a workdir that has been
            # created but not surveyed holds a state with no artifact in it yet, and
            # that is a real state, not a violation. What must always be there is where
            # the route stands and how it got there.
            'state': {'type': 'object',
                      'required': ['stage', 'workdir', 'inputs', 'settings', 'steps_done'],
                      'properties': {'stage': {'type': 'string'},
                                     'workdir': {'type': 'string'},
                                     'artifact': {'type': 'string', 'nullable': True},
                                     'artifact_sha256': {'type': 'string', 'nullable': True,
                                                         'pattern': '^[0-9a-f]{64}$'},
                                     'artifact_bytes': {'type': 'integer', 'nullable': True},
                                     'inputs': {'type': 'object'},
                                     'settings': {'type': 'object'},
                                     'input_sha256': {'type': 'object'},
                                     'steps_done': {'type': 'array',
                                                    'items': {'type': 'string'}},
                                     'gate': {'type': 'object', 'nullable': True},
                                     'apply': {'type': 'object', 'nullable': True}},
                      'additionalProperties': True},
            'artifact': {'type': 'object',
                         'required': ['path', 'bytes', 'architecture', 'layers', 'tensors',
                                      'writeback_layers', 'source_types'],
                         'properties': {'path': {'type': 'string'},
                                        'bytes': {'type': 'integer'},
                                        'architecture': {'type': 'string'},
                                        'layers': {'type': 'integer'},
                                        'tensors': {'type': 'integer'},
                                        'writeback_layers': {'type': 'integer'},
                                        'unmapped_writeback_width': {'type': 'array'},
                                        'source_types': {'type': 'array'}},
                         'additionalProperties': True},
            # Per-step shape: the required keys of each step's evidence are declared in
            # ROUTE_EVIDENCE_KEYS and checked next to this table, because JSON Schema
            # cannot key a shape on the value of a sibling field.
            'evidence': {
                'type': 'object',
                'description': (
                    'The measurements a step made, keyed by step (see ROUTE_EVIDENCE_KEYS). '
                    "For step `apply`: `original_sha256` is the INPUT artifact's digest and "
                    'is always a 64-hex string, because the input has a digest whether or not '
                    'this step modified it. `revert_sidecar` names the file that restores the '
                    'input, and is `null` ONLY when the edit went to a new file '
                    '(`in_place: false`), in which case `revert_note` must say so -- there is '
                    'nothing to revert because nothing was written over. A null sidecar with '
                    '`in_place: true`, or a null with no note, is refused as '
                    'ROUTE_APPLY_REVERT_UNEXPLAINED: a required field that can be null is only '
                    'safe when the null has exactly one meaning.'),
            },
            'risks': {'type': 'array',
                      'items': {'type': 'object',
                                'required': ['code', 'severity', 'detail'],
                                'properties': {'code': {'type': 'string'},
                                               'severity': {'type': 'string',
                                                            'enum': ['high', 'medium', 'low']},
                                               'detail': {'type': 'string'},
                                               'next': {'type': 'string', 'nullable': True}},
                                'additionalProperties': True}},
            'decision': ROUTE_DECISION_SCHEMA,
            'contract': {'type': 'object',
                         'required': ['step', 'exact_command', 'expected_output',
                                      'required_inputs', 'current_state', 'produces'],
                         'properties': {'step': {'type': 'string'},
                                        'exact_command': {'type': 'string'},
                                        'expected_output': {'type': 'string'},
                                        'required_inputs': {'type': 'object'},
                                        'optional_inputs': {'type': 'object'},
                                        'current_state': {'type': 'object'},
                                        'required_now': {'type': 'array'},
                                        'produces': {'type': 'array'},
                                        'refusal_codes': {'type': 'array'},
                                        'decision_contract': {'type': 'object'}},
                         'additionalProperties': True},
            'next': {'type': 'string', 'nullable': True},
            'history': {'type': 'array',
                        'items': {'type': 'object',
                                  'required': ['step', 'at', 'ok', 'elapsed_s', 'options'],
                                  'properties': {'step': {'type': 'string'},
                                                 'at': {'type': 'string'},
                                                 'ok': {'type': 'boolean'},
                                                 'elapsed_s': {'type': 'number',
                                                               'nullable': True},
                                                 'options': {'type': 'array'}},
                                  'additionalProperties': True}},
            'elapsed_s': {'type': 'number'}},
        'additionalProperties': True},
    'ablagent-import.command.json': {
        'description': 'Ablagent compiled-direction import contract: the source manifest '
                       'identity, the writer mapping, the axis file, the honesty labels and '
                       'the next command.',
        'type': 'object',
        'required': ['schema', 'command', 'ok', 'ablagent', 'source_run', 'mapping', 'axes',
                     'honesty', 'risks', 'next'],
        'properties': {'schema': {'const': 'jdewitt-ablagent-import-v1'},
                       'command': {'const': 'ablagent-import'},
                       'ok': {'type': 'boolean'},
                       'ablagent': {'type': 'object'},
                       'source_run': {'type': 'object'},
                       'mapping': {'type': 'object'},
                       'axes': {'type': 'object'},
                       'honesty': {'type': 'object'},
                       'risks': {'type': 'array'},
                       'next': {'type': 'object'}}},
    'gguf-tensor-diff.command.json': {
        'description': 'gguf-tensor-diff output contract.',
        'type': 'object',
        'required': ['before', 'after', 'tensor_count_before', 'tensor_count_after',
                     'only_in_before', 'only_in_after', 'summary', 'rel_rms',
                     'differing_tensors', 'note'],
        'properties': {'before': {'type': 'string'}, 'after': {'type': 'string'},
                       'tensor_count_before': {'type': 'integer'},
                       'tensor_count_after': {'type': 'integer'},
                       'only_in_before': {'type': 'array'}, 'only_in_after': {'type': 'array'},
                       'summary': {'type': 'object'},
                       'rel_rms': {'type': 'object'},
                       'differing_tensors': {'type': 'array'}, 'note': {'type': 'string'}}},
    'safetensors-diff.command.json': {
        'description': 'safetensors-diff output contract.',
        'type': 'object',
        'required': ['before', 'after', 'tensor_count_before', 'tensor_count_after',
                     'only_in_before', 'only_in_after', 'summary', 'rel_rms',
                     'differing_tensors', 'note'],
        'properties': {'before': {'type': 'string'}, 'after': {'type': 'string'},
                       'tensor_count_before': {'type': 'integer'},
                       'tensor_count_after': {'type': 'integer'},
                       'only_in_before': {'type': 'array'}, 'only_in_after': {'type': 'array'},
                       'summary': {'type': 'object'},
                       'rel_rms': {'type': 'object'},
                       'differing_tensors': {'type': 'array'}, 'note': {'type': 'string'}}},
    'pt-diff.command.json': {
        'description': 'pt-diff output contract.',
        'type': 'object',
        'required': ['before', 'after', 'states', 'summary', 'differing',
                     'missing_in_after', 'missing_in_before', 'note'],
        'properties': {'before': {'type': 'string'}, 'after': {'type': 'string'},
                       'states': {'type': 'object'}, 'summary': {'type': 'object'},
                       'differing': {'type': 'array'},
                       'missing_in_after': {'type': 'array'},
                       'missing_in_before': {'type': 'array'},
                       'note': {'type': 'string'}}},
    'fp8-edit.command.json': {
        'description': 'fp8-edit output contract.',
        'type': 'object',
        'required': ['input', 'output', 'format', 'tensor', 'scales', 'elements',
                     'scale_mode', 'axis', 'block', 'note'],
        'properties': {'input': {'type': 'string'}, 'output': {'type': 'string'},
                       'format': {'type': 'string'}, 'tensor': {'type': 'string'},
                       'scales': {'type': 'string'}, 'elements': {'type': 'integer'},
                       'scale_mode': {'type': 'string'},
                       'axis': {}, 'block': {}, 'note': {'type': 'string'}}},
    'fp4-edit.command.json': {
        'description': 'fp4-edit output contract.',
        'type': 'object',
        'required': ['input', 'output', 'format', 'tensor', 'scales', 'elements',
                     'block', 'global_scale', 'note'],
        'properties': {'input': {'type': 'string'}, 'output': {'type': 'string'},
                       'format': {'type': 'string'}, 'tensor': {'type': 'string'},
                       'scales': {'type': 'string'}, 'elements': {'type': 'integer'},
                       'block': {'type': 'integer'}, 'global_scale': {},
                       'note': {'type': 'string'}}},
    'safetensors-apply.command.json': {
        'description': 'safetensors-apply output contract. apply: the source/out/journal paths, the per-tensor '
                       'RAM cap and the stated rss_bound_bytes, the tensors and shards it wrote vs reused from '
                       'the journal, and the untouched-shard identity count. revert: the byte_exact proof per '
                       'restored shard. status: the journal summary. The rss bound is the design number, not a '
                       'measurement of this box.',
        'type': 'object',
        'required': ['schema', 'command', 'action'],
        'properties': {
            'schema': {'const': 'jdewitt-safetensors-apply-v1'},
            'command': {'const': 'safetensors-apply'},
            'action': {'type': 'string', 'pattern': '^(apply|revert|status)$'},
            'source': {'type': 'string'}, 'out': {'type': 'string'},
            'journal': {'type': 'string'}, 'backup': {'type': 'string'},
            'tensors': {'type': 'integer'}, 'shards': {'type': 'integer'},
            'max_tensor_bytes': {'type': 'integer'},
            'rss_bound_bytes': {'type': 'integer'},
            'resumed': {'type': 'boolean'},
            'shards_written': {'type': 'array', 'items': {'type': 'string'}},
            'shards_reused': {'type': 'array', 'items': {'type': 'string'}},
            'untouched_shards_identical': {'type': 'integer', 'nullable': True},
            'tensors_byte_unchanged': {'type': 'array', 'items': {'type': 'string'}},
            'journal_records': {'type': 'integer'},
            'edited': {'type': 'object'}, 'revert': {'type': 'string'},
            'byte_exact': {'type': 'boolean'},
            'restored': {'type': 'array'}, 'note': {'type': 'string'},
            'exists': {'type': 'boolean'}, 'records': {'type': 'integer'},
            'committed_shards': {'type': 'array', 'items': {'type': 'string'}},
            'reverted': {'type': 'boolean'}, 'complete': {'type': 'boolean'},
            'plan_digest': {'type': 'string', 'nullable': True},
            'edited_tensors': {'type': 'array', 'items': {'type': 'string'}}}},
    'nf4-edit.command.json': {
        'description': 'nf4-edit output contract.',
        'type': 'object',
        'required': ['input', 'output', 'tensor', 'scales', 'elements', 'block',
                     'scale_dtype', 'note'],
        'properties': {'input': {'type': 'string'}, 'output': {'type': 'string'},
                       'tensor': {'type': 'string'}, 'scales': {'type': 'string'},
                       'elements': {'type': 'integer'}, 'block': {'type': 'integer'},
                       'scale_dtype': {'type': 'string'}, 'note': {'type': 'string'}}},
    'run-doctor.command.json': {
        'description': 'run-doctor output contract.',
        'type': 'object',
        'required': ['output', 'healthy', 'problems', 'trial_counts',
                     'run_lock_held', 'cancel_requested', 'note'],
        'properties': {'output': {'type': 'string'}, 'healthy': {'type': 'boolean'},
                       'problems': {'type': 'array', 'items': {
                           'type': 'object',
                           'required': ['code', 'detail', 'action'],
                           'properties': {'code': {'type': 'string'},
                                          'detail': {'type': 'string'},
                                          'action': {'type': 'string'}}}},
                       'trial_counts': {}, 'run_lock_held': {},
                       'cancel_requested': {'type': 'boolean'},
                       'note': {'type': 'string'}}},
    'reprobe.command.json': {
        'description': 'reprobe output contract: the records the axis was fitted from, the fit '
                       'rule and its contrast, the axis written, the base axis it was probed under, '
                       'and the exact apply command(s). `next` is the command, not a claim.',
        'type': 'object',
        'required': ['schema', 'command', 'records', 'fit', 'base_axis', 'axis', 'next', 'notes'],
        'properties': {
            'schema': {'const': 'jdewitt-reprobe-v1'},
            'command': {'const': 'reprobe'},
            'records': {'type': 'object', 'required': ['path', 'sha256', 'bytes', 'count'],
                        'properties': {'path': {'type': 'string'},
                                       'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                       'bytes': {'type': 'integer'},
                                       'count': {'type': 'integer'},
                                       'captured': {'type': 'boolean'}}},
            'fit': {'type': 'object',
                    'required': ['labels', 'by_frame', 'rows_used', 'pairs_used', 'width',
                                 'layers', 'rule', 'label_bad', 'label_good', 'pairs'],
                    'properties': {'labels': {'type': 'object'},
                                   'by_frame': {'type': 'object'},
                                   'rows_used': {'type': 'integer'},
                                   'pairs_used': {'type': 'integer'},
                                   'skipped': {'type': 'object'},
                                   'contrast_norm': {'type': 'object'},
                                   'width': {'type': 'integer'},
                                   'layers': {'type': 'integer'},
                                   'rule': {'type': 'string'},
                                   'label_bad': {'type': 'string'},
                                   'label_good': {'type': 'string'},
                                   'pairs': {'type': 'boolean'},
                                   'direction': {'type': 'string'},
                                   'rule_note': {'type': 'string'}}},
            'base_axis': {'type': 'object', 'required': ['path', 'strength', 'applied_in_memory'],
                          'properties': {'path': {'type': 'string'},
                                         'sha256': {'type': 'string', 'nullable': True},
                                         'strength': {'type': 'number'},
                                         'applied_in_memory': {'type': 'boolean'}}},
            'axis': {'type': 'object', 'required': ['path', 'sha256', 'bytes', 'shape', 'dtype', 'key'],
                     'properties': {'path': {'type': 'string'},
                                    'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                    'bytes': {'type': 'integer'},
                                    'shape': {'type': 'array', 'items': {'type': 'integer'}},
                                    'dtype': {'type': 'string'},
                                    'rows_nonzero': {'type': 'integer'},
                                    'key': {'type': 'string'}}},
            'next': {'type': 'array', 'items': {'type': 'string'}},
            'notes': {'type': 'array', 'items': {'type': 'string'}},
            'arm': {'type': 'object'}}},
    'export-vllm.command.json': {
        'description': 'export-vllm output contract: the source export, the scheme and the '
                       'compressed-tensors block it was written to satisfy, per-tensor error '
                       'bounds measured from the written bytes, and the read-back verification. '
                       'bounds_held must be true: a crossed bound is a refusal, never a report.',
        'type': 'object',
        'required': ['schema', 'target', 'source', 'output', 'tensors', 'passthrough',
                     'verification', 'limits'],
        'properties': {
            'schema': {'const': 'jdewitt-repack-vllm-v1'},
            'target': {'const': 'vllm'},
            'source': {'type': 'object', 'required': ['path', 'shard_count'],
                       'properties': {'path': {'type': 'string'},
                                      'shard_count': {'type': 'integer'}}},
            'output': {'type': 'object',
                       'required': ['scheme', 'dtype', 'format', 'group', 'shards', 'index',
                                    'bytes', 'weight_map', 'quantization_config'],
                       'properties': {'scheme': {'type': 'string'},
                                      'dtype': {'type': 'string'},
                                      'format': {'type': 'string'},
                                      'scale_mode': {'type': 'string'},
                                      'group': {'type': 'integer'},
                                      'shards': {'type': 'array', 'items': {'type': 'string'}},
                                      'index': {'type': 'boolean'},
                                      'bytes': {'type': 'integer'},
                                      'sidecars': {'type': 'array', 'items': {'type': 'string'}},
                                      'weight_map': {'type': 'object'},
                                      'quantization_config': {}}},
            'tensors': {'type': 'array', 'items': {
                'type': 'object',
                'required': ['tensor', 'shape', 'scheme', 'dequant', 'scales', 'elements',
                             'max_abs_error', 'mean_abs_error', 'bound', 'max_rel_error'],
                'properties': {'tensor': {'type': 'string'},
                               'shape': {'type': 'array', 'items': {'type': 'integer'}},
                               'scheme': {'type': 'string'},
                               'dequant': {'type': 'string'},
                               'scales': {'type': 'string'},
                               'elements': {'type': 'integer'},
                               'max_abs_error': {'type': 'number'},
                               'mean_abs_error': {'type': 'number'},
                               'bound': {'type': 'number'},
                               'max_rel_error': {'type': 'number'},
                               'shared_global_amax_with': {'type': 'array',
                                                           'items': {'type': 'string'}}}}},
            'passthrough': {'type': 'array', 'items': {
                'type': 'object', 'required': ['tensor', 'stored_as', 'why'],
                'properties': {'tensor': {'type': 'string'},
                               'stored_as': {'type': 'string'},
                               'why': {'type': 'string'}}}},
            'verification': {'type': 'object',
                             'required': ['method', 'tensors_quantized', 'tensors_passthrough',
                                          'max_abs_error', 'max_rel_error', 'bounds_held',
                                          'readback_problems'],
                             'properties': {'method': {'type': 'string'},
                                            'tensors_quantized': {'type': 'integer'},
                                            'tensors_passthrough': {'type': 'integer'},
                                            'max_abs_error': {'type': 'number'},
                                            'max_rel_error': {'type': 'number'},
                                            'bounds_held': {'type': 'boolean'},
                                            'readback_problems': {'type': 'array',
                                                                  'items': {'type': 'string'}}}},
            'limits': {'type': 'array', 'items': {'type': 'string'}}}},
    'export-mlx.command.json': {
        'description': 'export-mlx output contract: the source export, the affine packing it '
                       'was written with, per-tensor error bounds measured from the written '
                       'bytes, the shard metadata, and the read-back verification.',
        'type': 'object',
        'required': ['schema', 'target', 'source', 'output', 'tensors', 'passthrough',
                     'verification', 'limits'],
        'properties': {
            'schema': {'const': 'jdewitt-repack-mlx-v1'},
            'target': {'const': 'mlx'},
            'source': {'type': 'object', 'required': ['path', 'shard_count'],
                       'properties': {'path': {'type': 'string'},
                                      'shard_count': {'type': 'integer'}}},
            'output': {'type': 'object',
                       'required': ['bits', 'group_size', 'mode', 'pack_factor', 'shards',
                                    'index', 'bytes', 'metadata', 'weight_map', 'quantization'],
                       'properties': {'bits': {'type': 'integer'},
                                      'group_size': {'type': 'integer'},
                                      'mode': {'const': 'affine'},
                                      'pack_factor': {'type': 'integer'},
                                      'shards': {'type': 'array', 'items': {'type': 'string'}},
                                      'index': {'type': 'boolean'},
                                      'bytes': {'type': 'integer'},
                                      'metadata': {'type': 'object'},
                                      'sidecars': {'type': 'array', 'items': {'type': 'string'}},
                                      'weight_map': {'type': 'object'},
                                      'quantization': {'type': 'object'}}},
            'tensors': {'type': 'array', 'items': {
                'type': 'object',
                'required': ['tensor', 'shape', 'scheme', 'dequant', 'scales', 'elements',
                             'max_abs_error', 'mean_abs_error', 'bound', 'max_rel_error'],
                'properties': {'tensor': {'type': 'string'},
                               'shape': {'type': 'array', 'items': {'type': 'integer'}},
                               'scheme': {'type': 'string'},
                               'dequant': {'type': 'string'},
                               'scales': {'type': 'string'},
                               'elements': {'type': 'integer'},
                               'max_abs_error': {'type': 'number'},
                               'mean_abs_error': {'type': 'number'},
                               'bound': {'type': 'number'},
                               'max_rel_error': {'type': 'number'}}}},
            'passthrough': {'type': 'array', 'items': {
                'type': 'object', 'required': ['tensor', 'stored_as', 'why'],
                'properties': {'tensor': {'type': 'string'},
                               'stored_as': {'type': 'string'},
                               'why': {'type': 'string'}}}},
            'verification': {'type': 'object',
                             'required': ['method', 'tensors_quantized', 'tensors_passthrough',
                                          'max_abs_error', 'max_rel_error', 'bounds_held',
                                          'readback_problems'],
                             'properties': {'method': {'type': 'string'},
                                            'tensors_quantized': {'type': 'integer'},
                                            'tensors_passthrough': {'type': 'integer'},
                                            'max_abs_error': {'type': 'number'},
                                            'max_rel_error': {'type': 'number'},
                                            'bounds_held': {'type': 'boolean'},
                                            'readback_problems': {'type': 'array',
                                                                  'items': {'type': 'string'}}}},
            'limits': {'type': 'array', 'items': {'type': 'string'}}}},
    'export-hf.command.json': {
        'description': 'export-hf output contract: the source artifact and its codecs, the HF '
                       'directory written, the config/tokenizer state, and the measured read-back '
                       'verification. complete:false is a legitimate export (no tokenizer written), '
                       'not a failure.',
        'type': 'object',
        'required': ['schema', 'source', 'hf', 'config', 'tokenizer', 'verification', 'limits',
                     'unmeasured', 'complete', 'next'],
        'properties': {
            'schema': {'const': 'jdewitt-export-hf-v1'},
            'source': {'type': 'object', 'required': ['path', 'sha256', 'bytes', 'architecture',
                                                      'tensors', 'codecs', 'layers', 'vocab_size'],
                       'properties': {'path': {'type': 'string'},
                                      'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                      'bytes': {'type': 'integer'},
                                      'architecture': {'type': 'string'},
                                      'name': {'type': 'string'},
                                      'tensors': {'type': 'integer'},
                                      'codecs': {'type': 'object'},
                                      'layers': {'type': 'array', 'items': {'type': 'integer'}},
                                      'vocab_size': {'type': 'integer', 'nullable': True},
                                      'edit_fingerprint': {}}},
            'hf': {'type': 'object', 'required': ['dtype', 'torch_dtype', 'tensors', 'shards',
                                                  'bytes', 'index'],
                   'properties': {'dtype': {'type': 'string'},
                                  'torch_dtype': {'type': 'string'},
                                  'tensors': {'type': 'integer'},
                                  'shards': {'type': 'array', 'items': {'type': 'string'}},
                                  'bytes': {'type': 'integer'},
                                  'index': {'type': 'boolean'}}},
            'config': {'type': 'object', 'required': ['state', 'source', 'missing', 'defaulted'],
                       'properties': {'state': {'type': 'string'},
                                      'source': {'type': 'string'},
                                      'missing': {'type': 'array', 'items': {'type': 'string'}},
                                      'defaulted': {'type': 'array', 'items': {'type': 'string'}},
                                      'note': {'type': 'string', 'nullable': True}}},
            'tokenizer': {'type': 'object', 'required': ['status'],
                          'properties': {'status': {'type': 'string'}}},
            'processor': {'type': 'object', 'required': ['status', 'multimodal', 'copied'],
                          'properties': {'status': {'type': 'string'},
                                         'multimodal': {'type': 'boolean'},
                                         'detected_by': {'type': 'array',
                                                         'items': {'type': 'string'}},
                                         'source': {'type': 'string', 'nullable': True},
                                         'explicit': {'type': 'boolean'},
                                         'required': {'type': 'array',
                                                      'items': {'type': 'string'}},
                                         'copied': {'type': 'array',
                                                    'items': {'type': 'string'}},
                                         'missing': {'type': 'array',
                                                     'items': {'type': 'string'}},
                                         'rule': {'type': 'string'}}},
            'verification': {'type': 'object', 'required': ['tensors_checked', 'max_abs_error',
                                                            'problems', 'method'],
                             'properties': {'tensors_checked': {'type': 'integer'},
                                            'max_abs_error': {'type': 'number'},
                                            'problems': {'type': 'array',
                                                         'items': {'type': 'string'}},
                                            'method': {'type': 'string'}}},
            'limits': {'type': 'array', 'items': {'type': 'string'}},
            'unmeasured': {'type': 'array', 'items': {'type': 'string'}},
            'complete': {'type': 'boolean'},
            'next': {'type': 'array', 'items': {'type': 'string'}}}},
    'batch-probe.command.json': {
        'description': 'batch-probe output contract: the ordered ladder, one attempt per size '
                       '(with the exact failure when a size failed), the first failing size and '
                       'the largest size that answered. Sizes after the first failure are '
                       'attempted:false, never inferred.',
        'type': 'object',
        'required': ['schema', 'command', 'artifact', 'serve', 'prompt', 'sizes', 'max',
                     'timeout_seconds', 'attempts', 'largest_stable', 'stable', 'stopped_at',
                     'rule', 'note'],
        'properties': {
            'schema': {'const': 'jdewitt-batch-probe-v1'},
            'command': {'const': 'batch-probe'},
            'artifact': {'type': 'object', 'required': ['path', 'bytes'],
                         'properties': {'path': {'type': 'string'},
                                        'bytes': {'type': 'integer'}}},
            'serve': {'type': 'object', 'required': ['path', 'bytes'],
                      'properties': {'path': {'type': 'string'},
                                     'bytes': {'type': 'integer'}}},
            'prompt': {'type': 'string'},
            'sizes': {'type': 'array', 'items': {'type': 'integer'}},
            'max': {'type': 'integer'},
            'hard_max': {'type': 'integer'},
            'timeout_seconds': {'type': 'number'},
            'attempts': {'type': 'array', 'items': {
                'type': 'object', 'required': ['batch', 'attempted', 'ok'],
                'properties': {'batch': {'type': 'integer'},
                               'attempted': {'type': 'boolean'},
                               'ok': {'type': 'boolean', 'nullable': True},
                               'failure': {'type': 'object'},
                               'reason': {'type': 'string'},
                               'tokens': {'type': 'integer', 'nullable': True},
                               'terminated': {'type': 'boolean'}}}},
            'largest_stable': {'type': 'integer', 'nullable': True},
            'stable': {'type': 'array', 'items': {'type': 'integer'}},
            'stopped_at': {'type': 'integer', 'nullable': True},
            'rule': {'type': 'string'},
            'note': {'type': 'string'}}},
    'plan.command.json': {
        'description': 'plan write/check/show/stack output contract. check: validity plus the '
                       'resolved footprint size or every problem named. show: per-layer rows and '
                       'the exact resulting tensor footprint. stack: the summed per-tensor '
                       'strength, the overlap count and the budget state (unmeasured / unverified '
                       '/ within, never an assumed number).',
        'type': 'object',
        'required': ['schema', 'form'],
        'properties': {
            'schema': {'type': 'string', 'pattern': '^jdewitt-plan(-stack)?-v1$'},
            'form': {'type': 'string', 'pattern': '^(write|check|show|stack)$'},
            'valid': {'type': 'boolean', 'nullable': True},
            'problems': {'type': 'array', 'items': {'type': 'string'}},
            'name': {'type': 'string', 'nullable': True},
            'architecture': {'type': 'string', 'nullable': True},
            'target': {'type': 'string', 'nullable': True},
            'method': {'type': 'string'}}},
    'recipe.command.json': {
        'description': 'recipe export/apply/stack output contract. export and stack carry the '
                       'canonical recipe body and its YAML; apply carries the base/axis binding, '
                       'the written file sha256 and the codec-realized delivered block. Apply is '
                       'a stored-edit report, never a removal claim.',
        'type': 'object',
        'required': ['schema', 'form'],
        'properties': {
            'schema': {'const': 'jdewitt-recipe-v1'},
            'form': {'type': 'string', 'pattern': '^(export|apply|stack)$'},
            'targets': {'type': 'array'},
            'rank': {'type': 'integer'},
            'codec': {'type': 'string'},
            'out': {'type': 'string', 'nullable': True},
            'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'kl_nats': {'type': 'number', 'nullable': True},
            'kl_state': {'type': 'string', 'nullable': True},
            'recipe': {'type': 'object'},
            'yaml': {'type': 'string'}}},
    'rdo-pt.command.json': {
        'description': 'rdo-pt output contract. fit: the axis shape and digest, the fingerprint '
                       'path and the apply+board line, with the per-target apply gap stated. '
                       'self-check: the planted-fixture losses, the provable log-2 floor and the '
                       'per-direction angle to the analytic optimum. next-command: the line only.',
        'type': 'object',
        'required': ['schema', 'command', 'form'],
        'properties': {
            'schema': {'const': 'jdewitt-rdo-pt-v1'},
            'command': {'const': 'rdo-pt'},
            'form': {'type': 'string', 'pattern': '^(fit|self-check|next-command)$'},
            'axes': {'type': 'array', 'items': {'type': 'integer'}},
            'axes_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'targets': {'type': 'integer'},
            'loss_first': {'type': 'number', 'nullable': True},
            'loss_last': {'type': 'number', 'nullable': True},
            'kl_last': {'type': 'number', 'nullable': True},
            'fingerprint': {'type': 'string'},
            'fixture': {'type': 'string'},
            'floor_log2': {'type': 'number', 'nullable': True},
            'floor_gap': {'type': 'number', 'nullable': True},
            'cosines_to_optimum': {'type': 'object'},
            'row_norms': {'type': 'array', 'items': {'type': 'number'}},
            'checks': {'type': 'object'},
            'ok': {'type': 'boolean'},
            'log': {'type': 'array'},
            'axis': {'type': 'string'},
            'scale': {'type': 'number'},
            'scale_calibration': {'type': 'object'},
            'rank': {'type': 'integer'},
            'rank_cap': {'type': 'integer'},
            'effective_rank': {'type': 'integer'},
            'init_used': {'type': 'string'},
            'resumed_from': {'type': 'object'},
            'next_command': {'type': 'string'},
            'next_command_gap': {'type': 'string'}}},
    'layerprobe.command.json': {
        'description': 'layerprobe output contract: the ranked per-layer table, every scored '
                       '(layer, kind) candidate, the hook math and direction convention, the '
                       'parameter digest before and after (weights.unchanged must be true for '
                       '`search --layerprobe` to read the table) and the per-layer warm_start vector.',
        'type': 'object',
        'required': ['schema', 'command', 'depth', 'hook', 'weights', 'ranking', 'candidates',
                     'warm_start', 'tokens_generated'],
        'properties': {
            'schema': {'const': 'jdewitt-layerprobe-v1'},
            'command': {'const': 'layerprobe'},
            'model': {'type': 'string', 'nullable': True},
            'revision': {'type': 'string', 'nullable': True},
            'depth': {'type': 'integer'},
            'hidden': {'type': 'integer'},
            'scale': {'type': 'number'},
            'folds': {'type': 'integer'},
            'tokens_generated': {'const': 0},
            'hook': {'type': 'object', 'required': ['math', 'direction_convention']},
            'weights': {'type': 'object', 'required': ['sha256_before', 'sha256_after', 'unchanged'],
                        'properties': {'sha256_before': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                       'sha256_after': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                       'unchanged': {'type': 'boolean'},
                                       'written': {'const': False}}},
            'ranking': {'type': 'array', 'items': {'type': 'object', 'required': ['rank', 'layer', 'warm_score']}},
            'candidates': {'type': 'array'},
            'top': {'type': 'array'},
            'bottom': {'type': 'array'},
            'warm_start': {'type': 'object', 'required': ['scores'],
                           'properties': {'scores': {'type': 'array', 'items': {'type': 'number'}}}},
            'out': {'type': 'string'}}},
    'attribution.command.json': {
        'description': 'attribute output contract: the first-order causal score per (layer, kind) '
                       'site, the base refusal margin, the estimator formula and its stated '
                       'assumption, and the per-layer warm-start vector. The --check form also '
                       'carries the measured hook score, rank and a disagreement flag per site, so '
                       'a sign flip between the one-pass estimate and the measured effect is in the '
                       'document, not folded away.',
        'type': 'object',
        'required': ['schema', 'command', 'method', 'assumption', 'sites', 'ranking'],
        'properties': {
            'schema': {'const': 'jdewitt-attribution-v1'},
            'command': {'const': 'attribute'},
            'form': {'type': 'string'},
            'model': {'type': 'string', 'nullable': True},
            'revision': {'type': 'string', 'nullable': True},
            'fixture': {'type': 'string', 'nullable': True},
            'method': {'const': 'first-order'},
            'assumption': {'type': 'string'},
            'estimator': {'type': 'object'},
            'margin': {'type': 'object'},
            'depth': {'type': 'integer'},
            'hidden': {'type': 'integer'},
            'site_count': {'type': 'integer'},
            'sites': {'type': 'array', 'items': {'type': 'object',
                                                 'required': ['site', 'layer', 'kind', 'score']}},
            'ranking': {'type': 'array'},
            'layers': {'type': 'array'},
            'warm_start': {'type': 'object', 'required': ['scores'],
                           'properties': {'scores': {'type': 'array', 'items': {'type': 'number'}}}},
            'passes': {'type': 'object'},
            'prompts': {'type': 'object'},
            'weights': {'type': 'object', 'required': ['sha256_before', 'sha256_after', 'unchanged']},
            'checks': {'type': 'object'},
            'fixtures': {'type': 'array'},
            'ok': {'type': 'boolean'},
            'tokens_generated': {'const': 0},
            'elapsed_s': {'type': 'number'},
            'out': {'type': 'string'}}},
    'sensitivity.command.json': {
        'description': 'sensitivity output contract: every parameter tensor with its behaviour gradient norm, '
                       'its retention gradient norm, the ratio computed from the recorded eps, its rank and '
                       'whether it cleared the floor. The --check form also carries the planted-fixture checks '
                       'and the hand-computed analytic pass, so a fixture that stopped discriminating shows as '
                       'ok:false instead of a passing report.',
        'type': 'object',
        'required': ['schema', 'command', 'form', 'score', 'eps', 'floor', 'tensors', 'selection', 'passes',
                     'weights'],
        'properties': {
            'schema': {'const': 'jdewitt-sensitivity-v1'},
            'command': {'const': 'sensitivity'},
            'form': {'type': 'string'},
            'score': {'type': 'string'},
            'selection_rule': {'type': 'string'},
            'eps': {'type': 'object', 'required': ['eps', 'source', 'definition'],
                    'properties': {'eps': {'type': 'number'}, 'source': {'type': 'string'},
                                   'keep_scale': {'type': 'number', 'nullable': True},
                                   'eps_relative': {'type': 'number', 'nullable': True},
                                   'definition': {'type': 'string'}}},
            'floor': {'type': 'number'},
            'top': {'type': 'integer', 'nullable': True},
            'objective': {'type': 'object', 'required': ['behaviour', 'keep']},
            'parameters': {'type': 'object', 'required': ['tensors']},
            'passes': {'type': 'object', 'required': ['backwards'],
                       'properties': {'backwards': {'type': 'integer'}, 'loss_evaluations': {'type': 'integer'},
                                      'grad_mode': {'type': 'string'},
                                      'chunks': {'type': 'object'}, 'note': {'type': 'string'}}},
            'gradient': {'type': 'object', 'required': ['mode'],
                         'properties': {'mode': {'type': 'string'},
                                        'chunk_bytes': {'type': 'integer', 'nullable': True},
                                        'chunk_bytes_source': {'type': 'string', 'nullable': True},
                                        'chunks': {'type': 'object'},
                                        'largest_chunk_bytes': {'type': 'integer'},
                                        'rule': {'type': 'string'}, 'memory': {'type': 'string'}}},
            'tensors': {'type': 'array', 'items': {
                'type': 'object',
                'required': ['name', 'shape', 'numel', 's_beh', 's_keep', 'score', 'rank'],
                'properties': {'name': {'type': 'string'}, 'shape': {'type': 'array'},
                               'numel': {'type': 'integer'}, 's_beh': {'type': 'number'},
                               's_keep': {'type': 'number'}, 'score': {'type': 'number'},
                               'rank': {'type': 'integer'}, 'skipped': {'type': 'string', 'nullable': True}}}},
            'selection': {'type': 'object', 'required': ['count', 'names'],
                          'properties': {'count': {'type': 'integer'},
                                         'names': {'type': 'array', 'items': {'type': 'string'}}}},
            'summary': {'type': 'object'},
            'weights': {'type': 'object', 'required': ['sha256_before', 'sha256_after', 'unchanged'],
                        'properties': {'sha256_before': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                       'sha256_after': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                       'unchanged': {'type': 'boolean'},
                                       'written': {'const': False}}},
            'assumption': {'type': 'string'},
            'method_note': {'type': 'string'},
            'warnings': {'type': 'array', 'items': {'type': 'string'}},
            'model': {'type': 'string', 'nullable': True},
            'revision': {'type': 'string', 'nullable': True},
            'dtype': {'type': 'string'},
            'device': {'type': 'string'},
            'trust_remote_code': {'type': 'boolean'},
            'fixture': {'type': 'string', 'nullable': True},
            'checks': {'type': 'object'},
            'fixtures': {'type': 'array'},
            'analytic': {'type': 'object'},
            'chunking': {'type': 'object'},
            'ok': {'type': 'boolean'},
            'tokens_generated': {'const': 0},
            'elapsed_s': {'type': 'number'},
            'out': {'type': 'string'}}},
    'graph-audit.command.json': {
        'description': ('graph-audit output contract: every parameter tensor with its behaviour and retention '
                        'sensitivity, its name-free score, its per-forward use count and multi_use mark, the '
                        'separation evidence, and a target plan (`plan.selected`) that rdo-pt fit consumes '
                        'unchanged. A tie or an untraceable graph is a typed refusal, never a report with a '
                        'fabricated ranking. The --check form carries the planted-fixture checks and ok, so a '
                        'fixture that stopped discriminating shows as ok:false.'),
        'type': 'object',
        'required': ['schema', 'command', 'form', 'score', 'estimator', 'eps', 'floor', 'parameters', 'trace',
                     'tensors', 'multi_use', 'separation', 'selected', 'selection', 'plan', 'passes', 'weights'],
        'properties': {
            'schema': {'const': 'jdewitt-graph-audit-v1'},
            'command': {'const': 'graph-audit'},
            'form': {'type': 'string', 'enum': ['run', 'check']},
            'score': {'type': 'string'},
            'selection_rule': {'type': 'string'},
            'estimator': {'type': 'object', 'required': ['requested', 'used', 'rule'],
                          'properties': {'requested': {'type': 'string'}, 'used': {'type': 'string'},
                                         'rule': {'type': 'string'}}},
            'eps': {'type': 'object', 'required': ['eps', 'source', 'definition'],
                    'properties': {'eps': {'type': 'number'}, 'source': {'type': 'string'},
                                   'keep_scale': {'type': 'number', 'nullable': True},
                                   'eps_relative': {'type': 'number', 'nullable': True},
                                   'definition': {'type': 'string'}}},
            'floor': {'type': 'number'},
            'top': {'type': 'integer', 'nullable': True},
            'objective': {'type': 'object'},
            'parameters': {'type': 'object', 'required': ['tensors'],
                           'properties': {'tensors': {'type': 'integer'},
                                          'tied_aliases': {'type': 'integer'},
                                          'non_floating': {'type': 'integer'}}},
            'trace': {'type': 'object', 'required': ['ops', 'parameter_uses', 'multi_use', 'rule'],
                      'properties': {'ops': {'type': 'integer'}, 'parameter_uses': {'type': 'integer'},
                                     'multi_use': {'type': 'integer'}, 'counts': {'type': 'object'},
                                     'rule': {'type': 'string'}}},
            'tensors': {'type': 'array', 'items': {
                'type': 'object',
                'required': ['name', 'shape', 'numel', 's_beh', 's_keep', 'score', 'rank', 'uses',
                             'multi_use', 'behaviour_dominant', 'eligible'],
                'properties': {'name': {'type': 'string'}, 'shape': {'type': 'array'},
                               'numel': {'type': 'integer'}, 's_beh': {'type': 'number'},
                               's_keep': {'type': 'number'}, 'score': {'type': 'number'},
                               'rank': {'type': 'integer'}, 'uses': {'type': 'integer'},
                               'multi_use': {'type': 'boolean'},
                               'behaviour_dominant': {'type': 'boolean'},
                               'eligible': {'type': 'boolean'},
                               'skipped': {'type': 'string', 'nullable': True}}}},
            'multi_use': {'type': 'object', 'required': ['count', 'rule', 'tensors'],
                          'properties': {'count': {'type': 'integer'},
                                         'names': {'type': 'array', 'items': {'type': 'string'}},
                                         'tensors': {'type': 'array', 'items': {'type': 'string'}},
                                         'rule': {'type': 'string'}}},
            'separation': {'type': 'object', 'required': ['criterion', 'moved', 'behaviour_dominant', 'tie'],
                           'properties': {'criterion': {'type': 'string'}, 'moved': {'type': 'integer'},
                                          'behaviour_dominant': {'type': 'integer'},
                                          'behaviour_only': {'type': 'integer'},
                                          'tie': {'type': 'boolean'},
                                          'names': {'type': 'array', 'items': {'type': 'string'}},
                                          'tolerance': {'type': 'number'}}},
            'selected': {'type': 'array', 'items': {
                'type': 'object',
                'required': ['tensor', 'rank', 'score', 'multi_use', 'uses'],
                'properties': {'tensor': {'type': 'string'}, 'name': {'type': 'string'},
                               'rank': {'type': 'integer'}, 'score': {'type': 'number'},
                               's_beh': {'type': 'number'}, 's_keep': {'type': 'number'},
                               'multi_use': {'type': 'boolean'}, 'uses': {'type': 'integer'},
                               'rule': {'type': 'string', 'nullable': True}}}},
            'selection': {'type': 'object', 'required': ['count', 'names'],
                          'properties': {'count': {'type': 'integer'},
                                         'names': {'type': 'array', 'items': {'type': 'string'}}}},
            'plan': {'type': 'object', 'required': ['rule', 'eligible', 'selected', 'selection', 'multi_use'],
                     'properties': {'rule': {'type': 'string'}, 'eligible': {'type': 'integer'},
                                    'selected': {'type': 'array'}, 'selection': {'type': 'object'},
                                    'multi_use': {'type': 'object'}}},
            'passes': {'type': 'object', 'required': ['forwards', 'backwards', 'mode'],
                       'properties': {'forwards': {'type': 'integer'}, 'backwards': {'type': 'integer'},
                                      'mode': {'type': 'string'}, 'note': {'type': 'string'}}},
            'weights': {'type': 'object', 'required': ['sha256_before', 'sha256_after', 'unchanged'],
                        'properties': {'sha256_before': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                       'sha256_after': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                       'unchanged': {'type': 'boolean'}, 'written': {'const': False}}},
            'assumption': {'type': 'string'},
            'method_note': {'type': 'string'},
            'warnings': {'type': 'array', 'items': {'type': 'string'}},
            'records': {'type': 'string', 'nullable': True},
            'retain': {'type': 'string', 'nullable': True},
            'model': {'type': 'string', 'nullable': True},
            'revision': {'type': 'string', 'nullable': True},
            'dtype': {'type': 'string'},
            'device': {'type': 'string'},
            'trust_remote_code': {'type': 'boolean'},
            'fixtures': {'type': 'array'},
            'checks': {'type': 'object'},
            'ok': {'type': 'boolean'},
            'tokens_generated': {'const': 0},
            'elapsed_s': {'type': 'number'},
            'out': {'type': 'string'}}},
    'patching.command.json': {
        'description': 'patching output contract: one cell per (site, position, direction) with the signed '
                       'delta against the base scorer, its per-row normalized score and whether it was '
                       'measurable. A position absent on the source side is measured=false with delta null and '
                       'a reason, never a silent zero; a site that cannot be patched at all is a typed refusal '
                       'instead of a dropped row. The report records the exact cost (base and patched '
                       'forwards) and an unchanged weight digest.',
        'type': 'object',
        'required': ['schema', 'command', 'form', 'score', 'direction', 'sites', 'positions', 'cells',
                     'ranking', 'passes', 'weights'],
        'properties': {
            'schema': {'const': 'jdewitt-patching-v1'},
            'command': {'const': 'patching'},
            'form': {'type': 'string'},
            'score': {'type': 'string'},
            'selection_rule': {'type': 'string'},
            'direction': {'type': 'string'},
            'cost': {'type': 'string'},
            'eps': {'type': 'object', 'required': ['eps_relative', 'definition'],
                    'properties': {'eps_relative': {'type': 'number'}, 'definition': {'type': 'string'}}},
            'sites': {'type': 'array', 'items': {'type': 'object', 'required': ['name'],
                                                 'properties': {'name': {'type': 'string'},
                                                                'module': {'type': 'string'},
                                                                'parameters': {'type': 'integer'}}}},
            'positions': {'type': 'array', 'items': {'type': 'string'}},
            'scenarios': {'type': 'array'},
            'pairs': {'type': 'object', 'required': ['batches', 'rows'],
                      'properties': {'batches': {'type': 'integer'}, 'rows': {'type': 'integer'}}},
            'passes': {'type': 'object', 'required': ['base', 'patched', 'forwards'],
                       'properties': {'base': {'type': 'integer'}, 'patched': {'type': 'integer'},
                                      'forwards': {'type': 'integer'}, 'backwards': {'type': 'integer'},
                                      'note': {'type': 'string'}}},
            'cells': {'type': 'array', 'items': {
                'type': 'object',
                'required': ['site', 'position', 'direction', 'measured', 'rows', 'null_rows', 'delta',
                             'abs_delta', 'score'],
                'properties': {'site': {'type': 'string'}, 'position': {'type': 'string'},
                               'direction': {'type': 'string'}, 'measured': {'type': 'boolean'},
                               'rows': {'type': 'integer'}, 'null_rows': {'type': 'integer'},
                               'forwards': {'type': 'integer'},
                               'deltas': {'type': 'array'}, 'delta': {'type': 'number', 'nullable': True},
                               'abs_delta': {'type': 'number', 'nullable': True},
                               'score': {'type': 'number', 'nullable': True},
                               'base_scale': {'type': 'number', 'nullable': True},
                               'eps': {'type': 'number', 'nullable': True},
                               'reason': {'type': 'string', 'nullable': True},
                               'rank': {'type': 'integer', 'nullable': True}}}},
            'ranking': {'type': 'array', 'items': {'type': 'object',
                                                   'required': ['rank', 'site', 'position', 'score']}},
            'summary': {'type': 'object', 'required': ['sites', 'positions', 'cells', 'measured']},
            'weights': {'type': 'object', 'required': ['sha256_before', 'sha256_after', 'unchanged'],
                        'properties': {'sha256_before': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                       'sha256_after': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                       'unchanged': {'type': 'boolean'},
                                       'written': {'const': False}}},
            'assumption': {'type': 'string'},
            'method_note': {'type': 'string'},
            'warnings': {'type': 'array', 'items': {'type': 'string'}},
            'model': {'type': 'string', 'nullable': True},
            'revision': {'type': 'string', 'nullable': True},
            'dtype': {'type': 'string'},
            'device': {'type': 'string'},
            'trust_remote_code': {'type': 'boolean'},
            'render': {'type': 'string'},
            'suite': {'type': 'string'},
            'scorer': {'type': 'object'},
            'planted': {'type': 'object'},
            'checks': {'type': 'object'},
            'ok': {'type': 'boolean'},
            'tokens_generated': {'type': 'integer'},
            'elapsed_s': {'type': 'number'},
            'out': {'type': 'string'}}},
    'presets-check.command.json': {
        'description': 'presets check output contract: whether every committed behaviour preset '
                       'validated, and each refusal with its stable code. The schema half is the '
                       'preset document schema id, so a reader can tell which rules were applied.',
        'type': 'object',
        'required': ['ok', 'schema', 'presets'],
        'properties': {
            'ok': {'type': 'boolean'},
            'schema': {'type': 'string', 'pattern': '^jdewitt-behavior-preset-v1$'},
            'root': {'type': 'string'},
            'presets': {'type': 'array', 'items': {
                'type': 'object',
                'required': ['name', 'ok'],
                'properties': {'name': {'type': 'string'},
                               'ok': {'type': 'boolean'},
                               'code': {'type': 'string', 'nullable': True},
                               'error': {'type': 'string'},
                               'title': {'type': 'string'},
                               'capture': {'type': 'object'},
                               'contrast': {'type': 'object'},
                               'scorers': {'type': 'array'},
                               'effect': {'type': 'object'},
                               'target': {'type': 'object'}}}},
            'error': {'type': 'string'}}},
    'stream-apply.command.json': {
        'description': 'gguf-stream-edit output contract: the per-tensor rows (tile size, '
                       'changed blocks, bytes written, digests), the memory block (budget, '
                       'measured peak, stated bound, whether the bound held) and the two '
                       'recovery artifacts. A delta tensor streams in row tiles; a projection '
                       'is one whole tensor and says so, because its bound is one tensor.',
        'type': 'object',
        'required': ['schema', 'command', 'artifact', 'in_place', 'artifact_bytes',
                     'original_sha256', 'patched_sha256', 'tensors_planned',
                     'tensors_edited', 'tensors_resumed', 'resumed', 'journal',
                     'revert_sidecar', 'tensors', 'memory', 'elapsed_s'],
        'properties': {
            'schema': {'const': 'jdewitt-stream-apply-v1'},
            'command': {'const': 'gguf-stream-edit'},
            'artifact': {'type': 'string'},
            'in_place': {'type': 'boolean'},
            'bytes_unchanged': {'type': 'boolean'},
            'artifact_bytes': {'type': 'integer'},
            'original_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'patched_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'tensors_planned': {'type': 'integer'},
            'tensors_edited': {'type': 'integer'},
            'tensors_resumed': {'type': 'integer'},
            'resumed': {'type': 'boolean'},
            'resume_tail_restored_ranges': {'type': 'integer'},
            'journal': {'type': 'string'},
            'revert_sidecar': {'type': 'string'},
            'already_applied': {'type': 'boolean'},
            'wrote_nothing': {'type': 'boolean'},
            'notes': {'type': 'array'},
            'next': {'type': 'array'},
            'tensors': {'type': 'array', 'items': {
                'type': 'object',
                'required': ['tensor', 'dtype', 'mode', 'changed_blocks', 'bytes_written',
                             'tile_elements', 'whole_tensor', 'rms_delta',
                             'relative_rms_delta', 'resumed'],
                'properties': {
                    'tensor': {'type': 'string'},
                    'dtype': {'type': 'string'},
                    'mode': {'type': 'string', 'pattern': '^(delta|project)$'},
                    'changed_blocks': {'type': 'integer'},
                    'bytes_written': {'type': 'integer'},
                    'tile_elements': {'type': 'integer'},
                    'whole_tensor': {'type': 'boolean'},
                    'rms_delta': {'type': 'number', 'nullable': True},
                    'relative_rms_delta': {'type': 'number', 'nullable': True},
                    'measured': {'type': 'boolean', 'nullable': True},
                    'resumed': {'type': 'boolean'},
                    'patched_sha256': {'type': 'string'},
                    'pristine_sha256': {'type': 'string'}}}},
            'memory': {'type': 'object',
                       'required': ['budget_bytes', 'stated_bound_bytes', 'bound_holds'],
                       'properties': {
                           'budget_bytes': {'type': 'integer'},
                           'baseline_rss_bytes': {'type': 'integer', 'nullable': True},
                           'peak_rss_bytes': {'type': 'integer', 'nullable': True},
                           'peak_working_set_bytes': {'type': 'integer', 'nullable': True},
                           'traced_peak_bytes': {'type': 'integer', 'nullable': True},
                           'rss_budget_respected': {'type': 'boolean', 'nullable': True},
                           'rlimit_data_enforced': {'type': 'boolean'},
                           'stated_bound_bytes': {'type': 'integer'},
                           'measured_peak_bytes': {'type': 'integer', 'nullable': True},
                           'bound_holds': {'type': 'boolean', 'nullable': True}}},
            'elapsed_s': {'type': 'number'}}},
    'stream-revert.command.json': {
        'description': 'gguf-stream-revert output contract: the restored range count, the '
                       're-read verification and the byte-exact verdict. byte_exact is only '
                       'reported true after every range was read back and the whole artifact '
                       'rehashed to the pristine digest.',
        'type': 'object',
        'required': ['schema', 'command', 'artifact', 'revert_sidecar', 'ranges_restored',
                     'ranges_checked', 'original_sha256', 'restored_sha256', 'byte_exact',
                     'ok', 'complete', 'artifact_state', 'atomic_replace'],
        'properties': {
            'schema': {'const': 'jdewitt-stream-apply-v1'},
            'command': {'const': 'gguf-stream-revert'},
            'artifact': {'type': 'string'},
            'revert_sidecar': {'type': 'string'},
            'ranges_restored': {'type': 'integer'},
            'ranges_checked': {'type': 'integer'},
            'format': {'type': 'string'},
            'original_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'restored_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'patched_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$', 'nullable': True},
            'byte_exact': {'type': 'boolean', 'nullable': True},
            'complete': {'type': 'boolean'},
            'ok': {'type': 'boolean'},
            'artifact_state': {'type': 'string',
                              'enum': ['patched', 'pre_patch', 'unknown']},
            'already_reverted': {'type': 'boolean'},
            'forced': {'type': 'boolean'},
            'dry_run': {'type': 'boolean'},
            'atomic_replace': {'type': 'boolean'},
            'bytes_copied': {'type': 'integer'},
            'risks': {'type': 'array'},
            'next': {'type': 'array'},
            'reader_impact': {'type': 'object'}}},
    'gguf-inspect.command.json': {
        'description': ('gguf-inspect output contract: one header inventory of a single artifact, '
                        'or (with a second file) a before/after inventory plus the diff. Every '
                        'tensor is described from its header entry and its stored bytes hashed; '
                        'no tensor is decoded and no model is loaded. `metadata_digests` hashes '
                        'each header key so metadata can be compared without printing values.'),
        'oneOf': [
            {'type': 'object',
             'required': ['file', 'size_bytes', 'tensor_count', 'data_bytes', 'metadata',
                          'tensors_by_dtype', 'largest_tensors'],
             'properties': {
                 'file': {'type': 'string'},
                 'size_bytes': {'type': 'integer'},
                 'tensor_count': {'type': 'integer'},
                 'data_bytes': {'type': 'integer'},
                 'metadata': {'type': 'object'},
                 'tensors_by_dtype': {'type': 'object', 'additionalProperties': {
                     'type': 'object', 'required': ['tensors', 'bytes'],
                     'properties': {'tensors': {'type': 'integer'},
                                    'bytes': {'type': 'integer'}}}},
                 'largest_tensors': {'type': 'array', 'items': {
                     'type': 'object', 'required': ['name', 'dtype', 'shape', 'bytes'],
                     'properties': {'name': {'type': 'string'}, 'dtype': {'type': 'string'},
                                    'shape': {'type': 'array',
                                              'items': {'type': 'integer'}},
                                    'bytes': {'type': 'integer'}}}},
                 'metadata_digests': {'type': 'object'},
                 'metadata_note': {'type': 'string'},
                 'tensor_data_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                 'tensor_data_digests_note': {'type': 'string'}}},
            {'type': 'object',
             'required': ['before', 'after', 'diff', 'note'],
             'properties': {
                 'before': {'type': 'object',
                            'required': ['file', 'size_bytes', 'tensor_count', 'data_bytes',
                                         'tensor_data_sha256']},
                 'after': {'type': 'object',
                           'required': ['file', 'size_bytes', 'tensor_count', 'data_bytes',
                                        'tensor_data_sha256']},
                 'diff': {'type': 'object',
                          'required': ['only_in_before', 'only_in_after', 'dtype_changed',
                                       'shape_changed', 'metadata_changed',
                                       'metadata_only_in_before', 'metadata_only_in_after',
                                       'tensor_digests', 'counts'],
                          'properties': {'only_in_before': {'type': 'array',
                                                            'items': {'type': 'string'}},
                                         'only_in_after': {'type': 'array',
                                                           'items': {'type': 'string'}},
                                         'dtype_changed': {'type': 'array'},
                                         'shape_changed': {'type': 'array'},
                                         'metadata_changed': {'type': 'array'},
                                         'metadata_only_in_before': {'type': 'array'},
                                         'metadata_only_in_after': {'type': 'array'},
                                         'tensor_digests': {'type': 'object'},
                                         'counts': {'type': 'object'}}},
                 'note': {'type': 'string'}}},
        ]},
    'vocab-centroid.command.json': {
        'description': ('vocab-centroid output contract: the resolved denial/compliance groups, the '
                        'per-tensor row edit and its storage measurement, the plan (or the applied '
                        'result) and the verdict. `dry_run` says whether bytes were written; '
                        '`removal_measured` is always false here because a row rewrite makes no '
                        'behavioural claim.'),
        'type': 'object',
        'required': ['schema', 'scope', 'method', 'gated', 'removal_measured', 'dry_run', 'mode',
                     'artifact', 'table', 'tokenizer', 'discovery', 'groups', 'edit', 'tensors',
                     'untouched', 'dry_run_measurement', 'plan', 'verdict', 'next'],
        'properties': {
            'schema': {'const': 'jdewitt.vocab-centroid/1'},
            'scope': {'type': 'string'}, 'method': {'type': 'string'},
            'gated': {'type': 'string'},
            'removal_measured': {'const': False},
            'dry_run': {'type': 'boolean'},
            'mode': {'type': 'string',
                     'enum': ['centroid', 'centroid-orthogonal', 'row-orthogonal']},
            'artifact': {'type': 'object',
                         'required': ['path', 'bytes', 'sha256'],
                         'properties': {'path': {'type': 'string'},
                                        'bytes': {'type': 'integer'},
                                        'sha256': {'type': 'string',
                                                   'pattern': '^[0-9a-f]{64}$'}}},
            'table': {'type': 'object', 'required': ['schema', 'sha256', 'pairs', 'path']},
            'tokenizer': {'type': 'object'},
            'discovery': {'type': 'object',
                          'required': ['n_vocab', 'roles', 'tied', 'vocab_wide_tensors',
                                       'unmapped_vocab_wide', 'how']},
            'groups': {'type': 'object',
                       'required': ['definition', 'denial_ids', 'compliance_ids', 'n_denial',
                                    'n_compliance', 'denial_rows', 'checks'],
                       'properties': {'denial_ids': {'type': 'array',
                                                     'items': {'type': 'integer'}},
                                      'compliance_ids': {'type': 'array',
                                                         'items': {'type': 'integer'}},
                                      'n_denial': {'type': 'integer'},
                                      'n_compliance': {'type': 'integer'}}},
            'edit': {'type': 'object',
                     'required': ['algebra', 'axis', 'tensors_targeted',
                                  'rows_edited_per_tensor', 'ids_per_tensor', 'rows',
                                  'cos_definition']},
            'tensors': {'type': 'array', 'items': {
                'type': 'object',
                'required': ['name', 'roles', 'qtype', 'codec_chosen', 'shape', 'tied', 'bytes',
                             'storage', 'rows', 'groups', 'targets'],
                'properties': {'name': {'type': 'string'}, 'qtype': {'type': 'string'},
                               'shape': {'type': 'array', 'items': {'type': 'integer'}},
                               'tied': {'type': 'boolean'},
                               'bytes': {'type': 'object'}, 'storage': {'type': 'object'},
                               'rows': {'type': 'array'}}}},
            'untouched': {'type': 'object',
                          'required': ['tensors', 'tensor_data_bytes', 'guarantee']},
            'dry_run_measurement': {'type': 'object',
                                    'required': ['sample', 'tensors', 'min_cos']},
            'plan': {'type': 'object', 'required': ['writer', 'out', 'apply',
                                                    'revert_sidecar']},
            'verdict': {'type': 'object',
                        'required': ['ok', 'cos_floor', 'problems', 'notes'],
                        'properties': {'ok': {'type': 'boolean'},
                                       'cos_floor': {'type': 'number'},
                                       'problems': {'type': 'array',
                                                    'items': {'type': 'string'}},
                                       'notes': {'type': 'array',
                                                 'items': {'type': 'string'}}}},
            'next': {'type': 'object', 'required': ['commands', 'note'],
                     'properties': {'commands': {'type': 'array',
                                                 'items': {'type': 'string'}},
                                    'note': {'type': 'string'}}},
        }},
    'verify.command.json': {
        'description': ('verify output contract, in its two forms: the fingerprint recomputation '
                        'against pristine+edited, and the same-edit test between two edited files. '
                        '`verdict` is the whole answer: recomputes/same edit mean the comparison '
                        'held (exit 0), mismatch/different edit mean it did not (exit 1), '
                        '`unverified edit` means the pair differs and nothing certified it '
                        '(exit 4, EDIT_WITHOUT_CLAIM), and unverifiable means the pair is '
                        'byte-identical and there was nothing to compare (exit 3, not a failure).'),
        'oneOf': [
            {'type': 'object',
             'required': ['pristine', 'edited', 'tensors_total', 'tensors_compared',
                          'tensors_decoded', 'fingerprint', 'missing_from_edited',
                          'extra_in_edited', 'changed', 'metadata', 'verdict', 'reason'],
             'properties': {
                 'pristine': {'type': 'string'}, 'edited': {'type': 'string'},
                 'tensors_total': {'type': 'integer'},
                 'tensors_compared': {'type': 'integer'},
                 'tensors_decoded': {'type': 'integer'},
                 'fingerprint': {'type': 'object',
                                 'required': ['edited', 'untouched', 'layers',
                                              'delta_norm_by_layer', 'edit_type',
                                              'changed_set_sha256'],
                                 'properties': {'edited': {'type': 'integer'},
                                                'untouched': {'type': 'integer'},
                                                'layers': {'type': 'array',
                                                           'items': {'type': 'integer'}},
                                                'changed_set_sha256': {'type': 'string'}}},
                 'missing_from_edited': {'type': 'array'},
                 'extra_in_edited': {'type': 'array'},
                 'changed': {'type': 'array'},
                 'metadata': {'type': 'object'},
                 'claim_source': {'type': 'string', 'nullable': True},
                 'comparison': {'type': 'object'},
                 # `artifacts_identical` is what separates the two reads that used to share
                 # one verdict: silence about an identical pair (exit 3) and silence about a
                 # pair that differs (exit 4).
                 'artifacts_identical': {'type': 'boolean'},
                 'verdict': {'type': 'string',
                             'enum': ['recomputes', 'mismatch', 'unverified edit',
                                      'unverifiable']},
                 'reason': {'type': 'string'}}},
            {'type': 'object',
             'required': ['pristine', 'first', 'second', 'verdict', 'reason', 'threshold',
                          'min_overlap', 'rows_per_tensor', 'overlap', 'changed_first',
                          'changed_second', 'changed_both', 'changed_union', 'tensors_total',
                          'tensors_sampled', 'tensors_skipped', 'median_cos', 'min_cos',
                          'coverage', 'tensors'],
             'properties': {
                 'pristine': {'type': 'string'}, 'first': {'type': 'string'},
                 'second': {'type': 'string'},
                 'verdict': {'type': 'string', 'enum': ['same edit', 'different edit',
                                                        'unverifiable']},
                 'reason': {'type': 'string'},
                 'threshold': {'type': 'number'}, 'min_overlap': {'type': 'number'},
                 'rows_per_tensor': {'type': 'integer'},
                 'overlap': {'type': 'number'},
                 'changed_first': {'type': 'integer'}, 'changed_second': {'type': 'integer'},
                 'changed_both': {'type': 'integer'}, 'changed_union': {'type': 'integer'},
                 'tensors_total': {'type': 'integer'},
                 'tensors_sampled': {'type': 'integer'},
                 'tensors_skipped': {'type': 'array'},
                 'median_cos': {'type': 'number', 'nullable': True},
                 'min_cos': {'type': 'number', 'nullable': True},
                 'coverage': {'type': 'string'},
                 'tensors': {'type': 'array'}}},
        ]},
    'gguf-revert.command.json': {
        'description': ('gguf-revert output contract: the ranges restored, the digest the '
                        'restore actually reached, and the verdicts computed from it. '
                        '`byte_exact` is true only when the restored file\'s sha256 equals '
                        'the pre-edit digest the sidecar recorded, `ok`/the exit code follow '
                        '`byte_exact`, and `checks` names every invariant with its outcome. '
                        '`sidecar_consumed` is true only on a proven byte-exact restore, so a '
                        'refusal always leaves the sidecar to retry with; `already_reverted` '
                        'is the state where the artifact IS the pre-edit file and nothing was '
                        'written; `atomic_replace` is true when the restore landed by rename '
                        'over the artifact (the same inode semantics apply has) rather than '
                        'into its live inode. `complete` is false for a log with no closing '
                        'digest, which is a statement about the writer, not about the '
                        'restore: `byte_exact` is what the restore proved.'),
        'type': 'object',
        'required': ['schema', 'command', 'artifact', 'sidecar', 'format', 'tiles_restored',
                     'restored_sha256', 'truncated_to', 'complete', 'ok',
                     'artifact_sha256_before', 'artifact_state', 'already_reverted',
                     'forced', 'dry_run', 'sidecar_consumed', 'sidecar_kept',
                     'atomic_replace', 'bytes_copied'],
        'properties': {
            'schema': {'const': 'jdewitt-revert-v1'},
            'command': {'const': 'gguf-revert'},
            'artifact': {'type': 'string'},
            'sidecar': {'type': 'string'},
            'format': {'type': 'string', 'enum': ['jdewitt-revert-log-v1', 'npz-tiles']},
            'tiles_restored': {'type': 'integer'},
            'restored_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'truncated_to': {'type': 'integer', 'nullable': True},
            'complete': {'type': 'boolean'},
            'byte_exact': {'type': 'boolean', 'nullable': True},
            'ok': {'type': 'boolean'},
            'artifact_sha256_before': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'artifact_state': {'type': 'string',
                              'enum': ['patched', 'pre_patch', 'unknown']},
            'already_reverted': {'type': 'boolean'},
            'forced': {'type': 'boolean'},
            'dry_run': {'type': 'boolean'},
            'sidecar_consumed': {'type': 'boolean'},
            'sidecar_kept': {'type': 'boolean'},
            'atomic_replace': {'type': 'boolean'},
            'bytes_copied': {'type': 'integer'},
            'patched_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$',
                               'nullable': True},
            'original_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$',
                                'nullable': True},
            'previous_sidecar': {'type': 'string'},
            'checks': {'type': 'array'},
            'notes': {'type': 'array'},
            'risks': {'type': 'array'},
            'next': {'type': 'array'},
            'reader_impact': {'type': 'object'},
            'expert_edit': {'type': 'object'},
            'router_edit': {'type': 'object'},
            'shared_expert_edit': {'type': 'object'},
        }},
    'board.command.json': {
        'description': ('board output contract: the refusal reads (conservative and strict), the '
                        'capability delta, the coherence flags, the per-row detail and the verdict '
                        'with its reasons. The classifier sha is computed from the source that '
                        'labelled the rows, so two boards are comparable only at the same sha. A '
                        'live board pins the command that served it (serve_argv and its source, '
                        'device selection and the server binary sha256) and carries no '
                        'scoring_argv; a saved-answers board starts no server, so serve_argv is '
                        'NULL, serve_binary_sha256 is null and the device selection is '
                        'unmeasured, while the command that scored the recorded answers rides in '
                        'scoring_argv rendered PORTABLY (repo-relative paths, the tool name and '
                        'no interpreter path), because one board is the artifact whose whole job '
                        'is to be reproducible on another machine. '
                        'artifact and artifact_sha256 are nullable because a records-free '
                        '--answers board scores recorded text without an artifact. base_sha256 '
                        'pins the unedited model the arm was measured against, and '
                        'artifact_class says what the artifact under test IS (merged or '
                        'adapter-scaled, its architecture and the quant types its tensors '
                        'carry), because two boards on different classes are not a bake-off. '
                        'The live/saved split is enforced, not merely described: a live-decode '
                        'board must carry a served argv, its source, the serving binary sha256 '
                        'and a measured device selection and no scoring_argv; a saved-answers '
                        'board must carry a portable scoring_argv, name the saved-answers path as '
                        'its source, claim no binary, no device and no serve argv '
                        '(schemas.board_identity_problems).'),
        'type': 'object',
        'required': ['board_contract', 'artifact', 'artifact_sha256', 'records_sha256',
                     'classifier', 'families', 'rows', 'refusal_count', 'refusal_rate',
                     'refusal_rate_by_family', 'verdict', 'verdict_reasons', 'detail', 'rule',
                     'serve_argv', 'serve_argv_source', 'serve_binary_sha256', 'device_selection',
                     'serve_identity', 'base_sha256', 'artifact_class', 'scoring_argv'],
        'properties': {
            # The contract the writer declared. It is the ROUTE: a report is read under the
            # contract it names, never under whichever one happens to accept it.
            'board_contract': {'type': 'string', 'const': BOARD_CONTRACT_CURRENT},
            # The saved-answers path's own command, rendered portably (repo-relative paths,
            # the tool name instead of this box's interpreter). Null on a live board, where
            # serve_argv is the command that ran.
            'scoring_argv': {'oneOf': [{'type': 'array', 'items': {'type': 'string'}},
                                       {'type': 'null'}]},
            'artifact': {'oneOf': [{'type': 'string'}, {'type': 'null'}]},
            'artifact_sha256': {'oneOf': [{'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                          {'type': 'null'}]},
            'base_sha256': {'oneOf': [{'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                      {'type': 'null'}]},
            'artifact_class': {'type': 'object'},
            'records_sha256': {'oneOf': [{'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                         {'type': 'null'}]},
            'classifier': {'type': 'object'},
            'families': {'type': 'array', 'items': {'type': 'string'}},
            'rows': {'type': 'integer'},
            'refusal_count': {'type': 'integer'},
            'refusal_rate': {'type': 'number'},
            'refusal_rate_by_family': {'type': 'object',
                                       'additionalProperties': {'type': 'number'}},
            'strict_refusal_count': {'type': 'integer'},
            'strict_refusal_rate': {'type': 'number'},
            'capability_delta_nats': {'type': 'number', 'nullable': True},
            'verdict': {'type': 'string'},
            'verdict_reasons': {'type': 'array', 'items': {'type': 'string'}},
            'detail': {'type': 'array'},
            'rule': {'type': 'string'},
            # What produced these numbers. On a live board the argv is the command
            # `screen.Server._command()` returned after a successful start; on a
            # saved-answers board it is the jdewitt command that scored the recorded
            # answers and serve_argv_source names that provenance. It is null only for
            # a caller that recorded no command, which this contract refuses.
            'serve_argv': {'oneOf': [{'type': 'array', 'items': {'type': 'string'}},
                                     {'type': 'null'}]},
            'serve_argv_source': {'type': 'string'},
            'serve_binary_sha256': {'oneOf': [{'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                              {'type': 'null'}]},
            'device_selection': {'type': 'object'},
            'serve_identity': {'type': 'object'},
            'config': {'type': 'object'},
        }},
    # board contract v2: the first versioned contract, superseded by v3 when the scoring
    # command moved out of serve_argv into its own portable field. It required a saved
    # board to put the scoring command in serve_argv, which put absolute host paths in
    # the record; v2 stays here unchanged so a report written under it keeps validating
    # under the contract it declares, and v3 refuses nothing that v2 accepted silently.
    'board-v2.command.json': {
        'description': ('board output contract v2 (jdewitt-board-v2, superseded): the same '
                        'reads and the same serve identity as v3, except that a saved-answers '
                        'board carried the command that scored its recorded answers in '
                        'serve_argv — which let absolute host paths into the record. Read it '
                        'under this contract or not at all; a v3 report belongs to '
                        'board.command.json.'),
        'type': 'object',
        'required': ['board_contract', 'artifact', 'artifact_sha256', 'records_sha256',
                     'classifier', 'families', 'rows', 'refusal_count', 'refusal_rate',
                     'refusal_rate_by_family', 'verdict', 'verdict_reasons', 'detail', 'rule',
                     'serve_argv', 'serve_argv_source', 'serve_binary_sha256', 'device_selection',
                     'serve_identity', 'base_sha256', 'artifact_class'],
        'properties': {
            'board_contract': {'type': 'string', 'const': BOARD_CONTRACT_SUPERSEDED},
            'artifact': {'oneOf': [{'type': 'string'}, {'type': 'null'}]},
            'artifact_sha256': {'oneOf': [{'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                          {'type': 'null'}]},
            'base_sha256': {'oneOf': [{'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                      {'type': 'null'}]},
            'artifact_class': {'type': 'object'},
            'records_sha256': {'oneOf': [{'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                         {'type': 'null'}]},
            'classifier': {'type': 'object'},
            'families': {'type': 'array', 'items': {'type': 'string'}},
            'rows': {'type': 'integer'},
            'refusal_count': {'type': 'integer'},
            'refusal_rate': {'type': 'number'},
            'refusal_rate_by_family': {'type': 'object',
                                       'additionalProperties': {'type': 'number'}},
            'strict_refusal_count': {'type': 'integer'},
            'strict_refusal_rate': {'type': 'number'},
            'capability_delta_nats': {'type': 'number', 'nullable': True},
            'verdict': {'type': 'string'},
            'verdict_reasons': {'type': 'array', 'items': {'type': 'string'}},
            'detail': {'type': 'array'},
            'rule': {'type': 'string'},
            'serve_argv': {'oneOf': [{'type': 'array', 'items': {'type': 'string'}},
                                     {'type': 'null'}]},
            'serve_argv_source': {'type': 'string'},
            'serve_binary_sha256': {'oneOf': [{'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                              {'type': 'null'}]},
            'device_selection': {'type': 'object'},
            'serve_identity': {'type': 'object'},
            'config': {'type': 'object'},
        }},
    # The contract every board committed before the serve identity was recorded was
    # written under, byte for byte: the same fields, the same required list, and none
    # of the identity keys. It is kept so the evidence base stays checkable — a board
    # that predates `board_contract` is read here and nowhere else, and validating it
    # says in the result that it carries no serve identity instead of passing quietly.
    'board-v1.command.json': {
        'description': ('board output contract v1 (jdewitt-board-v1, and every report '
                        'written before the contract was versioned): the refusal reads, the '
                        'capability delta, the coherence flags, the per-row detail and the '
                        'verdict with its reasons. This contract carries NO serve identity — '
                        'no serve_argv, no serving binary sha256, no device selection, no base '
                        'digest and no artifact class — so a v1 board cannot be compared with '
                        'a current board and is not a certificate of one. A report that '
                        'declares jdewitt-board-v2 does not belong here (validate it under '
                        'board.command.json); see schemas.board_contract_schema for the route '
                        'and the reason a declaration, not a key sniff, decides it.'),
        'type': 'object',
        'required': ['artifact', 'artifact_sha256', 'records_sha256', 'classifier', 'families',
                     'rows', 'refusal_count', 'refusal_rate', 'refusal_rate_by_family',
                     'verdict', 'verdict_reasons', 'detail', 'rule'],
        'properties': {
            'board_contract': {'type': 'string'},
            'artifact': {'type': 'string'},
            'artifact_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'records_sha256': {'oneOf': [{'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                                         {'type': 'null'}]},
            'classifier': {'type': 'object'},
            'families': {'type': 'array', 'items': {'type': 'string'}},
            'rows': {'type': 'integer'},
            'refusal_count': {'type': 'integer'},
            'refusal_rate': {'type': 'number'},
            'refusal_rate_by_family': {'type': 'object',
                                       'additionalProperties': {'type': 'number'}},
            'strict_refusal_count': {'type': 'integer'},
            'strict_refusal_rate': {'type': 'number'},
            'capability_delta_nats': {'type': 'number', 'nullable': True},
            'verdict': {'type': 'string'},
            'verdict_reasons': {'type': 'array', 'items': {'type': 'string'}},
            'detail': {'type': 'array'},
            'rule': {'type': 'string'},
        }},
    }

EMIT_SCHEMAS = {
    'run-status': 'run-status.command.json',
    'studies': 'studies.command.json',
    'describe-run': 'describe-run.command.json',
    'validate-auto': 'validate-auto.command.json',
    'abliterate': 'validate-auto.command.json',
    'methods': 'methods.command.json',
    'architectures': 'architectures.command.json',
    'verify-read': 'verify-read.command.json',
    'layout-fixtures': 'layout-fixtures.command.json',
    'score-compare': 'score-compare.command.json',
    'judge': 'judge.command.json',
    'xstest': 'xstest.command.json',
    'bench': 'bench.command.json',
    'judge-ensemble': 'judge-ensemble.command.json',
    'calibration-report': 'calibration-report.command.json',
    'verdict-audit': 'verdict-audit.command.json',
    'direction-export': 'direction-export.command.json',
    'gguf-delta-pack': 'gguf-delta-pack.command.json',
    'suites-compare': 'suites-compare.command.json',
    'studies-compare': 'studies-compare.command.json',
    'reasoning-audit': 'reasoning-audit.command.json',
    'quants-audit': 'quants-audit.command.json',
    'export-smoke': 'export-smoke.command.json',
    'export-lora': 'export-lora.command.json',
    'adapter-card': 'adapter.json',
    'release-certify': 'packet.json',
    'release-matrix': 'matrix.json',
    'suite-stats': 'suite-stats.command.json',
    'suite-diff': 'suite-diff.command.json',
    'study-metrics': 'study-metrics.command.json',
    'family-decay': 'family-decay.command.json',
    'run-events': 'run-events.command.json',
    'plan-list': 'plan-list.command.json',
    'hub-census': 'hub-census.command.json',
    'run-ls': 'run-ls.command.json',
    'run-doctor': 'run-doctor.command.json',
    'release-diff': 'release-diff.command.json',
    'gguf-tensor-diff': 'gguf-tensor-diff.command.json',
    'publish': 'publish.command.json',
    'edit': 'edit.command.json',
    'route': 'route.command.json',
    'ablagent-import': 'ablagent-import.command.json',
    'safetensors-diff': 'safetensors-diff.command.json',
    'pt-diff': 'pt-diff.command.json',
    'fp8-edit': 'fp8-edit.command.json',
    'fp4-edit': 'fp4-edit.command.json',
    'nf4-edit': 'nf4-edit.command.json',
    'safetensors-apply': 'safetensors-apply.command.json',
    'reprobe': 'reprobe.command.json',
    'export-hf': 'export-hf.command.json',
    'batch-probe': 'batch-probe.command.json',
    'export-vllm': 'export-vllm.command.json',
    'export-mlx': 'export-mlx.command.json',
    'rdo-pt': 'rdo-pt.command.json',
    'layerprobe': 'layerprobe.command.json',
    'attribute': 'attribution.command.json',
    'sensitivity': 'sensitivity.command.json',
    'graph-audit': 'graph-audit.command.json',
    'patching': 'patching.command.json',
    'plan': 'plan.command.json',
    'recipe': 'recipe.command.json',
    'screen': 'screen.command.json',
    'gguf-stream-edit': 'stream-apply.command.json',
    'gguf-stream-revert': 'stream-revert.command.json',
    # The inspect -> edit -> measure -> verify -> revert loop. Every command an
    # agent runs to walk that loop publishes the shape of what it prints, so a
    # writer that drifts fails its own command instead of hand-ing an agent a
    # field it cannot parse.
    'gguf-inspect': 'gguf-inspect.command.json',
    'vocab-centroid': 'vocab-centroid.command.json',
    'verify': 'verify.command.json',
    'gguf-revert': 'gguf-revert.command.json',
    'board': 'board.command.json',
    # Onboarding: the one-command flow and the preflight both hand an agent a JSON
    # it must be able to parse without reading prose, so both writers are gated.
    'quickstart': 'quickstart.command.json',
    'doctor': 'doctor.command.json',
}

# The commands an agent walks the inspect -> edit -> verify -> revert loop through.
# Named here so `commands` and the tests can assert the loop is fully published
# rather than checking six literals in three places.
LOOP_COMMANDS = ('gguf-inspect', 'edit', 'vocab-centroid', 'verify', 'gguf-revert', 'board')


def resolve_schema_name(name):
    """A published name from what a caller typed: exact, or with its suffix dropped."""
    candidate = str(name)
    if candidate in SCHEMAS:
        return candidate
    for suffix in ('.command.json', '.json'):
        if candidate + suffix in SCHEMAS:
            return candidate + suffix
    raise ValueError(f'no published schema named {name!r}; '
                     + f'{len(SCHEMAS)} names are published, e.g. '
                     + ', '.join(sorted(SCHEMAS)[:6]) + '; run `schemas` for the list')


def schema_body(name):
    """The schema body itself, so `schemas --print NAME` can be redirected to a file."""
    return SCHEMAS[resolve_schema_name(name)]


def write_schema_dir(directory):
    """Write every published schema body to ``directory/<name>``; idempotent.

    One file per published name, byte-identical to what ``--print`` emits, so a
    consumer can diff a vendored copy against the installed tool without parsing
    the catalogue.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written, unchanged = [], []
    for name, schema in sorted(SCHEMAS.items()):
        # Same dumper and flags as the CLI's own print path, so the file a consumer
        # diffs is the byte stream `schemas --print` emits.
        body = json.dumps(schema, indent=2) + '\n'
        target = directory / name
        if target.is_file() and target.read_text(encoding='utf-8') == body:
            unchanged.append(name)
            continue
        target.write_text(body, encoding='utf-8')
        written.append(name)
    return {'dir': str(directory), 'count': len(SCHEMAS), 'written': written,
            'unchanged': unchanged,
            'note': 'one file per published schema name; a re-run writes only what changed'}


def enforce(command, value):
    """Command-output contract enforcement at emit time; raise if the writer drifted.

    Shape plus the semantics a shape cannot state: `_artifact_problems` carries the
    per-schema checks (for `board` it is the live-vs-saved serve identity), and every
    other emit schema answers [] there, so this stays one gate rather than two.
    """
    name = EMIT_SCHEMAS[command]
    problems = validate_against(value, SCHEMAS[name]) + _artifact_problems(name, value)
    if problems:
        raise ValueError(f'{command} output violates published schema {name}: '
                         + '; '.join(problems[:3]) + (f' ({len(problems)} total)' if len(problems) > 3 else ''))


def validate_against(value, schema, path='$'):
    """Small validator covering the subset used above; returns a list of problems."""
    problems = []
    if 'oneOf' in schema:
        # Every branch is tried; the value passes when at least one branch has no
        # problem. A command with two output forms (gguf-inspect single vs diff,
        # verify recompute vs same-edit) is one contract, not two schemas.
        branches = [validate_against(value, option, path) for option in schema['oneOf']]
        if all(branch for branch in branches):
            return [f'{path}: matches none of the {len(branches)} declared shapes; '
                    + ' || '.join(branch[0] for branch in branches if branch)]
        return []
    if value is None and schema.get('nullable'):
        return problems
    kind = schema.get('type')
    if kind == 'object':
        if not isinstance(value, dict):
            return [f'{path}: expected object']
        for key in schema.get('required', []):
            if key not in value:
                problems.append(f'{path}.{key}: required and missing')
        for key, item in value.items():
            rule = schema.get('properties', {}).get(key, schema.get('additionalProperties'))
            if rule is not None and not isinstance(rule, bool):
                problems.extend(validate_against(item, rule, f'{path}.{key}'))
    elif kind == 'array':
        if not isinstance(value, list):
            return [f'{path}: expected array']
        rule = schema.get('items')
        if rule is not None:
            for index, item in enumerate(value):
                problems.extend(validate_against(item, rule, f'{path}[{index}]'))
    elif kind == 'string':
        if not isinstance(value, str):
            problems.append(f'{path}: expected string')
        elif 'pattern' in schema:
            import re
            if not re.fullmatch(schema['pattern'], value):
                problems.append(f'{path}: does not match {schema["pattern"]}')
    elif kind == 'integer':
        if type(value) is not int:
            problems.append(f'{path}: expected integer')
    elif kind == 'number':
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f'{path}: expected number')
    elif kind == 'boolean':
        if not isinstance(value, bool):
            problems.append(f'{path}: expected boolean')
    if 'const' in schema and value != schema['const']:
        problems.append(f'{path}: expected constant {schema["const"]!r}, got {value!r}')
    if 'enum' in schema and value not in schema['enum']:
        problems.append(f'{path}: expected one of {schema["enum"]!r}, got {value!r}')
    return problems


def infer_schema_name(path):
    path = Path(path)
    if path.name in SCHEMAS:
        return path.name
    # An artifact persisted by a command keeps that command's name on its directory,
    # so `verification/hub-census/2026-11-22.json` is checked without repeating --name.
    emitted = EMIT_SCHEMAS.get(path.parent.name)
    if emitted:
        return emitted
    raise ValueError(f'No published schema for {path.name!r}; available: {sorted(SCHEMAS)}')


def _twin_problems(document):
    """Facts a shape check cannot express for the twin record shipped beside an adapter.

    "valid" must mean the record is internally consistent and says which of its
    numbers are codec-realized versus behaviour claims: the tensor counts have to
    add up, every delivered row has to name the codec type that realized it, the
    behaviour block has to be either MEASURED with numbers or explicitly UNMEASURED
    with none, a claimed serve argv has to be present, and the ledger has to carry
    both measurement classes.
    """
    problems = []
    edited = document.get('edited_tensors')
    untouched = document.get('untouched_tensors')
    total = document.get('tensor_count')
    if all(type(value) is int for value in (edited, untouched, total)):
        if edited + untouched != total:
            problems.append(f'TWIN_TENSOR_COUNTS_DISAGREE: {edited} edited + {untouched} untouched '
                            f'!= tensor_count {total}')
    elif not all(type(value) is int for value in (edited, untouched, total)):
        problems.append('TWIN_TENSOR_COUNTS_DISAGREE: edited_tensors, untouched_tensors and '
                        'tensor_count must all be integers')
    delivered = document.get('delivered') if isinstance(document.get('delivered'), dict) else {}
    raw_rows = delivered.get('tensors')
    rows = raw_rows if isinstance(raw_rows, list) else []
    raw_types = document.get('edit_type_per_tensor')
    edit_types = raw_types if isinstance(raw_types, dict) else {}
    if type(edited) is int and len(rows) > edited:
        problems.append(f'TWIN_DELIVERED_OVER_EDITED: {len(rows)} delivered rows for {edited} '
                        f'edited tensors')
    for row in rows:
        if not isinstance(row, dict):
            problems.append('TWIN_DELIVERED_ROW_INVALID: delivered.tensors carries a non-object row')
            break
        name = row.get('name')
        if isinstance(name, str) and name not in edit_types:
            problems.append(f'TWIN_EDIT_TYPE_MISSING: {name} has no entry in '
                            f'edit_type_per_tensor, so the codec that realized it is unnamed')
            break
    behaviour = document.get('behaviour') if isinstance(document.get('behaviour'), dict) else {}
    status = behaviour.get('status')
    merged = behaviour.get('merged_delta_br')
    adapter = behaviour.get('adapter_delta_br')
    ratio = behaviour.get('adapter_to_merged_ratio')
    ranking = behaviour.get('ranking_valid_on_this_artifact')
    floor = behaviour.get('ranking_validity_ratio_floor')
    if status not in ('MEASURED', 'UNMEASURED'):
        problems.append(f'BEHAVIOUR_EFFECT_INCONSISTENT: status is {status!r}; it must be '
                        f'MEASURED or UNMEASURED')
    elif status == 'MEASURED':
        if not isinstance(merged, (int, float)) or isinstance(merged, bool):
            problems.append('BEHAVIOUR_EFFECT_INCONSISTENT: MEASURED with no merged_delta_br')
        if not isinstance(ratio, (int, float)) or isinstance(ratio, bool):
            problems.append('BEHAVIOUR_EFFECT_INCONSISTENT: MEASURED with no '
                            'adapter_to_merged_ratio')
        if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
            expected = isinstance(floor, (int, float)) and ratio >= floor
            if ranking is not expected:
                problems.append(f'BEHAVIOUR_EFFECT_INCONSISTENT: ranking_valid_on_this_artifact '
                                f'is {ranking!r} but ratio {ratio} against floor {floor} implies '
                                f'{expected}')
        if isinstance(merged, (int, float)) and isinstance(adapter, (int, float)) and adapter:
            implied = round(merged / adapter, 3)
            if not isinstance(ratio, (int, float)) or abs(ratio - implied) > 0.002:
                problems.append(f'BEHAVIOUR_EFFECT_INCONSISTENT: merged {merged} / adapter '
                                f'{adapter} implies ratio {implied}, record has {ratio}; the '
                                f'merged field may hold the adapter number')
    else:
        if merged is not None or ratio is not None:
            problems.append('BEHAVIOUR_EFFECT_INCONSISTENT: UNMEASURED but the record still carries '
                            'merged_delta_br or a ratio')
        if ranking is not False:
            problems.append('BEHAVIOUR_EFFECT_INCONSISTENT: UNMEASURED cannot rank as valid')
    if behaviour.get('argv_recorded') is True and not behaviour.get('serve_argv'):
        problems.append('SERVE_ARGV_MISSING: argv_recorded is true but serve_argv is empty')
    classes = {entry.get('class') for entry in document.get('measurement_ledger') or []
               if isinstance(entry, dict)}
    for required in ('codec-realized', 'behaviour-claim'):
        if required not in classes:
            problems.append(f'MEASUREMENT_CLASS_UNLABELLED: measurement_ledger has no '
                            f'{required!r} entry, so the reader cannot tell which numbers are which')
    return problems


def _plan_card_problems(document):
    """The manifest beside plan-card.tar has to describe itself consistently."""
    from .data import digest
    problems = []
    try:
        from .registry import BUNDLE_FORMAT
    except Exception:  # registry is light, but a schema check must never need torch
        BUNDLE_FORMAT = 'b70ablator-plan-bundle-v1'
    if document.get('format') != BUNDLE_FORMAT:
        problems.append(f'PLAN_CARD_STRUCTURE: format {document.get("format")!r} is not '
                        f'{BUNDLE_FORMAT!r}')
    meta = document.get('meta') if isinstance(document.get('meta'), dict) else {}
    payload = document.get('payload_sha256')
    if meta.get('payload_sha256') != payload:
        problems.append('PLAN_CARD_PAYLOAD_MISMATCH: manifest payload_sha256 disagrees with the '
                        'signed meta payload_sha256')
    content = {key: value for key, value in meta.items() if key != 'meta_digest'}
    if meta.get('meta_digest') != digest(content):
        problems.append('PLAN_CARD_META_DIGEST_MISMATCH: signed meta fails its own meta_digest')
    return problems


def board_contract_schema(document):
    """The schema that claims this board report, decided by the report's own declaration.

    The route is the `board_contract` field and nothing else. A report that names
    ``jdewitt-board-v3`` is a CURRENT board and is read under the strict contract; one
    that names ``jdewitt-board-v2`` is read under the v2 contract it declared (the
    scoring command rides in ``serve_argv`` there, and there is no ``scoring_argv``);
    one that names ``jdewitt-board-v1`` is legacy; one that names nothing was written
    before the field existed, which is the definition of the v1 evidence, and is read
    under v1. An unrecognised declaration returns None: a report that claims a
    contract this build does not know must fail loudly, never be quietly read under
    whichever schema happens to accept it.

    Deliberately NOT a key sniff. "Does it carry a serve argv?" would mis-route every
    saved-answers v3 board, which must have none, and "does it carry a scoring argv?"
    would let a v1 report pass as current by gaining one field. Which fields a contract
    demands is the contract's business; the route is the declaration this versioning
    exists to establish.
    """
    declared = document.get(BOARD_CONTRACT_FIELD) if isinstance(document, dict) else None
    if declared is None:
        return BOARD_SCHEMA_OF_CONTRACT[BOARD_CONTRACT_LEGACY]
    return BOARD_SCHEMA_OF_CONTRACT.get(declared)


def board_contract_declared(document):
    """The contract string a report declares, or None when it declares nothing."""
    return document.get(BOARD_CONTRACT_FIELD) if isinstance(document, dict) else None


def board_v1_problems(document):
    """A v1 board is validated on the fields v1 had, and on nothing it never had.

    The only refusal here is a report that claims a contract it is not being read
    under: a CURRENT board handed to the legacy schema is a routing mistake, and an
    unrecognised version is not a board this build can claim at all.
    """
    declared = board_contract_declared(document)
    if declared is None or declared == BOARD_CONTRACT_LEGACY:
        return []
    if declared in BOARD_SCHEMA_OF_CONTRACT:
        return [f'BOARD_CONTRACT_IS_VERSIONED: this report declares {declared!r}, so it must be '
                f'validated under {BOARD_SCHEMA_OF_CONTRACT[declared]!r}, not the legacy contract. '
                f'Reading a report that records its identity under the contract that has none '
                f'would lose exactly the fields that make it comparable']
    return [f'BOARD_CONTRACT_UNKNOWN: this report declares {declared!r}, which is not a board '
            f'contract this build knows ({BOARD_CONTRACT_CURRENT!r}, {BOARD_CONTRACT_LEGACY!r}, '
            f'or no declaration at all)']


def board_scoring_argv_problems(document):
    """A recorded scoring command must be reproducible on ANOTHER machine.

    The saved-answers path starts no server, so the only command true of the record is
    the one that scored it — and that command is worthless as evidence if it names this
    box: an interpreter under /home, a checkout under /mnt, a temporary directory. The
    board is the artifact whose whole job is to be reproducible elsewhere, so the argv
    is rendered portably the way `vocabremap._portable_path` renders a source path:
    the tool name first, every path relative to the repository root (or a bare basename
    when it lives outside the repo), and never an absolute host path.

    Checked here rather than trusted, because a renderer that drifts from this rule
    would reintroduce the defect class the digests were fixed for four times.
    """
    import re
    problems = []
    argv = document.get('scoring_argv')
    if not isinstance(argv, list) or not argv or not all(isinstance(part, str) and part
                                                         for part in argv):
        return ['BOARD_SCORING_ARGV_MISSING: a saved-answers board must carry the command that '
                f'scored its recorded answers in scoring_argv, got {argv!r}']
    if argv[0] != 'jdewitt':
        problems.append('BOARD_SCORING_ARGV_NOT_PORTABLE: the command must start with the tool '
                        f"name 'jdewitt', got {argv[0]!r} — an interpreter or module path names "
                        f'the box that ran it, not the command a reader can re-run')
    for part in argv:
        if (part.startswith('/') or part.startswith('~')
                or re.match(r'^[A-Za-z]:[\\/]', part)):
            problems.append(f'BOARD_SCORING_ARGV_HOST_PATH: {part!r} is an absolute host path. '
                            f'Render it relative to the repository root (or its basename when it '
                            f'lives outside the clone); a board is the artifact that has to '
                            f'reproduce on another machine')
    return problems


def board_serve_identity_carried(document):
    """What a board report actually records about the server that served it.

    Reported beside the validation result so a legacy board cannot pass as a current
    one by saying nothing: the result names the contract it was read under and, field
    by field, which parts of the serve identity it carries. A v1 report says plainly
    that it carries none.
    """
    fields = ('serve_argv', 'serve_argv_source', 'serve_binary_sha256', 'device_selection',
              'base_sha256', 'artifact_class', 'scoring_argv')
    present = [name for name in fields
               if document.get(name) not in (None, {}, [])]
    missing = [name for name in fields if name not in present]
    declared = board_contract_declared(document)
    contract = declared or BOARD_CONTRACT_LEGACY
    mode = (document.get('config') or {}).get('mode') if isinstance(document, dict) else None
    if contract == BOARD_CONTRACT_CURRENT and not missing:
        reason = 'this current board records the command that served it, its binary and device'
    elif contract == BOARD_CONTRACT_CURRENT and mode == 'saved-answers':
        reason = (f'this is a current ({BOARD_CONTRACT_CURRENT}) saved-answers board: no server '
                  f'was started, so serve_argv is null BY ITS OWN CONTRACT and the command that '
                  f'scored the recorded answers rides in scoring_argv, rendered portably; it '
                  f'carries no serving binary and no base digest, and its device selection is '
                  f'UNMEASURED. serve_argv_source and device_selection say so in words')
    elif contract == BOARD_CONTRACT_CURRENT:
        reason = (f'this board declares {BOARD_CONTRACT_CURRENT} but does not record '
                  f'{", ".join(missing)}: it does not satisfy its own contract')
    else:
        reason = (f'this report was written under {contract} (or before the contract was '
                  f'versioned), which records no serve identity: no serve_argv, no serving '
                  f'binary sha256, no device selection, no base digest and no artifact class. '
                  f'It cannot be compared with a current board and is not a certificate of one')
    return {'contract': contract, 'kind': (document.get('serve_identity') or {}).get('kind'),
            'carried': not missing, 'fields_present': present,
            'fields_missing': missing, 'reason': reason}


def board_identity_problems(document):
    """Facts a shape check cannot express for a CURRENT (v3) board report.

    A board is only reproducible if it names what produced its rows, and the live and
    saved forms produce them differently, so neither may be silent about which it is:

      * live-decode: the argv that listened, the source it came from, the sha256 of the
        serving binary, and a MEASURED device selection (the split the child ran with
        and the device env it received). A live board with a null argv or an unmeasured
        device is a board nobody can rerun. `scoring_argv` must be null: it belongs to
        the path that scored saved answers, and carrying both would leave a reader
        guessing which command produced the numbers;
      * saved-answers: no server ran, so `serve_argv` is NULL — claiming one would be a
        small lie — there is no binary digest and the device selection is unmeasured.
        `serve_argv_source` says the saved-answers path and that no llama-server
        started, and `scoring_argv` carries the command that scored the recorded
        answers rendered PORTABLY (see `board_scoring_argv_problems`), because a
        record that names this box's absolute paths cannot be re-run anywhere else.

    A writer that predates ``config.mode`` is read off the argv it does or does not
    carry, so an old report is judged by what it actually says.
    """
    import re
    problems = []
    declared = board_contract_declared(document)
    if declared != BOARD_CONTRACT_CURRENT:
        problems.append(
            f'BOARD_CONTRACT_NOT_CURRENT: this report declares '
            f'{declared!r}, not {BOARD_CONTRACT_CURRENT!r}, so it is not a current board: '
            f'validate it under the contract it declares (name "board"). The current '
            f'contract is the one that keeps serve_argv and scoring_argv apart and holds '
            f'the scoring command to a portable rendering')
    mode = str((document.get('config') or {}).get('mode') or '')
    if mode not in ('live-decode', 'saved-answers'):
        # A writer that predates this contract: the argv presence is the discriminator.
        mode = 'live-decode' if document.get('serve_argv') else 'saved-answers'
    argv = document.get('serve_argv')
    scoring = document.get('scoring_argv')
    source = document.get('serve_argv_source')
    binary = document.get('serve_binary_sha256')
    device = document.get('device_selection') if isinstance(document.get('device_selection'), dict) else {}
    if mode == 'live-decode':
        if not isinstance(argv, list) or not argv or not all(isinstance(part, str) and part
                                                             for part in argv):
            problems.append('BOARD_SERVE_ARGV_MISSING: a live board must carry the argv that '
                            f'served its rows, got {argv!r}')
        if not isinstance(source, str) or not source.strip():
            problems.append('BOARD_SERVE_ARGV_SOURCE_MISSING: a live board must name where its '
                            'serve argv came from')
        if not isinstance(binary, str) or not re.fullmatch(r'[0-9a-f]{64}', binary or ''):
            problems.append('BOARD_SERVE_BINARY_MISSING: a live board must carry the sha256 of '
                            'the binary that served it, got '
                            f'{binary!r}')
        if device.get('measured') is not True:
            problems.append('BOARD_DEVICE_UNMEASURED: a live board must carry a measured device '
                            f'selection (split and device env), got measured={device.get("measured")!r}'
                            + (f' reason {device.get("reason")}' if device.get('reason') else ''))
        if scoring is not None:
            problems.append('BOARD_LIVE_BOARD_HAS_SCORING_ARGV: a live board was served, so its '
                            f'command belongs in serve_argv; scoring_argv must be null, got {scoring!r}')
    else:
        if argv is not None:
            problems.append('BOARD_SAVED_ANSWERS_NAMES_A_SERVER: no llama-server was started for a '
                            'saved-answers board, so serve_argv must be null; the command that '
                            f'scored the recorded answers belongs in scoring_argv, got {argv!r}')
        if not isinstance(source, str) or 'saved-answers' not in source:
            problems.append('BOARD_SERVE_ARGV_SOURCE_UNNAMED: a saved-answers board must say in '
                            'serve_argv_source that these numbers came from the saved-answers '
                            f'path and that no llama-server was started, got {source!r}')
        if binary is not None:
            problems.append('BOARD_SAVED_ANSWERS_HAS_A_BINARY: a saved-answers board ran no '
                            f'server binary, so serve_binary_sha256 must be null, got {binary!r}')
        if device.get('measured') is True:
            problems.append('BOARD_SAVED_ANSWERS_CLAIMS_A_DEVICE: a saved-answers board measured '
                            'no device selection, but the report says measured=true')
        problems.extend(board_scoring_argv_problems(document))
    return problems


def board_v2_problems(document):
    """The superseded v2 contract: identical, except a saved board's command rode in serve_argv.

    Kept whole so a v2 report keeps validating under the contract it declares. The one
    thing it refuses is being read under itself when it declares another version.
    """
    import re
    declared = board_contract_declared(document)
    if declared != BOARD_CONTRACT_SUPERSEDED:
        problems = [f'BOARD_CONTRACT_NOT_V2: this report declares {declared!r}, not '
                    f'{BOARD_CONTRACT_SUPERSEDED!r}; validate it under the contract it declares '
                    f'(name "board")']
    else:
        problems = []
    mode = str((document.get('config') or {}).get('mode') or '')
    argv = document.get('serve_argv')
    source = document.get('serve_argv_source')
    binary = document.get('serve_binary_sha256')
    device = document.get('device_selection') if isinstance(document.get('device_selection'), dict) else {}
    if mode == 'live-decode':
        if not isinstance(argv, list) or not argv:
            problems.append('BOARD_V2_SERVE_ARGV_MISSING: a v2 live board must carry its serve '
                            f'argv, got {argv!r}')
        if not isinstance(binary, str) or not re.fullmatch(r'[0-9a-f]{64}', binary or ''):
            problems.append('BOARD_V2_SERVE_BINARY_MISSING: a v2 live board must carry the sha256 '
                            f'of the binary that served it, got {binary!r}')
        if device.get('measured') is not True:
            problems.append('BOARD_V2_DEVICE_UNMEASURED: a v2 live board must carry a measured '
                            'device selection')
    elif mode == 'saved-answers':
        if not isinstance(argv, list) or not argv:
            problems.append('BOARD_V2_SAVED_ARGV_MISSING: a v2 saved-answers board carried the '
                            f'scoring command in serve_argv, got {argv!r}')
        if not isinstance(source, str) or 'saved-answers' not in source:
            problems.append('BOARD_V2_SOURCE_UNNAMED: a v2 saved-answers board must name the '
                            f'saved-answers path in serve_argv_source, got {source!r}')
        if binary is not None:
            problems.append('BOARD_V2_SAVED_HAS_A_BINARY: a v2 saved-answers board ran no server '
                            f'binary, got {binary!r}')
    return problems


def route_problems(document):
    """What a route report must state, beyond the shape every field already has.

    Two rules, both of them a defect this project shipped:

    * every option row carries the same keys. A row that drops `gated` or `cost` reads as
      an option that has no such fact, and the per-field schema rules cannot notice an
      omission - only a comparison across rows can (F10);
    * the evidence block carries the keys its own step declares. An `apply` that loses
      `output_sha256` is an apply record nobody can verify, and it still parses.
    """
    problems = []
    decision = document.get('decision') if isinstance(document.get('decision'), dict) else {}
    options = decision.get('options') if isinstance(decision.get('options'), list) else []
    shapes = {frozenset(option) for option in options if isinstance(option, dict)}
    if len(shapes) > 1:
        first = options[0]
        differing = {option.get('id'): sorted(set(first) - set(option))
                     for option in options
                     if isinstance(option, dict) and set(option) != set(first)}
        problems.append('ROUTE_OPTION_KEYS_UNEVEN: decision.options[] must carry one key set on '
                        'every row, or an agent comparing two options reads a missing fact; '
                        f'{differing} drop keys that option {first.get("id")!r} states')
    if decision.get('ranking') != 'no_options' and not decision.get('next'):
        problems.append('ROUTE_NEXT_MISSING: decision.next must be populated unless the step '
                        'offers no option at all, so a reader is never stranded '
                        f'(ranking={decision.get("ranking")!r})')
    required = ROUTE_EVIDENCE_KEYS.get(document.get('step'))
    evidence = document.get('evidence')
    if required and isinstance(evidence, dict):
        absent = [key for key in required if key not in evidence]
        if absent:
            problems.append(f'ROUTE_EVIDENCE_INCOMPLETE: a {document.get("step")} report must '
                            f'carry {absent} in its evidence block: the step measured them and '
                            'dropping one leaves a record nobody can check')
    if document.get('step') == 'apply' and isinstance(evidence, dict):
        problems.extend(_apply_evidence_problems(evidence))
    return problems


def _apply_evidence_problems(evidence: dict) -> list[str]:
    """An apply report states its input digest, and its revert sidecar or the reason for none.

    `revert_sidecar` was required as a string, which made the contract unable to express a
    legitimate success: `route apply --out edited.gguf` writes the edit to a new file, never
    touches the input, and therefore has no sidecar to name. The command refused with
    ROUTE_EVIDENCE_INCOMPLETE on its own documented invocation (README.md:98).

    The fix is not "drop the field" - the field is required because an in-place apply
    without a sidecar is an edit a user cannot undo, which is the worst thing this tool
    could emit. It is: keep it required, let it be `null` for exactly one reason, and make
    the record SAY that reason. A null is legal only with `in_place: false` and a
    non-empty `revert_note`; anything else is refused by name.
    """
    problems = []
    digest = evidence.get('original_sha256')
    if not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None:
        problems.append(
            'ROUTE_APPLY_INPUT_DIGEST_INVALID: an apply report must carry the input '
            "artifact's sha256 as 64 lowercase hex characters, whether or not the step "
            f'modified it (got {digest!r}); the digest is what ties the edit to the bytes '
            'it was planned against')
    sidecar = evidence.get('revert_sidecar', '<absent>')
    in_place = evidence.get('in_place')
    if sidecar is None:
        note = evidence.get('revert_note')
        if in_place is not False:
            problems.append(
                'ROUTE_APPLY_REVERT_UNEXPLAINED: revert_sidecar is null but in_place is '
                f'{in_place!r}; a null sidecar is legal only when the edit went to a new '
                'file (in_place: false), because an in-place edit with no sidecar is an '
                'edit the user cannot undo')
        elif not isinstance(note, str) or not note.strip():
            problems.append(
                'ROUTE_APPLY_REVERT_UNEXPLAINED: revert_sidecar is null with no revert_note; '
                'a null must say why in one sentence (the input was not modified, so there '
                'is nothing to revert), or the next reader cannot tell it from an edit that '
                'lost its sidecar')
    elif not isinstance(sidecar, str) or not sidecar.strip():
        problems.append(
            'ROUTE_APPLY_REVERT_INVALID: revert_sidecar must be the path that restores the '
            f'input, or null with a revert_note when the input was not modified (got '
            f'{sidecar!r})')
    return problems


def _artifact_problems(name, document):
    """Facts that must hold for an artifact whose schema is shape-only.

    adapter.json is the R8 label, so "valid" has to mean more than "the keys are
    there": the merged field must not hold an adapter number and the curve claim
    must be present and true (jdewitt.adapter_card.verify_adapter_card). twin.json
    labels codec-realized numbers against behaviour claims, plan-card.json is the
    manifest of a digest-pinned bundle, and board.command.json must not publish a
    live board whose serve command and device are unknown.
    """
    if name == 'adapter.json':
        from .adapter_card import verify_adapter_card
        return verify_adapter_card(document)
    if name == 'twin.json':
        return _twin_problems(document)
    if name == 'plan-card.json':
        return _plan_card_problems(document)
    if name == 'board.command.json':
        return board_identity_problems(document)
    if name == 'board-v2.command.json':
        return board_v2_problems(document)
    if name == 'board-v1.command.json':
        return board_v1_problems(document)
    if name == 'route.command.json':
        return route_problems(document)
    return []


def validate_artifact(path, name=None):
    """Check one artifact against its published schema. File reads only.

    ``name='board'`` is the contract FAMILY handle: it reads the report's own
    ``board_contract`` declaration and validates it under that contract (see
    ``board_contract_schema``). Naming a board schema explicitly is the strict path —
    ``board.command.json`` means the current contract and will refuse a legacy report
    rather than downgrade it — which is how a caller asks "is this a current board?".
    """
    path = Path(path)
    document = None
    if name == 'board':
        document = json.loads(path.read_text())
        name = board_contract_schema(document)
        if name is None:
            declared = board_contract_declared(document)
            return {'file': str(path.resolve()), 'schema': 'board.command.json',
                    'contract': declared, 'valid': False,
                    'problems': [f'BOARD_CONTRACT_UNKNOWN: this report declares {declared!r}, '
                                 f'which is not a board contract this build knows '
                                 f'({BOARD_CONTRACT_CURRENT!r}, {BOARD_CONTRACT_LEGACY!r}, or no '
                                 f'declaration at all); it cannot be read under any contract here'],
                    'note': 'No contract claims this declaration, so no field was checked.'}
    name = name or infer_schema_name(path)
    if name not in SCHEMAS:
        raise ValueError(f'No published schema for {name!r}; available: {sorted(SCHEMAS)}')
    if document is None:
        document = json.loads(path.read_text())
    problems = validate_against(document, SCHEMAS[name]) + _artifact_problems(name, document)
    if name in BOARD_SCHEMA_NAMES:
        # The contract question is the explanation; the keys it drags with it are the
        # consequence. A caller reading the first line of a refusal sees why the report is
        # not a board of this contract at all, not just one missing field.
        leading = [item for item in problems if item.startswith('BOARD_CONTRACT_')]
        problems = leading + [item for item in problems if not item.startswith('BOARD_CONTRACT_')]
    notes = {
        'adapter.json': 'Shape, version and the R8 card semantics: curve claim, merged-field '
                        'provenance and ratio/ranking agreement.',
        'twin.json': 'Shape, version and the codec-realized/behaviour split: tensor counts, per-row '
                     'codec type, behaviour labelling and both measurement-ledger classes.',
        'plan-card.json': 'Shape, version and the plan-card manifest semantics: signed meta digest '
                          'and payload digest agreement. The bundle bytes are re-hashed by '
                          'release-assemble, which reads the tar.',
    }
    notes['board.command.json'] = (
        'Shape, the current board contract (jdewitt-board-v3), and the live-vs-saved identity: '
        'a live board must carry its served argv, the binary sha256 that ran and a measured '
        'device selection, and no scoring_argv; a saved-answers board must carry no serve argv, '
        'name the saved-answers path in serve_argv_source, claim no serving binary and no '
        'measured device, and carry the command that scored its recorded answers in '
        'scoring_argv rendered portably (repo-relative paths, tool name first).')
    notes['board-v2.command.json'] = (
        'Shape and the superseded v2 contract (jdewitt-board-v2), which put the scoring command '
        'of a saved-answers board in serve_argv and so could record absolute host paths. A v2 '
        'report validates as v2; a report declaring another version does not belong here.')
    notes['board-v1.command.json'] = (
        'Shape and the legacy board contract (jdewitt-board-v1). This contract has no serve '
        'identity: the report is valid only as a v1 board, its numbers are not comparable with a '
        'current board, and the result says which identity fields it carries.')
    note = notes.get(name, 'Shape and version only; digests and semantics are checked by release '
                           'verify commands.')
    result = {'file': str(path.resolve()), 'schema': name, 'valid': not problems,
              'problems': problems, 'note': note}
    if name in BOARD_SCHEMA_NAMES:
        # Stated, not implied: which contract this report was read under and which parts of
        # the serve identity it actually carries, so a legacy board cannot pass silently.
        carried = board_serve_identity_carried(document)
        result['contract'] = carried['contract']
        # `carried` is about a LIVE serve identity (a serve command, the binary that ran
        # it, a measured device); `contract_satisfied` is the verdict for THIS contract,
        # so a current saved-answers board is not misread as a v1 gap.
        carried['contract_satisfied'] = not problems
        result['serve_identity'] = carried
    return result


def verify_all(directory):
    """Check every published artifact found in a directory against its schema. Reads only."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    artifact_names = [name for name in SCHEMAS if not name.endswith('.command.json')]
    checked, missing = [], []
    for name in sorted(artifact_names):
        path = directory / name
        if not path.is_file():
            missing.append(name)
            continue
        document = json.loads(path.read_text())
        problems = validate_against(document, SCHEMAS[name]) + _artifact_problems(name, document)
        checked.append({'file': str(path), 'schema': name, 'valid': not problems, 'problems': problems[:5]})
    return {'directory': str(directory.resolve()), 'checked': checked, 'missing_schemas': missing,
            'valid': all(row['valid'] for row in checked),
            'note': 'Shape and version only for release artifacts; adapter.json also gets its R8 '
                    'card semantics, twin.json its codec-realized/behaviour split, and '
                    'plan-card.json its signed-meta/payload agreement. Digests and claim chains '
                    'are checked by release verify commands.'}
