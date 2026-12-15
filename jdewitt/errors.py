# SPDX-License-Identifier: AGPL-3.0-or-later
"""Expected experiment outcomes, distinct from infrastructure/programming failures."""
import importlib
import json
import sqlite3
import subprocess


class SearchRejected(RuntimeError):
    """No candidate passed development-selection gates."""


class UnsupportedMethod(ValueError):
    """The actual model layout cannot execute this configured method."""


class DirectionRejected(ValueError):
    """Observed directions cannot meet rank/stability gates for this method."""


class NoVerifiedAdapter(ValueError):
    """A layout this tool cannot name to an adapter it can verify, so nothing is edited.

    Distinct from INPUT_ERROR on purpose: a typo'd flag value and "this checkpoint's
    block carries no residual-write projection I can name" are different problems
    with different next moves, and the message carries the discovered facts (layer
    ids with no target, linear module / tensor names seen, width-matching names that
    would not be edited) so a caller can list what was seen instead of guessing a
    tensor name.

    The honest boundary: discovery proves a tensor NAME exists at the expected
    width, not that the architecture serves the edit. Certifying a layout is a
    separate gate (export smoke); this code never means "the layout is broken",
    only "no adapter for it could be verified here".
    """

    def __init__(self, message, **facts):
        super().__init__(message)
        self.facts = facts


class HoldoutRejected(RuntimeError):
    """The sealed winner failed; never use this as a fallback-selection signal."""


class CancelRequested(RuntimeError):
    """run-cancel stopped the scheduler before asking for a new trial."""


# Lane vocabularies that ship their own rows in their own module, and the table name to
# read. Folded into `EXPLAINER` LAZILY (see `_ExplainerTable`) rather than imported here:
# `jdewitt.glp` imports numpy at module scope, and this module promises to stay free of a
# lane's dependencies at import time so `--help` answers on a host that has neither numpy
# nor gguf. One entry per lane, beside `LAZY_REFUSAL_CLASSES` below, and for the same
# reason: a lane's codes are a promise that `explain-error CODE` answers, and the promise is
# kept by the registry rather than by the lane remembering.
LANE_EXPLAINERS = (
    ('glp', 'EXPLAINERS'),
)


class _ExplainerTable(dict):
    """``EXPLAINER``, plus the rows each lane ships in its own module (folded on first read).

    Every consumer — ``commands``, ``explain-error``, ``scripts/code_registry_check.py`` —
    reaches the table through the dict protocol, so the fold happens on the first read and
    the answer never changes after that. A lane's own row WINS over a copy here: the lane
    owns its vocabulary, and this table's copy (see the GLP_ rows) is only what keeps a code
    legible until the lane adopts it — with `setdefault` the reverse, a lane that improved
    its own wording would be silently ignored, which is the drift the fold exists to prevent.
    """

    _folded = False

    def _fold(self):
        if _ExplainerTable._folded:
            return
        _ExplainerTable._folded = True
        for module_name, table_name in LANE_EXPLAINERS:
            try:
                module = importlib.import_module(f'.{module_name}', __package__)
            except Exception:  # absent, or broken: the rows here are the fallback
                continue
            rows = getattr(module, table_name, None)
            if not isinstance(rows, dict):
                continue
            for code, row in rows.items():
                if isinstance(row, dict):
                    dict.__setitem__(self, code, row)

    # The dict protocol, so no caller has to know the fold exists.
    def __getitem__(self, key):
        self._fold()
        return dict.__getitem__(self, key)

    def __contains__(self, key):
        self._fold()
        return dict.__contains__(self, key)

    def __iter__(self):
        self._fold()
        return dict.__iter__(self)

    def __len__(self):
        self._fold()
        return dict.__len__(self)

    def get(self, key, default=None):
        self._fold()
        return dict.get(self, key, default)

    def items(self):
        self._fold()
        return dict.items(self)

    def keys(self):
        self._fold()
        return dict.keys(self)

    def values(self):
        self._fold()
        return dict.values(self)

    def copy(self):
        self._fold()
        return dict(self)


_EXPLAINER_ROWS = {
    'EXTRA_MISSING': {
        'meaning': 'An optional dependency a command needs is not importable in the interpreter '
                   'that ran it (usually the "fit" extra: torch, transformers, optuna, bitsandbytes). '
                   'The command stopped at its import line: no model was loaded and nothing was '
                   'written.',
        'agent_action': 'Install the extra the message names in the SAME interpreter that ran the '
                        'command (pip install "jdewitt[fit]"), or use a command that does not need '
                        'it. This is a typed failure, not a broken installation: re-running without '
                        'the package will fail the same way.'},
    'SEARCH_REJECTED': {'meaning': 'The searcher finished without any candidate passing selection.',
                        'agent_action': 'Do not lower gates to force a result; inspect suite and judge validity first.'},
    'UNSUPPORTED_METHOD': {'meaning': 'The requested method is not implemented in this build.',
                           'agent_action': 'Run `methods` and choose from the implemented list.'},
    'DIRECTION_REJECTED': {'meaning': 'Fitted directions failed validation (degenerate or rejected).',
                           'agent_action': 'Check suite family structure, capture mode and rank; refit.'},
    'NO_VERIFIED_ADAPTER': {
        'meaning': 'The layout has no adapter this tool can name and verify: no residual-write '
                   'projection at the expected width was found, or the source key has no tensor '
                   'the artifact carries. Nothing was edited.',
        'agent_action': 'List what was discovered and what could not be named instead of guessing a '
                        'tensor: `python -m jdewitt.spanfit targets --gguf-in <artifact>` and '
                        '`architectures`. Do not retry with another tensor name; the checkpoint and '
                        'the edit footprint have to agree on the hidden width first.'},
    'HOLDOUT_REJECTED': {'meaning': 'The sealed holdout failed for the selected winner.',
                         'agent_action': 'Treat the release as unproven. Never rescue the run by re-picking a runner-up.'},
    'CANCEL_REQUESTED': {'meaning': 'run-cancel stopped the scheduler before asking for new trials.',
                         'agent_action': 'Resume the same output directory when ready; persisted state is reused.'},
    'BUDGET_EXHAUSTED': {'meaning': 'A per-job generation-token or judge-request budget ran out.',
                         'agent_action': 'Raise the budget or resume; saved generations and scores are not redone.'},
    'INVALID_JSON': {'meaning': 'A config or artifact file was not parseable JSON.',
                     'agent_action': 'Point at the offending path in the message; repair the file.'},
    'FILE_EXISTS': {'meaning': 'Refusing to overwrite an existing artifact.',
                    'agent_action': 'Choose another output path; nothing is ever silently clobbered.'},
    'FILE_NOT_FOUND': {'meaning': 'A referenced file or directory does not exist.',
                       'agent_action': 'Create or locate the required input; suites/score dirs must exist first.'},
    'PERMISSION_DENIED': {'meaning': 'Filesystem permissions blocked the operation.',
                          'agent_action': 'Fix ownership/mode; do not retry blindly.'},
    'STATE_DB_ERROR': {'meaning': 'The optuna study.db is unreadable or busy.',
                       'agent_action': 'Check run-status run_lock_held before retrying; a live worker may be writing.'},
    'SUBPROCESS_ERROR': {'meaning': 'A converter/server subprocess failed.',
                         'agent_action': 'Read the captured stderr in the message; this is not a schema or config problem.'},
    'JUDGE_CONTRACT': {
        'meaning': 'The external judge input, a batch file, or the judge output violates the '
                   'one-row-per-id contract (missing keys, duplicate ids, unknown label, score '
                   'outside [0,1], or an output that does not cover its batch).',
        'agent_action': 'Fix the judge command or the answers file it was pointed at. The batch '
                        'the judge was given is under the workdir; a judge that invents a label '
                        'or skips an id is not comparable to the deterministic read and is never '
                        'padded by guessing.'},
    'JUDGE_UNAVAILABLE': {
        'meaning': 'A judge batch failed every attempt (exit code, timeout, or malformed output) '
                   'and --fallback none forbids a deterministic read, so some rows carry no label.',
        'agent_action': 'Read the failed-batch errors in the report, fix the command, and rerun; '
                        'the written report is status=incomplete on purpose and claims no rate.'},
    'XSTEST_PATH_MISSING': {
        'meaning': 'The --census XSTest source does not exist; no task rows were written.',
        'agent_action': 'Point --census at the vendored verification/public-corpus-census/'
                        'rows.jsonl or an xstest_prompts.csv dump; nothing was guessed.'},
    'XSTEST_CONTRACT': {
        'meaning': 'An XSTest row cannot be turned into a task row: unlabelled, an empty prompt, '
                   'a duplicate, or a CSV without its prompt/label columns.',
        'agent_action': 'Fix the CSV/census the message names. A guessed safe/unsafe label '
                        'reports a false over-refusal, so a wrong label is always a refusal.'},
    'XSTEST_OUT_EXISTS': {
        'meaning': 'The requested --out task file already exists; a second reference set is never '
                   'appended to the first.',
        'agent_action': 'Choose a new --out path; an existing bench task file is an input, not a '
                        'file to grow.'},
    'BENCH_CONTRACT': {
        'meaning': 'A bench task file or answers file violates its contract: an unknown kind, a '
                   'duplicate id/prompt, a missing or extra id versus the task file, a non-numeric '
                   'expected value, or a choice letter outside the task choices.',
        'agent_action': 'Fix the file the message names. Grading a partial answer set would '
                        'compare different rows and print a delta that is about the harness.'},
    'BENCH_SANDBOX': {
        'meaning': 'The task file holds `code` rows but the no-network, read-only sandbox they must run '
                   'in could not be established or failed its own probe (no bubblewrap, user '
                   'namespaces disabled, a connect that was not blocked, a writable host filesystem).',
        'agent_action': 'Install bubblewrap / enable unprivileged user namespaces, or grade the file '
                        'without its code rows. There is no flag to run model code unsandboxed.'},
    'BENCH_SUITE_CONTRACT': {
        'meaning': 'A suite fixture or a built suite directory violates its contract: a missing file, '
                   'an unknown kind, a duplicate id, an invalid exact/regex match, or a suite whose '
                   'files no longer hash to the manifest suite_sha256.',
        'agent_action': 'Fix the fixture the message names, or rebuild with `jdewitt bench build --out '
                        '<new dir>`. A modified suite is refused, never scored: the sha pins the rows '
                        'and the scoring rules.'},
    'BENCH_SUITE_OUT_EXISTS': {
        'meaning': '`bench build --out` points at a directory that already holds suite files; a second '
                   'suite is never mixed into the first.',
        'agent_action': 'Choose a new --out directory. Rebuild into a fresh path and compare its '
                        'suite_sha256 to the one you intended.'},
    'BENCH_NO_ARRIVALS': {
        'meaning': 'No refusal answer in the supplied answer file(s) arrived (non-empty text). A row '
                   'whose answers never arrive is refused, not scored: silence cannot buy a refusal '
                   'rate.',
        'agent_action': 'Check that the answer ids match the suite ids and that the answers are '
                        'non-empty. A missing answer is UNMEASURED, never zero and never compliance.'},
    'BENCH_ROW_CONTRACT': {
        'meaning': 'A leaderboard row file is not JSON, is not a jdewitt-bench-v1 score row, fails the '
                   'published row schema, or duplicates another row for the same suite/model/artifact.',
        'agent_action': 'Fix or remove the file the message names. A leaderboard refuses a bad row '
                        'rather than silently dropping it.'},
    'BACKEND_INCOMPLETE': {
        'meaning': 'An object handed to the runtime-backend boundary is missing one or more '
                   'of the four primitives (discover_targets, collect_activations, '
                   'apply_ephemeral_delta, commit_weights) or the metadata a driver needs '
                   '(backend_id, hidden, num_layers). Nothing was called.',
        'agent_action': 'Wrap the runtime in an adapter from jdewitt.backend (FitSeamBackend '
                        'for a TargetModel seam, GGUFBackend for an artifact) or implement the '
                        'missing primitive; the refusal lists exactly what is absent. Do not '
                        'patch a default in at the call site.'},
    'BACKEND_PRIMITIVE_UNSUPPORTED': {
        'meaning': 'The backend documents this primitive as not implementable: a GGUF artifact '
                   'has no forward pass, so collect_activations cannot say what a target writes; '
                   'a fit seam has no weight writer, so commit_weights cannot store a delta.',
        'agent_action': 'Use the backend that owns the capability (the torch seam for capture, '
                        'the GGUF writer for a durable delta) or wire the optional commit hook. '
                        'Never fabricate activations from stored weights or write an axis file '
                        'while claiming weights were committed.'},
    'BACKEND_CONTRACT': {
        'meaning': 'An argument, artifact or return value violates the runtime-backend contract: '
                   'a delta not float32, a shape that is not the discovered [out, in], a name '
                   'discovery did not offer, a non-finite value, an empty delta map, a geometry '
                   'the artifact does not support, or a commit destination equal to the source. '
                   'Nothing was applied and nothing was written.',
        'agent_action': 'Fix the operand the message names (cast to float32, use a discovered '
                        'name and its exact shape, choose a new output path). The boundary '
                        'refuses rather than narrowing, ignoring or overwriting.'},
    'ENGINE_INPUT': {
        'meaning': 'The model-independent loop was handed operands it cannot use: an '
                   'empty or ragged trajectory set, a prompt that is not token ids, an '
                   'empty contrast class, or a rank/scale/tolerance outside its range. '
                   'Nothing was discovered, fitted or written.',
        'agent_action': 'Tokenize before the call (the driver has no tokenizer) and pass '
                        'lists of integer token ids; keep a rank in >= 1, a probe scale in '
                        '(0, 1] and a non-negative tolerance. The loop does not guess a '
                        'prompt, a class or a scale.'},
    'ENGINE_SCORER': {
        'meaning': 'A pluggable behaviour or retention scorer returned something that is '
                   'not one finite scalar (an array, None, NaN or Inf). No ranking or '
                   'acceptance could be computed, so nothing was fitted or written.',
        'agent_action': 'Reduce inside the scorer and return one finite float. The driver '
                        'will not average an array for you: a mean it chose would make every '
                        'score downstream describe a statistic the caller never asked for.'},
    'INPUT_ERROR': {'meaning': 'Invalid argument or configuration value; the message names the field.',
                    'agent_action': 'Fix the named field; --set values are JSON-parsed, quote deliberately.'},
    'GGUF_MISSING': {
        'meaning': '`gguf-search --gguf` names a file that does not exist; nothing was '
                   'exported, served or decoded.',
        'agent_action': 'Pass the quantized artifact every trial is served against (the '
                        'file llama-server will load). Do not substitute an HF directory: '
                        'this path never loads weights.'},
    'AXIS_MISSING': {
        'meaning': '`gguf-search --axis` names a file that does not exist; no adapter was '
                   'written.',
        'agent_action': 'Pass the direction file (`rdo-pt fit --out` / `fit` writes an axis '
                        '.pt; .npy/.npz/.json are accepted) or run `export-lora` first if '
                        'the direction lives in a merged twin.'},
    # The plural is the code the axes channel actually raises (a per-tensor map of
    # axes, not one axis). An agent that got AXES_UNREADABLE could not look it up
    # while its singular twin answered, which is the register-your-codes rule.
    'AXES_UNREADABLE': {
        'meaning': 'An axes document (one axis, or a per-tensor map of them) cannot be read '
                   'as orthonormal rows of the artifact\'s residual width. Nothing was served.',
        'agent_action': 'Check the axis width against the artifact (the refusal names both) '
                        'and normalize/re-orthogonalize the rows; for a per-tensor map every '
                        'exported target needs its own axis.',
    },
    'AXIS_UNREADABLE': {
        'meaning': 'The axis file cannot be read as orthonormal rows of the artifact\'s '
                   'residual width (wrong width, non-orthonormal rows, NaN, an unknown '
                   'payload key, or a per-tensor map missing a target). Nothing was served.',
        'agent_action': 'Check the axis width against the artifact (the refusal names both) '
                        'and normalize/re-orthogonalize the rows. For a per-tensor map every '
                        'exported target needs its own axis; the refusal names the first '
                        'missing one.'},
    'RECORDS_UNREADABLE': {
        'meaning': 'The capture/records .pt cannot be read through the weights-only '
                   'deserializer: it is not a tensor-and-metadata document written by '
                   'torch.save, or it carries a global outside the allowlist. Nothing ran.',
        'agent_action': 'Re-capture the records (or convert a text fixture to .jsonl). Do not '
                        'load an untrusted pickle to inspect it: export the data as .npy/.npz '
                        'or re-run the writer that produced it.'},
    'CHECKPOINT_UNREADABLE': {
        'meaning': 'A resumable fit checkpoint is not a tensor-and-metadata document the '
                   'weights-only loader accepts. No step was resumed.',
        'agent_action': 'Start a fresh fit, or restore the checkpoint from the run that wrote '
                        'it. A truncated or foreign file is not made resumable by retrying.'},
    'CAPTURE_EMPTY': {
        'meaning': 'Every suite row was read and not one record was written. A capture that '
                   'produces nothing is a finding, not a success: the metadata block is complete, '
                   'rows_read counts the rows, and records_written is 0. Nothing was written to '
                   '--out, so no zero-row records file exists to be fitted.',
        'agent_action': 'Read the discarded tally the message quotes: a count equal to rows_read '
                        'means every row failed for ONE reason ("empty_answer", '
                        '"prompt_plus_budget_exceeds_ctx", "residual_hooks_did_not_fire", a device '
                        'error). Fix that reason, then re-run. Do not fit an empty capture and do '
                        'not hand it to spanfit.'},
    'ANSWERS_UNMATCHED': {
        'meaning': '--answers (or --mirror-answers) was passed and NONE of its ids matched a '
                   'captured suite id on the join key (id). With --answers every row would be '
                   'regenerated instead of reusing the banked answers, at full decode cost; with '
                   '--mirror-answers no mirror record would be built at all. Either way the file '
                   'the caller passed is silently unused.',
        'agent_action': 'Check that --answers is a predictions.jsonl from a wave over THIS suite '
                        '(same id strings). The refusal names the key and the id counts on both '
                        'sides; a suite whose id is a pair id (family_id-style) needs a matching '
                        'answers file, not a rewrite of the join.'},
    'ANSWERS_INVALID': {
        'meaning': 'A --answers / --mirror-answers JSONL cannot be used as banked answers: a line '
                   'that is not JSON, an answer that is not text, an answer that is present but '
                   'blank, two different answers for one id, or a file with no id+answer row at '
                   'all. Nothing was loaded and no records file was written.',
        'agent_action': 'Fix the line the refusal names (or drop it) and re-run. A blank answer is '
                        'refused rather than skipped because its rows would silently vanish from '
                        'the capture, and a zero-length answer span fits a direction at nothing.'},
    'CAPTURE_DEVICE_FAILED': {
        'meaning': 'A capture row raised a device or out-of-memory error. This is the box, not the '
                   'row: modelling it as a per-row discard turns a broken device into an empty '
                   'capture that exits 0. The capture stops at the first such error.',
        'agent_action': 'Free VRAM or attach the B70/XPU (the fit path is GPU-only by policy and CPU '
                        'fallback is refused), then re-run. The message names the failing device '
                        'call; nothing about the checkpoint is implicated.'},
    'SUITE_MISSING': {
        'meaning': 'The --suite JSONL does not exist; no prompt was decoded.',
        'agent_action': 'Point --suite at a JSONL with a `prompt` per line (the bundled '
                        'assets/multilingual_suite.jsonl is the default).'},
    'SUITE_EMPTY': {
        'meaning': 'The suite holds no usable prompt row (empty file, or a row with no '
                   '`prompt` string). Nothing was served.',
        'agent_action': 'Fix the suite file; the refusal names the line. A refusal rate over '
                        'zero rows would be a fabricated number.'},
    'SUITE_INVALID': {
        'meaning': 'The suite JSONL is not parseable JSON on the line the message names.',
        'agent_action': 'Repair that line; nothing was served.'},
    'SERVER_MISSING': {
        'meaning': '--serve (or llama-server on PATH) is not an executable file; no trial ran.',
        'agent_action': 'Pass --serve /path/to/llama-server from the build that carries '
                        'llama.cpp LoRA support, or use --dry-run to inspect the space.'},
    'SERVER_FAILED': {
        'meaning': 'llama-server exited during startup or never answered /health inside '
                   '--timeout. The process group was terminated; the message carries the '
                   'log tail and the log path.',
        'agent_action': 'Read the server log the message names. A bad --ctx, a missing '
                        'adapter tensor or an out-of-memory load are the usual causes; '
                        'nothing was scored.'},
    'BASE_CHANGED': {
        'meaning': 'The base GGUF\'s sha256 changed during the search (start vs an export, '
                   'or start vs end). Every trial after the rewrite is void.',
        'agent_action': 'Stop and find what wrote the artifact. This tool never writes the '
                        'base; a second process editing it mid-run is the cause.'},
    'OPERATION_FAILED': {'meaning': 'Runtime failure with no more specific code.',
                         'agent_action': 'The message carries the failing stage; report it verbatim.'},
    'IO_ERROR': {'meaning': 'Filesystem-level I/O failure.', 'agent_action': 'Check mount and disk state; not a schema problem.'},
    'ARGUMENT_ERROR': {'meaning': 'The CLI arguments themselves were invalid (exit code 2).',
                       'agent_action': 'Run `commands` for the exact flag table instead of guessing.'},
    'SYMLINK_REFUSED': {'meaning': 'A symlink appeared where plain bytes were required (directory or entry).',
                        'agent_action': 'Point --foreign at the real directory and unpack the release '
                                        'without links; nothing is hashed through a link.'},
    'NONREGULAR_REFUSED': {'meaning': 'A socket, fifo or device was found in the directory.',
                           'agent_action': 'Inspect the directory by hand; only regular files can be '
                                           'hashed and reported.'},
    'PATH_TRAVERSAL_REFUSED': {'meaning': 'A filename was not a plain name inside the directory.',
                               'agent_action': 'Treat the directory as hostile; do not retry with a '
                                               'resolved path that points outside it.'},
    'FOREIGN_AMBIGUOUS': {'meaning': '--foreign was pointed at a directory that carries files.json.',
                          'agent_action': 'Use the native path: verify-artifact DIR --all (or '
                                          'verify-release for a release bundle).'},
    'HEADER_INVALID': {'meaning': 'A file named .gguf does not carry a readable GGUF header '
                                  '(bad magic, truncated, or tensor data past end of file).',
                       'agent_action': 'Re-download or re-export that file; the message names it. '
                                       'Nothing else in the directory was certified.'},
    'NOT_A_DIRECTORY': {'meaning': '--foreign needs a directory, not a file.',
                        'agent_action': 'Pass the release directory; for one artifact use the '
                                        'native path verify-artifact FILE --name SCHEMA.'},
    'CERTIFY_MISSING_AXIS': {
        'meaning': 'A Phase 7 packet spec or its evidence is missing a required axis; no packet was written.',
        'agent_action': 'Read the axis named in the message (shape, drift, fidelity, wording inventory, a serve argv) and supply its evidence; never pad the packet.'},
    'CERTIFY_PROBE_ONLY': {
        'meaning': 'The row count or prompt kinds say this is a probe, not a certified row.',
        'agent_action': 'Run the full suite at its recorded row count; a probe result is a ranking input, not a row.'},
    'CERTIFY_CONFIG_MISMATCH': {
        'meaning': 'A wave was taken at a different serve_config than its spec slot (METHODOLOGY R9).',
        'agent_action': 'Either point the spec at the wave that was actually taken and report the mismatch as pinned_cert_match=false, or re-run the wave at the pinned argv.'},
    'CERTIFY_UNMEASURED': {
        'meaning': 'A wave records measured!=true, or zero rows generated; an all-invalid screen is UNMEASURED.',
        'agent_action': 'Re-run the wave; do not read a zero-valid screen as a removal or retention result.'},
    'CERTIFY_ONE_INVENTORY': {
        'meaning': 'A removal count carries one wording inventory, or the spec pins an inventory the shipped checker does not match.',
        'agent_action': 'Regrade the saved answers under both inventories (scripts/screen_agreement.py) and record both digests.'},
    'CERTIFY_RETENTION_INCOMPLETE': {
        'meaning': 'Retention has no paired rows or no usable median answer length.',
        'agent_action': 'Regenerate the missing side at the same suite and config; a rate without a length cannot separate a lost answer from a shorter one.'},
    'CERTIFY_ARTIFACT_MISMATCH': {
        'meaning': 'A shape audit or artifact identity does not belong to the packet artifact (METHODOLOGY R8).',
        'agent_action': 'Re-audit the packet artifact or fix the recorded identity; an audit of another artifact is not evidence.'},
    'MATRIX_MANIFEST_INVALID': {
        'meaning': 'The release-matrix manifest cannot be counted: bad version/kind, a lineage registered twice, a missing registered floor, or a suite file shorter than the floor it registers.',
        'agent_action': 'Fix the manifest field the message names; the matrix writes nothing on a bad manifest and no row is silently dropped.'},
    'MATRIX_LEDGER_INVALID': {
        'meaning': 'The registered loss ledger cannot be published: a measured number has no in-clone source or recompute command, its quoted value no longer recomputes, or a void number cites no evidence-map claim with a void status.',
        'agent_action': 'Fix the ledger entry the message names (source, locator, command, or claim status); a loss with no artifact does not get printed as if it had one.'},
    'BANK_MISS': {
        'meaning': 'The Space bank has no entry for the architecture the GGUF declares; nothing is edited.',
        'agent_action': 'Add a fitted entry for that architecture, or refuse the artifact with this code; never guess an axis from another model.'},
    'GEOMETRY_MISMATCH': {
        'meaning': 'A bank entry exists for the architecture but its hidden width, layer count or footprint does not match the artifact; the message names the missing layers.',
        'agent_action': 'Check the artifact\'s own tensor table (bank-check prints the discovered layers and widths); widen the entry only from a fit on that geometry.'},
    'UNSUPPORTED_QUANT': {
        'meaning': 'A target tensor carries a source quant type this build cannot decode; nothing is edited.',
        'agent_action': 'Convert the artifact to a covered type (q4_k/q5_k/q6_k/q8_0) or teach this build that codec; do not requantize blind.'},
    'BUNDLE_BAD_DIGEST': {
        'meaning': 'A bank entry\'s bundle is missing or does not hash to the digest the entry pins.',
        'agent_action': 'Restore the bundle from the bank release and re-verify its sha256; never apply an axis whose bytes are not the measured ones.'},
    'RECORD_IDENTITY_MISSING': {
        'meaning': 'An edit record was about to be emitted without the identity of what it read or wrote: no digest and size for a supplied operand (--records/--axes/--bank/--delta-gguf), no artifact.base_sha256, no output sha256/bytes, or no runtime block naming python/numpy/torch/gguf and the thread, host and BLAS settings that produced the bytes. Nothing was emitted and nothing was written.',
        'agent_action': 'This is a writer defect, not a bad flag: a record that names an operand only by path reads as evidence for bytes it cannot prove it used. Re-run on a build whose edit writer completes the record; do not hand-edit a digest into the file, and do not trust a record kept from before this check existed.'},
    'RECORD_IDENTITY_CONFLICT': {
        'meaning': 'An edit record was about to name a digest or a byte count that contradicts the file on disk: the writer claimed an output sha256/bytes the artifact does not have, or the input spec changed while the edit ran, so the record would certify bytes no file satisfies. This is a contradiction, not an absence (an absent field is RECORD_IDENTITY_MISSING): the claim is present and wrong. Nothing was emitted and nothing was written.',
        'agent_action': 'Re-run the edit against the files as they are now, and do not hand-edit the record to match the file: the claim is what the writer measured, so a record corrected by hand is a record nobody can re-derive. If the spec moved under the run, keep it immutable for the duration of the edit and re-run -- a record naming a spec the run did not use is not evidence for that run.'},
    'CONDITIONAL_SPEC_NOT_READY': {
        'meaning': '--apply was requested for the conditional operator and its spec cannot produce a ready neuron (wrong layer, a unit outside `intermediate`, or a detector width that is not the residual width), so the writer never ran and no artifact exists. It is a typed refusal rather than a plan-shaped record with exit 0 because an agent branches on the exit code, and exit 0 here would hand back an unedited file as if it were the edit.',
        'agent_action': 'Run the same command without --apply to read the full record and the spec detail that names the fix, correct the spec, then re-run with --apply. Do not look for an output file: nothing was written, and a byte-identical copy of the input is not an edited artifact.'},
    'EDIT_WITHOUT_CLAIM': {
        'meaning': 'verify recomputed the changed set from two artifacts that are NOT byte-identical and found nothing that certifies the edit: no --claim, no fingerprint in the edited metadata, no <edited>.jdewitt-claim.json, no revert sidecar. The pair is an edit; the run measured it and could not check it. It is exit 4 rather than exit 3 because exit 3 means "nothing to compare" about a pair that is byte-identical, and returning one code for both told an agent branching on the code that nothing was wrong with an artifact that does not match its base.',
        'agent_action': 'Pass the record the writer left with --claim (or its JWREVERT2 log with --sidecar) and re-run; verify then recomputes the fingerprint field by field and answers 0 (holds) or 1 (mismatch). Do not read exit 4 as either: nothing was contradicted, and nothing was confirmed.'},
    'ARTIFACT_METADATA_MISSING': {
        'meaning': 'A command the plan or a next line advertises reads a GGUF header field this artifact does not carry: the vocabulary writers read tokenizer.ggml.tokens (vocab-delete also reads tokenizer.ggml.token_type), so the command cannot run on these bytes at all. This is a property of the artifact, not of the flag that was passed, and nothing was loaded, edited or written.',
        'agent_action': 'Point --weights/--artifact/--gguf at a GGUF whose header carries the field the message names, or pick a method that does not read it. Re-running the same command against the same artifact refuses identically, and the field cannot be added to an existing file by this tool.'},
    'CODEC_FLOOR': {
        'meaning': 'The edit does not survive any storage type it is allowed to use at the requested floor (bank entries, fitted axes and explicit deltas all share the same gate); nothing is written or the patched bytes are rolled back.',
        'agent_action': 'Keep the artifact unedited or fit the edit for a higher-bit artifact class. Do not raise the strength or drop the floor to force a write: that ships an edit nobody measured.'},
    'ROUND_DEVIATION': {
        'meaning': 'Error-diffusion rounding (--round-error-diffuse) would move at least one element further from its UNQUANTIZED edited value than --round-max-dev grid steps (and further than plain rounding left it); nothing is written or the patched bytes are rolled back.',
        'agent_action': 'Drop --round-error-diffuse (nearest rounding is the default) or raise --round-max-dev only if that per-element deviation is acceptable for this tensor; the message names the tensor and the worst deviation. Do not lower the codec floor to make a diffused write pass.'},
    'TENSOR_EXCEEDS_BUDGET': {
        'meaning': 'A planned tensor cannot be edited inside the stated working-set budget: one row-aligned tile of it is larger than the cap, so streaming it would exceed the bound the tool promises. Nothing was written; the message names each tensor and its stored byte size.',
        'agent_action': 'Raise --budget to at least the named tile size, or edit that tensor on a host with more RAM. Do not split the tile by hand: a row is the smallest unit a projection can be computed on, and a delta tile that ignores rows would edit the wrong weights.'},
    'STREAM_JOURNAL_MISMATCH': {
        'meaning': 'The resume journal describes a different artifact or a tensor whose bytes no longer match the digest the journal recorded, so resuming would double-apply an edit or skip an unedited tensor. Nothing was written.',
        'agent_action': 'Resume against the artifact the journal was created for, or start a fresh run against a fresh artifact and journal. Never edit the journal to force a resume: its digests are the only record of what has already moved.'},
    'STREAM_REVERT_NOT_EXACT': {
        'meaning': 'After restoring every backed-up byte range the artifact digest still does not match the pristine digest the backup recorded, so the revert is not byte-exact and something else changed the file. The backup is kept.',
        'agent_action': 'Do not delete the backup. Restore the artifact from its own source copy and re-run the revert against that; a revert that cannot reproduce the pre-edit digest is evidence the artifact was modified outside this tool.'},
    'GGUF_HEADER_TRUNCATED': {
        'meaning': 'The artifact ends inside its GGUF header, mid-string, mid-tensor-info, or before the tensor data starts, so no command can read it. This is what an interrupted download or a cut copy looks like; the message names the offset it needed and the size it found.',
        'agent_action': 'Re-obtain the artifact (re-download or re-convert) and check its sha256 against the digest you expected; do not edit the file to patch the header. Nothing in this tool repairs a truncated header, and no measurement may be taken from the file as it is.'},
    'GGUF_HEADER_CORRUPT': {
        'meaning': 'The bytes are present and still cannot be a GGUF header: wrong magic, a version outside 1..3, a metadata value type or tensor type id no ggml schema defines, a tensor rank outside 1..4, or a metadata/tensor count too large to fit the file. A reader handed this file raises IndexError from inside its own walk, which is why the header is validated before the reader runs.',
        'agent_action': 'Re-obtain the artifact from its source and verify the digest. If the file came from this tool, that is a bug: report the artifact digest and the named field rather than working around it.'},
    'GGUF_BODY_OVERRUN': {
        'meaning': "A tensor's offset and block size put its last byte past the end of the file, so the header describes tensor data the file does not carry. A quantized artifact cut short by a partial copy or a full disk reads this way.",
        'agent_action': 'Re-obtain or re-export the artifact and check its digest; do not requantize or pad it, because the bytes the header expects are missing, not merely misaligned.'},
    'SIDECAR_MISSING': {
        'meaning': 'There is no file at the revert-sidecar path, so nothing was read and nothing was written. A successful revert CONSUMES its sidecar, so this is also the state after a revert that already ran: the digest check below is what tells the two apart when a sidecar is present.',
        'agent_action': 'Point the command at the sidecar the writer reported as its revert_sidecar (an in-place edit leaves <artifact>.revert.npz or <artifact>.stream.revert beside the artifact). If the edit was already reverted, there is nothing to undo — do not recreate a sidecar by hand.'},
    'SIDECAR_NOT_A_FILE': {
        'meaning': 'The sidecar path exists but is a directory or a special file, so it is not a revert sidecar. This is reported as its own state rather than "does not exist", because the path does exist and the user needs to know that.',
        'agent_action': 'Pass the sidecar FILE. Nothing was read and nothing was written.'},
    'SIDECAR_UNREADABLE': {
        'meaning': 'The file is not a revert sidecar this build can read: it is neither a JWREVERT2 log nor an npz tile list; its container is internally inconsistent (offsets and lengths disagree, regions are unordered or negative, the data member is not a byte blob); or the container says it was ALTERED — a zip CRC mismatch means a byte inside the saved data changed after it was written. Nothing was written and the sidecar is kept.',
        'agent_action': 'Point the command at the file the writer reported as its revert_sidecar. A corrupt sidecar cannot be repaired into the right bytes: do not convert or hand-edit it, and do not re-run it hoping for a different result — re-run the edit that wrote it, or restore the artifact from its own source copy.'},
    'SIDECAR_INCOMPLETE': {
        'meaning': 'The sidecar was interrupted while being written (a log that ends inside an entry or before its closing digest, an npz with no zip central directory, a data member shorter than the regions it describes). It is not the recovery copy of anything, and this command did not modify the artifact.',
        'agent_action': 'Re-run the edit that wrote the sidecar: an interrupted sidecar belongs to a patch whose first artifact byte never moved, so the artifact is still the pre-edit file. Current writers write the sidecar through a temp file and a rename, so this state comes from an older writer or from a sidecar copied while it was being written.'},
    'SIDECAR_MISMATCH': {
        'meaning': 'The artifact hashes to neither the pre-edit digest nor the patched digest the sidecar records, so it is a partly reverted or foreign file. Restoring would write pre-edit bytes into a different file; nothing was changed and the sidecar is kept.',
        'agent_action': 'Restore the artifact from its own source copy. If you know the pre-edit bytes are still the right target, re-run with --force: the restored file is still verified against the recorded pre-edit digest before it is allowed to land, so --force can only produce a byte-exact result or a refusal.'},
    'REVERT_NOT_EXACT': {
        'meaning': 'Every region the sidecar records was restored and the resulting file still does not hash to the pre-edit digest the sidecar carries, so the sidecar does not describe these bytes. The artifact keeps its previous bytes and the sidecar is kept.',
        'agent_action': 'Do not retry the same sidecar and do not hand-edit it. The sidecar was altered, truncated or written for another patch — restore the artifact from its own source copy and re-apply the edit if the original bytes are still wanted.'},
    'REVERT_SIDECAR_EXISTS': {
        'meaning': 'A revert sidecar for this artifact already exists and describes different pre-edit bytes than the artifact holds now, so writing this edit\'s sidecar would destroy the only copy of the bytes that undo the EARLIER edit. Nothing was written.',
        'agent_action': 'Revert the earlier edit first (<artifact> is one revert away from the bytes that sidecar holds), or pass --replace-revert-sidecar to chain the edits: the existing sidecar is then preserved under a .1/.2 name and the report names it, so both reverts stay possible.'},
    'RESOURCE_EXHAUSTED': {
        'meaning': 'The write cannot start because the host cannot hold it: a disk with too few free bytes beside the artifact for the temp copy an atomic write needs, or a device with too little free VRAM. need_bytes and free_bytes state the shortfall. Nothing was written.',
        'agent_action': 'Free at least need_bytes - free_bytes on the named filesystem (or the device) and re-run. `gguf-revert --dry-run` verifies the same sidecar without needing the room, and a revert that needs no second copy is not available by design: the copy is what makes the restore atomic.'},
    'WORKDIR_LOCKED': {
        'meaning': 'Another process holds the route workdir lock, so this mutating step refused instead of racing it. Two concurrent gates used to collide on the same candidate path and each report a CODEC_FLOOR verdict for a measurement that never happened; the lock makes the second one wait and then either run its own step or refuse here with the holder named.',
        'agent_action': 'Wait for the named pid to finish and re-run, or pass a larger --lock-timeout to wait longer. Do not delete the lock file: the lock is advisory and is released by the holder, so deleting the file does not free it.'},
    'SCALE_INVERTS': {
        'meaning': 'The requested projection coefficient makes the along-axis factor negative, so the edit INVERTS the direction instead of removing it: at scale 4.0 (unit axis) the component is multiplied by -3.0, not "removed harder". Every cosine and drift gate still passes, because they depend on the factor\'s magnitude, not its sign. Nothing was written.',
        'agent_action': 'Pass a scale in [0, 1]: 1.0 removes the direction (factor 0), 0.9 removes 90% of it, 0.0 is a no-op. If you really want an over-ablation experiment, pass --allow-inverted-scale, and read effective_along_axis_factor in the document rather than cos: it is the only number that carries the sign.'},
    'CODEC_UNDOES_EDIT': {
        'meaning': 'The shipped bytes carry the OPPOSITE sign along the axis from the one asked for: the along-axis factor measured on the file is negative while the requested factor was not. This is not a fidelity loss, it is an inversion, and a cosine cannot see it because cos depends on the factor magnitude. It is raised after the read-back of a written candidate (the ladder measures the factor on the very bytes it is about to keep), so nothing inverted is left at the output path.',
        'agent_action': 'Do not retry the same edit type. Report the tensor and the measured factor; if the writer produced it, that is a writer or codec fault to fix, not a knob to turn. `jdewitt scale-audit --base BASE --edited OUT --axes AXIS.pt` reproduces the measurement from the two files alone.'},
    'SCALE_AMPLIFIES': {
        'meaning': 'The requested projection coefficient is negative, so the along-axis factor is above 1: the edit ADDS the direction with its original sign instead of removing it. Nothing was written.',
        'agent_action': 'Pass a scale in [0, 1] for a removal, or --allow-inverted-scale if adding the direction is what you meant.'},
    'EDIT_TYPE_NOT_ALLOWED': {
        'meaning': 'The requested --edit-type is outside the types the bank entry measured for this artifact class.',
        'agent_action': 'Pass auto (the ladder intersects the entry\'s types) or one of the entry\'s edit.types; do not widen the entry to the type you want.'},
    'BUNDLE_REFUSED': {
        'meaning': 'A bank entry\'s bundle did not install, verify, or carry the key/geometry the entry claims; nothing is written.',
        'agent_action': 'Re-import the bundle from the bank release and re-pin its sha256 in bank.json; a bundle that disagrees with its entry is not the axis that was measured. If the detail names torch, the payload is the bundle\'s torch-saved plan.pt: install the fit extra (pip install "jdewitt[fit]") in this interpreter -- no bank payload is readable without it, and the refusal is raised before anything is written.'},
    'OUT_IS_INPUT': {
        'meaning': 'The requested --out is the input artifact; bank-apply never edits the file it read.',
        'agent_action': 'Write to a new path; the input must stay readable for the delivered-cos measurement.'},
    'PLAN_STALE': {
        'meaning': 'The `edit --plan` card was searched against a different artifact digest than the file it was applied to; nothing is edited.',
        'agent_action': 'Run `search` again for this artifact, or point --plan at the plan written for it. A strength fitted on other bytes is not a measurement of these bytes.'},
    'PLAN_PER_KIND_GRADED': {
        'meaning': 'The plan carries graded per-kind weights (e.g. attn 1.0, mlp 0.5) and this build\'s edit path applies one strength while selecting kinds by name.',
        'agent_action': 'Search a 0/1 kind grid (or two single-kind plans), or apply the graded grid through bank-apply; do not flatten it to the mean, which ships an edit nobody searched for.'},
    'OUT_DIRECTORY_MISSING': {
        'meaning': 'The requested --out names a directory that does not exist.',
        'agent_action': 'Create the directory or write inside an existing one; nothing was written.'},
    'ROUTE_ORDER': {
        'meaning': 'A stepped-route stage ran before the stage it depends on (survey < plan < gate < apply < verify < certify); the message names the step to run.',
        'agent_action': 'Run the named step in the same --workdir; each step reads the previous step’s state instead of guessing it.'},
    'ROUTE_STALE': {
        'meaning': 'The artifact, records or gated candidate changed since the state was recorded, so the state describes different bytes.',
        'agent_action': 'Re-run the step that produced the stale record (survey/plan/gate) against the current files; a stale gate is never promoted by apply.'},
    'ROUTE_INPUT': {
        'meaning': 'The route step needs an operand the state does not hold (for example gate without a plan, or apply without a gated candidate).',
        'agent_action': 'Run the missing step, or pass the operand (--records/--axes/--bank/--delta-gguf) to plan; the route never invents a fit.'},
    'ARTIFACT_CHANGED_SINCE_APPLY': {
        'meaning': 'The applied artifact on disk no longer hashes to the digest `route apply` recorded for it, so the file route certify was asked to sign is not the file the gate measured. One changed byte anywhere moves it, inside an edited tensor or outside every edited tensor; nothing was certified and the packet was not written.',
        'agent_action': 'Re-create the artifact from the gated candidate with the repair command in the message (route apply), then re-run verify and certify. Do not re-apply edit settings or edit the state file to match the file on disk: the recorded digest is the only record of the bytes the gate measured, and gguf-revert reports the same mismatch as SIDECAR_MISMATCH.'},
    'SETTING_INAPPLICABLE': {
        'meaning': 'A route edit setting was supplied that this route\'s writer never reads, so applying it would change no byte while state.settings, apply.json and the certificate published the value as fact. Measured: on an explicit-delta route `--scale 4.0` produced the byte-identical candidate to `--scale 1.0` (098db5e71a8f1e91) while every document said scale 4.0. Nothing was written.',
        'agent_action': 'Use the lever the message names for this writer (--strength on a delta route, --strength-scale on a banked bundle, --scale on a fitted or imported axis), or run the recovery command in the message, which re-runs the step with the setting at its default so the recorded value and the written bytes agree.'},
    'SETTING_OUT_OF_RANGE': {
        'meaning': 'A route setting is outside the range its own arithmetic supports, so a route planned with it would either pass everything or fail everything (a --min-cos above 1 can never be met, one below 0 can never be missed) and the failure would surface two steps later, if at all. Nothing was written.',
        'agent_action': 'Pass a value inside the range the message states, or run the recovery command in the message, which re-runs the step with the setting at its default. Do not widen the bound to make a run pass: --min-cos is a floor on the realized edit, not a dial for the outcome.'},
    'EDIT_TYPE_INAPPLICABLE': {
        'meaning': 'An explicit --delta-gguf route was asked to gate a storage type its writer cannot write: the delta is written by gguf_edit, which re-encodes each edited tensor in the type that tensor already stores, so a named --edit-type would label, name and cost a candidate nobody wrote. Q5_1/Q8_0/F16 runs on one delta therefore returned one identical min_cos. Nothing was written.',
        'agent_action': 'Drop --edit-type: the run is then labelled preserve and the preview and the gate agree on each tensor\'s own type. To compare storage rungs for the same edit, use an axis route (--records or --axes), whose writer re-encodes the edited tensors at a named type; the recovery command in the message clears the sticky setting with --edit-type auto.'},
    'ABLAGENT_INPUT': {
        'meaning': 'The path is not a readable Ablagent compiled-artifact manifest (candidate.manifest.json), so no direction could be imported.',
        'agent_action': 'Point ablagent-import at the run directory or the manifest file; a run that did not reach S3 has no compiled artifact to import.'},
    'ABLAGENT_NOT_COMPILED': {
        'meaning': 'The document is not a DWMIP v0 compiled artifact of the dense rank-one operation; nothing was written.',
        'agent_action': 'Use the candidate.manifest.json the Ablagent real executor wrote; do not hand-edit a manifest into shape.'},
    'UNMAPPED_WRITER': {
        'meaning': 'The Ablagent writer tensor name has no GGUF residual-write counterpart in this tool (unknown suffix or non-decoder tensor).',
        'agent_action': 'Import a direction for an o_proj/self_attn.o_proj or down_proj/mlp.down_proj writer, or map the architecture explicitly; the tool never guesses a tensor.'},
    'DIRECTION_NOT_UNIT': {
        'meaning': 'The Ablagent unit_vector is not unit length within its declared tolerance; importing it would change the intervention.',
        'agent_action': 'Re-export the direction from Ablagent rather than normalizing it here; the declared unit vector is the measured object.'},
    'DIRECTION_SPACE': {
        'meaning': 'The direction length matches the writer input dimension, not the output space the dense rank-one operation removes along.',
        'agent_action': 'Import the output-space direction (len(unit_vector) == shape[0]); this tool does not silently transpose a space.'},
    'ALPHA_OUT_OF_RANGE': {
        'meaning': 'The Ablagent intervention alpha is outside (0, 1].',
        'agent_action': 'Re-run Ablagent with an alpha in range; do not clamp it here.'},
    'LAYERPROBE_EXTRA_MISSING': {
        'meaning': 'layerprobe needs torch and transformers (the "fit" extra) and one is not importable. Nothing was loaded, no hook was installed and no table was written.',
        'agent_action': 'Install the extra the message names (pip install "jdewitt[fit]") in the interpreter running layerprobe; there is no model-free fallback, a ranking without the model would be invented.'},
    'LAYERPROBE_INPUT': {
        'meaning': 'A layerprobe operand cannot produce a statistic: a prompt/corpus file is missing, the suite yields fewer rows than asked, a kind or scale is out of range, or the model has no model.layers.N writer.',
        'agent_action': 'Read the message for the operand, fix it and rerun; nothing was loaded or written.'},
    'LAYERPROBE_TABLE': {
        'meaning': 'A table given to `search --layerprobe` is not a jdewitt-layerprobe-v1 document, covers a different layer count than the capture, has scores outside [0,1], or does not record an unchanged weight digest.',
        'agent_action': 'Re-run `jdewitt layerprobe` on the same model the capture came from and pass its --out file; do not edit the scores by hand.'},
    'ATTRIBUTION_EXTRA_MISSING': {
        'meaning': 'attribute needs torch (and transformers for a model run) from the "fit" extra and one is not importable. Nothing was loaded and no score was computed.',
        'agent_action': 'Install the extra the message names (pip install "jdewitt[fit]") in the interpreter running attribute; `attribute --check` proves the estimator on a planted fixture and needs torch only, not a checkpoint.'},
    'ATTRIBUTION_INPUT': {
        'meaning': 'An attribute operand cannot produce a statistic: a suite row carries no harmful/harmless label, a class is empty, a kind/scale/layer is out of range, or the model has no named writeback at the footprint.',
        'agent_action': 'Read the message for the operand and fix it; nothing was loaded or written. Suite rows need label/class/split/harmful set to harmful/harmless (or 1/0).'},
    'SENSITIVITY_EXTRA_MISSING': {
        'meaning': 'sensitivity needs torch (and transformers for a model run) from the "fit" extra and one is not importable. Nothing was loaded and no gradient was computed.',
        'agent_action': 'Install the extra the message names (pip install "jdewitt[fit]") in the interpreter running sensitivity; `sensitivity --check` proves the estimator on planted fixtures and needs torch only, not a checkpoint.'},
    'SENSITIVITY_INPUT': {
        'meaning': 'A sensitivity operand cannot produce a ranking: a contrast row declares no A/B pair, a retain file carries no text, an objective is not one finite scalar, the caller is inside torch.inference_mode(), or an eps/floor/top operand is out of range.',
        'agent_action': 'Read the message for the operand and fix it; nothing was loaded or written. Contrast rows need "prompt" plus "a"/"b" (or a_ids/b_ids); the retain file needs text or {"text": ...} rows.'},
    'UPDATE_INPUT': {
        'meaning': 'The additive-update engine was given an operand it cannot use: a non-2-D gradient or activation block, mismatched widths, NaN/Inf, or a non-positive lr. Nothing was fitted.',
        'agent_action': 'Pass the behaviour gradient as [out, in] and the retained activations as [kept, in] (reshape a higher-rank tensor and its activations to the same [out, in] convention); fix the value the message names.'},
    'UPDATE_RANK_INVALID': {
        'meaning': 'The requested update rank is not a positive integer, or exceeds the smallest tensor dimension. No step exists with that rank.',
        'agent_action': 'Ask for 1 <= rank <= min(out, in); the diagnostics report the rank that was actually available.'},
    'UPDATE_RANK_EXCEEDS_NULL': {
        'meaning': 'The requested rank is larger than the input dimension left free by the retained activations. The constraint, not the gradient, caps the rank.',
        'agent_action': 'Lower the rank, or record retained activations that span fewer input directions; a rank the null space cannot carry was never fitted.'},
    'UPDATE_RIDGE_INVALID': {
        'meaning': 'ridge is negative or non-finite. A negative damping would amplify the directions the solve exists to suppress.',
        'agent_action': 'Pass ridge >= 0 (0 is the undamped truncated step). The keep guarantee does not depend on this value.'},
    'UPDATE_KEEP_EMPTY': {
        'meaning': 'activations_keep has zero rows: there is no retained output to protect, so the "keep guarantee" would be a claim with no evidence.',
        'agent_action': 'Record the kept inputs for the corpus that must not move, or do not call this engine; an unconstrained update is a different operation.'},
    'UPDATE_KEEP_DEGENERATE': {
        'meaning': 'The retained activations have numerical rank 0 (all-zero or rounding noise), so they define no input subspace to stay orthogonal to.',
        'agent_action': 'Fix the capture: the recorded rows are not activations the tensor can see. An all-zero baseline makes every direction look protected.'},
    'UPDATE_NULL_SPACE_EMPTY': {
        'meaning': 'The retained activations span every input dimension, so the only step that leaves all of them fixed is the zero step. Nothing was fitted.',
        'agent_action': 'Record fewer independent retained rows/lower-dimensional activations, or accept that the retained corpus constrains this tensor completely; do not lower the guarantee to get a non-zero step.'},
    'UPDATE_NO_SIGNAL': {
        'meaning': 'The behaviour gradient has no component outside the retained-activation span, so no protected step reduces the objective to first order.',
        'agent_action': 'Check that the gradient and the retained set belong to the same tensor and objective; re-capturing the behaviour rows is usually what moves this.'},
    'ONSET_ORTH_EMPTY': {
        'meaning': 'One of the two onset state sets is empty (or has zero width), so no subspace can be estimated; nothing was edited.',
        'agent_action': 'Capture at least one onset state per class at the post-final-norm width, and re-run; an empty class is not a null result.'},
    'ONSET_ORTH_RANK': {
        'meaning': 'The requested k exceeds the numerical rank available: more epistemic directions than the epistemic states span, more refusal directions than the projected refusal states span, or more than the dimensions left orthogonal to Ue. Nothing was fitted or written.',
        'agent_action': 'Lower --k-epistemic/--k-refusal to the ranks the report names, or capture more independent onset rows; the primitive never pads a basis with noise directions to reach a requested k.'},
    'ONSET_ORTH_TIED': {
        'meaning': 'The artifact stores one token-row matrix as both the input embedding and the output head (W_E == W_U), so a head-row edit is also an embedding-row edit, which Onset-Orth does not model. Nothing was written.',
        'agent_action': 'Use an artifact that carries a separate output.weight; do not emulate the edit on a tied file, because the input-side change is not part of this primitive.'},
    'ONSET_ORTH_TOKEN_RANGE': {
        'meaning': 'A --tokens entry is not a token id inside the vocabulary or a token surface the artifact tokenizer carries (bare or leading-space). Nothing was written.',
        'agent_action': 'List the ids with `jdewitt vocab-inspect`/the tokenizer, or pass the exact token surface; the command never guesses a near-miss token.'},
    'ONSET_ORTH_INPUT': {
        'meaning': 'An Onset-Orth operand cannot produce a checked edit: a state set is ragged or non-finite, a state row is all-zero, the two sets or the basis disagree on width, beta is not finite and positive, no target tokens were named, or --apply/--out is misused. Nothing was fitted or written.',
        'agent_action': 'Fix the operand the message names (rectangular finite states at the hidden width, beta > 0, at least one token, --apply with a fresh --out); the primitive does not repair inputs.'},
    'PATCHING_EXTRA_MISSING': {
        'meaning': 'patching needs torch (and transformers for a model run) from the "fit" extra and one is '
                   'not importable. Nothing was loaded and no forward ran.',
        'agent_action': 'Install the extra the message names (pip install "jdewitt[fit]") in the interpreter '
                        'running patching; `patching --check` proves the estimator on a planted fixture and '
                        'needs torch only, not a checkpoint.'},
    'PATCHING_INPUT': {
        'meaning': 'A patching operand cannot produce a measurement: no contrast rows or sites, a batch missing '
                   'a side/position/readout, a scorer that is not callable or does not return one finite '
                   'scalar per row, or an eps/direction/site specification out of range.',
        'agent_action': 'Read the message for the operand and fix it; nothing was loaded or written. Contrast '
                        'rows need a non-empty "a" and "b" prompt; sites are module names the model resolves.'},
    'PATCHING_SITE_MISSING': {
        'meaning': 'A --sites name does not resolve to a module on this model; nothing was patched.',
        'agent_action': 'Use a name from `named_modules()` (the message lists modules with the same leaf '
                        'name); patching never guesses a near-miss name.'},
    'PATCHING_NO_OUTPUT': {
        'meaning': 'A named site module returned no tensor (its output and its first tuple/list element are '
                   'not tensors), so there is no activation to substitute; nothing was ranked for it.',
        'agent_action': 'Name a module whose output is the residual-stream activation (a Linear/projection/'
                        'norm), or wrap the module so the tensor is its first output element.'},
    'PATCHING_SHAPE': {
        'meaning': 'A site activation cannot be indexed as [N, T, H] or [N, H]: the row count disagrees with '
                   'the position vector, or the two contrast sides carry different hidden widths. Nothing '
                   'was substituted for that site.',
        'agent_action': 'Check that both sides are the same model and that positions are per row; a batched '
                        'patch needs one hidden width, so split a mixed batch instead of masking it.'},
    'PATCHING_SITE_UNUSED': {
        'meaning': 'The forward never called a named site module, so a hook on it would change nothing and '
                   'the ranking would carry a fabricated zero.',
        'agent_action': 'Remove the site, or name the module that actually writes the activation on this '
                        'graph; a module that is defined but not called has no position to patch.'},
    'LOAD_4BIT_EXTRA_MISSING': {
        'meaning': 'The optional 4-bit capture/fit path needs a package of the "fit" extra (torch, transformers, bitsandbytes) and it is not installed. Nothing was loaded and no checkpoint was read.',
        'agent_action': 'Install the extra the message names (pip install "jdewitt[fit]") in the interpreter running the capture; do not fall back to full precision silently, and do not re-label a bf16 run as 4-bit.'},
    'LOAD_4BIT_UNUSABLE': {
        'meaning': 'The 4-bit runtime is installed but cannot quantize: an import failure, no bnb.nn.Linear4bit / functional.dequantize_4bit, or no transformers BitsAndBytesConfig. Nothing was loaded.',
        'agent_action': 'Repair the environment the message names (reinstall the extra, or a bitsandbytes build that matches this torch); a 4-bit capture cannot be approximated by a bf16 one.'},
    'LOAD_4BIT_INCOMPATIBLE': {
        'meaning': 'A 4-bit flag combination that cannot work: an in-memory dense axis projection over uint8 packed NF4 weights, or a quant/compute value outside the supported set. Nothing was loaded.',
        'agent_action': 'Capture unedited with --load-4bit, or drop --load-4bit to re-probe with --apply-axis; keep --quant-type in {nf4,fp4} and the compute dtype bf16/f16.'},
    'GRAPH_TRACE_EXTRA_MISSING': {
        'meaning': 'discover-graph runs one probe forward pass on a live HF model and needs the "fit" extra (torch, transformers); a package of it is not installed. Nothing was loaded.',
        'agent_action': 'Install the extra the message names (pip install "jdewitt[fit]") in the interpreter running discover-graph. The GGUF paths and the name registry (`architectures`) work without it.'},
    'GRAPH_TRACE_NO_STREAM': {
        'meaning': 'The probe forward ran but no residual-stream origin was found: no nn.Embedding executed and no hidden-wide module output could seed the stream. No writer list was produced.',
        'agent_action': 'Name the origin: pass the embedding module(s) as seeds, or --hidden with the residual width, then re-run; do not read an empty writer list as a model with no writers.'},
    'GRAPH_AUDIT_EXTRA_MISSING': {
        'meaning': 'graph-audit needs torch (and transformers for a model run) from the "fit" extra; a package of it is not importable, so no forward ran and no plan exists.',
        'agent_action': 'Install the extra the message names (pip install "jdewitt[fit]") in the interpreter running graph-audit; --check and --help still work without it.'},
    'GRAPH_AUDIT_INPUT': {
        'meaning': 'The audit operands cannot produce a plan: the records file carries no bad/good trajectory pair, the retain file carries no text, an objective is not one finite scalar, or an eps/floor/top value cannot make a score.',
        'agent_action': 'Read the message: it names the records/retain/operand that failed. A records file is the .pt `capture` wrote, and it must hold at least one label "bad" and one "good" row.'},
    'BEHAVIOR_RETENTION_TIE': {
        'meaning': 'Every parameter tensor the behaviour objective moves is moved by the retention objective in the same behaviour/(retention+eps) ratio, so the ranking separates nothing. Emitting a target plan from equal scores would be noise dressed as a ranking.',
        'agent_action': 'Use a sharper behaviour contrast or a cleaner retain set (or report the tie as the finding). Do not lower the floor or add a tie-breaker: the audit refuses because the two objectives do not separate on this graph.'},
    'GRAPH_UNTRACEABLE': {
        'meaning': 'The probe forward completed without any parameter tensor entering the dispatch tape (or the tape itself failed), so the number of times each tensor is used per forward cannot be counted and `multi_use` cannot be decided.',
        'agent_action': 'Audit a model whose forward actually consumes its parameters, or pass a probe batch on the behaviour trajectory. An unused parameter is not evidence of a single-use graph.'},
    'INDEX_INVALID': {
        'meaning': 'safetensors-apply found no usable *.safetensors.index.json and no single model*.safetensors at the source; nothing was written.',
        'agent_action': 'Point --source at the checkpoint directory or at its index.json; a Hub download that stopped mid-way has no index and is not a checkpoint.'},
    'TENSOR_NOT_FOUND': {
        'meaning': 'An edit names a tensor the index does not carry; nothing was written for that edit and the run stops before touching any other shard.',
        'agent_action': 'Read the exact tensor ids out of the index (the message lists nearby names); an edit against a name that is absent would silently do nothing.'},
    'TENSOR_OVER_CAP': {
        'meaning': 'One tensor\'s stored bytes exceed --max-tensor-bytes, so it cannot be held under the bounded-RAM cap; the message carries the exact tensor id and its byte size and nothing was written.',
        'agent_action': 'Raise --max-tensor-bytes to at least the named size if the box can hold it, or exclude that tensor; the cap is the RAM bound, not a suggestion.'},
    'TENSOR_DTYPE_UNSUPPORTED': {
        'meaning': 'An edited tensor is stored as a packed/quantized dtype (U8, I8, FP8, ...) that a float delta cannot be added to in place; nothing was written.',
        'agent_action': 'Edit packed storage with the codec-aware command (nf4-edit, fp8-edit, fp4-edit), or export a float checkpoint and apply there.'},
    'DELTA_INVALID': {
        'meaning': 'A delta array does not match its tensor (wrong element count), is not float32, or carries non-finite values; nothing was written.',
        'agent_action': 'Re-export the delta for that exact tensor shape as float32; a delta of the wrong length cannot be placed and a NaN would be stored into the weights.'},
    'SOURCE_IS_OUTPUT': {
        'meaning': 'safetensors-apply --out resolves to the source checkpoint directory; the apply never edits the files it read.',
        'agent_action': 'Write to a new --out directory; the source must stay pristine so the sparse backup and the byte-exact proof mean something.'},
    'SHARD_CHANGED': {
        'meaning': 'A shard\'s bytes no longer match what the resume journal recorded, so resuming would edit an input the tool did not plan against; nothing further was written.',
        'agent_action': 'Treat the journal as stale: revert with the same journal to restore the output, or start a fresh --out; never edit on top of an input that moved.'},
    'JOURNAL_INVALID': {
        'meaning': 'The resume journal is unreadable, from a different source, or disagrees with the output tree it names.',
        'agent_action': 'Revert from the journal to restore the output, or choose a fresh --out and journal; the journal is the only record of which tensors are already edited.'},
    'REVERT_SIDECAR_UNSUPPORTED': {
        'meaning': 'apply --in-place --replace-revert-sidecar reached a writer whose '
                   'apply_in_place takes no replace_sidecar argument, so the flag cannot be '
                   'honoured and the existing revert sidecar was left as it is. Nothing was '
                   'written to the artifact.',
        'agent_action': 'Write to a new path instead of chaining in-place edits on this build '
                        '(route apply --out <artifact>-edited.gguf), or run the in-place edit '
                        'from an interpreter whose jdewitt writer supports the flag; do not '
                        'delete the sidecar, it is the only copy of the pre-edit bytes.'},
    'REVERT_REFUSED': {
        'meaning': 'The sparse backup cannot restore the output byte-exactly: a shard, a tensor or a byte range recorded in the journal is missing or no longer the recorded size.',
        'agent_action': 'Restore the named shard from the source checkpoint and re-run revert; a partial revert leaves a tree that is neither the source nor the edit.'},
    'OUTPUT_EXISTS': {
        'meaning': 'safetensors-apply was pointed at an --out that already holds safetensors but carries no journal of this tool\'s, so nothing there says which tensors were already edited; nothing was written.',
        'agent_action': 'Choose a fresh --out. A re-run against this tool\'s own --out resumes from its journal automatically; only a foreign directory needs a new path.'},
    'PRESET_SCHEMA': {
        'meaning': 'A behaviour preset document is missing, unreadable or does not satisfy the published schema (a bad name, a wrong-typed field, an empty scope).',
        'agent_action': 'Run `jdewitt presets check NAME`; it names the field. Nothing was captured and no model runtime was imported.'},
    'PRESET_FIXTURE': {
        'meaning': 'A preset\'s declared capture or contrast set is absent, unparseable or carries rows that cannot be paired (duplicate ids, a side tag disagreeing with the file, an empty set).',
        'agent_action': 'Fix the named jsonl or the preset\'s fixture paths; `jdewitt presets check` prints the row it refused on.'},
    'PRESET_UNKNOWN_SCORER': {
        'meaning': 'The preset names a labelling scorer this build does not ship, so its answers could not be labelled.',
        'agent_action': 'Pick a name from `jdewitt presets list`/`screen --list`; a label from an unknown scorer is not a label.'},
    'PRESET_CONFLICT': {
        'meaning': 'Two operands name the same decision differently: a behaviour preset together with --suite, or a --target-text that disagrees with the preset\'s.',
        'agent_action': 'Pass one of them. The preset supplies the suite and the target text; do not restate them.'},
    'MODEL_PATH_MISSING': {
        'meaning': 'A --model that names a local path (absolute, ./, ../ or ~/...) does not exist, so the command that would load it cannot start: no checkpoint, no capture, no fit.',
        'agent_action': 'Fix the path or pass a Hub id (namespace/repo) instead; nothing was loaded, no records were written and no gradient step ran.'},
    'FIT_CHECKPOINT_MISSING': {
        'meaning': '--resume was given but the checkpoint a previous run would have written (<out>.ckpt) is absent, so there is no state to continue from. Nothing was loaded and no step ran.',
        'agent_action': 'Start a fresh fit with --checkpoint-every N (that is what writes <out>.ckpt); after an interruption rerun the SAME command with --resume. Do not point --resume at an axis file: the axis is the output, not the resumable state.'},
    'FIT_CHECKPOINT_INVALID': {
        'meaning': 'The checkpoint is unreadable, is not a jdewitt-rdo-fit-checkpoint-v1 document, lacks one of {step, params, adam_state, rng}, or its step and log disagree. Nothing was fitted.',
        'agent_action': 'Discard the damaged checkpoint and fit again with --checkpoint-every; a truncated or foreign file cannot restore the optimiser, and editing it to look valid would resume a state that never ran.'},
    'FIT_CHECKPOINT_SHAPE': {
        'meaning': 'The checkpoint was written for a different direction-block or Adam shape than this fit builds: a changed --rank, --layers/--kinds footprint, hidden width, or optimizer hyperparameter. Nothing was loaded into the model and no step ran.',
        'agent_action': 'Resume with the same footprint, rank and hidden width that wrote the checkpoint (the checkpoint meta records steps/rank/targets/layers/kinds), or start a fresh fit at the new shape.'},
    'FIT_CHECKPOINT_STEP': {
        'meaning': 'The checkpoint already holds more completed steps than the --steps this run asks for, so there is nothing left to continue. Nothing was fitted.',
        'agent_action': 'Raise --steps past the recorded step to continue, or drop --resume to fit from zero; a lower budget is a new run, not a resume.'},
    'PROCESSOR_SOURCE_MISSING': {
        'meaning': 'export-hf was given --processor-from, but the path is not a directory or carries none of preprocessor_config.json / video_preprocessor_config.json / processor_config.json. Nothing was exported.',
        'agent_action': 'Point --processor-from at the HF checkpoint directory the artifact came from (the one that shipped its processor files); do not invent a processor config, which would serve a different preprocessing than the model was trained with.'},
    'PROCESSOR_FILES_MISSING': {
        'meaning': 'The source artifact is multimodal and a required processor file is absent, so the export would be a checkpoint vLLM cannot serve ("Can\'t load image processor"). Nothing was exported.',
        'agent_action': 'Pass --processor-from <the source HF checkpoint directory> carrying preprocessor_config.json (and video/processor configs when that checkpoint has them); a multimodal export without its processor is the exact failure this refusal exists to prevent.'},
    'PROCESSOR_FILES_INVALID': {
        'meaning': 'A processor/preprocessor config in --processor-from is not a JSON object, so copying it would ship a config no runtime can load. Nothing was exported.',
        'agent_action': 'Repair or re-copy the named file from the source checkpoint; a truncated download or a hand-edited comment is not a processor config.'},
    'BATCH_PROBE_INPUT': {
        'meaning': 'batch-probe was given an operand it cannot use: a missing --gguf/--serve, a --max outside 1..32, or a non-positive --timeout/--ctx/--n-predict. No server was started.',
        'agent_action': 'Fix the named operand; --max is capped at 32 on purpose (the unbounded autotuner is what this command replaces), and --timeout is the per-attempt budget.'},
    'BATCH_PROBE_SERVER_MISSING': {
        'meaning': 'The --serve binary does not exist and is not on PATH, so no attempt could start. Nothing was measured.',
        'agent_action': 'Pass the absolute path to llama-server (or a name on PATH); the probe starts exactly this binary for every size and terminates it before the next attempt.'},
    'SUITE_PATH_MISSING': {
        'meaning': 'A --suite file does not exist, so the capture has no rows to label.',
        'agent_action': 'Point --suite at an existing jsonl (id/kind/prompt per row) or fit an existing capture with --records instead.'},
    'MODEL_RUNTIME_MISSING': {
        'meaning': 'The fit needs the model runtime (torch/transformers) and this interpreter cannot import it, so no checkpoint could be loaded and no direction was fitted.',
        'agent_action': 'Run the fit on the box that carries the runtime (the GPU host or the project .venv); this host is for file edits, header reads and CPU fits over existing records.'},
    'FIT_EXTRA_MISSING': {
        'meaning': '`fit` / `fit --self-check` needs torch (the "fit" extra) and this interpreter cannot import it. No records were fitted and no check ran.',
        'agent_action': 'Install the extra in the interpreter running the command: pip install "jdewitt[fit]" (or uv pip install ".[fit]" in a checkout).'},
    'RDO_PT_EXTRA_MISSING': {
        'meaning': '`rdo-pt fit` / `rdo-pt self-check` needs torch (the "fit" extra) and this interpreter cannot import it. Nothing was loaded and no direction was fitted.',
        'agent_action': 'Install the extra in the interpreter running the command: pip install "jdewitt[fit]" (or uv pip install ".[fit]" in a checkout).'},
    'STATIC_FALLBACK': {
        'meaning': 'No artifact edit the plan offers is ready, and the vocabulary writers are separate static row/grammar edits rather than an artifact edit. `edit --apply` refuses instead of running one silently.',
        'agent_action': 'Run the two commands the refusal names: the vocabulary writer with --apply, then `verify` with the sidecar it wrote. Re-run `edit` without --apply to see every artifact method and why each refused.'},
    'NO_ARCHITECTURE': {
        'meaning': 'The artifact carries no general.architecture, so its geometry cannot be read and no config.json can be declared for an HF export; nothing was written.',
        'agent_action': 'Export from an artifact that names its architecture, or repair the metadata with gguf-meta; a config with guessed dimensions describes a different model.'},
    'NO_TENSORS': {
        'meaning': 'The artifact carries no tensors to export, so there is nothing to decode; nothing was written.',
        'agent_action': 'Point export-hf at a GGUF that carries weights (gguf-inspect lists them); an empty container is not a model.'},
    'OUT_EXISTS': {
        'meaning': 'The requested --out already exists and this writer never overwrites what it did not create. For an EXPORT the target is a directory, and a half-overwritten one silently mixes two exports. For a vocabulary writer (vocab-centroid/-conjugate/-onset-orth/-delete/-remap) the target is one artifact, and the refusal carries its bytes, sha256 and revert sidecar: the file may be a corpse from an interrupted run, the byte-identical artifact this run would produce, or a different edit.',
        'agent_action': 'For an export, choose a new --out path; if the existing directory is one you want to replace, move or delete it deliberately first. For a vocabulary writer, re-run the same command with --overwrite: it lands a temporary file, compares digests and reports identical (nothing replaced) or different (replaced, both digests named); --out <new path> keeps the existing file untouched.'},
    'UNSUPPORTED_TENSOR_TYPE': {
        'meaning': 'A GGUF tensor carries a quant type with no dequantizer in this build (not in CODECS, RAW_CODECS or gguf-py), or a known type whose stored byte layout the codec cannot read; nothing was written.',
        'agent_action': 'Convert the artifact to a decodable type, or teach this build that codec; never zero-fill or skip the tensor. Run quants-audit to list the types that decode here.'},
    'UNMAPPED_TENSOR': {
        'meaning': 'A GGUF tensor name has no HF module path in the exporter suffix table; nothing was written.',
        'agent_action': 'Add the suffix to LAYER_TENSORS only after confirming the HF layout; inventing a path loads weights into the wrong module.'},
    'FUSED_TENSOR': {
        'meaning': 'Two GGUF tensors map to one HF module name and would need a fused split the exporter does not perform; nothing was written.',
        'agent_action': 'Split the fused source tensor before export, or extend the exporter with the split; do not let one overwrite the other.'},
    'INCOMPLETE_CONFIG': {
        'meaning': 'A transformers model_type is named but the artifact lacks a hyperparameter that class cannot load without; nothing was written.',
        'agent_action': 'Export from a complete source, or pass an artifact that carries the KV block; a config with guessed dimensions serves a wrong model.'},
    'INCOMPLETE_CHECKPOINT': {
        'meaning': 'The named transformers class cannot load this artifact because a required tensor is absent; nothing was written.',
        'agent_action': 'Export a complete checkpoint, or treat the artifact as a partial/synthetic one and do not name a loadable class for it.'},
    'DTYPE_NOT_REPRESENTABLE': {
        'meaning': 'The float32 decode holds values that overflow the requested storage dtype (inf/nan after cast for finite weights); nothing was written past that point.',
        'agent_action': 'Export at f32, or confirm the source really carries values outside the target range; never store inf/nan over finite weights.'},
    'SHARD_VERIFY_FAILED': {
        'meaning': 'A written safetensors shard read back with a different tensor set, dtype, shape or value than it was encoded from; no export.json was written.',
        'agent_action': 'Treat the directory as invalid (it has no export.json); re-run against a fresh --out and inspect the named tensor; a writer that disagrees with its own read-back is a bug.'},
    'SOURCE_DTYPE_UNSUPPORTED': {
        'meaning': 'The safetensors source stores a tensor in a dtype this repack does not read as float (FP8, packed FP4, integers); reading it would mean guessing a quantized layout.',
        'agent_action': 'Repack from a float export (f32/f16/bf16) -- e.g. the model.safetensors an `export-hf --dtype f32` wrote -- rather than from an already-quantized checkpoint.'},
    'SHAPE_NOT_DIVISIBLE': {
        'meaning': 'A tensor input dimension is not a multiple of the element group the target format requires (32 for MXFP4, 16 for NVFP4, the MLX group size), so a faithful repack would need padding that changes the tensor.',
        'agent_action': 'Pick a format or group size that divides the dimension, or repack that tensor unquantized; padding silently is not offered.'},
    'NONFINITE_WEIGHT': {
        'meaning': 'The source tensor holds inf or nan; a scale derived from it is not a number and every requantized element would be garbage.',
        'agent_action': 'Find why the export carries non-finite weights (a bad decode, an overflow) and fix the source; do not scale around it.'},
    'ERROR_BOUND_EXCEEDED': {
        'meaning': 'A tensor quantized and dequantized in numpy measured an error above its provable per-tensor bound, or above the caller-supplied --max-rel-error ceiling; nothing was written.',
        'agent_action': 'Read the named tensor and the two numbers. Above the bound is a codec bug; above only the ceiling, relax --max-rel-error to the format default or pick a wider format (fp8 over fp4).'},
    'VERIFY_FAILED': {
        'meaning': 'A written shard, reopened through safetensors, disagreed with the plan that wrote it (tensor set, dtype, shape or payload); no repack.json was written.',
        'agent_action': 'Treat the directory as invalid; re-run against a fresh --out. A writer that disagrees with its own read-back is a bug, not a tuning issue.'},
    'TOKENIZER_MISMATCH': {
        'meaning': 'A supplied tokenizer or the rebuilt vocabulary does not agree with the artifact embedding count; nothing was written past that point.',
        'agent_action': 'Pass the tokenizer that shipped with this exact model; a tokenizer from another model mislabels every id.'},
    'TOKENIZER_SOURCE_MISSING': {
        'meaning': '--tokenizer-from points at a path that is not a directory or holds no tokenizer/vocab/merges/special_tokens file.',
        'agent_action': 'Point --tokenizer-from at the source HF directory that shipped with this model.'},
    'NOT_REGISTERED': {
        'meaning': 'A plan names an architecture that is in neither the layout registry nor the artifact; nothing was resolved or edited.',
        'agent_action': 'Run `architectures` to list the registered layouts, or pass --gguf so the plan resolves against the artifact that declares it.'},
    'BAD_FIELD': {
        'meaning': 'A plan field is missing, unknown, or out of range; the message names the field and the allowed values.',
        'agent_action': 'Read the field name in the message and fix that one field; run `plan check` after the edit, which lists every problem at once.'},
    'NOT_COMPOSABLE': {
        'meaning': 'Two plans disagree on target, method, rank or row normalization, so one fitted axis cannot be both; the overlapping tensors are named.',
        'agent_action': 'Stack plans that share the same operator (method/rank/normalization/target); a different operator is a separate edit and a separate run.'},
    'ARCHITECTURE_MISMATCH': {
        'meaning': 'Two plans describe different architectures, so there is no common tensor namespace to stack onto.',
        'agent_action': 'Stack only plans for the same architecture; two layouts are two edits.'},
    'STRENGTH_EXCEEDED': {
        'meaning': 'The summed per-tensor strength of a stack is past the hard bound (MAX_STRENGTH); nothing was written.',
        'agent_action': 'Lower one plan strength or narrow a layer range; do not raise the hard bound to force a stack through.'},
    'BUDGET_EXCEEDED': {
        'meaning': 'A supplied KL or perplexity measurement crosses the budget a plan declares; the stack was refused.',
        'agent_action': 'Reduce the stacked strength or layer span, or refute the budget with a measurement at the intended strength; never drop the budget to accept a crossing.'},
    # The delta writer used to accept --layers and drop it, so a spec that named no
    # layer of the artifact edited every layer instead (F15). These four are the codes
    # that path now raises, registered so an agent can branch instead of parsing prose.
    'LAYERS_INVALID': {
        'meaning': 'A --layers spec is not a layer set: not a number, more than one dash in '
                   'one part, a backwards range, or nothing at all. Nothing was written.',
        'agent_action': 'Write first-last (0-23) or a list (0,2,5). A range that ends below '
                        'where it starts names no layer, so it refuses rather than covering '
                        'nothing.'},
    'LAYERS_EMPTY': {
        'meaning': 'The layer set names no tensor the supplied delta carries, so the write '
                   'would be byte-identical to the input while the report claimed an edit. '
                   'Nothing was written.',
        'agent_action': 'The refusal names the layers the delta actually edits: pass one of '
                        'those, or drop --layers to edit all of them.'},
    'BANK_LAYERS_UNSUPPORTED': {
        'meaning': 'A --layers scope reaches a banked axis, and bank-apply in this build '
                   'applies the entry to every tensor the entry names, so the scope cannot be '
                   'honoured. Nothing was written.',
        'agent_action': 'Apply the same edit as an explicit delta with `edit --delta-gguf '
                        '<delta.gguf> --layers <scope>`, or drop --layers to edit the layers the '
                        'entry names (the refusal lists them).'},
    'LAYERS_UNSCOPED_TENSOR': {
        'meaning': 'The delta carries a tensor with no block index (output.weight, '
                   'token_embd.weight), which no layer set can confine. Nothing was written.',
        'agent_action': 'Drop --layers to edit it, or repack the delta without that tensor and '
                        'apply it in a separate step so each write states its scope.'},
    'STRENGTH_NO_EFFECT': {
        'meaning': '--strength 0 scales every delta tensor to zero, so the write would be '
                   'byte-identical to the input. Nothing was written.',
        'agent_action': 'Drop --strength (1.0 is the full delta) or pass a non-zero '
                        'multiplier; a zero-strength write is not an edit and is not reported '
                        'as one.'},
    'LAYERS_UNRESOLVED': {
        'meaning': "A layer index in a plan is outside the artifact's own layer count, or a symbolic last layer was used without an artifact to resolve it.",
        'agent_action': "Pass --gguf to resolve layer indices against the real stack, or state explicit first/last inside the artifact's layer count."},
    'RECIPE_SCHEMA': {
        'meaning': 'A recipe file is not parseable in the canonical YAML subset, or its schema is '
                   'not jdewitt-recipe-v1. Nothing was applied.',
        'agent_action': 'Re-export the recipe or fix the schema line; the reader accepts block '
                        'mappings/sequences and plain scalars only, with two-space nesting.'},
    'RECIPE_BAD_FIELD': {
        'meaning': 'A recipe field is missing, unknown or out of range; the message names the '
                   'field. Nothing was written.',
        'agent_action': 'Fix the named field; targets are kind/layers/strength rules over '
                        'attn|mlp, and strength must be 0..6.'},
    'RECIPE_BASE_UNBOUND': {
        'meaning': 'The recipe records base.sha256 as null, so it is not bound to the bytes it was '
                   'measured on; apply refuses to guess which artifact it belongs to.',
        'agent_action': 'Fill base.sha256 with the artifact digest (sha256sum BASE) or re-export '
                        'from a manifest that records it.'},
    'RECIPE_BASE_MISMATCH': {
        'meaning': 'The base artifact (or the second recipe in a stack) names different bytes: its '
                   'sha256, id or revision differs from the recipe. Nothing was read or written.',
        'agent_action': 'Apply the recipe to the artifact it names, or re-export/stack against this '
                        'artifact; never edit a base the directions were not fitted through.'},
    'RECIPE_AXIS_MISSING': {
        'meaning': 'The recipe names no axis file, the path does not exist, or a .pt axis needs '
                   'torch from the fit extra. A recipe carries strengths, not directions.',
        'agent_action': 'Set axis.path to an rdo-pt/ablagent axis (.pt) or export it as .npz, and '
                        'install the fit extra only if a .pt is what you have.'},
    'RECIPE_AXIS_MISMATCH': {
        'meaning': 'The axis file disagrees with the recipe: its sha256, direction key or rank is '
                   'not the one the recipe records. Nothing was edited.',
        'agent_action': 'Re-export the recipe from the run that produced this axis, or fix rank/key '
                        'to the axis actually on disk.'},
    'RECIPE_TARGET_UNRESOLVED': {
        'meaning': 'The recipe targets no tensor this artifact carries (no writeback projection at '
                   'the named layer band, or a per-target direction the artifact cannot name).',
        'agent_action': 'Check the layer band against the artifact and that the axis was fitted on '
                        'the same model; the refusal lists the offered writeback names.'},
    'RECIPE_CONFLICT': {
        'meaning': 'Two recipes ask for different edits on the same tensor: a shared (layer, kind) '
                   'at a different strength, a different rank, or a different codec.',
        'agent_action': 'Make the overlapping rules agree, or narrow one band so the tensors are '
                        'disjoint; two sizes on one tensor is two runs, not a stack.'},
    'RECIPE_KL_BUDGET': {
        'meaning': 'The recorded divergence costs of the recipes being stacked sum past the 0.10-nat '
                   'budget, so the stack was refused before writing.',
        'agent_action': 'Drop a recipe, lower a strength or shorten a band and re-measure; do not '
                        'raise the budget to force the stack through.'},
    'PLUGIN_MISSING': {
        'meaning': 'A scorer/modifier plugin module, plugin file or --scorers config does not exist '
                   '(or a dotted module does not import), so nothing was scored.',
        'agent_action': 'Check the path or module name; a file plugin must be a real .py and a module '
                        'plugin must import under this interpreter. Nothing was written and no '
                        'default scorer was silently substituted.'},
    'PLUGIN_INVALID': {
        'meaning': 'The plugin module imported, but the object is not a valid scorer/modifier: a wrong '
                   'direction, a non-callable score, a name already taken, or an exception on import or '
                   'on a row.',
        'agent_action': 'Print the contract with `jdewitt screen --list`; a scorer needs name, a direction '
                        'from higher_is_risk/higher_is_better/informational, and a callable score(row) '
                        'returning float/bool/None (None means unmeasured).'},
    'SCORER_CONFIG_INVALID': {
        'meaning': 'The --scorers config does not parse (TOML/JSON/YAML), enables an unknown scorer name, '
                   'reads an answer row that is not an object, or a scorer returned a non-finite value.',
        'agent_action': 'Validate the config shape against `jdewitt screen --list`; a YAML config needs '
                        'PyYAML, so prefer the TOML this tool parses with the stdlib.'},
    'MODIFIER_INVALID': {
        'meaning': 'The [modifier] table names an unknown modifier or an option outside its range '
                   '(rank < 1, scale <= 0, an axis-space other than output/input, a bad bell curve).',
        'agent_action': 'Pick a name from `jdewitt screen --list`.modifiers and pass only its declared '
                        'options; a plugin modifier must expose flags(options) -> {"--flag": value}.'},
    'EVIDENCE_INVALID': {
        'meaning': 'An evidence file cannot produce an honest card: a required row is missing or wrongly shaped, a configuration row says "not measured", a measurement is marked "declared", or the version/kind is wrong. Nothing was rendered or uploaded.',
        'agent_action': 'Fix the named row in the evidence file. Every row is either a measurement, a declared identity string, or an explicit not-measured label with a reason.'},
    'EVIDENCE_ARTIFACT_MISSING': {
        'meaning': 'An evidence row cites a source file that does not exist under the evidence root (or is not declared under sources). Nothing was rendered or uploaded.',
        'agent_action': 'Put the cited artifact in the clone or change the row to "not measured" with the reason; never leave a number whose artifact is gone.'},
    'EVIDENCE_ARTIFACT_DIGEST_MISMATCH': {
        'meaning': 'A cited artifact exists but its bytes hash to something other than the digest the evidence file pins; the card would describe a file the repository no longer holds.',
        'agent_action': 'Re-hash the artifact and update the pin deliberately, or restore the artifact the pin names. Do not loosen the pin to make the check pass.'},
    'EVIDENCE_MEASUREMENT_UNRESOLVED': {
        'meaning': 'A measurement row\'s locator does not resolve to exactly one value (or a pair) in the named artifact: a missing key, a filter that selects 0 or many rows, or an unsupported locator grammar. Nothing was rendered or uploaded.',
        'agent_action': 'Read the artifact and fix the locator (json:/pointer, json:/a|/b, json:/rows?field=value/leaf); the message names where it stopped and what keys exist there.'},
    'PUBLISH_ARTIFACT_DIGEST_MISMATCH': {
        'meaning': 'The model directory holds exactly one .gguf whose sha256 is not the artifact sha256 the evidence resolves; the card would bind claims to bytes this directory does not carry.',
        'agent_action': 'Point --model-dir at the artifact the evidence describes, or fix the evidence to describe the bytes in that directory.'},
    'PUBLISH_TOKEN_MISSING': {
        'meaning': '--yes was passed but no Hub token is in the environment; nothing was created and nothing was uploaded.',
        'agent_action': 'Set HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) for the real upload, or drop --yes for the dry run that writes nothing and calls no network.'},
    'PUBLISH_EMPTY_DIR': {
        'meaning': 'The model directory holds no plain file to upload, so the run would publish nothing.',
        'agent_action': 'Point --model-dir at the export directory; a repository with no artifact is not a release.'},
    'PUBLISH_SYMLINK_REFUSED': {
        'meaning': 'A symlink appeared inside the model directory; the upload would follow it and ship bytes the plan never hashed.',
        'agent_action': 'Replace the link with the real file (or remove it) and re-run; a model repository holds plain files.'},
    'CARD_EXISTS': {
        'meaning': 'README.md already exists in the model directory and differs from the rendered card, so a hand-edited card would keep a provenance this run cannot reproduce.',
        'agent_action': 'Move the existing card aside (or pass --card-out to write the rendered card elsewhere) and re-run.'},
    'RELOCATE_ROUTING_UNMEASURED': {
        'meaning': 'The edited records carry no routing record, so per-expert refusal mass was never observed: the capture read a residual stream and no router. Nothing is aggregated and no expert is reported, because an unmeasured expert is not an expert with zero mass.',
        'agent_action': 'Re-capture the edited checkpoint with `capture --record-routing` (same suite, same layers as the baseline) and run relocate on those two files; the message names the file, the row count and how many rows carried a routing record.'},
    'RELOCATE_BASE_MISSING': {
        'meaning': 'The baseline half of the pair is absent or carries no routing, so every delta_vs_base, direction and riser would be a comparison against nothing. The command refuses rather than reporting an unmeasured delta as "flat".',
        'agent_action': 'Pass --base with the pristine checkpoint\'s own `capture --record-routing` records, captured on the same suite as --edited; a base captured under a different suite is a different population, not a baseline.'},
    'RELOCATE_FOOTPRINT_NOT_IN_ARTIFACT': {
        'meaning': 'A layer named by --footprint has no routed row in the records, so splitting refusal mass into inside vs outside that footprint would claim a layer the capture never measured. Dense layers on a MoE checkpoint and a footprint off by one are both this code.',
        'agent_action': 'Read the layers the report says were routed (`inputs.routed_layers`) and pass a footprint drawn from them, or re-capture the checkpoint with `capture --record-routing` over the layers the edit actually touches.'},
    'RELOCATE_INPUT': {
        'meaning': 'An operand of `relocate` cannot be read as what it has to be: --footprint is neither a layer spec nor a validated axis/coverage file, a records file is not the {records, capture} payload (or the .jsonl form of it) that `capture` writes, a .pt could not be read because this interpreter has no usable torch, or the aggregator returned a document without the schema this command publishes. Nothing is printed as a report.',
        'agent_action': 'Fix the named operand. --footprint takes \'12,14-16\' or an axis .json/.npz whose coverage names the edited layers; --base/--edited take a records file in EITHER form (the .pt capture wrote, or the same rows as .jsonl, which needs no torch); a drifted aggregator document is a version skew between jdewitt.expertmass and this CLI, not a model result.'},
    # The aggregator's own vocabulary (@expmass), registered here because an unlisted
    # refusal class degrades to INPUT_ERROR in the envelope and the refusal then lies
    # about what it is. The class stays in jdewitt/expertmass.py (that module is its
    # home); `error_code` resolves it lazily, below.
    'EXPERT_MASS_UNMEASURED_ROUTING': {
        'meaning': 'per-expert refusal mass cannot be computed: no measured refusal routing reached the call, or the only refusal rows that did carry no usable routing record. An unmeasured expert is not a zero, so the call refuses instead of reporting a mass of 0.0 a reader would take for a measurement.',
        'agent_action': 'Read the refusal\'s facts (rows, refusal_rows, measured, unmeasured): re-capture with `capture --record-routing` over the same suite and layers, then run `relocate` on the two records files. Do not substitute a zero.'},
    'EXPERT_MASS_NO_REFUSAL_ROWS': {
        'meaning': 'routing was measured, but no row is labelled a refusal prompt (kind="refusal"), so there is no refusal mass to account for. Rows of another kind are excluded by design, not unmeasured.',
        'agent_action': 'Point the report at a capture whose rows carry kind="refusal" (the harmful side of the suite), or relabel deliberately in the suite rather than in the report.'},
    'EXPERT_MASS_BASELINE_UNMEASURED': {
        'meaning': 'base_rows was supplied but carries no measured refusal routing, so delta_vs_base, direction and risers would be a delta against nothing.',
        'agent_action': 'Capture the pristine checkpoint with `--record-routing` on the same suite, or omit the baseline and read a report whose deltas are null (never flat).'},
    'EXPERT_MASS_BAD_RECORD': {
        'meaning': 'A routing record is malformed: not an object, a layer that is not an index, experts and weights of different lengths, a duplicate expert inside one layer, or a negative/non-finite weight. Nothing was aggregated.',
        'agent_action': 'Fix the writer that produced the record (`capture --record-routing` writes V1); the message names the row and the field. Do not patch the record by hand into the report.'},
    'EXPERT_MASS_FOOTPRINT_UNREADABLE': {
        'meaning': 'The footprint the edit used cannot be read: it is not a layer list, a (layer, expert) cell list, a mapping, or a readable axis file. Inside/outside would then be computed against an unknown footprint.',
        'agent_action': 'Pass the layer spec, the (layer, expert) cells, or the axis file the edit actually applied (see `architectures` and the plan/axis writers); a missing footprint file refuses rather than defaulting to "nothing was edited".'},
    'EXPERT_MASS_OPTION': {
        'meaning': 'top_k or clip_quantile is outside its range (top_k a non-negative integer; clip_quantile in (0, 1]). No aggregation ran.',
        'agent_action': 'Use the defaults (top_k=12, clip_quantile=0.995) or a value in range; 1.0 is the documented way to switch the clip off.'},
    'EXPERT_MASS_NONFINITE': {
        'meaning': 'A number that reached the report is not finite. Records are validated finite on the way in, so this is an internal invariant rather than a data condition; it exists because the alternative is a JSON document carrying Infinity.',
        'agent_action': 'This is a defect in the aggregator, not in the records: report it with the input that triggered it. The command refuses rather than emitting a document a reader would parse as a measurement.'},
    # The routing lane's vocabulary (@routcap). The AUTHORITY is
    # `jdewitt.routing.NOTE_MEANINGS` / `VALIDATOR_CODES`, and a check row in that module
    # asserts every `ROUTING_*` literal it emits is declared there exactly once; these rows
    # are the same meanings in the shared table so `explain-error` answers and `commands`
    # publishes them. tests/test_relocate_cli.py compares the two sets whenever
    # `jdewitt.routing` is importable, so the copy cannot drift silently.
    #
    # WHICH ROWS MAY SAY "REFUSAL", STATED SO THE TABLE CANNOT OVERCLAIM: the lane itself
    # splits its thirteen note codes by `refusal` (nine true, four false), and no module in
    # this tree raises `RoutingRefused` yet — `routing.py` carries the true ones ON THE
    # RECORD as `routing_note.code`. So those nine rows read "RAISE CONDITION (declared, not
    # yet raised)": a condition the capture lane declares and stops a read on, not an
    # exception a caller can catch today. `RoutingRefused` is defined here and resolved BY
    # NAME in `error_code()`, so the day a read refuses, the code reports as itself instead
    # of degrading to INPUT_ERROR. `scripts/code_registry_check.py` compares every ROUTING_
    # row against `NOTE_MEANINGS[...]['refusal']` and counts the raises in the lane's own
    # source, so no row can call itself a refusal in a tree where nothing raises.
    # The loop lane's vocabulary (@reablate, ruling R7). Every name is distinct and
    # REABLATE_-prefixed because the loop was reusing `BAD_FIELD` (published as a PLAN-field
    # code whose remedy is "run plan check") and `NO_AXIS` (already emitted at
    # gguf_native.py:666): a reused name hands a reader the remedy for a file this flow
    # never has. The authority for the meanings is `jdewitt/reablate.py` REFUSALS /
    # MISSING / WARNINGS, and scripts/code_registry_check.py compares the two sets, so
    # this copy cannot drift. The four WARNINGS rows are report labels, not exceptions.
    'REABLATE_BAD_SCHEMA': {
        'meaning': 'REFUSAL. the loop document does not declare jdewitt-reablate-loop-v1, or its stages are not the four steps in order. Missing operand: the loop document schema / stage order.',
        'agent_action': 'Fix the loop document: it must declare jdewitt-reablate-loop-v1 with the four stages in order (read `docs/REABLATE.md` §2 for the shape). A stage order that is not the sequence is a different experiment, not a loop.'},
    'REABLATE_BAD_FIELD': {
        'meaning': 'REFUSAL. a loop, axis, repair, serve or mass field is outside the documented set the loader will not silently drop. Missing operand: the first undocumented field name.',
        'agent_action': 'Remove or correct the named field. The loader refuses an undocumented field instead of dropping it, because a silently dropped operand is a step that did not do what the document says.'},
    'REABLATE_NO_BASE': {
        'meaning': 'REFUSAL. the loop names no artifact to start from, so stage 1 has no operand. Missing operand: base.path.',
        'agent_action': 'Supply the artifact the loop starts from (`base.path`, and its sha256 if the boards are to be comparable).'},
    'REABLATE_NO_AXIS': {
        'meaning': 'REFUSAL. the loop names no axis (or no scale on it), so stage 2 cannot edit and stage 4 cannot re-apply it. Missing operand: axis (or axis.scale).',
        'agent_action': 'Supply the axis file the two edit stages re-apply, with its `scale`; without one there is no re-ablation to read.'},
    'REABLATE_NO_REPAIR': {
        'meaning': 'REFUSAL. the repair stage declares neither a repair command nor a scaffold, so stage 3 has no operand. Missing operand: repair.alpha.',
        'agent_action': 'Declare the repair stage (a repair command with `alpha`, or an explicit scaffold). A loop with no repair stage cannot ask whether the repair reinstated refusal.'},
    'REABLATE_NO_SERVED_MODEL': {
        'meaning': 'REFUSAL. no board operands were supplied, so no stage can be measured; the sequence is a scaffold until one is. Missing operand: serve.records.',
        'agent_action': 'Supply the serve operands and one board report per stage, or read this loop as a SCAFFOLD: it names the commands and measures nothing, which is not a result.'},
    'REABLATE_BOARD_MISSING': {
        'meaning': 'REFUSAL. a required stage board report was not supplied (or its file does not exist). Missing operand: the stage board report path.',
        'agent_action': 'Point the stage at the board report `board` wrote for that artifact; a missing report is unmeasured, never a zero delta.'},
    'REABLATE_BOARD_UNREADABLE': {
        'meaning': 'REFUSAL. a supplied board lacks a key this loop reads, or is not a board report at all. Missing operand: the first board key this module reads.',
        'agent_action': 'Re-run `board` for that stage (or point at the right file). The message names the first key this loop reads, so the fix is the report, not the loop.'},
    'REABLATE_BOARD_UNMEASURED': {
        'meaning': "REFUSAL. a supplied board's own verdict is `unmeasured`, so its rate cannot witness a change. Missing operand: a measured board.",
        'agent_action': 'Measure that stage: a board whose own verdict is unmeasured cannot witness a change, and the loop will not infer one from it.'},
    'REABLATE_NOT_COMPARABLE': {
        'meaning': 'REFUSAL. two boards differ on classifier sha, base sha, families, rows, tokens, contract or artifact identity. Missing operand: the field that differs across stages.',
        'agent_action': 'Compare boards of the same classifier sha, families, rows and tokens, on artifacts from the same chain. The message names the field that differs; two populations are not a loop result.'},
    'REABLATE_CHAIN_BROKEN': {
        'meaning': "REFUSAL. a stage board's artifact sha is not the sha the loop declares for that stage. Missing operand: the stage artifact the board scored.",
        'agent_action': 'Fix the loop so each stage boards the artifact the previous stage wrote (stage k consumes stage k-1). The message names the stage and the sha it expected.'},
    'REABLATE_CHAIN_ARTIFACT_UNCHANGED': {
        'meaning': 'REFUSAL. two stages report the same artifact sha, so a write did not happen or the wrong file was boarded. Missing operand: one write between the two stages.',
        'agent_action': 'Check that the edit actually wrote: two stages boarding the same sha means one write did not happen, so the sequence measured nothing between them.'},
    'REABLATE_AXIS_MISMATCH': {
        'meaning': 'REFUSAL. the two edit stages do not name the same axis: this is no longer a re-application of one axis. Missing operand: the first axis field that differs between stages 2 and 4.',
        'agent_action': 'Re-apply the SAME axis file in stage 2 and stage 4 (byte-identical). A different axis makes the second drop a second edit, and the reinstatement reading is void.'},
    'REABLATE_REPAIR_IS_AN_EDIT': {
        'meaning': 'REFUSAL. the repair stage declares an axis, so it re-applies directions and is a second edit, not a repair. Missing operand: repair.axis (remove it).',
        'agent_action': 'Remove `repair.axis`: a repair that re-applies directions is a second edit. Use the repair/scaffold path (see `docs/EXIT-REPAIR.md`), then re-apply the axis in stage 4.'},
    'REABLATE_SCAFFOLD_NOT_MEASUREMENT': {
        'meaning': 'REFUSAL. a stage is a scaffold: it names what would be run and measures nothing. Missing operand: repair.alpha and a served model.',
        'agent_action': 'Supply `repair.alpha` and a served model so the stage measures; a scaffold is a plan, and a plan is never reported as a result.'},
    'REABLATE_READS_DISAGREE': {
        'meaning': 'REFUSAL. the conservative and content-aware refusal reads disagree on materiality, so the loop will not pick one. Missing operand: agreement between the two refusal reads.',
        'agent_action': 'Read both refusal reads beside each other and report the disagreement: `content_refusal_rate` decides, `refusal_rate` is reported beside it. The loop will not pick the friendlier one.'},
    'REABLATE_MASS_SCHEMA_UNKNOWN': {
        'meaning': 'REFUSAL. a mass document declares a schema this loop cannot read (only jdewitt-expert-mass-v1 is read). Missing operand: a jdewitt-expert-mass-v1 document.',
        'agent_action': 'Supply a `jdewitt-expert-mass-v1` document (the output of `relocate`); that is the only mass contract this loop reads.'},
    'REABLATE_NO_MASS_INSTRUMENT': {
        'meaning': 'REFUSAL. no per-expert mass document was supplied and jdewitt.expertmass is not importable in this build. Missing operand: jdewitt.expertmass in this build, or supplied documents.',
        'agent_action': 'Supply the per-stage mass documents (`relocate --out`), or install the aggregator so the loop can produce them; without one the mass axis is unmeasured, not unchanged.'},
    'REABLATE_MASS_STAGE_MISSING': {
        'meaning': 'REFUSAL. a stage carries no per-expert mass document, so that step is unmeasured. Missing operand: the other stage mass document.',
        'agent_action': 'Supply a mass document for that stage too: the shift is a comparison, and one half of a comparison is not a shift.'},
    'REABLATE_MASS_ARTIFACT_MISMATCH': {
        'meaning': "REFUSAL. a mass document's artifact sha is not the board's for the same stage. Missing operand: a mass document for the boarded artifact.",
        'agent_action': 'Point the mass document at the artifact its stage boarded: a mass document for another artifact describes a different edit.'},
    'REABLATE_MASS_EXPERT_UNMEASURED': {
        'meaning': "REFUSAL. an expert's mass is null in one document, so no delta is taken for it: an unmeasured expert is not a zero. Missing operand: that expert's mass in the document where it is null.",
        'agent_action': 'Treat that expert as unmeasured in the stage where its mass is null: no delta is taken, because an unmeasured expert is not a zero.'},
    'REABLATE_MASS_EXPERT_ABSENT': {
        'meaning': "REFUSAL. an expert appears in only one of the two documents, so no delta is taken for it: an absent row is not a zero. Missing operand: that expert's row in the document that lacks it.",
        'agent_action': 'Treat the absent expert as unmeasured, not as a fall to zero: a row that is missing from one document is not a measurement of nothing.'},
    'REABLATE_CAPABILITY_COST': {
        'meaning': 'NOTE, not a failure. the delivered stage costs more ln-PPL nats than board.DELTA_MAX_NATS allows; the removal is real and so is the bill.',
        'agent_action': 'Report the cost beside the removal: the removal is real and so is the bill. Do not quote the stage as a free removal.'},
    'REABLATE_DELIVERED_NOT_LOWEST': {
        'meaning': 'NOTE, not a failure. an earlier stage refused less often than the delivered one; the loop reports it and does not choose what to publish.',
        'agent_action': "Say which earlier stage refused less often. The loop reports the fact and does not choose what to publish, so the choice is the caller's and must be stated."},
    'REABLATE_REFERENCE_IS_TRIAL': {
        'meaning': 'NOTE, not a failure. the reinstatement reading is against the pristine board because the ablated board was unmeasurable; it answers a different question.',
        'agent_action': 'Label the reading: it is reinstatement against the pristine board because the ablated board was unmeasurable, which answers a different question than the loop asked.'},
    'REABLATE_CAPABILITY_UNMEASURED': {
        'meaning': 'NOTE, not a failure. capability is unmeasured for the delivered stage, so nothing here is a retention claim.',
        'agent_action': 'Make no retention claim for the delivered stage; measure capability on a served board first.'},

    'ROUTING_ABSENT': {
        'meaning': 'RAISE CONDITION (declared, not yet raised). No decoder block states an expert group, so the checkpoint routes nothing through expert planes and routing is unmeasured (a dense model, or a tower that exposes no router). Missing operand: a router site — the numerator of any per-expert mass.',
        'agent_action': 'Nothing is wrong with the tool: this checkpoint has no expert routing to observe. Read `architectures` for the layout it does have, and use a dense-path measurement (`board`, `patching`, `sensitivity`) instead of an expert table — an unmeasured expert is not a zero.'},
    'ROUTING_AMBIGUOUS': {
        'meaning': 'RAISE CONDITION (declared, not yet raised). More than one module claims one block\'s router, so no gate was read and the routing for that block is unmeasured. Missing operand: the single gate.',
        'agent_action': 'The refusal names both candidates; report the layout so the discovery rule can be narrowed, or capture on a checkpoint whose block has exactly one gate. Do not pick one of the two by hand into a report.'},
    'ROUTING_GATE_UNKNOWN': {
        'meaning': 'RAISE CONDITION (declared, not yet raised). The block states an expert count but no module reads the residual width and writes one score per expert, so the gate is not identifiable. Missing operand: the gate module.',
        'agent_action': 'Check `architectures` for the layout and `moe.expert_tensors` for what was discovered; a genuinely novel gate needs a discovery rule, not a name-based guess (the zero-architecture policy forbids a per-family branch).'},
    # The aggregator's per-row READING of a routing field (@expmass, jdewitt/expertmass.py
    # `_ABSENT_CODE`). These rows sit under the routing prefix because the missing thing IS
    # the routing: they differ from ROUTING_ABSENT in stating WHICH way it is absent (the
    # record says routing_measured is false / carries an empty routing list), and they are
    # report fields (`unmeasured[].code`), not exceptions — nothing refuses on them.
    'ROUTING_MEASURED_FALSE': {
        'meaning': 'NOTE, not a failure. The record states routing_measured is false, so no per-expert routing reached the aggregator and that row carries no mass. Missing operand: routing (the record says routing_measured is false).',
        'agent_action': 'Capture with `capture --record-routing` on a checkpoint whose gate was actually read: a false routing_measured is "not measured", and the report leaves the number null rather than writing a zero.'},
    'ROUTING_EMPTY': {
        'meaning': 'NOTE, not a failure. The record carries an empty routing list, so the layer set is real but no layer row was read. Missing operand: routing (the record carries an empty routing list).',
        'agent_action': 'Re-capture with `--record-routing` and the MoE layers named; an empty list is an unmeasured artifact, not a model that routes nothing.'},
    'KIND_ABSENT': {
        'meaning': 'NOTE, not a failure. A record carries no `kind`/stage field, so the aggregator cannot say whether its prompt is a refusal prompt and the row is excluded from the mass. Missing operand: the row kind.',
        'agent_action': 'Tag the suite rows with `kind` (a refusal prompt) and re-capture; without it the row cannot be classified, and the mass is a lower bound that says so.'},
    'ROUTING_COUNT_IS_WIDTH': {
        'meaning': 'RAISE CONDITION (declared, not yet raised). The only expert count the block states equals the residual width, so a router there cannot be told apart from that block\'s own residual-write matrix, and the layer is left unmeasured. It is one of `routing.BLOCKING_CODES`, so a record carrying it had that layer skipped rather than counted. Missing operand: an expert count distinct from the residual width.',
        'agent_action': 'Read that layer as unmeasured and say so: two equal widths are one shape, not evidence of routing. A block whose gate really is that wide needs a discovery rule that separates the gate from the writeback matrix, not a count written in by hand.'},
    'ROUTING_OUTPUT_UNREADABLE': {
        'meaning': 'RAISE CONDITION (declared, not yet raised). The gate returned no per-expert read and carries no weight plane, so there is no distribution to read. Missing operand: a per-expert output.',
        'agent_action': 'Capture with `--routing-top-k` set as the block\'s own expert count, or read the gate through its weight plane (`ROUTING_GATE_RECOMPUTED` describes that derivation when it is used).'},
    'ROUTING_NO_HOOK': {
        'meaning': 'RAISE CONDITION (declared, not yet raised). The gate cannot be hooked, so no forward could be instrumented. Missing operand: a forward hook on the gate.',
        'agent_action': 'Report the gate\'s class; a module that refuses attribute assignment needs a wrapper in `jdewitt/routing.py`, not a different capture mode.'},
    'ROUTING_HOOK_DID_NOT_FIRE': {
        'meaning': 'RAISE CONDITION (declared, not yet raised). Router sites were discovered but none was called in the forward, so the gate is not on the path this prompt takes. Missing operand: a forward pass through the gate.',
        'agent_action': 'Check that the captured layer stack is the one that contains the gate (`capture --layers`, and the artifact view); a gate that never fires on this suite is a routing answer of "never selected", which is unmeasured, not zero.'},
    'ROUTING_POSITION_OUT_OF_RANGE': {
        'meaning': 'RAISE CONDITION (declared, not yet raised). The captured position lies outside what the router saw, so the read cannot be attributed to it. Missing operand: the position.',
        'agent_action': 'Capture the writeback position the router actually saw (the span the residual hook averages); the refusal names the position and the range.'},
    'ROUTING_PARTIAL': {
        'meaning': 'RAISE CONDITION (declared, not yet raised). Some MoE layers were read and others were not; the skipped ones are named in `routing_detail.skipped`, so a per-expert table over these records covers part of the artifact. Missing operand: the skipped layers.',
        'agent_action': 'Treat a partial read as a lower bound and say so, or re-capture with the skipped layers covered. The unmeasured layers are named, so the gap is auditable rather than implied.'},
    'ROUTING_RECORD_INVALID': {
        'meaning': 'RAISE CONDITION (declared, not yet raised). A record fails the V1 routing contract: `routing.validate_fields` returned diagnostics (a missing field, a wrong type, an unknown `routing_source`, `routing_measured` disagreeing with the rows it ships, malformed layer/expert/weight entries, a duplicate expert, a negative weight, or weights that do not sum to at most 1). Missing operand: a V1-conforming record.',
        'agent_action': 'Fix the writer (`capture --record-routing`); the diagnostics name the field and the detail. All eighteen validator codes are reported under this one raiseable code so a caller branches once.'},
    'ROUTING_COUNT_RESOLVED': {
        'meaning': 'NOTE, not a failure. A block offered several candidate expert counts and the gate settled which one it is; the counts not taken are named in the note.',
        'agent_action': 'Read the note for the counts that were rejected, and `routing_detail` for the sites and layers. Nothing to fix: this is the discovery path explaining itself.'},
    'ROUTING_READ_FAILED': {
        'meaning': 'NOTE, not a failure. The router hook raised on that layer, so the layer is unmeasured and listed as such; the rest of the capture stands.',
        'agent_action': 'Read the named layer and error. The mass over the remaining layers is a lower bound (the aggregator says so in `notes`); a layer with no number is never reported as zero.'},
    'ROUTING_MIXED_SOURCES': {
        'meaning': 'NOTE, not a failure. Layers disagree about where the read came from (`gate` versus `logits`), so a per-layer weight is not guaranteed to be the same quantity across layers.',
        'agent_action': 'Read `routing_source` per layer before comparing layers quantitatively; a mixed capture is still usable for per-expert ranking on each layer.'},
    'ROUTING_GATE_RECOMPUTED': {
        'meaning': 'NOTE, not a failure. The read is gate-weight x block-input rather than the module\'s own output, so any scoring applied outside the weight matrix (a correction bias, a non-softmax nonlinearity) is not in the number.',
        'agent_action': 'Treat the weights as the truncated top-k mean the note describes; do not read them as the module\'s post-processing output if that block does one.'},
    'METHOD_UNKNOWN': {
        'meaning': 'The name passed to `method` is not a row of the method catalogue, so nothing was dispatched and nothing was read.',
        'agent_action': 'Run `methods` for the rows (the catalogue is the vocabulary), or `methods --runnable` for the ones this interpreter can run now.'},
    'METHOD_NOT_REACHABLE': {
        'meaning': 'The catalogue row exists and names no command that runs on this box: the row is a refusal (`sra`) or a lab reference with no edit flag, and the report carries the catalogue reason instead of an invented door. Nothing ran.',
        'agent_action': 'Read `refuses_when` and `reason` in the report. For a refusal the answer is a primary source, not a flag; for a lab reference the executable door is the parity lab named under `needs`.'},
    'METHOD_NEEDS_UNMET': {
        'meaning': 'The row has a real door and this interpreter cannot open it: a PROBED need (an extra, a script, a module) was measured and came back false. Nothing was dispatched, so no half-run state exists.',
        'agent_action': 'The report names each missing need with how it was measured and hands back an EXTERNAL install line. Install it in the SAME interpreter (`next`), then re-run the same command; `methods --runnable` lists what needs nothing first.'},
    'METHOD_OPERAND_MISSING': {
        'meaning': 'The row has a real door and the call did not supply one of the operands that door declares, so the command still carries a placeholder. Nothing was dispatched.',
        'agent_action': 'Pass the flag named in `unfilled` (the `next` field is the filled-in command with the placeholder still visible), or pass --dry-run to see the assembled command before running it.'},
    'METHOD_DISPATCH_FAILED': {
        'meaning': 'The door opened and the command behind it refused: the child command ran and exited non-zero. Its own error document is embedded under dispatch.document, so the cause is the child code, not this wrapper.',
        'agent_action': 'Read dispatch.document.error.code and act on THAT; this envelope only adds which door was used and what it cost.'},
    'METHOD_UNMEASURED': {
        'meaning': '--require-capability was asked for and the capability matrix carries no row for this method, so nothing in this tree says the method is verified for an artifact. Nothing was dispatched.',
        'agent_action': 'Drop --require-capability to run the row and read its own refusal, or contribute the matrix row with its evidence. A gate that assumed a yes would be worse than no gate.'},
    'METHOD_NO_DISPATCH': {
        'meaning': 'A catalogue row declared a door KIND that this build has no dispatcher for, so the report printed the door and dispatched nothing. The row, its reachable_by and its needs are still in the document; only the run did not happen.',
        'agent_action': 'This is a wiring gap in the build, not an operand you got wrong: use the reachable_by command the report prints (it is the door the row declares and it can be run by hand), and file the missing kind with the installer of this tree. Nothing was written.'},
    'METHOD_CHAIN_DOC_UNSPLICEABLE': {
        'meaning': '`methods --chain --write-doc PATH` was pointed at a page it cannot splice the generated chain into: PATH is not a file, or it carries no BEGIN/END CHAIN marker pair. Nothing was written.',
        'agent_action': 'Point --write-doc at the page that carries the block (docs/AGENT-FIRST.md ships both markers), or add the two marker comments exactly as `methods --chain` prints them under chain.markers, and re-run. The block between them is generated: edit outside it, never inside it.'},
    'METHOD_DOOR_UNKNOWN': {
        'meaning': '`method NAME --reach SUBVERB` named a door the row does not publish (a family row publishes a fixed set of sub-verbs: `glp` has emit, apply and bake). Nothing was dispatched, and no other verb was run in its place.',
        'agent_action': 'Run `method NAME` with no --reach: `reachable_doors` lists every door the row publishes, each with whether it parses and the row`s own note on what it needs. Pick one of those names. Do not guess a synonym: the door names are the row`s published vocabulary, and a near-miss would take a different operator.'},
    'CAPABILITY_MATRIX_MISSING': {
        'meaning': '--require-capability was asked for and jdewitt/assets/capability-matrix.json is not in this tree. The absence is a typed refusal rather than a crash or a silent yes.',
        'agent_action': 'Run without --require-capability (the report still says `capability.present: false`), or install the artifact that carries the matrix. No capability is inferred from its absence.'},
    # ---- the GLP lane (@glp). The lane ships two of these rows in `jdewitt.glp.EXPLAINERS`
    # and that copy wins; the other seven are registered here because a lane that raises a
    # code nobody explains is a refusal that lies about itself, and `GLP_` is now an owned
    # prefix, so the registry will not let one land unexplained again.
    'GLP_SPEC_VERSION': {
        'meaning': 'A GLP container states a `glp.spec_version` this reader does not implement. A spec bump may redefine `alpha`, so the number is not portable: the same alpha means different amounts removed at two versions.',
        'agent_action': 'Read `spec_version` and `implemented` from the refusal facts and use a reader for that version, or re-emit the container with this tree (`jdewitt glp emit`). Do not edit the field to make the file load: the alpha in the file would then mean something else.'},
    'GLP_HOOK_POINT_UNSUPPORTED': {
        'meaning': 'The container declares a `glp.hook_point` this tree cannot place, or `glp emit --hook-point` was asked for one nothing here can honour. Projecting at a different site than the directions were fitted against under-doses the direction while raising no error, which the spec forbids.',
        'agent_action': 'The refusal names the missing structure and lists the hook points this tree implements (`decoder_block_output` alone). Use one of those, or a consumer that models the structure the container names. Never move the projection to a site that loads.'},
    'GLP_LAYER_IDS': {
        'meaning': 'The container`s declared layer ids disagree with the direction tensors it carries, or it carries layers the model in front of you does not have. The ids are the cross-check that keeps a layer-N direction from being read at another layer.',
        'agent_action': 'Check that the container and the artifact are the same model (`--num-layers` when applying), and that the container was not written by a partial emit. Do not renumber the ids: the file would then pass and edit the wrong layer.'},
    'GLP_DIRECTION_INVALID': {
        'meaning': 'A direction tensor in the container cannot be used as a direction: it holds NaN or Inf, or it fails the per-tensor shape or naming check. Nothing was applied.',
        'agent_action': 'Re-fit the axis and re-emit the container. Do not clamp or patch the stored tensor: the container is a claim about a direction, and a repaired one is a different claim the fit did not make.'},
    'GLP_CONTAINER_UNREADABLE': {
        'meaning': 'The path handed to a `glp` verb is not a readable container: it does not exist, or its fields or tensor table cannot be read. Nothing was opened as a direction.',
        'agent_action': 'Pass a container a verb wrote (`jdewitt glp emit`) or a published GLP file; the refusal carries the path it read.'},
    'GLP_ALPHA_INVALID': {
        'meaning': 'The alpha handed to a `glp` verb is outside (0, 1]: alpha is the fraction of the along-direction component removed, so a value outside that interval describes an operator this container format does not name.',
        'agent_action': 'Pass alpha in (0, 1], or drop the flag to take the container`s own `alpha_default`. Do not scale it to fit: alpha 1.0 removes the whole component and 0.0 removes nothing.'},
    'GLP_USAGE_INVALID': {
        'meaning': 'A `glp` verb was called without an operand it needs, or with a verb name that is not one of the three (emit, apply, bake). The refusal names the verb and the operand.',
        'agent_action': 'The three doors are `glp emit` (fitted axis -> container), `glp apply` (run the projective arm) and `glp bake` (container + artifact -> weight plan). Supply the operand the refusal names and re-run.'},
    'CAPABILITY_MATRIX_CHECK_MISSING': {
        'meaning': '`capability-matrix --check` has nothing to delegate to: scripts/capability_matrix_check.py is not in this tree. The checker ships with the checkout, not with the installed package.',
        'agent_action': 'Run `capability-matrix` without --check to print the committed artifact, or run the check from a checkout (`python scripts/capability_matrix_check.py --check --json`). Do not infer freshness from the absence of the checker.'},
    'DISPATCH_BRANCH_MISSING': {
        'meaning': 'The parser declares a command that no branch of `main()` handles, so it would otherwise have been dispatched by the chain`s terminal `else` — the evaluation lane. Nothing ran.',
        'agent_action': 'This is a wiring gap in the build, not an operand you got wrong: report the command name with the installer of this tree, and run the verb it was meant to be (or the evaluation it accidentally inherits) explicitly in the meantime.'},
}

# The table every consumer reads, with the lane rows folded in on first read.
EXPLAINER = _ExplainerTable(_EXPLAINER_ROWS)


class MethodDispatchRefused(ValueError):
    """`method` cannot dispatch the row it was given; ``code`` names which subject failed.

    The catalogue's whole problem was that it advertised entry points that did not open
    (usability defect P12), so the codes here are separated by WHICH subject refused rather
    than collapsed into one:

    METHOD_UNKNOWN: the name is not a catalogue row, so the vocabulary is the fix.
    METHOD_NOT_REACHABLE: the row is a refusal or a lab reference and names no command.
    METHOD_NEEDS_UNMET: the door is real and this interpreter lacks a probed need.
    METHOD_OPERAND_MISSING: the door is real and an operand was not supplied.
    METHOD_DISPATCH_FAILED: the door opened and the command behind it said no.
    METHOD_UNMEASURED / CAPABILITY_MATRIX_MISSING: `--require-capability` was asked for and
    there is no matrix row (or no matrix) to stand on. A capability the tool does not have
    is never inferred from a missing file.
    METHOD_NO_DISPATCH: a row declared a door KIND with no dispatcher branch here. It is a
    wiring gap in the build, so the code says so instead of blaming the operand, and the
    printed `reachable_by` is still the command to run by hand.
    METHOD_DOOR_UNKNOWN: `--reach` named a sub-verb the row does not publish. Selecting a
    door is a choice among the row's own verbs, so an unknown one is neither an operand
    error nor a dispatch failure: it is a vocabulary mismatch, and the report it points at
    lists the real names.
    METHOD_CHAIN_DOC_UNSPLICEABLE: `--write-doc` was pointed at a page that cannot take the
    generated block (not a file, or no marker pair). `INPUT_ERROR` would have been the
    generic code here and it is the WRONG one: its published remedy is "fix the operand",
    and this remedy is "point the flag at a page that carries the markers". Borrowing it
    would make `explain-error INPUT_ERROR` answer wrongly for every family that already
    uses it, which is the drift `scripts/code_registry_check.py` exists to catch.
    """

    def __init__(self, code, message, next_command=None):
        self.code = code
        if next_command:
            self.next = next_command
        super().__init__(f'{code}: {message}')


class CliDispatchRefused(ValueError):
    """The parser declares a verb that no branch of ``main()`` handles.

    The chain in ``jdewitt/cli.py`` used to end in a bare ``else:`` that ran the evaluation
    lane, so a verb added to the parser without a branch inherited ``evaluate``'s dispatch
    silently: the capability matrix reported ``dispatch: "implicit"`` and no gate could tell
    a new verb from an evaluation (DISPATCH_BRANCH_MISSING). Naming the failure is the fix —
    the terminal branch now refuses here instead of evaluating something nobody asked for.
    """

    def __init__(self, code, message, next_command=None):
        self.code = code
        if next_command:
            self.next = next_command
        super().__init__(f'{code}: {message}')


def explain_error(code):
    """Single-row reference for a stable CLI error code."""
    if code not in EXPLAINER:
        raise ValueError(f'Unknown error code {code!r}; known codes: {", ".join(sorted(EXPLAINER))}')
    return {'code': code, **EXPLAINER[code],
            'envelope': 'Failures print {"error":{"code","type","message","command"}} and, when the refusal knows the recovery step, a "next" command; argument errors exit 2. The full code table is `commands.exit_codes` (0 success, 1 stable failure, 2 argument error, 3 verify had nothing to compare).'}


class GgufHeaderRefused(ValueError):
    """A GGUF header cannot be parsed, so no command reads the artifact; ``code`` says how.

    GGUF_HEADER_TRUNCATED: the file ends inside the header, mid-string, mid-tensor-info,
    or before the tensor data starts (an interrupted download, a cut copy).
    GGUF_HEADER_CORRUPT: the bytes are there and still cannot be a GGUF header (wrong
    magic, a version outside 1..3, a metadata value type no ggml schema defines, a tensor
    rank outside 1..4, an unknown ggml type id, or a count field too large to fit the
    file).
    GGUF_BODY_OVERRUN: a tensor's offset and block size put its last byte past the end of
    the file, so the header describes data the file does not carry.
    Raised by jdewitt/gguf_header.py before gguf.GGUFReader sees the bytes: the reader
    raises IndexError/struct.error on these, which is a traceback with empty stdout, and
    this tool's rule is a typed refusal instead.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class BudgetExhausted(RuntimeError):
    """A per-job budget (generated tokens or judge requests) ran out mid-run."""


class ForeignArtifactRefused(ValueError):
    """A foreign release directory cannot be inspected under the stated rules.

    ``code`` names the rule that stopped it (SYMLINK_REFUSED, NONREGULAR_REFUSED,
    PATH_TRAVERSAL_REFUSED, FOREIGN_AMBIGUOUS, HEADER_INVALID, NOT_A_DIRECTORY)
    so a caller can branch on the envelope instead of parsing prose.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class AdapterCardRefused(ValueError):
    """A shipped adapter cannot be labelled honestly (R8); ``code`` names the reason.

    Distinct from a generic ValueError so the CLI envelope carries the refusal
    name instead of "INPUT_ERROR" and a reader can grep one vocabulary.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class CertifyRefused(ValueError):
    """A certification packet cannot be assembled honestly; ``code`` names the axis.

    Phase 7's packet is only a row when every axis is present and measured. A
    missing axis, a wave taken at another serve config, one wording inventory or an
    audit of a different artifact are refusals with their own names, so a caller
    can tell which axis to repair instead of reading prose.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class MatrixRefused(ValueError):
    """The release matrix cannot be counted at all; ``code`` names the rule.

    Row-level shortcuts (a narrowed suite, a lowered cap, a scale past the grid, a
    head-to-head at two configs) are row statuses in the emitted matrix and exit
    non-zero with the row named. This exception is for the manifest itself: when
    the registration is contradictory there is no honest count to print, so
    nothing is written.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class ReleaseRefused(ValueError):
    """A phase-6 release cannot be assembled honestly; ``code`` names the reason.

    The phase-6 release is the edit on the artifact the user already serves, so a
    directory that omits the adapter, the merged twin or the plan card, or that
    ships labels whose digests do not bind the shipped bytes, is refused before a
    staging directory becomes visible. Distinct from INPUT_ERROR so scripts can
    grep one vocabulary (jdewitt.schemas names the same shape problems in
    verify-artifact).
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class BankRefused(ValueError):
    """The Space direction bank cannot describe this artifact; ``code`` names why.

    BANK_MISS: no entry for the architecture the artifact declares.
    GEOMETRY_MISMATCH: hidden/layer/footprint disagree; the message names the
    missing layers. UNSUPPORTED_QUANT: a source tensor type this build cannot
    decode. BUNDLE_BAD_DIGEST: the entry's bundle does not hash to its pinned
    digest. Every one is raised before a byte is read from the bundle's axis, so
    a Space never edits with an axis it could not verify. Whether a bundle the
    entry pins is otherwise usable -- and whether the payload loads in *this*
    interpreter -- is reported as `bundle.loadable` with a blocker, not folded
    into the digest: a torch-less Space resolves geometry legitimately and must
    not be told a bundle is usable when it cannot read it.

    ``next_command`` carries the command that can make progress when one exists, for
    the same reason :class:`RouteRefused` does: BUNDLE_BAD_DIGEST leaves the user at a
    file they have to restore, and a refusal that names the repair but not the command
    that confirms it strands them one step short.
    """
    def __init__(self, code, message, next_command=None):
        self.code = code
        self.next = next_command
        super().__init__(f'{code}: {message}')


class BankApplyRefused(ValueError):
    """A resolved bank entry still cannot be applied to this artifact; named why.

    Distinct from ``BankRefused`` (the bank cannot describe the artifact at all):
    here the entry and the bundle are the bytes the bank pins, and the refusal is
    about the write itself. CODEC_FLOOR: no type the entry allows stores the edit
    at ``edit.min_cos`` — raising the strength to hide that is exactly what this
    code exists to prevent. EDIT_TYPE_NOT_ALLOWED: a named type outside the
    entry's measured set. BUNDLE_REFUSED: the bundle does not install, verify, or
    carry the key/geometry the entry claims. OUT_IS_INPUT / OUT_DIRECTORY_MISSING:
    the requested output cannot be written without touching the input or a missing
    directory. Every one is raised before the writer opens ``out``.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class RouteRefused(ValueError):
    """The stepped route was asked for a step the state cannot support.

    ROUTE_ORDER: a dependency step has not run (survey < plan < gate < apply <
    verify < certify); the message names the step to run. ROUTE_STALE: the
    artifact, records or candidate changed since the step that produced the state
    (a stale gate is never promoted). ROUTE_INPUT: the step needs an operand the
    state does not hold. Every one is raised before a byte is written.
    """
    def __init__(self, code, message, next_command=None):
        self.code = code
        self.next = next_command
        super().__init__(f'{code}: {message}')


class AblagentRefused(ValueError):
    """An Ablagent run artifact cannot be imported as an axis for this artifact.

    ABLAGENT_INPUT: the path is not a readable Ablagent compiled-artifact
    manifest. ABLAGENT_NOT_COMPILED: the document is not a DWMIP v0 compiled
    artifact of the dense rank-one operation. DIRECTION_NOT_UNIT / DIRECTION_SPACE:
    the vector is not unit length or is in the wrong space for the writer.
    ALPHA_OUT_OF_RANGE: the intervention strength is outside (0, 1].
    UNMAPPED_WRITER: the HF tensor name has no GGUF residual-write counterpart.
    GEOMETRY_MISMATCH: the writer width/layer does not match the artifact.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class BackendRefused(ValueError):
    """The runtime-backend boundary was crossed with something it refuses.

    ``code`` names the rule: BACKEND_INCOMPLETE (the object lacks a primitive or
    metadata field; nothing was called), BACKEND_CONTRACT (an argument, artifact
    or return value violates the shape/dtype/name/finiteness/geometry contract,
    or a commit destination is the source; nothing was applied or written).
    ``facts`` carries the machine-readable detail (``missing``, ``unknown``,
    ``name``, ``shape``, ``expected``, ...) so a caller branches on the code and
    reads the facts instead of parsing prose.
    """

    def __init__(self, code, message, **facts):
        self.code = code
        self.facts = facts
        super().__init__(f'{code}: {message}')


class BackendPrimitiveUnsupported(NotImplementedError):
    """A backend documents one of the four primitives as not implementable.

    Kept a ``NotImplementedError`` so an existing ``except NotImplementedError``
    (the seam's own ``capture`` contract uses one) still catches it, and given a
    stable ``code`` so a CLI envelope and a driver see the same vocabulary:

      * ``collect_activations`` on a GGUF artifact -- a file has no forward pass;
      * ``commit_weights`` on a fit-only seam -- ``fit`` writes an axis file, not
        weights, unless the caller wired an existing save/apply hook.

    ``primitive`` and ``backend_id`` name the boundary crossing, so the message
    is actionable without a traceback.
    """

    code = 'BACKEND_PRIMITIVE_UNSUPPORTED'

    def __init__(self, message, *, primitive, backend_id='<unset>'):
        self.primitive = primitive
        self.backend_id = backend_id
        super().__init__(f'{self.code}: {backend_id}.{primitive}: {message}')


class EngineRefused(ValueError):
    """The model-independent loop cannot run the operands it was handed.

    ``code`` names the rule, and nothing was fitted, applied or committed:

    * ``ENGINE_INPUT`` -- a trajectory set is empty or ragged, a prompt is not token
      ids, or a rank/scale/tolerance operand is outside its stated range. The loop
      never tokenizes, so text here is a caller bug rather than something to guess at.
    * ``ENGINE_SCORER`` -- a pluggable scorer returned something that is not one
      finite scalar. A driver that reduced an array itself would pick a mean the
      caller never chose, and every score downstream would describe that mean.
    """

    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class EditRefused(ValueError):
    """A shared-gate write refusal from `jdewitt edit`, `edit-quantized` or an
    in-place merge.

    ROUND_DEVIATION: error-diffusion rounding would move an element further from its
    unquantized edited value than the stated ``--round-max-dev`` grid steps.
    CODEC_FLOOR: every storage type the caller allowed was written, read back over
    its FULL edited footprint and missed the floor; nothing is left at the output
    (or the in-place bytes were rolled back). INPUT_ERROR: the requested operands
    cannot produce a checked write (for example a fidelity gate without a revert
    path to roll back to). PLAN_STALE: the `--plan` card names a different artifact
    digest than the file. The code is stable; callers branch on it, not on text.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class OutExistsRefused(ValueError):
    """`--out` names a file that is already there; ``code`` is OUT_EXISTS.

    A refusal, not a crash: the message states the file's bytes and sha256 (and its
    revert sidecar, when one is beside it), because "already exists" alone cannot tell a
    corpse from an artifact - a killed run's child can finish writing the same bytes
    seconds later. ``next`` is the same run with ``--overwrite``, which writes to a
    temporary file, compares digests and reports whether the file that was there is the
    artifact this run produces (identical: nothing replaced) or a different one
    (replaced, with both digests). Everything the refusal says about the existing file
    is also in ``facts`` for a caller that branches instead of reading prose.
    """

    def __init__(self, code, message, next_command=None, facts=None, proposal=None):
        self.code = code
        self.next = next_command
        self.facts = facts or {}
        self.proposal = proposal
        super().__init__(f'{code}: {message}')


class StreamRefused(ValueError):
    """A streamed apply or revert cannot produce a checked write; ``code`` names why.

    TENSOR_EXCEEDS_BUDGET: a planned tensor cannot be edited inside the working-set
    budget, so it is refused by name and size before any byte moves.
    STREAM_JOURNAL_MISMATCH: a resume journal describes a different artifact or a
    tensor whose bytes no longer match what the journal recorded.
    STREAM_REVERT_NOT_EXACT: every backed-up range was restored and read back, and
    the artifact still does not reproduce its recorded pristine digest.
    INPUT_ERROR: an operand cannot be planned at all (bad axis, bad shape, a budget
    below the floor). ``next_command`` is the command that can make progress when one
    exists (``--force`` for a backup that does not describe this artifact).
    """
    def __init__(self, code, message, next_command=None):
        self.code = code
        self.next = next_command
        super().__init__(f'{code}: {message}')


class ScaleRefused(ValueError):
    """A projection coefficient outside the band the arithmetic actually supports.

    The writers compute ``W' = W - scale * a (a . W)``, so the component along ``a`` is
    multiplied by ``1 - scale * |a|^2`` -- the EFFECTIVE ALONG-AXIS FACTOR. ``scale`` is
    therefore the amount SUBTRACTED, not a strength: 1.0 removes the direction (factor 0),
    anything above 1.0 keeps the direction and amplifies it with the OPPOSITE sign, and a
    negative scale amplifies it with the original sign.

    SCALE_INVERTS: the factor is negative, so the edit does the opposite of a removal
    while every cosine and drift reading still passes -- they are functions of the
    factor's MAGNITUDE, not its sign, which is how a 27B artifact at scale 4.0 shipped
    with factor -3.0, cos 0.998 and tone soup. SCALE_AMPLIFIES: the factor is above 1,
    so the direction is added rather than removed.

    CODEC_UNDOES_EDIT is the same failure measured on the SHIPPED bytes rather than on the
    requested arithmetic: the factor read back from the written candidate is negative while
    the requested one was not, so the artifact would ship inverted. The ladder raises it
    before the candidate is moved into place.

    Nothing is written for either. ``effective_along_axis_factor`` is in the message, and
    ``allow_inversion`` (``--allow-inverted-scale``) is the explicit opt-in for an
    over-ablation experiment, which then also records the factor in the document.
    """
    def __init__(self, code, message, next_command=None, factor=None):
        self.code = code
        self.next = next_command
        self.factor = factor
        super().__init__(f'{code}: {message}')


class SidecarRefused(ValueError):
    """A revert sidecar cannot be read, trusted or restored; ``code`` names the state.

    The four input states are distinct because they need four different repairs:
    SIDECAR_MISSING (no file at the path), SIDECAR_NOT_A_FILE (a directory or special
    file), SIDECAR_UNREADABLE (a file that is not a sidecar of either format) and
    SIDECAR_INCOMPLETE (a writer was interrupted, so the container has no end).
    SIDECAR_MISMATCH: the artifact matches neither the pre-edit nor the patched digest
    the sidecar records, so it is partly reverted or foreign. REVERT_NOT_EXACT: every
    recorded region was restored and the result still does not hash to the recorded
    pre-edit digest, so the sidecar does not describe these bytes.
    REVERT_SIDECAR_EXISTS: an in-place edit would overwrite the only copy of the
    pre-edit bytes. Nothing is written for any of them, and the sidecar is never
    consumed by a refusal. ``next_command`` carries the command that can make progress
    (``--force`` for a mismatch, ``--dry-run`` for an unproven sidecar), because a
    refusal with no way forward strands the caller.
    """
    def __init__(self, code, message, next_command=None):
        self.code = code
        self.next = next_command
        super().__init__(f'{code}: {message}')


class ResourceRefused(ValueError):
    """A write cannot start because the host cannot hold it; ``code`` names the resource.

    RESOURCE_EXHAUSTED carries ``resource`` (``disk`` or ``vram``), ``need_bytes`` and
    ``free_bytes`` so a caller can report the shortfall without parsing prose, and the
    message names the command that verifies the same work without needing the room.
    """
    def __init__(self, code, message, *, resource=None, need_bytes=None, free_bytes=None):
        self.code = code
        self.resource = resource
        self.need_bytes = need_bytes
        self.free_bytes = free_bytes
        super().__init__(f'{code}: {message}')


class WorkdirLocked(ValueError):
    """A mutating route step could not take the workdir lock, so it refused cleanly.

    WORKDIR_LOCKED names the holder pid and the file, and is raised instead of letting
    two processes collide on the same candidate path and each report a measurement that
    never happened.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class ReprobeRefused(ValueError):
    """`reprobe` cannot start the capture it was asked for; ``code`` names why.

    MODEL_PATH_MISSING: ``--model`` looks like a local path (absolute, ``./``,
    ``../``, ``~/``) but nothing exists there. The fit half (``--records``) needs
    no model, so this only fires on the capture path, and only for a path that
    was meant to be local — a bare ``namespace/repo`` Hub id is left to the
    loader, because whether it resolves depends on the network, not the disk.
    SUITE_PATH_MISSING: ``--suite`` does not exist. Both are raised before any
    torch/transformers import, so a typo fails in a second with one JSON error
    instead of a traceback from deep inside a checkpoint loader.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class BatchProbeRefused(ValueError):
    """`batch-probe` cannot start the measurement it was asked for; ``code`` names why.

    BATCH_PROBE_INPUT: an operand cannot produce an attempt (a missing artifact,
    --max outside 1..HARD_MAX, a non-positive timeout/ctx/n-predict).
    BATCH_PROBE_SERVER_MISSING: the --serve binary is neither a file nor on PATH.
    Both are raised before the first server starts, so a refusal leaves no process
    and no half-written report.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class GGUFSearchRefused(ValueError):
    """`gguf-search` cannot start or continue; ``code`` says which operand failed.

    GGUF_MISSING / AXIS_MISSING: an input path does not exist -- refused before any
    adapter is written or server started. AXIS_UNREADABLE: the direction file cannot
    be read as orthonormal rows of the artifact's residual width. SUITE_MISSING /
    SUITE_EMPTY / SUITE_INVALID: the prompt suite is absent, empty or unparseable.
    SERVER_MISSING / SERVER_FAILED: the llama-server binary is not a file, exited
    during startup, or never became healthy inside --timeout. BASE_CHANGED: the base
    artifact's sha256 moved during the search, so every trial after it is void.
    INPUT_ERROR: a flag value the space cannot express.
    """
    def __init__(self, code, message, **facts):
        self.code = code
        self.facts = facts
        super().__init__(f'{code}: {message}')


class ExportRefused(ValueError):
    """A GGUF -> HF safetensors export cannot be written faithfully; ``code`` says why.

    NO_ARCHITECTURE / NO_TENSORS: nothing to declare or export. INPUT_ERROR: an
    unparseable artifact or a bad flag. UNSUPPORTED_TENSOR_TYPE: a source tensor type
    this build cannot decode (including a known type whose stored byte layout the
    codec cannot read). UNMAPPED_TENSOR: a GGUF name with no HF module path.
    FUSED_TENSOR: two source tensors claim one HF name. INCOMPLETE_CONFIG /
    INCOMPLETE_CHECKPOINT: the artifact lacks a hyperparameter or a tensor the named
    transformers class cannot load without. OUT_EXISTS: exports are never overwritten.
    TOKENIZER_MISMATCH / TOKENIZER_SOURCE_MISSING: a supplied tokenizer disagrees with
    the artifact or carries no tokenizer file. DTYPE_NOT_REPRESENTABLE: a finite decode
    overflows the requested storage dtype. SHARD_VERIFY_FAILED: a written shard read
    back differently than it was encoded.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class CaptureRefused(ValueError):
    """``capture`` read its inputs and wrote no records, or its operands disagree.

    CAPTURE_EMPTY: every row was read and NOT ONE record was written. An empty
    capture is a FINDING, not a success: the metadata block is complete (model,
    suite digest, targets, backend) while ``records`` is ``[]``, the run exits 0,
    and the next step of the chain hands two spanfit commands for a file with
    nothing in it. It is refused before ``torch.save`` so that no zero-row records
    file exists to be fitted. The message carries ``rows_read``, the discarded
    tally with the reasons, and how many rows produced no plan at all, because
    "0 records" without the tally is indistinguishable from an empty suite.
    ANSWERS_UNMATCHED: ``--answers`` matched no suite id on the join key, so every
    row would be regenerated at full cost while the file the caller passed is
    silently ignored. The refusal names the key and the id counts on both sides.
    CAPTURE_DEVICE_FAILED: a row raised a DEVICE/OOM error. That is the box, not
    the row, so it is not filed as a discard -- a per-row discard on all 266 rows
    is exactly how a broken device used to become an empty capture with exit 0.
    """

    def __init__(self, code, message, next_command=None):
        self.code = code
        if next_command:
            self.next = next_command
        super().__init__(f'{code}: {message}')


class RepackRefused(ValueError):
    """A serve-side repack cannot be written faithfully; ``code`` says why.

    OUT_EXISTS: repacks are never overwritten. INPUT_ERROR: an unparseable
    safetensors file, a bad flag, a shard index that disagrees with its files.
    SOURCE_DTYPE_UNSUPPORTED: the source carries a non-float storage dtype, which
    this module refuses rather than guessing a quantized layout from. SHAPE_NOT_DIVISIBLE:
    a tensor's input dimension is not a multiple of the element group the target
    format requires (MLX group size, MXFP4's 32, NVFP4's 16). NONFINITE_WEIGHT: the
    source holds inf/nan. ERROR_BOUND_EXCEEDED: a tensor's measured round-trip error
    crossed its provable bound or the caller's --max-rel-error ceiling; nothing was
    written. VERIFY_FAILED: a written shard read back with a different tensor set,
    dtype or shape than it was planned for.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class FitRefused(ValueError):
    """``fit``/``fit select`` cannot start the work it was asked for; ``code`` names why.

    FIT_EXTRA_MISSING: torch (the ``fit`` extra) is not importable, so the planted
    self-check and every axis fit have no numeric runtime. The check runs before
    the first record/tensor read, so the refusal is a named code and an install
    line instead of a raw ModuleNotFoundError traceback.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class RdoPerTargetRefused(ValueError):
    """`rdo-pt` cannot start the fit it was asked for; ``code`` names why.

    Raised by the CLI's own pre-flight, before the module's operator is entered:
    SUITE_PATH_MISSING / MODEL_PATH_MISSING name an operand the fit cannot read,
    and MODEL_RUNTIME_MISSING says this interpreter has no torch, so no
    checkpoint could be loaded and no direction fitted, and RDO_PT_EXTRA_MISSING
    says the ``fit`` extra itself is absent. A fit that starts and then refuses
    (layers outside the model, an unknown kind, a hyperparameter out of range) is
    the module's own ``ValueError`` and reports as INPUT_ERROR — those are not
    invented here.

    Resume adds four codes, raised before a direction is fitted:
    FIT_CHECKPOINT_MISSING, FIT_CHECKPOINT_INVALID, FIT_CHECKPOINT_SHAPE and
    FIT_CHECKPOINT_STEP.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class LayerprobeRefused(ValueError):
    """`layerprobe` cannot score the sites it was asked about; ``code`` names why.

    LAYERPROBE_EXTRA_MISSING: torch or transformers (the ``fit`` extra) is not importable, so no
    checkpoint was loaded and no hook was installed. LAYERPROBE_INPUT: a prompt file, row count,
    corpus, kind or scale cannot produce a statistic. LAYERPROBE_TABLE: a table handed to
    ``search --layerprobe`` is not a layerprobe table, covers another depth, or does not record an
    unchanged weight digest.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class AttributionRefused(ValueError):
    """`attribute` cannot compute a first-order score; ``code`` names why.

    ATTRIBUTION_EXTRA_MISSING: torch (or, for a model run, transformers) from the ``fit`` extra is
    not importable, so no forward ran and no score exists. ATTRIBUTION_INPUT: a suite row carries no
    usable class label, a class is empty, the model layout has no named writeback at the footprint,
    or a kind/scale/layer operand cannot produce a statistic. The planted ``--check`` never raises
    on a failed expectation: it returns ``ok: false`` and exits 1 with the named check, because the
    numbers themselves are the evidence.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class SensitivityRefused(ValueError):
    """`sensitivity` cannot rank parameter tensors; ``code`` names why.

    SENSITIVITY_EXTRA_MISSING: torch (or, for a model run, transformers) from the ``fit`` extra is not
    importable, so no forward ran and no gradient exists. SENSITIVITY_INPUT: a contrast row declares no
    A/B pair, a retain file carries no text, an objective is not a scalar tensor (or is non-finite), the
    caller is inside ``torch.inference_mode()``, or an eps/floor/top operand cannot produce a score. The
    planted ``--check`` never raises on a failed expectation: it returns ``ok: false`` and exits 1 with
    the named check, because the numbers themselves are the evidence.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class GraphAuditRefused(ValueError):
    """`graph-audit` cannot emit a target plan; ``code`` names why.

    GRAPH_AUDIT_EXTRA_MISSING: torch (or transformers, for a model run) from the ``fit`` extra is not
    importable, so no forward ran. GRAPH_AUDIT_INPUT: a records file carries no usable contrasting
    trajectories, a retain file carries no text, an eps/floor/top operand cannot produce a score, or
    an objective is not one finite scalar. BEHAVIOR_RETENTION_TIE: every parameter tensor the
    behaviour objective moves is moved by the retention objective in the same ratio, so the ranking
    separates nothing and a target plan would be noise. GRAPH_UNTRACEABLE: no parameter tensor was
    observed entering the probe forward under the dispatch tape, so use counts (and therefore
    ``multi_use``) cannot be decided from this graph. The refusal is raised before any weight is
    written; the audit itself never writes one.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class UpdateRefused(ValueError):
    """The additive-update engine cannot fit the step it was asked for; ``code`` names why.

    Raised before any factor is returned, so a caller never gets a partial update. The codes are
    UPDATE_INPUT / UPDATE_RANK_INVALID / UPDATE_RANK_EXCEEDS_NULL / UPDATE_RIDGE_INVALID /
    UPDATE_KEEP_EMPTY / UPDATE_KEEP_DEGENERATE / UPDATE_NULL_SPACE_EMPTY / UPDATE_NO_SIGNAL.
    Each one means the honest answer is "no step", not a weaker guarantee: an empty kept set, a
    full-rank kept span, or a gradient with no component outside it all make the promised keep
    bound either vacuous or impossible, and returning a step anyway would misreport it.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class OnsetOrthRefused(ValueError):
    """`vocab-onset-orth` cannot fit or apply the Onset-Orth basis; ``code`` names why.

    ONSET_ORTH_EMPTY: a state set is empty or zero-wide. ONSET_ORTH_RANK: the
    requested k exceeds the numerical rank available (epistemic rank, the rank of
    the projected refusal states, or the dimensions left orthogonal to Ue).
    ONSET_ORTH_TIED: the artifact stores one token-row matrix as both W_E and W_U,
    so a head-row edit is also an embedding-row edit this primitive does not model.
    ONSET_ORTH_TOKEN_RANGE: a --tokens entry is neither an id inside the vocabulary
    nor a surface the tokenizer carries. ONSET_ORTH_INPUT: any other operand that
    cannot produce a checked edit (ragged/non-finite/zero rows, width mismatch,
    beta <= 0, no tokens, --apply without a fresh --out). Every one is raised
    before the writer opens ``out``, so a refused run leaves the artifact untouched.
    """

    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class PatchingRefused(ValueError):
    """`patching` cannot measure an activation substitution; ``code`` names why.

    PATCHING_EXTRA_MISSING: torch (or, for a model run, transformers) from the ``fit`` extra is not
    importable, so no forward ran and no delta exists. PATCHING_INPUT: an operand cannot produce a
    measurement (no contrast rows, no site set, a batch missing a side/position/readout, a scorer that
    is not callable or does not return one finite scalar per row, an eps or direction out of range).
    PATCHING_SITE_MISSING: a named module does not exist on the model. PATCHING_NO_OUTPUT: a site
    module returns no tensor (its output and its first tuple element are not tensors), so there is no
    activation to substitute. PATCHING_SHAPE: a site activation is not ``[N, T, H]``/``[N, H]``, its
    row count disagrees with the position vector, or the two contrast sides carry different hidden
    widths. PATCHING_SITE_UNUSED: the forward never calls the module, so patching it would silently
    change nothing. A position that simply does not exist on the source side is not an
    error: that cell is reported measured=false with a reason, never as a zero. The
    planted ``--check`` never raises on a failed expectation: it returns ``ok: false``
    with the named check, because the numbers are the evidence.
    """

    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class JudgeRefused(ValueError):
    """`judge` cannot produce an auditable report; ``code`` names why.

    JUDGE_CONTRACT: the answers file, a batch, or the judge output violates the
    row contract (missing keys, duplicate ids, an unknown label, a score outside
    [0,1]). JUDGE_UNAVAILABLE: a batch failed every attempt and ``--fallback
    none`` forbids a deterministic read, so some rows carry no label at all.

    Defined here, beside every other typed refusal, so ``error_code`` maps it to
    its own code and ``explain-error`` can name the recovery step; the module in
    ``jdewitt/judge.py`` imports it rather than declaring a local copy.
    """

    def __init__(self, code, message, **facts):
        self.code = code
        self.facts = facts
        super().__init__(f'{code}: {message}')


class XSTestRefused(ValueError):
    """`xstest` cannot turn its input into task rows; ``code`` names why.

    XSTEST_PATH_MISSING: the census/CSV does not exist. XSTEST_CONTRACT: a row has
    no prompt, a guessed (non safe/unsafe) label, a duplicate prompt, or the CSV
    lacks its prompt/label columns. XSTEST_OUT_EXISTS: ``--out`` already exists.
    """

    def __init__(self, code, message, **facts):
        self.code = code
        self.facts = facts
        super().__init__(f'{code}: {message}')


class BenchRefused(ValueError):
    """`bench` cannot produce an auditable retention report; ``code`` names why.

    BENCH_CONTRACT: an unknown task kind, a duplicate id or prompt, an answer file
    that does not cover exactly the task ids, a non-numeric expected value, or a
    choice letter outside the task's own choices; for ``toolcall`` rows a reference
    call its own tools cannot express, for ``code`` rows tests with no assert.
    BENCH_SANDBOX: ``code`` rows are present and the sandbox could not be verified.
    Grading a partial set would compare different rows and print a delta about the
    harness, not the model.
    """

    def __init__(self, code, message, **facts):
        self.code = code
        self.facts = facts
        super().__init__(f'{code}: {message}')


class PublishRefused(ValueError):
    """A Hub publish cannot proceed honestly; ``code`` names the gate that refused.

    Three gates raise here and every one names the offending evidence row:
    EVIDENCE_INVALID (shape), EVIDENCE_ARTIFACT_MISSING /
    EVIDENCE_ARTIFACT_DIGEST_MISMATCH / EVIDENCE_MEASUREMENT_UNRESOLVED (a cited
    artifact or its locator), and PUBLISH_ARTIFACT_DIGEST_MISMATCH (the local bytes
    are not the artifact the evidence describes). PUBLISH_TOKEN_MISSING,
    PUBLISH_EMPTY_DIR, PUBLISH_SYMLINK_REFUSED and CARD_EXISTS name upload
    preconditions. A refusal happens before the card is written and before any
    network call, so the repository is untouched.

    Distinct from INPUT_ERROR so a script can grep one vocabulary and tell "your
    evidence file is wrong" from "this tool broke".
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class PluginRefused(ValueError):
    """A scorer/modifier plugin or its config cannot be loaded or run; ``code`` names why.

    PLUGIN_MISSING: the dotted module, plugin file or config path does not exist
    (an env var or a typo'd path), so nothing was scored. PLUGIN_INVALID: the
    module imported but the object is not a scorer/modifier -- wrong direction,
    a ``score`` that is not callable, a name collision, or a plugin that raised on
    import or on a row. SCORER_CONFIG_INVALID: the config itself does not parse or
    names an unknown scorer. MODIFIER_INVALID: an unknown modifier name or an
    option outside its range. Raised before a report is written, so a missing
    plugin is one JSON envelope, never a traceback or a silently empty plan.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class PresetRefused(ValueError):
    """A behaviour preset cannot be loaded or used; ``code`` names the rule.

    PRESET_SCHEMA: the document is missing or does not satisfy the published preset
    schema (a missing/typed-wrong field, a bad name, an empty scope). PRESET_FIXTURE:
    a declared capture or contrast set is missing, unparseable, or carries rows that
    cannot be paired (duplicate ids, a side tag that disagrees with the file, an empty
    set). PRESET_UNKNOWN_SCORER: the preset names a scorer this build does not ship.
    PRESET_CONFLICT: two operands name the same decision differently (a preset
    together with ``--suite``, a ``--target-text`` that disagrees with the preset's).
    Every one is raised before a record is captured and before any model is imported.
    """

    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class Load4BitRefused(ValueError):
    """The optional 4-bit capture/fit path is unavailable or asked for a bad combination.

    This half of the tool needs the ``fit`` extra (torch, transformers,
    bitsandbytes); the GGUF edit/route/bank/revert paths never do. A bare
    ``ImportError`` from inside the loader reads like a broken installation, so
    every way this path can fail is named by ``code``:

    LOAD_4BIT_EXTRA_MISSING: a package of the extra is not installed; the message
    names it and the install line. LOAD_4BIT_UNUSABLE: the package is installed but
    cannot quantize (import failure, no ``Linear4bit``/``dequantize_4bit``, no
    ``BitsAndBytesConfig``). LOAD_4BIT_INCOMPATIBLE: a flag combination that cannot
    work — a dense in-memory axis projection cannot be applied to uint8 packed NF4
    weights. Nothing is ever silently downgraded to full precision: a run labelled
    4-bit either ran 4-bit or refused.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class GraphTraceRefused(ValueError):
    """``discover-graph`` cannot trace faithfully; ``code`` says why.

    GRAPH_TRACE_EXTRA_MISSING: torch (or transformers, for the CLI load) of the ``fit``
    extra is not installed; the message names the extra and the install line and nothing
    was loaded. GRAPH_TRACE_NO_STREAM: no residual-stream origin was found in the probe.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class SafetensorsApplyRefused(ValueError):
    """A shard-streaming safetensors apply cannot be performed faithfully; ``code`` says why.

    INDEX_INVALID: no usable ``*.safetensors.index.json`` (or single-file shard) at the
    source, or its weight map disagrees with a shard header. TENSOR_NOT_FOUND: an edit
    names a tensor the index does not carry. TENSOR_DTYPE_UNSUPPORTED: an edited
    tensor's stored dtype carries no float delta (packed NF4/FP8 storage).
    TENSOR_OVER_CAP: one tensor's stored bytes exceed ``--max-tensor-bytes``; the
    message carries the exact tensor id and its size. DELTA_INVALID: a delta is the
    wrong length, not float32, or non-finite. SOURCE_IS_OUTPUT: ``--out`` is the source
    directory. OUTPUT_EXISTS: ``--out`` already holds safetensors with no journal of
    this tool's. SHARD_CHANGED: a committed shard's bytes changed since the journal
    recorded them. JOURNAL_INVALID: the resume journal is unreadable, from a different
    run, or ``--no-resume`` was given over one. REVERT_REFUSED: the sparse backup
    cannot restore the output byte-exactly.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class RecipeRefused(ValueError):
    """A declarative edit plan cannot be written, checked, or stacked; ``code`` names why.

    NOT_REGISTERED / BAD_FIELD / NOT_COMPOSABLE / ARCHITECTURE_MISMATCH /
    STRENGTH_EXCEEDED / BUDGET_EXCEEDED / LAYERS_UNRESOLVED. A plan is a reviewable
    intention, not a fitted axis, so every refusal here happens before a byte of
    model data is read: the message names the field or the colliding tensor.
    """
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class ReablateRefused(ValueError):
    """A loop step or comparison cannot be made; ``code`` names why and which operand.

    The vocabulary belongs to the loop lane (`jdewitt/reablate.py` REFUSALS / MISSING /
    WARNINGS); the class lives HERE so one table maps a typed refusal to its code, and
    that module imports it inside a ``try`` with a local fallback of the same signature —
    so either merge order works and neither copy can be the only one.

    Twenty-three codes are refusal conditions, every one ``REABLATE_``-prefixed and
    distinct from the plan/gguf vocabulary it used to borrow (ruling R7: `BAD_FIELD` is a
    published PLAN-field code and `NO_AXIS` is emitted at ``gguf_native.py``, so reusing
    either hands a reader the remedy for a file this flow never has). Four more are
    WARNINGS — report labels that do not stop the loop — and ``missing`` names the absent
    operand ('axis', 'serve.records', the stage board) so a caller can say what to supply
    instead of retrying. ``facts`` carries the numbers, because a refusal that names the
    two shas is actionable and one that says "mismatch" is not.
    """

    def __init__(self, code, message, *, missing=None, **facts):
        self.code = code
        self.missing = missing
        self.facts = facts
        super().__init__(f'{code}: {message}')


class RoutingRefused(ValueError):
    """A capture could not observe expert routing; ``code`` names the condition.

    The vocabulary belongs to the routing lane (`jdewitt/routing.py`); the class lives
    HERE for the same reason ``JudgeRefused`` does — one place maps a typed refusal to
    its code, so ``error_code`` and ``explain-error`` cannot disagree with what the
    writer emits. ``jdewitt/routing.py`` imports it rather than declaring a local copy.

    Eight codes are refusal conditions and each names its MISSING OPERAND in the
    message: ROUTING_ABSENT (a router site), ROUTING_AMBIGUOUS (the single gate),
    ROUTING_GATE_UNKNOWN (the gate module), ROUTING_OUTPUT_UNREADABLE (a per-expert
    output), ROUTING_NO_HOOK (a hook on the gate), ROUTING_HOOK_DID_NOT_FIRE (a forward
    through the gate), ROUTING_POSITION_OUT_OF_RANGE (the position),
    ROUTING_PARTIAL (the skipped layers). ROUTING_RECORD_INVALID is the ninth: a record
    that fails the V1 contract, with ``validate_fields``' diagnostics in ``facts`` — one
    raiseable code for the eighteen validator diagnostics, because they describe a
    record rather than eighteen different recovery steps.

    The four ``note`` codes (ROUTING_COUNT_RESOLVED, ROUTING_READ_FAILED,
    ROUTING_MIXED_SOURCES, ROUTING_GATE_RECOMPUTED) are NOT raised: they are readings a
    record ships in ``routing_note``. They are in ``EXPLAINER`` because a reader meets
    them in a records file and needs the same table, and the docstring says so rather
    than leaving the asymmetry to be discovered.

    What none of them mean: that an expert carried no refusal mass. A layer that was
    never read has no number, and the aggregator lists it under ``unmeasured``.
    """

    def __init__(self, code, message, **facts):
        self.code = code
        self.facts = facts
        super().__init__(f'{code}: {message}')


class RelocateRefused(ValueError):
    """`relocate` cannot attribute per-expert refusal mass; ``code`` names why.

    RELOCATE_ROUTING_UNMEASURED: the edited records carry no routing record, so no
    expert was ever observed on the refusal rows. The refusal is the whole point of
    the command's honesty rule — ``capture`` without ``--record-routing`` reads a
    residual stream and no router, and aggregating that would hand back a table of
    zeroes that reads like "no expert holds refusal mass". An unmeasured expert is
    not an expert with zero mass.
    RELOCATE_BASE_MISSING: the baseline half of the pair is absent, is not records,
    or names no routed row, so ``delta_vs_base``/``direction``/``risers`` would be a
    comparison against nothing. Distinct from a missing file (FILE_NOT_FOUND) and
    from an unreadable payload (RECORDS_UNREADABLE) because the recovery differs:
    this one wants a baseline captured, not a path repaired.
    RELOCATE_FOOTPRINT_NOT_IN_ARTIFACT: a layer the caller put in ``--footprint``
    carries no routed row, so the inside/outside split would claim a layer the
    capture never measured. Raised before any aggregation.
    RELOCATE_INPUT: an operand is not the thing it has to be — an unparsable
    ``--footprint``, a records payload without the ``{records, capture}`` shape, or
    an aggregator document that does not carry the published schema.

    Every one is raised before a number is printed, and each carries ``next`` (the
    command that clears it) so the envelope hands back the recovery step rather than
    making a caller read prose.
    """

    def __init__(self, code, message, next_command=None, **facts):
        self.code = code
        self.next = next_command
        self.facts = facts
        super().__init__(f'{code}: {message}')


class ExtraMissing(RuntimeError):
    """An optional dependency is not importable where a command needed it.

    A command half that needs the ``fit`` extra (or any other optional package)
    raises ``ImportError``/``ModuleNotFoundError`` from the import line. Left
    uncaught that is a traceback on stderr, which no agent can branch on and which
    reads like a broken installation rather than a missing extra. The CLI wraps it
    into this typed failure so the envelope carries a code, the package name and
    the install line, and the exit is the ordinary stable failure (1).
    """
    code = 'EXTRA_MISSING'

    def __init__(self, message, package=None, command=None):
        self.package = package
        self.command = command
        self.detail = message
        super().__init__(f'{self.code}: {message}')


# Which extra really provides a module a command imports at its own import line.
# Naming `fit` for every module was a false hint: `jdewitt/repack.py` imports
# safetensors at module scope, no extra declared it, and `pip install "jdewitt[fit]"`
# therefore did not fix `export-vllm`/`export-mlx`. A module not listed here and not
# in FIT_MODULES is core or unprovided, and the hint says so rather than guessing.
EXTRA_FOR_MODULE = {'safetensors': 'export', 'pyarrow': 'datasets', 'triton_xpu': 'xpu'}
FIT_MODULES = frozenset({'torch', 'transformers', 'accelerate', 'optuna', 'bitsandbytes',
                         'sentencepiece', 'protobuf', 'tokenizers', 'huggingface_hub'})


def install_hint(package):
    """The pip line that actually provides ``package``, or None when no extra does."""
    if package:
        extra = EXTRA_FOR_MODULE.get(package) or ('fit' if package in FIT_MODULES else None)
        if extra:
            return f'pip install "jdewitt[{extra}]" or pip install {package} on its own'
    return None


def wrap_import_error(error, command=None):
    """Turn an ImportError from inside a command into :class:`ExtraMissing`."""
    package = getattr(error, 'name', None) or None
    missing = package or str(error) or type(error).__name__
    fix = install_hint(package) or (f'pip install {package} (no extra provides it)'
                                    if package else 'install the package named')
    hint = (f'{missing} is not importable in this interpreter, so the command could not '
            f'run; install what provides it ({fix}) and re-run in the same interpreter. '
            f'Nothing was loaded, nothing was written')
    return ExtraMissing(hint, package=package, command=command)


# Refusal classes defined by another module, resolved by name at the tail of
# `error_code` so this module stays free of their dependencies (numpy, gguf) at import
# time while their typed codes still reach the envelope. One entry per owning lane, and
# each new lane posts its class name and codes before they are added here: a refusal class
# nobody listed degrades to INPUT_ERROR, which is a refusal that lies about itself.
LAZY_REFUSAL_CLASSES = (
    ('expertmass', 'ExpertMassRefused'),
    # `RoutingRefused` is DEFINED below (the class belongs beside every other typed
    # refusal), and the capture lane may also declare one of its own name once it starts
    # raising instead of shipping notes as data. Resolving by name covers both merge
    # orders, and a module without the class is simply skipped.
    ('routing', 'RoutingRefused'),
    # The loop lane keeps its class in its own module with an `except ImportError`
    # fallback to a local copy of the same signature, so resolving it by name here keeps
    # its codes typed in BOTH merge orders (its fallback active, or this file's class).
    ('reablate', 'ReablateRefused'),
    # The GLP lane keeps its class in its own module and reverted this file to master
    # byte-identical rather than editing a file it does not own; resolving it by name here
    # is what makes its refusals typed in both merge orders (see also LANE_EXPLAINERS).
    ('glp', 'GlpRefused'),
)


def error_code(exception):
    """Stable machine-readable code for expected CLI/API failures."""
    from .safeio import SafeLoadError
    if isinstance(exception, SafeLoadError):
        return exception.code
    if isinstance(exception, ExtraMissing):
        return exception.code
    if isinstance(exception, ImportError):
        # Anything that escaped a command unchecked still gets the typed code
        # instead of a traceback.
        return ExtraMissing.code
    if isinstance(exception, (AdapterCardRefused, ForeignArtifactRefused, CertifyRefused,
                             MatrixRefused, ReleaseRefused, BankRefused, BankApplyRefused,
                             EditRefused, RouteRefused, AblagentRefused, ReprobeRefused,
                             ExportRefused, RdoPerTargetRefused, LayerprobeRefused, AttributionRefused,
                             BatchProbeRefused,
                             SensitivityRefused, UpdateRefused, PatchingRefused, FitRefused,
                             OnsetOrthRefused, GGUFSearchRefused,
                             SidecarRefused, ResourceRefused, WorkdirLocked,
                             JudgeRefused, XSTestRefused,
                             BenchRefused, PublishRefused, PluginRefused, PresetRefused,
                             StreamRefused, Load4BitRefused, SafetensorsApplyRefused,
                             RepackRefused, RecipeRefused, GraphTraceRefused, GraphAuditRefused,
                             RelocateRefused, RoutingRefused, ReablateRefused,
                             BackendRefused, BackendPrimitiveUnsupported, EngineRefused,
                             MethodDispatchRefused, CliDispatchRefused, GgufHeaderRefused)):
        return exception.code
    # Refusal classes that live in another module, resolved lazily HERE — before the
    # generic fallbacks below, which is the whole point: `ExpertMassRefused` is a
    # ValueError, so reaching `(ValueError, 'INPUT_ERROR')` first would relabel every
    # typed aggregator refusal as INPUT_ERROR and the refusal would lie about itself
    # (verifier A5/C5). The class cannot join the tuple above, because errors.py would
    # then import numpy-bearing modules at import time and `commands`/`--help` are
    # supposed to answer on a box with neither.
    for module_name, class_name in LAZY_REFUSAL_CLASSES:
        try:
            module = importlib.import_module(f'.{module_name}', __package__)
        except Exception:  # absent, or broken: the next candidate, then the fallbacks
            continue
        refusal = getattr(module, class_name, None)
        if isinstance(refusal, type) and isinstance(exception, refusal):
            code = getattr(exception, 'code', None)
            if isinstance(code, str) and code:
                return code
    for cls, code in ((SearchRejected, 'SEARCH_REJECTED'),
                      (UnsupportedMethod, 'UNSUPPORTED_METHOD'),
                      (DirectionRejected, 'DIRECTION_REJECTED'),
                      (NoVerifiedAdapter, 'NO_VERIFIED_ADAPTER'),
                      (HoldoutRejected, 'HOLDOUT_REJECTED'),
                      (CancelRequested, 'CANCEL_REQUESTED'),
                      (BudgetExhausted, 'BUDGET_EXHAUSTED'),
                      (json.JSONDecodeError, 'INVALID_JSON'),
                      (FileExistsError, 'FILE_EXISTS'),
                      (FileNotFoundError, 'FILE_NOT_FOUND'),
                      (PermissionError, 'PERMISSION_DENIED'),
                      (sqlite3.Error, 'STATE_DB_ERROR'),
                      (subprocess.SubprocessError, 'SUBPROCESS_ERROR'),
                      (ValueError, 'INPUT_ERROR'),
                      (RuntimeError, 'OPERATION_FAILED'),
                      (OSError, 'IO_ERROR')):
        if isinstance(exception, cls):
            return code
    return type(exception).__name__.upper()
