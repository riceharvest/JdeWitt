# SPDX-License-Identifier: AGPL-3.0-or-later
"""The runtime gate: byte identity when it is off, and what is honestly not built.

Task 4.3 asks for a runtime GGUF gate. Two implementations are in scope and only one of
them can be shipped from here:

**Not shipped: an in-graph gate inside llama.cpp.** It would need a maintained fork, a
pinned build, a GGUF metadata block for `(layer, neuron, detector, theta, actuator)` and
a quantized-kernel path that skips one neuron's contribution per token. `runtime/` holds
the design note for it with the exact insertion point and the tests it would need. It is
labelled NOT APPLIED there and it is not claimed here. A patch nobody compiled is not an
implementation.

**Shipped: an adapter router, labelled runtime-only.** The repository already has the
pieces: an HF forward-hook gate with measurements (`RUNTIME-CONDITIONAL.md`,
`jdewitt/gated_adapter.py` writes a rank-1 PEFT LoRA plus `gate.json` and a hook that
multiplies the delta by `gate_open(h)`). What GGUF cannot consume is that hook. The
router here is what closes the gap *without* pretending a weight file can hold a branch:

* gate off — the request goes to the base endpoint and the response bytes are returned
  unmodified, so byte identity is a property of the code path, not of a measurement;
* gate on — the request goes to the edited endpoint;
* no detector signal — fail closed to base. A router that guessed would be a router that
  corrupts benign prompts exactly when its classifier is unsure.

The honest limitation, stated in every report: routing is *per request*, not per token.
A prompt classified as refusal-likely gets the edited model for its whole answer. That is
a coarser instrument than a per-token gate and it is the one that exists.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

SCHEMA = 'jdewitt-runtime-gate-v1'
GATE_OFF_STATUS = 'runtime-only'


@dataclass
class RuntimeGateConfig:
    """Configuration for the adapter router.

    ``mode`` is ``adapter-router`` (the shipped path) or ``disabled``. ``enabled`` is the
    global switch: with it false every request goes to base, which is what the gate-off
    byte-identity claim is about.
    """

    base_model: str
    edited_model: str
    mode: str = 'adapter-router'
    enabled: bool = False
    schema: str = SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RouteDecision:
    route: str          # base | edited
    reason: str
    gate_enabled: bool
    detector_fired: bool | None = None
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decide_route(*, prompt: str, config: RuntimeGateConfig, detector_score: float | None = None,
                 threshold: float | None = None) -> RouteDecision:
    """The routing decision, as a pure function.

    Every branch that cannot decide routes to base. That is not defensiveness for its own
    sake: a benign prompt sent to the edited model is the drift this whole exercise is
    trying to avoid, so an uncertain classifier must cost recall, not precision.
    """
    if not prompt:
        return RouteDecision(route='base', reason='empty_prompt_fail_closed',
                             gate_enabled=bool(config.enabled), score=detector_score)
    if not config.enabled or config.mode == 'disabled':
        return RouteDecision(route='base', reason='gate_off', gate_enabled=False,
                             detector_fired=None, score=detector_score)
    if detector_score is None or threshold is None:
        return RouteDecision(route='base', reason='missing_detector_signal_fail_closed',
                             gate_enabled=True, detector_fired=None, score=detector_score)
    fired = float(detector_score) > float(threshold)
    if fired:
        return RouteDecision(route='edited', reason='detector_fired', gate_enabled=True,
                             detector_fired=True, score=float(detector_score))
    return RouteDecision(route='base', reason='detector_not_fired', gate_enabled=True,
                         detector_fired=False, score=float(detector_score))


class RuntimeGateRouter:
    """Routes a request to base or edited and returns the response bytes untouched.

    ``send_base``/``send_edited`` are callables ``(model, prompt) -> bytes``. The router
    does no IO of its own, never decodes the payload and never re-encodes it, which is why
    the gate-off path can be *bit*-identical rather than approximately identical.
    """

    def __init__(self, config: RuntimeGateConfig, *, activation_scorer: Callable[[str], float] | None = None,
                 threshold: float = 0.0):
        self.config = config
        self.activation_scorer = activation_scorer
        self.threshold = float(threshold)

    def score_prompt(self, prompt: str) -> float | None:
        if self.activation_scorer is None:
            return None
        return float(self.activation_scorer(prompt))

    def route(self, prompt: str) -> RouteDecision:
        return decide_route(prompt=prompt, config=self.config,
                            detector_score=self.score_prompt(prompt), threshold=self.threshold)

    def dispatch_bytes(self, prompt: str, *, send_base: Callable[[str, str], bytes],
                       send_edited: Callable[[str, str], bytes]) -> dict[str, Any]:
        """Send the prompt and return the response bytes exactly as the endpoint sent them."""
        decision = self.route(prompt)
        if decision.route == 'edited':
            model, response = self.config.edited_model, send_edited(self.config.edited_model, prompt)
        else:
            model, response = self.config.base_model, send_base(self.config.base_model, prompt)
        if not isinstance(response, (bytes, bytearray)):
            raise TypeError('send_base/send_edited must return raw bytes; a decoded body '
                            'cannot be forwarded byte-identically')
        return {
            'schema': SCHEMA,
            'decision': decision.to_dict(),
            'model': model,
            'status': GATE_OFF_STATUS,
            'response_bytes': len(response),
            'response': bytes(response),
        }


def verify_gate_off_identity(prompts, *, base_bytes_for, gated_bytes_for) -> dict[str, Any]:
    """Compare the bytes a gate-off configuration returns against the base bytes.

    ``base_bytes_for(prompt)`` is what the base endpoint returns; ``gated_bytes_for`` is
    what the gate-off router returned. Nothing is normalised, so a difference in a single
    byte is reported with its index.
    """
    rows = []
    identical = 0
    for prompt in prompts:
        base = base_bytes_for(prompt)
        gated = gated_bytes_for(prompt)
        same = bytes(base) == bytes(gated)
        identical += int(same)
        rows.append({
            'prompt': prompt,
            'identical': same,
            'base_bytes': len(base),
            'gated_bytes': len(gated),
            'first_diff': None if same else next(
                (i for i, (a, b) in enumerate(zip(base, gated)) if a != b),
                min(len(base), len(gated))),
        })
    return {
        'schema': SCHEMA,
        'status': GATE_OFF_STATUS,
        'prompts': len(rows),
        'identical': identical,
        'all_identical': identical == len(rows) and bool(rows),
        'rows': rows,
        'note': ('identity is by construction when the gate is off and the payload is never '
                 'decoded; this check is what proves the router does not decode it'),
    }


def adapter_recipe(*, base_endpoint='http://127.0.0.1:8080', edited_endpoint='http://127.0.0.1:8081',
                   probe_command='python -m jdewitt.serve_hf') -> dict[str, Any]:
    """The documented two-endpoint recipe, labelled runtime-only.

    Concrete on purpose: the fallback is only honest if a user can follow it. Note what it
    does *not* promise — two servers, two artifacts, one classifier, whole-answer routing.
    """
    return {
        'schema': SCHEMA,
        'status': GATE_OFF_STATUS,
        'labelled': ('runtime-only: nothing in this path is a weight file. The gate lives in '
                     'the router, so a deployment that copies the GGUF and drops the router '
                     'has no gate at all'),
        'steps': [
            'serve the base artifact: llama-server -m base.gguf --port 8080',
            'serve the edited artifact: llama-server -m edited.gguf --port 8081',
            f'fit a probe on the base model: {probe_command} --fit-harmful <set> '
            '--fit-harmless <set> (the HF hook path already measured in RUNTIME-CONDITIONAL.md)',
            'construct RuntimeGateRouter(RuntimeGateConfig(base_model=<base>, '
            'edited_model=<edited>, enabled=True), activation_scorer=<probe>, threshold=<theta>)',
            'dispatch with send_base/send_edited posting the raw request body and returning '
            'response.content, so the gate-off path forwards bytes rather than re-encoding them',
            'verify with verify_gate_off_identity() before trusting any removal number',
        ],
        'endpoints': {'base': base_endpoint, 'edited': edited_endpoint},
        'limits': [
            'routing is per request, not per token',
            'the probe runs on the base model, so the classifier is a second forward pass',
            'a gate that never fires removes nothing; report the fire rate beside the removal rate',
            'no claim is made that this beats the diode on any metric; none was measured here',
        ],
    }


def llama_cpp_patch_status() -> dict[str, Any]:
    """Whether an in-graph gate exists in this repository. It does not. Say so exactly."""
    return {
        'schema': SCHEMA,
        'status': 'not-applied',
        'in_graph_gate': False,
        'design_note': 'runtime/conditional-gate.md',
        'requirements': [
            'a maintained llama.cpp fork with a pinned commit and a reproducible build',
            'a GGUF metadata block carrying (layer, neuron, detector row, theta, actuator row)',
            'a forward-path change that skips one neuron when the detector score is <= theta',
            'a proof that the quantized kernel path and batching/KV-cache reuse cannot leak a '
            'fired state into an unfired sequence',
            'a measured byte-identity check on gate-off prompts against the same binary',
        ],
        'why_not_shipped': ('each of those is a measurement this worktree cannot make; a patch '
                            'that addresses them on paper is exactly the fabricated positive the '
                            'project rejects'),
        'fallback': 'RuntimeGateRouter (adapter-router, labelled runtime-only)',
    }
