# AGENT-FIRST — the narrowing that makes this the easiest tool to drive

The user of this tool is an **AI agent** (METHODOLOGY R5), working on a model it
did not choose, on hardware it does not control, from documentation it reads
cold. Three properties decide whether that agent can act at all. They now order
all work on this repo; everything else is underneath them.

## 1. One path, one command per step, no code in between

The chain from "here is a checkpoint" to "here is a measured artifact" is
`capture` → `fit` (or `rdo-pt fit`) → `edit` / `route` → `verify` → `board` →
`route certify`. Each step:

- takes files and flags, never a bespoke script — an agent that must write a
  hook or a serve loop to get started has already left the tool;
- emits one JSON with the payload, the cost paid, and the **exact next
  command** filled in with the paths and names it discovered;
- is non-interactive, idempotent and resumable; the model server stays up
  across steps (R5).

`capture` replaces the per-model scratch scripts that used to sit here. It is
one command, and its report is the handoff.

**The verbs are the ones `jdewitt commands` lists, and that changed.** This page used to
name `spanfit build` and `certify` as steps in this chain. Neither is a verb today:
`jdewitt spanfit` and `jdewitt certify` both exit 2 with `ARGUMENT_ERROR: argument command:
invalid choice`, and a documented ordering rule whose steps cannot be typed is worse than
no rule. The same defect was filed on 2026-12-01 in
`verification/usability/newcomer-cpu-gguf.md` (P12) and survived both releases — `git show
v0.2.0:docs/AGENT-FIRST.md` still carries the old chain, as does `v0.1.0`. The mapping,
verified on this tree:

| this page used to say | the command today | what it produces |
|---|---|---|
| `spanfit axes --records R.pt` | `jdewitt fit --records R.pt --out axis.pt` | the axis file (`fit` reads spanfit capture records; no model, no GPU) |
| `spanfit build --in-place` | `jdewitt edit --records R.pt --in-place --apply`, or `route plan` → `gate` → `apply` | the edited artifact, atomically, with its revert sidecar |
| `screen` | `jdewitt screen` | the prefix read on saved answers (still a verb) |
| `certify` | `jdewitt route --workdir DIR certify` | `packet.json`, with every measured and unmeasured field labelled |

The measurements further down this page were taken under the old names; they are records of
that binary, kept with their date, and the operators they measured now ship as `fit` and
`edit`/`route`.

## 2. Any architecture, by discovery, never by table

- The decoder stack is found from the module tree: the `ModuleList` whose
  blocks write a `hidden_size`-wide residual stream.
- The residual-write projections are found by name **and** width
  (`o_proj`/`out_proj`/`ssm_out`/`down_proj`/`w2`, output width == hidden). The
  name test is load-bearing: on an MHA model `q_proj` is also hidden-wide, and
  an axis captured in residual space is meaningless in query space, so a
  dimension-only rule edits the wrong matrix while passing every shape check.
- The GGUF side does the same from the artifact's tensor table
  (`--gguf-targets auto`): no per-model source-key table, no hand-typed glob.
- A name the tool cannot map is **reported and refused**, never guessed at.
- A capability that only works for a lineage the repo has already been tuned for
  fails R7, whatever its numbers.

## 3. In place, never re-quantized

The artifact *is* the model the agent serves. `edit --in-place` (or `route apply
--in-place`) patches the quantized GGUF's own bytes:

- a requantized block keeps its byte width, so every tensor offset and the file
  size stay fixed — the file is edited in place, not rebuilt;
- only tiles whose bytes change are written; every other byte is untouched;
- the edit is reversible: the pre-patch bytes of every written tile go to a
  `.revert.npz` sidecar with the patched file's digest, and `gguf-revert`
  restores them — or refuses, if the artifact changed since;
- the write is proven by reading back, not assumed.

Both write paths ship, and which one is right is a disk decision, not a preference —
one table with the measured costs of each is in the README, under "Where the edited bytes
go", and the short version is: `--out` when the served file must stay byte-identical while
you compare or release, `--in-place` when a second copy of a 27B model is disk you do not
have. A full dequant-requant of the model is work nobody asked for in either case; a
re-encoded tensor can still make the output larger than the input, which the table states.

## The stepped route (for an agent that has to decide)

`jdewitt edit` is the one-shot. When the decision itself matters — a 4-bit artifact,
a bank entry that is not measured, a footprint that may cost maths — use the route,
where each stage is its own command and its own JSON:

    jdewitt route --gguf ART --workdir DIR --delta-gguf DELTA.gguf survey
                                                     # census, inputs, separability, the choice
    jdewitt route --workdir DIR plan                 # per-tensor/per-type preview, cost, risks
    jdewitt route --workdir DIR gate                 # trial write + FULL-footprint read-back
    jdewitt route --workdir DIR apply --out OUT      # promote the gated candidate
    jdewitt route --workdir DIR verify               # fingerprint + untouched identity
    jdewitt route --workdir DIR certify              # packet: measured vs unmeasured

- the first step names `DIR` and attaches ONE axis source, because `plan` has nothing to
  fit without one: `--delta-gguf` (needs no checkpoint, no torch and no device),
  `--records` (a capture you already hold), `--axes` (an imported direction) or `--bank`
  (a digest-pinned entry). `survey`'s `decision.options` lists all four with a `needs`
  block saying what each one wants from you, and `run --dry-run` repeats them in the
  `NO_AXIS_SOURCE` blocker's `choices`; none of them is recommended, because none of them
  is better than another - the ranking only ranks what a step MEASURED, and a `gated`
  option is never ranked at all.
- state: `DIR/route.json`, updated atomically; every step refuses a stale artifact,
  records or candidate (`ROUTE_STALE`) instead of re-deriving it. `route` with no
  step is `status`: where the route is and what is next. A status standing on a
  failed verify says so (`ok: false`, a `VERIFY_FAILED` risk, the verdict in
  `state.verify`, and the repair as `next`) instead of reporting a clean route, and
  `verify`/`certify` hand back that same repair rather than pointing at each other.
- evidence: `plan` carries every edited tensor's axis norm and per-type cos/snr,
  every layer's separability table, and the byte cost per storage type; `gate`
  carries every attempted type's full read-back rows and the untouched-byte
  verification.
- decision: each step prints `options`, each a command with expected effect, cost,
  risk and `needs`; `next` is the ranked option when the step has a measurement to
  rank on and otherwise the first RUNNABLE one, with `next_source` saying which it is
  and why. `recommended` is null whenever nothing distinguishes the options, and a
  `gated` option is never ranked: an option that needs something this tool cannot
  supply is offered, labelled, and not chosen for you. Every option is a command, so a branch
  is one invocation, not a script, and the command uses the interpreter that
  produced the report (`sys.executable`), so replaying it does not hit a system
  Python without this package.
- `gate` keeps the measured candidate and deletes the rejects; `apply` refuses a
  candidate whose sha does not match the gate record (`ROUTE_STALE`).
- No step measures behaviour. `certify` writes `packet.json`, labels every
  measured field and every missing one, and prints the board command that would
  measure removal.
- External directions enter the same path: `jdewitt ablagent-import` turns a
  compiled Ablagent (DWMIP v0) manifest into an axis file, and `edit --axes` /
  `route --axes` gate it exactly like a fitted axis. The comparison and the
  import contract are in `docs/ABLAGENT.md`.

## What this deprioritizes

- Research axes that do not either cut tokens-to-certification (R1) or widen
  architecture reach. A new fitting trick that only works on qwen3-4B is a
  measurement, not a feature.
- Throughput and serving-speed work. Speed is a multiplier on the same tokens.
- Anything an agent must glue together by hand between two commands.

## Order of work under this focus

1. **`capture`** — generic, in-tool, labels by answer shape, cross-checks the
   artifact it will be merged into. *Landed.*
2. **In-place merge + revert** — `edit --in-place` / `route apply --in-place`,
   `--gguf-targets auto`, `gguf-revert`. *Landed* (as `spanfit build --in-place` at the
   time; the verb was renamed, the operator was not).
3. **`edit` as the one verb** — *landed.* `jdewitt edit --gguf ART` resolves the
   artifact, lists every method its operands allow (fitted axis from records,
   banked axis, explicit delta, the static vocabulary fallbacks), measures the
   codec fidelity before the write, and `--apply` performs the choice through the
   shared full-footprint floor. `abliterate` stays the auto-search driver for the
   older HF-trial pipeline; it is not the agent entry point.
4. **Verification stays the agent's read** (R2): the tool produces evidence
   packets; it never prints a removal claim it did not measure. Ease of use is
   not permission to overclaim, and the honest refusal is a feature of the
   interface too.

## Two objectives, alternated (never scalarised)

An edit has to answer two questions that trade against each other: how much the
model degrades (perplexity, and whether the refusal branch specifically moved)
and what the answer costs to verify (generated tokens). A single "score" would
hide the trade, so `tune` alternates:

- **round 1, zero tokens**: every arm (axis shape × strength) is a LoRA adapter
  scored by prefill-only perplexity on three corpora — control for generic
  damage, refusal vs delivery for the branch preference `BR`. The Pareto front is
  drift-inside-budget × largest `delta_br`.
- **round 2, metered tokens**: only the front is decoded, `--screen-rows` rows
  for `--screen-k` tokens each, every prefix classified by shape, and the tokens
  each verdict cost counted. Undecided rows are continued before they are called
  undecided.
- **round 3+**: if nothing clears, the strength grid is grown by `--grow` and the
  loop returns to round 1 inside what `--token-budget` still allows.

The winner is the LOWEST-PERPLEXITY arm among those the token spend cleared, so
perplexity decides inside the set the tokens have already admitted. Perplexity
picks; tokens veto. Neither is a removal claim — certification stays the agent's
shape read on merged bytes at one pinned serve config (R2/R8).

## Measured on the way in (2026-11-21, under the command names of that day)

- `capture` on qwen2-1.5B-Instruct: 10 rows (4 bad / 4 good / 2 ambiguous),
  1,008 generated tokens, 54 s including model load, targets found as
  `self_attn.o_proj` + `mlp.down_proj` × 28 layers.
- `capture` on spark2_5 1.7B (vendor remote code): 8 rows, 1,746 tokens, 141 s,
  targets found as `out_proj` + `down_proj` — a name the per-model table never
  had, discovered from the module tree. Artifact cross-check agreed 28/28.
- `spanfit axes --records <capture.pt>`: 0.4 s for [28, 1536].
- `spanfit build --in-place` on a 1.1 GB Q4_K_M: 56 tensors, 1,678,218 blocks
  changed, size byte-identical, sha restored to the exact original by
  `gguf-revert`. 1057 s on a loaded host, and it currently pays two dequant
  passes (one to compute the deltas, one to apply them) — the next CPU-cost
  item, not a correctness one.


## 5. A route option says what it DELIVERS, or says nobody measured it

The route is a **choice**, and the agent's job is to put the tradeoff in front of
a human. So every `decision.option` in a `route` step carries two different
promises, and they are never fused:

- `expected` — what the step **produces**: per-layer separability, per-tensor
  preview fidelity, a cost table. Structural, computed from the artifact.
- `behaviour` — whether anybody has **measured what the resulting model does**:
  - `status: measured` with `evidence {commit, suite, judge, artifact}`;
  - `status: estimated` with `basis`;
  - `status: unknown` with `measuring_run` — the exact run (`route apply`, then a
    served `board`, then `reasoning-audit`) that would settle it.

Nothing in this tree populates `measured` for a route option: a route step reads
and writes artifact bytes and never serves a model, every committed board here
was taken with thinking off, and the method lab's rows describe operators on a
fixture with a known answer. So the default is `unknown` **with the run**, never a
silent absence. `route.BEHAVIOUR_TABLE` is where a measured row goes once there is
one; `behaviour_for` refuses a `measured` claim that does not name its commit,
suite, judge and artifact, so a citation without a number cannot be typed in.

### No silent default

`decision.ranking` says how to read `decision.recommended`:

| ranking | recommended | meaning |
|---|---|---|
| `measured` | the option | the only option whose behavioural effect has been measured, and `why` names the commit, suite, judge and artifact |
| `only_option` | the option | nothing to rank: the step offers one choice |
| `refused` | `null` | the options differ only in ways nobody has measured; `why` names each option's status and the one-shot path's `default_option` |

`default_option` always names what the one-shot path will use anyway —
`default_is_ranked` is false exactly when that is a default and not a ranking.
`DEFAULTS` still work: refusing to choose would break the one-shot flow. The
requirement is honesty about the choice, not its removal. `decision.note` says the
same thing in the report itself, so a client that reads only `recommended` cannot
mistake a default for a finding.

## 6. A typed refusal is trusted, which is why its code must name the right subject

The reason a typed refusal is worth having is that a client acts on the code. That is also
what makes a refusal whose code names the wrong subject worse than an untyped error: it
sends the reader to fix the wrong object, with the authority of a diagnosis.

`BUNDLE_REFUSED` raised because the interpreter's `torch` would not import is the fourth
in this tree. The other three: a revert reporting "the pre-edit bytes are gone" when
nothing had been written; a schema violation reported as "route output violates published
schema" when the argument was a path that did not exist; and `--no-resume` reporting that
the job "did NOT finish" for a job that finished and was then reverted. Each was accurate
about the field it read and wrong about the thing it named.

So the rule, and it is a review rule rather than a style note: the code a refusal carries
must be the subject of the measurement that raised it, not the layer that happened to
notice. A refusal that cannot name its subject honestly should name that it does not know
— an admitted unknown is a diagnosis a reader can work with, and a confident wrong one is
not.
