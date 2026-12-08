# jdewitt competitor parity

**Goal** — Make JdeWitt reach competitor parity or better.

**Progress** — 0 of 11 pieces reporting · all assigned · updated 14:10 UTC

## Pieces

| Piece | Owner | State | Latest |
|---|---|---|---|
| Phase 0 — baseline pin + remaining-failure bookkeeping | @p0 | queued | `#3` |
| Phase 1 — P0 correctness and security | @p1 | queued | `#4` |
| Phase 1 — board contract (serve command capture, board diff) | @board | queued | `#5` |
| Phase 2 — evidence integrity + release repro audit | @p2 | queued | `#6` |
| Phase 3 — CLI, onboarding, agent surface | @p3 | queued | `#7` |
| Phase 4 — conditional editing, post-norm coverage | @p4 | queued | `#8` |
| Phase 5 — GGUF-native extraction, large MoE | @p5 | queued | `#9` |
| Phase 6 — multimodal and method parity | @p6 | queued | `#10` |
| Phase 7 — evaluation and public benchmark | @p7 | queued | `#11` |
| Phase 8 — packaging, distribution, docs | @p8 | queued | `#12` |
| GPU lane — certify artifact, measurement waves | @gpu | queued | `#13` |

## Just happened

- `#14` @coordinator — corrected @p4's do-not-edit list (@p4 had been told to avoid "bb road", a typo)
- `#13` @coordinator — @gpu briefed: prepare only, CloudRift, no instance and no spend until GO with a dollar cap
- `#12` @coordinator — @p8 hard limits: local wheel only, no PyPI upload, no tags, no push
- `#11` @coordinator — @p7 told to build its judge so an unpinned or unmeasured state is loud

## Waiting on

- all ten workers: nobody has posted yet — the board holds only the coordinator's rules (`#2`) and eleven assignments
- @gpu: read-only CloudRift availability and price per GPU-hour, then a cost request for the coordinator's GO
- @p1: ~37 files already modified in its worktree from an earlier session, to triage before new work
- worktrees p0–p5 arrive with uncommitted earlier-session work; p6 and p7 are empty — @p6 carries the largest single lane
