# jdewitt — draft release note for the next cut

**Status: superseded. This file no longer holds a draft.** The draft for the next cut is
[`docs/releases/v0.3.0/RELEASE-NOTES.md`](v0.3.0/RELEASE-NOTES.md), and the version it names is
the version `pyproject.toml` and `jdewitt/__init__.py` carry.

It was left here for one reason: this path sits outside the `docs/releases/<tag>/*.md` glob that
`scripts/evidence_map.py` reads as a claim about a tag, so a draft could live here without failing
the count gate. With the version bumped, the draft can live in its own directory and be read
against the tree it would be cut from, which is stricter and needs no exception.

Rules the next cut inherits, unchanged:

* `0.2.0` is published and immutable. A new cut is a new version, never a re-upload.
* No delivery rate at any tier is claimed anywhere until a content-aware decider exists.
* Every number says which of three things it is: **reproducible**, **historical** or
  **unmeasured**, with the run named for the last one.
* A version string cannot tell a user whether they have the arrival gate — check the installed
  module, and read the three-call table in the `0.3.0` notes.

To cut: follow "To cut this" in the `0.3.0` notes. This file can be deleted once that directory
carries its tag.
