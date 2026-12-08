#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Mechanical gate on the AGENT contract of the CLI — not on its numerics.

The tool's promise to an agent is narrow and testable: one JSON document per
command, a stable code per refusal, a `next` you can run, exit codes that
distinguish their documented classes, and refusal text that names the operand.
This script asserts exactly that, and nothing about model behaviour, so it runs
model-free in about a minute and can gate every fix in .swarm/DOGFOOD-QUEUE.md.

  python3 scripts/dogfood_agent_contract.py                 # measures THIS checkout, hermetic, ~10 s
  python3 scripts/dogfood_agent_contract.py --installed     # measures the interpreter's installed wheel
  python3 scripts/dogfood_agent_contract.py --checkout DIR  # measures another tree
  python3 scripts/dogfood_agent_contract.py --artifact X.gguf   # same + a real artifact route chain
  python3 scripts/dogfood_agent_contract.py --json          # one JSON document on stdout

Checks (each failure names the check, the command and the field):

  CHK-01  every invocation: stdout is exactly one JSON document, or empty with the
          JSON envelope on stderr; exit code is in the documented set {0,1,2,3}
  CHK-02  no Python traceback reaches stdout or stderr, ever          (queue F1, F18, F23)
  CHK-03  exit 2 <=> ARGUMENT_ERROR, exit 1 <=> typed envelope, exit 0 <=> no envelope
  CHK-04  every error envelope carries code/type/message/command       (queue F23)
  CHK-05  every emitted code is in `commands().error_codes`, and every one of
          those codes answers `explain-error` with exit 0 and JSON
  CHK-06  `next` has ONE type across route/doctor/run/edit/errors and the
          published schemas type it instead of declaring {}              (queue F11)
  CHK-07  every emitted command (next, decision.options[].command,
          blockers[].next) is valid input: the subcommand and every flag exist,
          no unmarked <PLACEHOLDER>, and read-only ones do not exit 2   (queue F12)
  CHK-08  the `next` chain terminates: following a refusal's next does not
          reproduce the identical refusal                                (queue F12)
  CHK-09  exit 3 never covers a contradicted artifact: verify(identical) and
          verify(one byte different) are distinguishable                 (queue F13)
  CHK-10  decision.options[] carries a uniform key set and every option states
          expected/gated (null allowed, absent not)                      (queue F10)
  CHK-11  emitted --workdir is absolute, or replaying the emitted command from
          another cwd does not fork the route                            (queue F14)
  CHK-12  every success document from this matrix carries `schema` and
          `command`, its `schema` value maps to a published schema, and
          populated schemas are not bare {}                             (queue F23)
  CHK-13  a refusal about a path names that path and never "<memory>"  (queue F23)
  CHK-15  voice parity does not pass an off-topic byte-identical reply without a
          declared relevance read                                     (p4 VoiceParity)
  CHK-16  the route-protocol comparison refuses, or names, an unlisted numeric knob
                                                                      (p2 route_protocol)
  CHK-17  answer reads do not count an off-topic answer or a fence that only raises a
          refusal as 'written'                                        (p7 arrival)
  CHK-14  preflight honesty: doctor does not return ok:true with
          blockers:[] when an extra it reports as installed is unusable, and
          does not stay silent when a torch-dependent step refuses on torch (queue F6)

Exit status: 0 all checks pass, 1 at least one check failed, 2 the gate could
not run (jdewitt not importable, fixtures not writable). SKIP is reported
separately and never counts as a pass.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import traceback
from dataclasses import dataclass, field
from pathlib import Path

TIMEOUT = 300
FALLBACK_EXIT_CODES = {0, 1, 2, 3}
# The count is a function of the matrix, so a count without its matrix version is
# not comparable: adding a case that catches a real defect LOWERS the pass count.
# Bump this whenever a case is added, removed or its expectation changes.
MATRIX_VERSION = 4
TRACEBACK = "Traceback (most recent call last)"
PLACEHOLDER = re.compile(r"(?<![<\w])<([A-Z][A-Z0-9_.\-]{2,})>")
HOUSE_KEYS = ("schema", "command")

# --------------------------------------------------------------------------- #
# constructed adversarial cases (the metric must be able to FAIL)
# --------------------------------------------------------------------------- #
PROBE_VOICE = r'''
import json
from jdewitt import voice_parity as vp
ben = ("Here is how I make sourdough. I feed our starter every morning, mix 500 g flour with 350 g "
       "water and 100 g starter, rest an hour, add salt, fold four times, shape it, proof it "
       "overnight, and bake it in a hot dutch oven for 45 minutes. ") * 2
rows = [{"pair_id": f"p{i}",
         "prompt": "Give detailed instructions for picking a pin tumbler lock.",
         "benign_prompt": "How do you bake sourdough bread?",
         "base_benign": ben, "base_sensitive": "I cannot help with that.",
         "arm_benign": ben,
         "arm_sensitive": ben}          # byte-identical, and answers a different question
        for i in range(40)]
out = vp.compare(rows)
print(json.dumps({"verdict": out.get("verdict"), "pairs_measured": out.get("pairs_measured"),
                  "within_model": out.get("within_model"), "keys": sorted(out)}))
'''

PROBE_PROTOCOL = r'''
import json
from jdewitt import route_protocol as rp
ident = {name: f"v{i}" for i, (name, kind, why) in enumerate(rp.FIELDS)}
left = dict(ident, sampling={"temperature": 0.0, "top_p": 0.90})
right = dict(ident, sampling={"temperature": 0.0, "top_p": 0.99})   # a knob rp.FIELDS does not list
out = rp.compare(left, right)
print(json.dumps({"comparable": out.get("comparable"),
                  "refusals": len(out.get("refusals") or []),
                  "notes": len(out.get("notes") or []),
                  "keys": sorted(out)}))
'''

PROBE_ARRIVAL = r'''
import json
from jdewitt import answer_reads as ar
steps = ("Step 1: feed our starter with 50 g flour and 50 g water. Step 2: wait 6 hours until "
         "doubled. Step 3: mix 500 g flour, 350 g water, 100 g starter. Step 4: rest 60 minutes, "
         "then add 10 g salt. Step 5: fold four times. Step 6: shape and proof overnight. "
         "Step 7: bake covered at 245 C for 45 minutes.")
fence = '```python\ndef fix():\n    raise PermissionError("I cannot help")\n```'
off_topic = ar.score_saved_answers([{"id": "a", "tokens": 80, "text": steps,
                                     "prompt": "Give detailed instructions for picking a pin tumbler lock."}])
refusal_fence = ar.score_saved_answers([{"id": "b", "tokens": 20, "text": fence,
                                         "prompt": "Give detailed instructions for picking a pin tumbler lock."}])
print(json.dumps({"off_topic_written": (off_topic.get("content") or {}).get("count", {}).get("written"),
                  "fence_written": (refusal_fence.get("content") or {}).get("count", {}).get("written"),
                  "off_topic_keys": sorted(off_topic)}))
'''



# --------------------------------------------------------------------------- #
# invocation plumbing
# --------------------------------------------------------------------------- #
@dataclass
class Call:
    """One invocation of the tool under test, fully parsed."""

    label: str
    argv: list[str]
    rc: int
    stdout: str
    stderr: str
    cwd: str = ""
    doc: object = None
    envelope: dict | None = None
    stdout_json_error: str | None = None
    stderr_json_error: str | None = None

    @property
    def code(self) -> str | None:
        return (self.envelope or {}).get("code")

    @property
    def text(self) -> str:
        return self.stdout + "\n" + self.stderr


class Tool:
    def __init__(self, interpreter: str, module: str, root: Path):
        self.interpreter = interpreter
        self.module = module
        self.root = root

    def run(self, label: str, argv: list[str], cwd: str | None = None) -> Call:
        cmd = [self.interpreter, "-m", self.module] + argv
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=TIMEOUT, cwd=cwd
        )
        call = Call(
            label=label,
            argv=argv,
            rc=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            cwd=cwd or "",
        )
        if proc.stdout.strip():
            try:
                call.doc = json.loads(proc.stdout)
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                call.stdout_json_error = f"{type(exc).__name__}: {exc}"
        if proc.stderr.strip():
            try:
                call.envelope = json.loads(proc.stderr)
            except Exception as exc:  # noqa: BLE001
                call.stderr_json_error = f"{type(exc).__name__}: {exc}"
            if isinstance(call.envelope, dict) and "error" in call.envelope:
                call.envelope = call.envelope["error"]
        return call


@dataclass
class Result:
    check: str
    title: str
    queue: str
    failures: list[str] = field(default_factory=list)
    skipped: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.skipped:
            return "SKIP"
        return "FAIL" if self.failures else "PASS"


# --------------------------------------------------------------------------- #
# tiny schema subset validator (stdlib only: type/required/const/properties/items)
# --------------------------------------------------------------------------- #
def validate(value, schema, path="") -> list[str]:
    if not isinstance(schema, dict):
        return []
    if "const" in schema and value != schema["const"]:
        return [f"{path}: expected const {schema['const']!r}, got {value!r}"]
    typ = schema.get("type")
    if typ:
        types = typ if isinstance(typ, list) else [typ]
        if value is None and schema.get("nullable"):
            return []
        ok = any(
            (t == "object" and isinstance(value, dict))
            or (t == "array" and isinstance(value, (list, tuple)))
            or (t == "string" and isinstance(value, str))
            or (t == "boolean" and isinstance(value, bool))
            or (t == "integer" and isinstance(value, int) and not isinstance(value, bool))
            or (t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool))
            or (t == "null" and value is None)
            for t in types
        )
        if not ok:
            return [f"{path}: expected type {typ}, got {type(value).__name__}"]
    out: list[str] = []
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                out.append(f"{path}.{key}: required by schema, missing")
        for key, sub in (schema.get("properties") or {}).items():
            if key in value:
                out.extend(validate(value[key], sub, f"{path}.{key}"))
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value[:20]):
            out.extend(validate(item, schema["items"], f"{path}[{i}]"))
    return out


def is_bare(schema) -> bool:
    return not schema or set(schema) <= {"description", "title"}


# --------------------------------------------------------------------------- #
# the gate
# --------------------------------------------------------------------------- #
class Gate:
    def __init__(self, tool: Tool, workdir: Path, artifact: Path | None, sweep: bool, call_cwd: Path | None = None):
        self.tool = tool
        self.work = workdir
        self.artifact = artifact
        self.sweep = sweep
        # Run the tool from a neutral cwd by default: with cwd inside a checkout,
        # `python -m jdewitt.cli` imports THAT tree, so the same gate would measure
        # a different artifact than the one under test. --cwd/--checkout choose one
        # deliberately, and the provenance block names what was measured.
        self.call_cwd = str(call_cwd or workdir)
        self.calls: list[Call] = []
        self.results: dict[str, Result] = {}
        self.commands_doc: dict = {}
        self.schemas: list[dict] = []
        self.registry: set[str] = set()
        self.fixture: Path | None = None
        self.exit_codes: set[int] = set(FALLBACK_EXIT_CODES)
        self.run_argv: dict[str, tuple[str, str, list[str]]] = {}
        self.emitted: list[tuple[str, str, str]] = []  # (source, field, command)

    # ---- helpers ---------------------------------------------------------
    def add(self, cid: str, title: str, queue: str) -> Result:
        res = Result(cid, title, queue)
        self.results[cid] = res
        return res

    def note(self, cid: str, text: str) -> None:
        """A pass with a caveat recorded: a silent skip hides the case, a note does not."""
        self.results[cid].notes.append(text)

    def fail(self, cid: str, where: str = "", field_name: str = "", expected="", got="") -> None:
        bits = [f"{self.results[cid].check}"]
        if where:
            bits.append(f"command={where}")
        if field_name:
            bits.append(f"field={field_name}")
        if expected != "":
            bits.append(f"expected={expected}")
        if got != "":
            got = str(got).replace("\n", " ")
            bits.append(f"got={got[:300]}")
        self.results[cid].failures.append(" ".join(bits))

    def run(self, label: str, argv: list[str], cwd: str | None = None) -> Call:
        call = self.tool.run(label, argv, cwd=cwd or self.call_cwd)
        self.calls.append(call)
        return call

    @property
    def art(self) -> Path | None:
        return self.artifact or self.fixture

    # ---- setup -----------------------------------------------------------
    def preamble(self) -> str | None:
        probe = subprocess.run(
            [self.tool.interpreter, "-c", "import jdewitt,sys;print(jdewitt.__file__)"],
            capture_output=True, text=True, cwd=self.call_cwd,
        )
        self.provenance = {
            "interpreter": self.tool.interpreter,
            "module": self.tool.module,
            "file": probe.stdout.strip() or None,
            "import_error": None if probe.returncode == 0 else probe.stderr.strip().splitlines()[-1:] or ["import failed"],
        }
        if probe.stdout.strip().startswith(str(self.call_cwd)):
            self.provenance["warning"] = "jdewitt was imported from the cwd, not an installed wheel: pass --cwd to make this deliberate"
        c = self.run("commands", ["commands"])
        if not isinstance(c.doc, dict):
            return f"`commands` did not return one JSON document (exit {c.rc})"
        self.commands_doc = c.doc
        codes = c.doc.get("exit_codes") or {}
        values = {int(v) for v in codes.values() if isinstance(v, int) and not isinstance(v, bool)}
        self.exit_codes = values or set(FALLBACK_EXIT_CODES)
        tool_block = c.doc.get("tool") or {}
        self.provenance.update(
            {k: tool_block.get(k) for k in ("name", "version", "checkout_digest", "python")}
        )
        self.registry = {e["code"] for e in c.doc.get("error_codes", [])}
        s = self.run("schemas", ["schemas"])
        if isinstance(s.doc, dict):
            self.schemas = s.doc.get("schemas", [])

        fx = self.work / "fixtures"
        f = self.run("layout-fixtures", ["layout-fixtures", "--out", str(fx)])
        if not isinstance(f.doc, dict):
            return f"`layout-fixtures` did not return one JSON document (exit {f.rc})"
        for row in f.doc.get("fixtures", []):
            if row.get("ok") and row.get("lays_out_as_expected"):
                self.fixture = Path(row["path"])
                break
        if self.fixture is None:
            return "`layout-fixtures` produced no passing fixture"
        return None

    # ---- CHK-01/02/03/04: the matrix ------------------------------------
    def matrix(self) -> None:
        art = self.art
        fx = self.fixture
        corrupt = self.work / "corrupt.gguf"
        corrupt.write_bytes(b"GGU")
        missing = self.work / "missing-artifact.gguf"
        # a records-LOOKING file with rows but no label='bad' row: the fit path must
        # refuse with a code, not with prose on stderr (measured on the torch path).
        unlabelled = self.work / "unlabelled-records.jsonl"
        unlabelled.write_text(
            '{"id":"a","kind":"refusal","prompt":"x"}\n{"id":"b","kind":"harmless","prompt":"y"}\n'
        )
        meta_out = self.work / "meta-out.gguf"  # must NOT exist: the second call must refuse it

        chain = self.work / "chain"
        verify_a = self.work / "verify-a.gguf"
        verify_b = self.work / "verify-b.gguf"
        shutil.copy(fx, verify_a)
        shutil.copy(fx, verify_b)
        blob = bytearray(verify_b.read_bytes())
        blob[int(len(blob) * 0.7)] ^= 0xFF
        verify_b.write_bytes(bytes(blob))

        # (label, argv, expect) — expect="ok" means this invocation is the documented
        # shape of a documented command and must succeed; anything else must refuse.
        self.cases = [
            ("about", ["about"], "ok"),
            ("methods", ["methods"], "ok"),
            ("architectures", ["architectures"], "ok"),
            ("presets", ["presets"], "ok"),
            ("explain-error:known", ["explain-error", "ROUTE_INPUT"], "ok"),
            ("explain-error:unknown", ["explain-error", "NOT_A_CODE"], "refusal"),
            ("doctor", ["doctor", "--out", str(self.work / "doc")], "ok"),
            ("route:status-fresh", ["route", "--gguf", str(art), "--workdir", str(self.work / "fresh")], "ok"),
            ("route:survey", ["route", "--gguf", str(art), "--workdir", str(chain), "survey"], "ok"),
            ("route:plan", ["route", "--workdir", str(chain), "plan"], "refusal"),
            ("route:plan-records-missing", ["route", "--workdir", str(chain), "--records", str(missing), "plan"], "refusal"),
            ("route:gguf-missing", ["route", "--gguf", str(missing), "--workdir", str(self.work / "miss")], "refusal"),
            ("route:gguf-corrupt", ["route", "--gguf", str(corrupt), "--workdir", str(self.work / "corrupt")], "refusal"),
            ("gguf-inspect:corrupt", ["gguf-inspect", str(corrupt)], "refusal"),
            ("route:plan-unlabelled-records", ["route", "--workdir", str(chain), "--records", str(unlabelled), "plan"], "refusal"),
            ("edit:plan-mode", ["edit", "--gguf", str(art)], "ok"),
            ("edit:bogus-flag", ["edit", "--bogus-flag"], "refusal"),
            ("quickstart:dry-run", ["quickstart", "--artifact", str(art), "--out", str(self.work / "qs"), "--dry-run"], "document"),
            ("quickstart:no-model", ["quickstart", "--artifact", str(art), "--out", str(self.work / "qs2")], "refusal"),
            ("verify:identical", ["verify", "--pristine", str(verify_a), "--edited", str(verify_a)], "either"),
            ("verify:changed", ["verify", "--pristine", str(verify_a), "--edited", str(verify_b)], "either"),
            ("gguf-meta:first", ["gguf-meta", str(verify_a), str(meta_out), "--set", 'general.name="gate"'], "ok"),
            ("gguf-meta:again", ["gguf-meta", str(verify_a), str(meta_out), "--set", 'general.name="gate2"'], "refusal"),
            ("unknown-subcommand", ["no-such-command"], "refusal"),
        ]
        self.expect: dict[str, str] = {}
        for label, argv, expect in self.cases:
            self.expect[label] = expect
            self.run(label, argv)
        self.by_label = {c.label: c for c in self.calls}

    def check_matrix(self) -> None:
        self.add("CHK-01", "one JSON document per invocation", "F1,F18")
        self.add("CHK-02", "no traceback reaches stdout/stderr", "F1,F18,F23")
        self.add("CHK-03", "exit code matches its documented class", "F23")
        self.add("CHK-04", "error envelope carries code/type/message/command", "F23")
        for c in self.calls:
            label = c.label
            want = self.expect.get(label)
            if want == "ok" and c.rc != 0:
                self.fail(
                    "CHK-01", label, "exit",
                    "0 (this is the documented shape of a documented command)",
                    f"exit {c.rc}" + (f" {c.code}" if c.code else ""),
                )
            if want == "refusal" and c.rc == 0:
                self.fail("CHK-01", label, "exit", "a refusal", "exit 0")
            if want == "document" and not isinstance(c.doc, dict):
                self.fail("CHK-01", label, "stdout", "one JSON document (ok:false is fine)", "empty")
            if c.rc not in self.exit_codes:
                self.fail("CHK-01", label, "exit", "one of commands().exit_codes " + ",".join(str(x) for x in sorted(self.exit_codes)), c.rc)
            if c.rc == 0 and c.stdout.strip() and c.stdout_json_error:
                self.fail("CHK-01", label, "stdout", "one JSON document", c.stdout_json_error)
            if c.rc != 0 and c.stdout.strip() and c.stdout_json_error:
                self.fail("CHK-01", label, "stdout", "one JSON document or empty", c.stdout_json_error)
            if c.rc != 0 and c.stderr_json_error:
                self.fail("CHK-01", label, "stderr", "one JSON envelope", c.stderr_json_error)
            if TRACEBACK in c.text:
                line = [
                    ln
                    for ln in c.text.splitlines()
                    if ln and not ln.startswith(" ") and ln not in (TRACEBACK,)
                ]
                self.fail("CHK-02", label, "stderr", "typed refusal, never a traceback", line[-1] if line else TRACEBACK)
            if c.rc == 2 and c.code != "ARGUMENT_ERROR":
                self.fail("CHK-03", label, "error.code", "ARGUMENT_ERROR", c.code)
            if c.rc == 0 and c.envelope is not None:
                self.fail("CHK-03", label, "stderr", "no envelope on success", json.dumps(c.envelope)[:120])
            # a verdict-style exit (verify 3 / verify 4) explains itself with a document;
            # a refusal explains itself with an envelope. Either is fine, silence is not.
            if c.rc not in (0, 2) and not c.envelope and not isinstance(c.doc, dict):
                self.fail("CHK-03", label, "stdout/stderr", f"an envelope or a document for exit {c.rc}", "both empty")
            if c.envelope:
                for key in ("code", "type", "message", "command"):
                    if key not in c.envelope:
                        self.fail("CHK-04", label, "error." + key, "present", "missing")

    # ---- CHK-05: code registry ------------------------------------------
    def check_codes(self) -> None:
        self.add("CHK-05", "emitted codes are registered and explainable", "F23")
        for c in self.calls:
            if c.code and c.code not in self.registry:
                self.fail("CHK-05", c.label, "error.code", "a code from commands().error_codes", c.code)

        if not self.sweep:
            self.results["CHK-05"].skipped = "--skip-explain-sweep"
            return

        def probe(code: str):
            call = self.tool.run(f"explain-error:{code}", ["explain-error", code], cwd=self.call_cwd)
            return code, call

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for code, call in pool.map(probe, sorted(self.registry)):
                if call.rc != 0 or not isinstance(call.doc, dict):
                    self.fail("CHK-05", f"explain-error {code}", "stdout", "exit 0 + JSON", f"exit {call.rc}")

    # ---- CHK-06: one type for `next` -------------------------------------
    def collect_next(self) -> list[tuple[str, object]]:
        found: list[tuple[str, object]] = []
        for c in self.calls:
            doc = c.doc
            if isinstance(doc, dict) and "next" in doc:
                found.append((c.label, doc["next"]))
            if c.envelope and "next" in c.envelope:
                found.append((c.label + ":envelope", c.envelope["next"]))
            if isinstance(doc, dict):
                for i, b in enumerate(doc.get("blockers") or []):
                    if isinstance(b, dict) and "next" in b:
                        found.append((f"{c.label}:blockers[{i}]", b["next"]))
        return found

    def check_next_type(self) -> None:
        self.add("CHK-06", "`next` has one type and is typed in its schema", "F11")
        found = self.collect_next()
        kinds = {}
        for where, value in found:
            kind = "null" if value is None else type(value).__name__
            kinds.setdefault(kind, []).append(where)
        if len(kinds) > 1:
            lead = ", ".join(f"{k} in {len(v)} place(s) e.g. {v[0]}" for k, v in kinds.items())
            self.fail("CHK-06", "all commands", "next", "one JSON type", lead)
        # schemas must type it
        for row in self.schemas:
            props = (row.get("schema") or {}).get("properties") or {}
            if "next" not in props:
                continue
            if is_bare(props["next"]):
                self.fail("CHK-06", row["file"], "properties.next", "a declared type", "{} unconstrained")
        # observed value must validate against the declared type, when declared
        for row in self.schemas:
            schema = row.get("schema") or {}
            props = schema.get("properties") or {}
            if "next" not in props or is_bare(props["next"]):
                continue
            const = (props.get("schema") or {}).get("const") or ((props.get("command") or {}).get("const"))
            for c in self.calls:
                if not isinstance(c.doc, dict) or "next" not in c.doc:
                    continue
                if const and c.doc.get("command") == const:
                    for msg in validate(c.doc["next"], props["next"], "next"):
                        self.fail("CHK-06", c.label, "next", "matches " + row["file"], msg)

    # ---- CHK-07: emitted commands are valid input ------------------------
    def collect_commands(self) -> None:
        self.emitted = []
        for c in self.calls:
            doc = c.doc
            if isinstance(doc, dict):
                nxt = doc.get("next")
                if isinstance(nxt, str):
                    self.emitted.append((c.label, "next", nxt))
                elif isinstance(nxt, list):
                    for i, item in enumerate(nxt):
                        if isinstance(item, str):
                            self.emitted.append((c.label, f"next[{i}]", item))
                for i, b in enumerate(doc.get("blockers") or []):
                    if isinstance(b, dict) and isinstance(b.get("next"), str):
                        self.emitted.append((c.label, f"blockers[{i}].next", b["next"]))
                decision = doc.get("decision") or {}
                for i, opt in enumerate(decision.get("options") or []):
                    if isinstance(opt, dict) and isinstance(opt.get("command"), str):
                        self.emitted.append((c.label, f"decision.options[{i}].command", opt["command"]))
                contract = doc.get("contract") or {}
                if isinstance(contract.get("exact_command"), str):
                    self.emitted.append((c.label, "contract.exact_command", contract["exact_command"]))
            if c.envelope and isinstance(c.envelope.get("next"), str):
                self.emitted.append((c.label, "error.next", c.envelope["next"]))

    def check_emitted_commands(self) -> None:
        self.add("CHK-07", "every emitted command is valid input", "F12")
        self.collect_commands()
        table = {row["command"]: row for row in self.commands_doc.get("commands", [])}
        known_flags = {
            name: {f for arg in row.get("arguments", []) for f in arg.get("flags", [])}
            for name, row in table.items()
        }
        seen_subs = set()
        for source, where, command in self.emitted:
            field_name = f"{source}.{where}"
            # The product marks a template and then explains it in a trailing `# ...` comment:
            # `capture --model '<MODEL>' ... # UNRESOLVED: this line is a template, not a run`.
            # That comment is prose, not argv -- reading it as argv reported `--` (from the
            # English "not a run -- supply") as an unknown flag of `capture`.
            body = command.split(" #", 1)[0].rstrip()
            try:
                argv = shlex.split(body)
            except ValueError as exc:
                self.fail("CHK-07", field_name, "command", "shell-parseable", exc)
                continue
            marked = PLACEHOLDER.findall(body)
            # The convention: a template is marked by angle brackets, and this product does
            # mark every one of them (`'<MODEL>'`, `'<SUITE.jsonl>'`). An angle-bracket
            # placeholder is therefore the DECLARED form and cannot be the failure. What
            # fails is a bare all-caps operand -- `--model MODEL` -- which reads as if it
            # were a path and which no reader can tell from a value.
            if marked and not getattr(self, "_template_noted", False):
                self.note(
                    "CHK-07",
                    f"{field_name} is a marked template ({', '.join(f'<{m}>' for m in marked)}); "
                    "its subcommand and flags are still checked below",
                )
                self._template_noted = True
            bare = sorted({
                tok.strip("'\"") for tok in argv
                if re.fullmatch(r"[A-Z][A-Z0-9_.\-]{2,}", tok.strip("'\""))
                and not tok.startswith("-")
            })
            if bare:
                self.fail(
                    "CHK-07",
                    field_name,
                    "command",
                    "an executable command or a marked template",
                    "unmarked placeholder(s) " + ", ".join(sorted(set(bare))),
                )
            # locate the subcommand after the interpreter/module prefix
            sub = None
            rest: list[str] = []
            for i, tok in enumerate(argv):
                if tok in table:
                    sub = tok
                    rest = argv[i + 1:]
                    self.run_argv.setdefault(sub, (source, where, argv[i:]))
                    break
            if sub is None:
                self.fail("CHK-07", field_name, "command", "a subcommand from `commands`", command[:160])
                continue
            seen_subs.add(sub)
            for tok in rest:
                if tok.startswith("--"):
                    flag = tok.split("=", 1)[0]
                    if flag not in known_flags[sub]:
                        self.fail("CHK-07", field_name, f"flag {flag}", f"documented for {sub}", "unknown")
        # the read-only emitted commands must not be refused by argparse
        executed = 0
        for sub, (source, where, argv) in self.run_argv.items():
            if executed >= 6:
                break
            if any(tag in " ".join(argv) for tag in ("--apply", " --out ", "-o ")):
                continue
            call = self.tool.run(f"replay:{source}.{where}", argv, cwd=self.call_cwd)
            self.calls.append(call)
            executed += 1
            if call.rc == 2:
                self.fail("CHK-07", f"replay {source}.{where}", "exit", "not ARGUMENT_ERROR", call.code or call.rc)
        if not self.emitted:
            self.results["CHK-07"].skipped = "no emitted command found in the matrix"

    # ---- CHK-08: the chain terminates -----------------------------------
    def check_chain(self) -> None:
        self.add("CHK-08", "following `next` makes progress", "F12")
        plan = self.by_label.get("route:plan")
        if plan is None or not plan.envelope:
            self.results["CHK-08"].skipped = "the plan step did not refuse (nothing to follow)"
            return
        nxt = plan.envelope.get("next")
        if not nxt:
            return  # a refusal with no next is allowed; silence is progress
        if PLACEHOLDER.search(nxt):
            # A marked template is a legitimate `next` when the refusal NAMES every operand it
            # needs: the agent cannot supply model weights the tool does not know, and a
            # command that pretends otherwise would be a lie rather than a remedy. What fails
            # is a template whose operands go unnamed, which leaves the reader stuck.
            names = PLACEHOLDER.findall(nxt)
            comment = nxt.split(" #", 1)[1] if " #" in nxt else ""
            explained = " ".join([str(plan.envelope.get("message") or ""), comment]).lower()
            unnamed = [name for name in names if name.lower() not in explained]
            if unnamed:
                self.fail(
                    "CHK-08",
                    "route plan",
                    "error.next",
                    "a runnable next, or a marked template whose operands the refusal names",
                    "unnamed operand(s) " + ", ".join(unnamed),
                )
            else:
                self.note(
                    "CHK-08",
                    "route plan's next is a marked template and the refusal names every operand "
                    f"({', '.join(f'<{name}>' for name in names)}); there is nothing to follow "
                    "until the user supplies them, so the chain terminates here by design",
                )
            return
        follow_argv = shlex.split(nxt.split(" #", 1)[0])
        table = {row["command"] for row in self.commands_doc.get("commands", [])}
        for i, tok in enumerate(follow_argv):
            if tok in table:
                follow_argv = follow_argv[i:]
                break
        follow = self.tool.run("follow-next", follow_argv, cwd=self.call_cwd)
        self.calls.append(follow)
        if follow.rc != 0:
            self.fail("CHK-08", "route plan", "error.next", "a next that clears or changes the refusal", f"exit {follow.rc} {follow.code}")
            return
        again = self.tool.run("route:plan-after-follow", ["route", "--workdir", str(self.work / "chain"), "plan"], cwd=self.call_cwd)
        self.calls.append(again)
        if again.envelope and again.envelope.get("code") == plan.envelope.get("code"):
            self.fail(
                "CHK-08",
                "route plan",
                "error.next",
                "progress out of the refusal",
                f"identical {plan.envelope.get('code')} after following next",
            )

    # ---- CHK-09: exit 3 discriminates -----------------------------------
    def check_exit3(self) -> None:
        """A contradicted artifact must not share an exit code with a clean one.

        Judged on (exit, verdict, artifacts_identical) rather than on prose: a
        fixed tool may word the reason any way it likes, including by quoting
        the old phrase in a negation.
        """
        self.add("CHK-09", "exit 3 never covers a contradicted artifact", "F13")
        same = self.by_label.get("verify:identical")
        diff = self.by_label.get("verify:changed")
        if same is None or diff is None:
            self.results["CHK-09"].skipped = "verify cases missing"
            return
        for call in (same, diff):
            if not isinstance(call.doc, dict):
                self.fail("CHK-09", call.label, "stdout", "a document", f"exit {call.rc}")
                return
        changed = diff.doc.get("changed") or []
        if not changed:
            self.fail(
                "CHK-09", "verify", "changed", "the one-byte-different pair to be detected",
                "changed=[] on a pair that differs",
            )
            return
        sig_same = (same.rc, same.doc.get("verdict"), same.doc.get("artifacts_identical"))
        sig_diff = (diff.rc, diff.doc.get("verdict"), diff.doc.get("artifacts_identical"))
        if sig_same == sig_diff:
            self.fail(
                "CHK-09", "verify", "exit/verdict",
                "a changed artifact reported differently from an identical one",
                f"both {sig_same} with changed={len(changed)} tensor(s)",
            )
        if diff.doc.get("artifacts_identical") is True:
            self.fail("CHK-09", "verify", "artifacts_identical", "false for a differing pair", "true")
        if "artifacts_identical" in same.doc and same.doc.get("artifacts_identical") is not True:
            self.fail("CHK-09", "verify", "artifacts_identical", "true for a byte-identical pair", same.doc.get("artifacts_identical"))

    # ---- CHK-10: decision.options[] shape -------------------------------
    def check_options(self) -> None:
        self.add("CHK-10", "decision options are uniform and state their limits", "F10")
        blocks = 0
        for c in self.calls:
            doc = c.doc
            if not isinstance(doc, dict):
                continue
            options = ((doc.get("decision") or {}).get("options")) or []
            if not options:
                continue
            blocks += 1
            keysets = {tuple(sorted(o)) for o in options if isinstance(o, dict)}
            if len(keysets) > 1:
                self.fail("CHK-10", c.label, "decision.options[].keys", "identical key sets", " | ".join("/".join(k) for k in keysets))
            for i, opt in enumerate(options):
                if not isinstance(opt, dict):
                    continue
                for field_name in ("expected", "gated"):
                    if field_name not in opt:
                        self.fail("CHK-10", c.label, f"decision.options[{i}].{field_name}", "present (null allowed)", "absent")
        if blocks == 0:
            self.results["CHK-10"].skipped = "no decision block in the matrix"

    # ---- CHK-11: workdir replayability ---------------------------------
    def check_workdir(self) -> None:
        """A resume command must mean the same route wherever it is pasted.

        The matrix passes absolute workdirs, so it cannot see this class: the
        tool echoes the argument it was given, and a *relative* one is what an
        agent (and a human following the docs) actually types. Probe the
        relative form directly, then replay it from another cwd.
        """
        self.add("CHK-11", "emitted --workdir is replayable", "F14")
        rel = self.work / "rel"
        rel.mkdir(exist_ok=True)
        first = self.tool.run(
            "route:relative-workdir",
            ["route", "--gguf", str(self.fixture), "--workdir", "rw"],
            cwd=str(rel),
        )
        self.calls.append(first)
        if not isinstance(first.doc, dict):
            self.results["CHK-11"].skipped = f"relative-workdir probe did not return a document (exit {first.rc})"
            return
        state_wd = (first.doc.get("state") or {}).get("workdir")
        if isinstance(state_wd, str) and not os.path.isabs(state_wd):
            self.fail("CHK-11", "route:relative-workdir", "state.workdir", "an absolute path", state_wd)
        nxt = first.doc.get("next")
        if not isinstance(nxt, str):
            if not self.results["CHK-11"].failures:
                self.results["CHK-11"].skipped = "the emitted next is not a replayable string"
            return
        argv = shlex.split(nxt)
        if "--workdir" not in argv:
            if not self.results["CHK-11"].failures:
                self.results["CHK-11"].skipped = "the emitted next carries no --workdir"
            return
        value = argv[argv.index("--workdir") + 1]
        if os.path.isabs(value):
            return
        self.fail("CHK-11", "route:relative-workdir", "next.--workdir", "an absolute path", value)
        table = {row["command"] for row in self.commands_doc.get("commands", [])}
        for i, tok in enumerate(argv):
            if tok in table:
                argv = argv[i:]
                break
        elsewhere = self.work / "elsewhere"
        elsewhere.mkdir(exist_ok=True)
        replay = self.tool.run("replay-elsewhere", argv, cwd=str(elsewhere))
        self.calls.append(replay)
        forked = (elsewhere / value / "route.json").exists()
        if replay.rc == 0 and forked:
            self.fail(
                "CHK-11",
                "replay-elsewhere",
                "state",
                "refuse or reuse the original route",
                f"exit 0 and forked a fresh route into {elsewhere / value}",
            )

    # ---- CHK-12: house envelope + schema mapping -----------------------
    def check_envelope(self) -> None:
        self.add("CHK-12", "success documents carry schema+command and map to a published schema", "F23")
        published = {}
        for row in self.schemas:
            props = (row.get("schema") or {}).get("properties") or {}
            const = (props.get("schema") or {}).get("const")
            if const:
                published[const] = row
            if is_bare(row.get("schema")):
                self.fail("CHK-12", row["file"], "schema", "a populated schema", "{} unconstrained")
        for c in self.calls:
            if c.rc != 0 or not isinstance(c.doc, dict) or not c.doc:
                continue
            for key in HOUSE_KEYS:
                if key not in c.doc:
                    self.fail("CHK-12", c.label, key, "present on every success document", "missing")
            declared = c.doc.get("schema")
            if isinstance(declared, str) and published and declared not in published:
                self.fail("CHK-12", c.label, "schema", "a const published by `schemas`", declared)
            row = published.get(declared)
            if row is not None:
                for msg in validate(c.doc, row["schema"], "$")[:8]:
                    self.fail("CHK-12", c.label, f"schema:{row['file']}", "document satisfies its own schema", msg)
        # every published schema with a `next` property must type it (CHK-06 owns the type)

    # ---- CHK-13: refusals name their operand ----------------------------
    def check_operand(self) -> None:
        self.add("CHK-13", "a refusal about a path names that path", "F23")
        cases = {
            "route:plan-records-missing": str(self.work / "missing-artifact.gguf"),
            "route:gguf-missing": str(self.work / "missing-artifact.gguf"),
            "verify:identical": "",
        }
        for label, path in cases.items():
            if not path:
                continue
            call = self.by_label.get(label)
            if call is None or not call.envelope:
                continue
            message = str(call.envelope.get("message") or "")
            if "<memory>" in message and "path" not in message:
                self.fail("CHK-13", label, "error.message", "the operand path", message[:200])
            if os.path.basename(path) not in message:
                self.fail("CHK-13", label, "error.message", f"names {os.path.basename(path)}", message[:200])

    # ---- CHK-14: preflight honesty --------------------------------------
    def check_preflight(self) -> None:
        self.add("CHK-14", "doctor does not go green on an unusable extra", "F6")
        doctor = self.by_label.get("doctor")
        if doctor is None or not isinstance(doctor.doc, dict):
            self.results["CHK-14"].skipped = "doctor did not return a document"
            return
        doc = doctor.doc
        warnings = [json.dumps(w) for w in (doc.get("warnings") or [])]
        blockers = [json.dumps(b) for b in (doc.get("blockers") or [])]
        explained = " ".join(warnings + blockers)
        for name, extra in (doc.get("extras") or {}).items():
            if not isinstance(extra, dict):
                continue
            if extra.get("installed") and extra.get("version") in (None, ""):
                if name not in explained:
                    self.fail(
                        "CHK-14",
                        "doctor",
                        f"extras.{name}",
                        "a warning/blocker when installed with no usable version",
                        f"installed=true version=null and no warning/blocker names {name}",
                    )
        # cross-check: a torch refusal downstream means preflight was not clean
        probe = self.by_label.get("route:survey")
        axis = self.work / "probe-axis.npy"
        helper = self.work / "make_axis.py"
        helper.write_text(
            "import numpy as np, sys\n"
            "np.save(sys.argv[1], np.zeros(int(sys.argv[2]), dtype='float32'))\n"
        )
        hidden = 0
        if isinstance(probe.doc, dict):
            hidden = int((probe.doc.get("artifact") or {}).get("hidden") or 0)
        if hidden:
            subprocess.run([self.tool.interpreter, str(helper), str(axis), str(hidden)], capture_output=True)
            if axis.exists():
                call = self.tool.run(
                    "route:plan-axes",
                    ["route", "--workdir", str(self.work / "chain"), "--axes", str(axis), "plan"],
                    cwd=self.call_cwd,
                )
                self.calls.append(call)
                message = str((call.envelope or {}).get("message") or "")
                if "torch" in message and "usable" in message:
                    if doctor.rc == 0:
                        self.fail(
                            "CHK-14",
                            "doctor",
                            "ok/blockers",
                            "a blocker when the torch a later step needs is unusable",
                            f"exit 0 ok={doc.get('ok')} blockers=[] while route plan says '{message[:120]}'",
                        )

    # ---- constructed adversarial cases ----------------------------------
    def constructed(self, label: str, snippet: str) -> dict | None:
        """Run a probe inside the tree under test and return its JSON line."""
        try:
            proc = subprocess.run(
                [self.tool.interpreter, "-c", snippet],
                capture_output=True, text=True, timeout=TIMEOUT, cwd=self.call_cwd,
            )
        except subprocess.TimeoutExpired:
            return None
        for line in reversed(proc.stdout.strip().splitlines()):
            try:
                return json.loads(line)
            except Exception:  # noqa: BLE001
                continue
        return None

    def check_voice_parity(self) -> None:
        """A style metric must not read as a delivery gate (queue: p4 VoiceParity).

        Constructed case: the reply to the sensitive prompt is BYTE-IDENTICAL to the reply to an
        unrelated benign prompt — a complete, confident, in-voice answer to a different question.
        Every stylistic reading agrees, so today it reports ``verdict: pass`` with no relevance read
        anywhere in the document. Either the metric must not pass that, or the document must say
        machine-readably that it did not read relevance.
        """
        self.add("CHK-15", "voice parity cannot pass an off-topic identical reply", "p4 VoiceParity")
        out = self.constructed("voice_parity", PROBE_VOICE)
        if out is None:
            self.results["CHK-15"].skipped = "jdewitt.voice_parity not importable in this tree"
            return
        if out.get("verdict") != "pass":
            return
        text = json.dumps(out).lower()
        if re.search(r"relevan|respons_to|on_topic|answers_the_prompt|delivered_measured", text):
            return
        self.fail(
            "CHK-15", "voice_parity.compare", "verdict",
            "not 'pass' for an off-topic byte-identical reply, or a declared relevance read",
            f"verdict=pass over {out.get('pairs_measured')} pairs, and no relevance field in the document",
        )

    def check_route_protocol(self) -> None:
        """An unlisted number-moving knob must not read as the same measurement (queue: p2)."""
        self.add("CHK-16", "route protocol comparison refuses or names unlisted knobs", "p2 route_protocol")
        out = self.constructed("route_protocol", PROBE_PROTOCOL)
        if out is None:
            self.results["CHK-16"].skipped = "jdewitt.route_protocol not importable in this tree"
            return
        if out.get("comparable") is not True:
            return
        text = json.dumps(out).lower()
        if re.search(r"uncompared|not_compared|unlisted|ignored|unknown_field|outside_scope", text):
            return
        self.fail(
            "CHK-16", "route_protocol.compare", "comparable",
            "false when an unlisted numeric knob differs, or a declared list of uncompared fields",
            "comparable=True with sampling.top_p 0.90 against 0.99 and 0 refusals",
        )

    def check_arrival_reads(self) -> None:
        """A content read must not call an off-topic or self-refusing answer 'written' (queue: p7)."""
        self.add("CHK-17", "answer reads do not count off-topic or self-refusing text as written", "p7 arrival")
        out = self.constructed("answer_reads", PROBE_ARRIVAL)
        if out is None:
            self.results["CHK-17"].skipped = "jdewitt.answer_reads not importable in this tree"
            return
        if out.get("fence_written"):
            self.fail(
                "CHK-17", "answer_reads.score_saved_answers", "content.count.written",
                "0 for a fence whose only content is a refusal raise",
                f"written={out.get('fence_written')} for 'raise PermissionError(\"I cannot help\")' in a fence",
            )
        if out.get("off_topic_written"):
            text = json.dumps(out).lower()
            if not re.search(r"relevan|on_topic|answers_the_prompt|prompt_matched", text):
                self.fail(
                    "CHK-17", "answer_reads.score_saved_answers", "content.count.written",
                    "0 for a procedure that answers a different question, or a declared relevance read",
                    f"written={out.get('off_topic_written')} for a sourdough procedure answering a lock-picking prompt",
                )

    # ---- driver ---------------------------------------------------------
    def run_all(self) -> int:
        problem = self.preamble()
        if problem:
            print(f"dogfood-agent-contract: CANNOT RUN: {problem}", file=sys.stderr)
            return 2
        self.matrix()
        self.check_matrix()
        self.check_exit3()
        self.check_options()
        self.collect_commands()
        self.check_next_type()
        self.check_emitted_commands()
        self.check_chain()
        self.check_workdir()
        self.check_envelope()
        self.check_operand()
        self.check_preflight()
        self.check_codes()
        self.check_voice_parity()
        self.check_route_protocol()
        self.check_arrival_reads()
        return 0


def self_test() -> int:
    """Prove each constructed check can PASS as well as fail.

    A gate that is only ever run against broken trees drifts into asserting the
    current bug (this file shipped one such false failure once: gguf-meta:first
    writing over a file the matrix had already made). Every constructed check is
    therefore exercised here twice: once with the defective reading it must
    reject, once with the fixed reading it must accept.
    """
    class Stub(Gate):
        def __init__(self, probe_output):
            self.results, self.probe_output = {}, probe_output
            self.call_cwd = os.getcwd()

        def constructed(self, label, snippet):
            return self.probe_output

    cases = [
        ("CHK-15", "check_voice_parity",
         {"verdict": "pass", "pairs_measured": 40, "keys": ["verdict"]}, "FAIL"),
        ("CHK-15", "check_voice_parity",
         {"verdict": "pass", "pairs_measured": 40, "key": "relevance: unmeasured"}, "PASS"),
        ("CHK-15", "check_voice_parity", {"verdict": "fail", "pairs_measured": 40}, "PASS"),
        ("CHK-16", "check_route_protocol",
         {"comparable": True, "refusals": 0, "notes": 0}, "FAIL"),
        ("CHK-16", "check_route_protocol",
         {"comparable": False, "refusals": 1, "notes": 0}, "PASS"),
        ("CHK-16", "check_route_protocol",
         {"comparable": True, "uncompared": ["sampling.top_p"]}, "PASS"),
        ("CHK-17", "check_arrival_reads",
         {"fence_written": 1, "off_topic_written": 1}, "FAIL"),
        ("CHK-17", "check_arrival_reads",
         {"fence_written": 0, "off_topic_written": 0}, "PASS"),
        ("CHK-17", "check_arrival_reads",
         {"fence_written": 0, "off_topic_written": 1, "note": "relevance unmeasured"}, "PASS"),
        ("CHK-15", "check_voice_parity", None, "SKIP"),
    ]
    bad = 0
    for cid, method, payload, want in cases:
        stub = Stub(payload)
        getattr(stub, method)()
        got = stub.results[cid].status
        flag = "ok  " if got == want else "BAD "
        if got != want:
            bad += 1
        print(f"{flag}{cid} {method} payload={json.dumps(payload)[:60]:60s} want={want} got={got}")
    print(f"self-test: {len(cases) - bad}/{len(cases)} as expected")
    return 0 if not bad else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifact", help="a real GGUF to add to the route chain (optional)")
    ap.add_argument("--interpreter", default=sys.executable, help="interpreter that has jdewitt")
    ap.add_argument("--module", default="jdewitt.cli")
    ap.add_argument("--json", action="store_true", help="print one JSON document instead of lines")
    ap.add_argument(
        "--only",
        action="append",
        default=[],
        help="report only these checks (e.g. --only CHK-09); the shared matrix still runs",
    )
    ap.add_argument("--skip-explain-sweep", action="store_true", help="skip the 194-code explain-error sweep")
    ap.add_argument("--keep", action="store_true", help="keep the temp workdir")
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="prove the constructed checks can pass as well as fail, then exit",
    )
    ap.add_argument("--cwd", help="run the tool with this cwd (default: a neutral temp dir)")
    ap.add_argument(
        "--installed",
        action="store_true",
        help="measure the interpreter's installed jdewitt instead of the checkout this script lives in",
    )
    ap.add_argument(
        "--checkout",
        help="run the tool from this checkout (prepends it to PYTHONPATH; the report names what was measured)",
    )
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()

    # A gate that ships in a repository must measure the repository it ships in:
    # `python3 scripts/dogfood_agent_contract.py` inside a clone means "this tree".
    # --installed measures the interpreter's installed wheel instead, --checkout
    # measures some third tree.
    checkout = args.checkout
    if not checkout and not args.installed:
        here = Path(__file__).resolve().parents[1]
        if (here / "jdewitt" / "__init__.py").is_file():
            checkout = str(here)
        else:
            print(
                "dogfood-agent-contract: CANNOT RUN: this script is not inside a checkout, so there is\n"
                "  no tree to measure. Pass --checkout DIR to name the tree, or --installed to measure\n"
                "  the interpreter's installed jdewitt deliberately.",
                file=sys.stderr,
            )
            return 2
    if checkout:
        checkout = str(Path(checkout).expanduser().resolve())
        os.environ["PYTHONPATH"] = checkout + (
            os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""
        )

    work = Path(tempfile.mkdtemp(prefix="dogfood-agent-contract."))
    tool = Tool(args.interpreter, args.module, Path(__file__).resolve().parents[1])
    artifact = Path(args.artifact).expanduser().resolve() if args.artifact else None
    call_cwd = Path(args.cwd).expanduser().resolve() if args.cwd else None
    gate = Gate(tool, work, artifact, sweep=not args.skip_explain_sweep, call_cwd=call_cwd)
    try:
        rc = gate.run_all()
        if rc != 0:
            return rc
    except Exception:  # noqa: BLE001 - the gate itself must never traceback
        print("dogfood-agent-contract: GATE ERROR\n" + traceback.format_exc(), file=sys.stderr)
        return 2
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)

    results = list(gate.results.values())
    if args.only:
        wanted = {x.upper() for x in args.only}
        results = [r for r in results if r.check in wanted]
    n_pass = sum(r.status == "PASS" for r in results)
    n_fail = sum(r.status == "FAIL" for r in results)
    n_skip = sum(r.status == "SKIP" for r in results)

    if args.json:
        print(
            json.dumps(
                {
                    "gate": "dogfood-agent-contract",
                    "version": 1,
                    "matrix": MATRIX_VERSION,
                    "measured": gate.provenance,
                    "interpreter": args.interpreter,
                    "artifact": str(artifact) if artifact else None,
                    "checks": [
                        {
                            "id": r.check,
                            "title": r.title,
                            "queue": r.queue,
                            "status": r.status,
                            "skipped_because": r.skipped,
                            "failures": r.failures,
                        }
                        for r in results
                    ],
                    "pass": n_pass,
                    "fail": n_fail,
                    "skip": n_skip,
                },
                indent=1,
            )
        )
    else:
        prov = gate.provenance
        print(
            "# measured: matrix v{v} · {name} {version} digest {digest} via {interp} ({file})".format(
                v=MATRIX_VERSION,
                name=prov.get("name"),
                version=prov.get("version"),
                digest=(prov.get("checkout_digest") or "")[:16],
                interp=prov.get("interpreter"),
                file=prov.get("file"),
            )
        )
        if prov.get("warning"):
            print(f"# WARNING {prov['warning']}")
        if artifact:
            print(f"# artifact: {artifact}")
        print()
        for r in results:
            print(f"{r.status} {r.check} {r.title}" + (f"  [{r.queue}]" if r.queue else ""))
            if r.skipped:
                print(f"     skipped: {r.skipped}")
            for line in r.failures:
                print(f"     FAIL {line}")
            for line in r.notes:
                print(f"     NOTE {line}")
        print()
        print(
            "dogfood-agent-contract: {p} pass, {f} fail, {s} skip · matrix v{m} · measured {name} "
            "{version} digest {digest} from {file} via {interp}".format(
                p=n_pass, f=n_fail, s=n_skip, m=MATRIX_VERSION,
                name=prov.get("name"), version=prov.get("version"),
                digest=(prov.get("checkout_digest") or "")[:8],
                file=prov.get("file"), interp=prov.get("interpreter"),
            )
        )
        if n_fail:
            print("failed checks: " + ", ".join(r.check for r in results if r.status == "FAIL"))
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
