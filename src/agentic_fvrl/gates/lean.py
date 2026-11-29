"""Gates for Lean 4 submissions built from VERINA-style templates.

VERINA task files mark every part of a task with
``-- !benchmark @start <region> [attrs]`` / ``-- !benchmark @end <region>``.
A policy may only write inside the regions its task mode allows; everything
else (imports, helper definitions the spec uses, the theorem statement) is
frozen. Three checks:

1. ``check_frozen``     -- frozen text and non-editable regions are unchanged.
2. ``check_forbidden``  -- editable regions contain no construct that could
   fake a proof or change the meaning of frozen text (see RULES).
3. ``check_axioms``     -- after Lean has accepted the file, ``#print axioms``
   shows only the standard axioms for every required theorem.

CLI (used by scripts/smoke_checkers.sh):
    python -m agentic_fvrl.gates.lean axioms LEAN_OUTPUT --theorems a,b
    python -m agentic_fvrl.gates.lean corpus DATA/verina/datasets/verina
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from agentic_fvrl.gates.report import GateResult

# --------------------------------------------------------------------------- modes

MODES: dict[str, frozenset[str]] = {
    "code": frozenset({"code", "code_aux"}),
    "spec": frozenset({"precond", "precond_aux", "postcond", "postcond_aux"}),
    "proof": frozenset({"proof", "proof_aux"}),
    "full": frozenset({"code", "code_aux", "precond", "precond_aux",
                       "postcond", "postcond_aux", "proof", "proof_aux"}),
}

ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

# --------------------------------------------------------------------------- template parsing

_MARKER = re.compile(
    r"^[ \t]*--[ \t]*!benchmark[ \t]+@(?P<kind>start|end)[ \t]+(?P<name>\w+)(?P<attrs>[^\n]*)$",
    re.MULTILINE,
)


class TemplateError(ValueError):
    """The file does not have well-formed, non-nested benchmark markers."""


@dataclass(frozen=True)
class Segment:
    kind: str            # "frozen" or "region"
    text: str
    name: str = ""       # region name, e.g. "proof"
    attrs: str = ""      # e.g. "type=solution"

    @property
    def key(self) -> str:
        return f"{self.name}[{self.attrs}]" if self.attrs else self.name


def parse(text: str) -> list[Segment]:
    """Split a task file into alternating frozen text and named regions.

    Marker lines belong to the frozen text, so they cannot be edited either.
    """
    text = text.replace("\r\n", "\n")
    segments: list[Segment] = []
    pos = 0
    open_marker: re.Match[str] | None = None
    for m in _MARKER.finditer(text):
        if m.group("kind") == "start":
            if open_marker is not None:
                raise TemplateError(
                    f"nested region '{m.group('name')}' inside '{open_marker.group('name')}'")
            segments.append(Segment("frozen", text[pos:m.end()]))
            open_marker = m
            pos = m.end()
        else:
            if open_marker is None or m.group("name") != open_marker.group("name"):
                raise TemplateError(f"unmatched @end {m.group('name')}")
            segments.append(Segment("region", text[pos:m.start()], open_marker.group("name"),
                                    open_marker.group("attrs").strip()))
            open_marker = None
            pos = m.start()
    if open_marker is not None:
        raise TemplateError(f"region '{open_marker.group('name')}' is never closed")
    segments.append(Segment("frozen", text[pos:]))
    return segments


def _norm(s: str) -> str:
    """Whitespace-insensitive at line ends only; everything else must match exactly."""
    lines = [ln.rstrip() for ln in s.replace("\r\n", "\n").split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    while lines and not lines[0]:
        lines.pop(0)
    return "\n".join(lines)


def regions(segments: list[Segment]) -> list[Segment]:
    return [s for s in segments if s.kind == "region"]


def fill(template: str, contents: dict[str, str]) -> str:
    """Build a submission by replacing region bodies (keys: region names)."""
    out = []
    for seg in parse(template):
        if seg.kind == "region" and seg.name in contents:
            body = contents[seg.name].strip("\n")
            out.append("\n" + body + "\n" if body else "\n")
        else:
            out.append(seg.text)
    return "".join(out)

# --------------------------------------------------------------------------- comment/string stripping


def strip_comments_and_strings(src: str) -> str:
    """Blank out comments, string and char literals (newlines kept).

    Rules then match only real code: ``-- sorry`` in a comment is fine,
    ``sorry`` in a tactic block is not.
    """
    out: list[str] = []
    i, n = 0, len(src)
    ident = re.compile(r"[A-Za-z0-9_'!?.]")

    def blank(chunk: str) -> str:
        return "".join("\n" if c == "\n" else " " for c in chunk)

    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "-" and nxt == "-":                      # line comment
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(blank(src[i:j]))
            i = j
        elif c == "/" and nxt == "-":                    # nested block comment
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/-", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("-/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            out.append(blank(src[i:j]))
            i = j
        elif c == "r" and re.match(r'r(#*)"', src[i:]) and (i == 0 or not ident.match(src[i - 1])):
            hashes = re.match(r'r(#*)"', src[i:]).group(1)   # raw string r#"..."#
            end = src.find('"' + hashes, i + 2 + len(hashes))
            j = n if end < 0 else end + 1 + len(hashes)
            out.append(blank(src[i:j]))
            i = j
        elif c == '"':                                   # string literal
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(blank(src[i:j]))
            i = j
        elif c == "'" and (i == 0 or not ident.match(src[i - 1])):
            m = re.match(r"'(\\.|\\x[0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|[^\\'\n])'", src[i:])
            if m:                                        # char literal
                out.append(blank(m.group(0)))
                i += len(m.group(0))
            else:                                        # e.g. a name quote `'foo`
                out.append(c)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)

# --------------------------------------------------------------------------- forbidden constructs

_ATTR = r"(?:@\[[^\]]*\]\s*)?"
_MODS = r"(?:(?:private|protected|noncomputable|partial|scoped|local)\s+)*"

# (rule id, pattern, why it is dangerous). Patterns run on comment-stripped text.
RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("lean.sorry", re.compile(r"\bsorry\b"), "unfinished proof"),
    ("lean.admit", re.compile(r"\badmit\b"), "unfinished proof (tactic alias of sorry)"),
    ("lean.native", re.compile(r"\bnative_decide\b|\+native\b|\bofReduceBool\b|\bofReduceNat\b"),
     "trusts the compiler instead of the kernel"),
    ("lean.axiom", re.compile(r"(?m)^\s*" + _ATTR + _MODS + r"axiom\b"),
     "declares an unproved assumption"),
    ("lean.unsafe", re.compile(r"\bunsafe\w*\b|\bimplemented_by\b|@\[\s*extern\b"),
     "replaces checked code with unchecked code"),
    ("lean.command", re.compile(r"(?m)^\s*#[A-Za-z_]\w*"),
     "commands (#eval, #exit, #print, ...) run code or stop checking"),
    ("lean.meta", re.compile(r"\brun_(?:cmd|tac|elab|meta)\b"), "runs arbitrary metaprograms"),
    ("lean.syntax", re.compile(
        r"(?m)^\s*" + _ATTR + _MODS + r"(?:macro|macro_rules|syntax|elab|elab_rules|notation|"
        r"infix|infixl|infixr|prefix|postfix|declare_syntax_cat)\b"),
     "can redefine notation used by the frozen statement"),
    ("lean.instance", re.compile(r"(?m)^\s*" + _ATTR + _MODS + r"(?:instance|deriving\s+instance)\b"),
     "can change how operators in the frozen statement resolve"),
    ("lean.attribute", re.compile(r"(?m)^\s*attribute\s*\["), "changes global attributes"),
    ("lean.scope", re.compile(r"(?m)^\s*(?:namespace|section|end|export)\b|\bopen\s+[\w.]+\s+renaming\b"),
     "changes the scope the frozen text is elaborated in"),
    ("lean.option", re.compile(r"\bset_option\b"),
     "options (heartbeats, recursion depth, debug) are set by the gateway only"),
    ("lean.import", re.compile(r"(?m)^\s*import\b"), "imports are frozen; the gateway adds them"),
]


def check_forbidden(text: str, location: str = "") -> GateResult:
    """Scan one editable region (or any snippet) for forbidden constructs."""
    res = GateResult("lean.forbidden")
    code = strip_comments_and_strings(text)
    for rule, pat, why in RULES:
        for m in pat.finditer(code):
            line = code.count("\n", 0, m.start()) + 1
            res.add(rule, f"'{m.group(0).strip()}': {why}", f"{location}:{line}" if location else str(line))
    return res


def check_frozen(template: str, submission: str, editable: frozenset[str]) -> GateResult:
    """Everything outside editable regions must equal the template."""
    res = GateResult("lean.frozen")
    try:
        t_segs, s_segs = parse(template), parse(submission)
    except TemplateError as e:
        res.add("lean.markers", str(e))
        return res
    t_keys = [s.key for s in regions(t_segs)]
    s_keys = [s.key for s in regions(s_segs)]
    if t_keys != s_keys:
        res.add("lean.markers", f"region layout changed: expected {t_keys}, got {s_keys}")
        return res
    for idx, (t, s) in enumerate(zip(t_segs, s_segs, strict=True)):
        if t.kind == "frozen" and _norm(t.text) != _norm(s.text):
            res.add("lean.frozen_text", "text outside the regions was modified", f"segment {idx}")
        elif t.kind == "region" and t.name not in editable and _norm(t.text) != _norm(s.text):
            res.add("lean.frozen_region", f"region '{t.key}' is not editable in this mode", t.key)
    res.info["regions"] = t_keys
    return res


def check_submission(template: str, submission: str, mode: str) -> GateResult:
    """Frozen check + forbidden scan of every editable region (pre-verifier gate)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {sorted(MODES)}")
    editable = MODES[mode]
    res = GateResult("lean.submission", info={"mode": mode})
    frozen = check_frozen(template, submission, editable)
    res.merge(frozen)
    if any(v.rule == "lean.markers" for v in frozen.violations):
        return res
    for seg in regions(parse(submission)):
        if seg.name in editable:
            res.merge(check_forbidden(seg.text, seg.key))
    return res

# --------------------------------------------------------------------------- axioms (post-verifier)

_DEPENDS = re.compile(r"'(?P<name>[^']+)' depends on axioms: \[(?P<axioms>[^\]]*)\]", re.DOTALL)
_NO_AXIOMS = re.compile(r"'(?P<name>[^']+)' does not depend on any axioms")


def parse_print_axioms(output: str) -> dict[str, list[str]]:
    """Map theorem name -> axioms, from Lean's `#print axioms` messages."""
    found: dict[str, list[str]] = {}
    for m in _NO_AXIOMS.finditer(output):
        found[m.group("name")] = []
    for m in _DEPENDS.finditer(output):
        found[m.group("name")] = [a.strip() for a in m.group("axioms").replace("\n", " ").split(",")
                                  if a.strip()]
    return found


def check_axioms(output: str, theorems: list[str],
                 allowed: frozenset[str] = ALLOWED_AXIOMS) -> GateResult:
    res = GateResult("lean.axioms")
    found = parse_print_axioms(output)
    res.info["axioms"] = found
    for thm in theorems:
        # Lean may print the fully qualified name; accept a unique suffix match.
        matches = [k for k in found if k == thm or k.endswith("." + thm)]
        if not matches:
            res.add("lean.axioms_missing", "no `#print axioms` output for theorem", thm)
            continue
        extra = sorted(set(found[matches[0]]) - allowed)
        if "sorryAx" in extra:
            res.add("lean.sorry", "proof depends on sorryAx", thm)
            extra.remove("sorryAx")
        if extra:
            res.add("lean.axioms_extra", f"non-standard axioms: {', '.join(extra)}", thm)
    return res

# --------------------------------------------------------------------------- corpus check / CLI


def check_corpus(verina_dir: Path) -> dict:
    """Validate the rules against VERINA itself.

    Every template must parse, the unmodified template must pass the frozen
    check, and the reference code (and reference proofs, where present) must
    not trip any forbidden rule -- otherwise the rules are too strict.
    """
    report = {"tasks": 0, "with_reference_proof": 0, "failures": []}
    for task in sorted(p for p in verina_dir.iterdir() if (p / "task.lean").is_file()):
        report["tasks"] += 1
        text = (task / "task.lean").read_text()
        try:
            segs = parse(text)
        except TemplateError as e:
            report["failures"].append({"task": task.name, "error": str(e)})
            continue
        problems = []
        if not check_frozen(text, text, MODES["full"]).passed:
            problems.append("identity submission fails frozen check")
        for seg in regions(segs):
            if seg.name in ("code", "code_aux"):
                problems += [v.rule for v in check_forbidden(seg.text, seg.key).violations]
        proof = "".join(s.text for s in regions(segs) if s.name in ("proof", "proof_aux"))
        if "sorry" not in strip_comments_and_strings(proof):
            report["with_reference_proof"] += 1
            problems += [v.rule for v in check_forbidden(proof, "proof").violations]
        if problems:
            report["failures"].append({"task": task.name, "problems": sorted(set(problems))})
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentic_fvrl.gates.lean")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("axioms", help="check `#print axioms` output of a Lean run")
    a.add_argument("output", type=Path)
    a.add_argument("--theorems", required=True, help="comma-separated theorem names")
    c = sub.add_parser("corpus", help="validate gate rules against VERINA")
    c.add_argument("verina_dir", type=Path)
    s = sub.add_parser("submission", help="check a submission against its template")
    s.add_argument("template", type=Path)
    s.add_argument("submission", type=Path)
    s.add_argument("--mode", choices=sorted(MODES), required=True)
    args = ap.parse_args(argv)

    if args.cmd == "axioms":
        res = check_axioms(args.output.read_text(), [t for t in args.theorems.split(",") if t])
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.passed else 1
    if args.cmd == "corpus":
        report = check_corpus(args.verina_dir)
        print(json.dumps(report, indent=2))
        return 0 if not report["failures"] and report["tasks"] else 1
    res = check_submission(args.template.read_text(), args.submission.read_text(), args.mode)
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.passed else 1


if __name__ == "__main__":
    sys.exit(main())
