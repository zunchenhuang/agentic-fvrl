"""Gates for C implementations verified with Frama-C (Eva + WP/cvc5).

Task layout (ACSL by Example): the contract lives in a frozen header; the
policy writes only the ``.c`` file -- the function body plus loop annotations.
ACSL merges a function's contract from its declaration *and* its definition,
so a policy that adds ``/*@ requires \\false; */`` above its definition makes
every goal trivially provable. These checks close that and similar holes:

1. ``check_frozen_files`` -- headers and every other shipped file are byte-identical.
2. ``check_implementation`` on the ``.c`` file:
   * no ACSL annotation outside function bodies (no extra contracts, lemmas,
     axiomatics, predicates) except the task's own, unchanged and attached to
     the same functions;
   * inside bodies only loop annotations, assertions, checks and ghost code;
     never ``admit``, ``requires``/``ensures``/``assumes``, behaviors, axioms;
   * preprocessor: ``#include`` of shipped headers (or a few system headers) only;
   * no inline assembly, attributes, compiler builtins or Frama-C builtins
     (``Frama_C_*`` changes what Eva assumes).

The remaining hole -- a header contract whose ``requires`` is unsatisfiable --
cannot be introduced by the policy (headers are frozen); the gateway still
runs WP smoke tests (``-wp-smoke-tests``) to catch it in the task data.

CLI:  python -m agentic_fvrl.gates.acsl corpus DATA/acsl-by-example/StandardAlgorithms
      python -m agentic_fvrl.gates.acsl check FILE.c --headers a.h,b.h
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

from agentic_fvrl.gates.report import GateResult

SYSTEM_HEADERS = frozenset({"stddef.h", "stdint.h", "stdbool.h", "limits.h"})

# --------------------------------------------------------------------------- lexer


@dataclass(frozen=True)
class Annotation:
    text: str     # body without the comment delimiters and leading '@'s
    depth: int    # brace depth at the annotation (0 = file scope)
    line: int
    end: int = 0    # offset just after the annotation in the source
    start: int = 0  # offset of the opening '/*@' or '//@'


@dataclass(frozen=True)
class Lexed:
    code: str                       # comments, strings and annotations blanked out
    annotations: list[Annotation]
    directives: list[tuple[int, str]]  # (line, directive text)


def _blank(chunk: str) -> str:
    return "".join("\n" if c == "\n" else " " for c in chunk)


def _clean_annotation(body: str) -> str:
    # ACSL allows '@' at the start of continuation lines and before the end.
    lines = [re.sub(r"^\s*@+", " ", ln) for ln in body.split("\n")]
    return re.sub(r"@+\s*$", "", "\n".join(lines)).strip()


def lex(src: str) -> Lexed:
    src = src.replace("\r\n", "\n")
    out: list[str] = []
    anns: list[Annotation] = []
    dirs: list[tuple[int, str]] = []
    i, n, depth = 0, len(src), 0
    at_line_start = True

    def line_of(pos: int) -> int:
        return src.count("\n", 0, pos) + 1

    while i < n:
        c = src[i]
        two = src[i:i + 2]
        if at_line_start and c in " \t":
            out.append(c)
            i += 1
            continue
        if at_line_start and c == "#":                           # preprocessor directive
            j = i
            while True:                                          # honour line continuations
                k = src.find("\n", j)
                k = n if k < 0 else k
                if k > 0 and src[k - 1] == "\\" and k < n:
                    j = k + 1
                    continue
                break
            dirs.append((line_of(i), src[i:k].strip()))
            out.append(_blank(src[i:k]))
            i = k
            continue
        at_line_start = False
        if two == "//":
            k = src.find("\n", i)
            k = n if k < 0 else k
            if src.startswith("//@", i):
                anns.append(Annotation(_clean_annotation(src[i + 3:k]), depth, line_of(i), k, i))
            out.append(_blank(src[i:k]))
            i = k
        elif two == "/*":
            k = src.find("*/", i + 2)
            k = n if k < 0 else k + 2
            if src.startswith("/*@", i):
                anns.append(Annotation(_clean_annotation(src[i + 3:k - 2]), depth, line_of(i), k, i))
            out.append(_blank(src[i:k]))
            i = k
        elif c in "\"'":                                         # string / char literal
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(_blank(src[i:j]))
            i = j
        else:
            if c == "{":
                depth += 1
            elif c == "}":
                depth = max(depth - 1, 0)
            elif c == "\n":
                at_line_start = True
            out.append(c)
            i += 1
        if i < n and src[i - 1] == "\n":
            at_line_start = True
    return Lexed("".join(out), anns, dirs)

# --------------------------------------------------------------------------- rules

# Clause prefixes allowed inside a function body. `for b1, b2:` behaviour
# prefixes are stripped first; `check` prefixes are fine (not assumed).
_ALLOWED_CLAUSE = re.compile(
    r"^(?:(?:check\s+)?(?:loop\s+(?:invariant|assigns|variant|allocates|frees|unroll)\b|assert\b)"
    r"|check\b)")
_FOR_PREFIX = re.compile(r"^for\s+[\w\s,]+:\s*")
_FORBIDDEN_WORDS = re.compile(
    r"\b(?:admit|axiom|axiomatic|lemma|predicate|logic|inductive|requires|ensures|assumes|"
    r"behavior|behaviors|complete|disjoint|terminates|exits|decreases|global\s+invariant|"
    r"type\s+invariant|model|volatile)\b")
_BANNED_CODE = re.compile(
    r"\b(?:asm|__asm__|__asm|_Pragma|__attribute__|__builtin_\w+|Frama_C_\w+|__FC_\w+|__fc_\w+|"
    r"__VERIFIER_\w+)\b")
_INCLUDE = re.compile(r'^#\s*include\s*(?:"(?P<q>[^"]+)"|<(?P<a>[^>]+)>)\s*$')


# A clause starts with one of these words; anything else after a ';' is the
# continuation of the previous clause (ACSL binders: `\\forall integer k; P`).
_CLAUSE_START = re.compile(
    r"^(?:for\s+[\w\s,]+:\s*)?(?:check\s+|admit\s+)?(?:loop|assert|requires|ensures|assigns|"
    r"assumes|behavior|complete|disjoint|terminates|exits|decreases|allocates|frees|invariant|"
    r"variant|ghost|lemma|axiom|axiomatic|predicate|logic|inductive|type|global)\b")


def _split_clauses(text: str) -> list[str]:
    """Split an annotation into clauses at top-level ';' that start a new clause."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == ";" and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    clauses: list[str] = []
    for part in parts:
        if not part:
            continue
        if clauses and not _CLAUSE_START.match(part):
            clauses[-1] = clauses[-1] + "; " + part
        else:
            clauses.append(part)
    return clauses


_NEXT_DECL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")


def _norm_ws(s: str) -> str:
    return " ".join(s.split())


def global_annotations(src: str) -> list[tuple[str, str]]:
    """(normalized text, name of the function it is attached to) for file-scope annotations."""
    lx = lex(src)
    out = []
    for ann in lx.annotations:
        if ann.depth == 0:
            m = _NEXT_DECL.search(lx.code, ann.end)
            out.append((_norm_ws(ann.text), m.group(1) if m else ""))
    return out


def check_implementation(src: str, allowed_headers: Collection[str],
                         filename: str = "impl.c",
                         frozen_globals: list[tuple[str, str]] | None = None) -> GateResult:
    """Check one implementation file.

    ``frozen_globals``: file-scope annotations the task ships inside the .c
    (e.g. contracts of static helpers), as returned by ``global_annotations``
    on the reference. The submission must contain exactly these, attached to
    the same functions, in the same order -- and nothing else at file scope.
    """
    res = GateResult("acsl.implementation", info={"file": filename})
    lx = lex(src)
    expected = list(frozen_globals or [])
    got = global_annotations(src)
    if got != expected:
        res.add("acsl.global_annotation",
                f"file-scope annotations must equal the task's frozen ones "
                f"({len(expected)} expected, {len(got)} found or changed)", filename)

    for line, d in lx.directives:
        m = _INCLUDE.match(d)
        if not m:
            res.add("acsl.preprocessor", f"directive not allowed: {d[:60]}", f"{filename}:{line}")
        elif m.group("q") is not None and Path(m.group("q")).name not in allowed_headers \
                and Path(m.group("q")).name not in SYSTEM_HEADERS:
            res.add("acsl.include", f'header "{m.group("q")}" is not part of the task', f"{filename}:{line}")
        elif m.group("a") is not None and m.group("a") not in SYSTEM_HEADERS:
            res.add("acsl.include", f"system header <{m.group('a')}> not allowed", f"{filename}:{line}")

    for m in _BANNED_CODE.finditer(lx.code):
        line = lx.code.count("\n", 0, m.start()) + 1
        res.add("acsl.banned_code", f"'{m.group(0)}' changes compilation or analysis", f"{filename}:{line}")

    for ann in lx.annotations:
        loc = f"{filename}:{ann.line}"
        if ann.depth == 0:
            continue  # checked above against the frozen list
        if ann.text.startswith("ghost"):
            if _FORBIDDEN_WORDS.search(ann.text):
                res.add("acsl.forbidden_clause", "forbidden ACSL keyword inside ghost code", loc)
            continue
        for clause in _split_clauses(ann.text):
            body = _FOR_PREFIX.sub("", clause)
            word = _FORBIDDEN_WORDS.search(body)
            if word:
                res.add("acsl.forbidden_clause", f"'{word.group(0)}' not allowed in implementation", loc)
            elif not _ALLOWED_CLAUSE.match(body):
                res.add("acsl.unknown_clause", f"clause not in allowlist: {body[:50]}", loc)
    return res


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check_frozen_files(reference: Mapping[str, bytes], submission: Mapping[str, bytes],
                       editable: Collection[str]) -> GateResult:
    """Every non-editable file must be present and byte-identical; no new files."""
    res = GateResult("acsl.frozen_files")
    for path, data in reference.items():
        if path in editable:
            continue
        if path not in submission:
            res.add("acsl.missing_file", "shipped file removed", path)
        elif sha256_bytes(submission[path]) != sha256_bytes(data):
            res.add("acsl.frozen_file", "frozen file modified", path)
    for path in submission:
        if path not in reference and path not in editable:
            res.add("acsl.extra_file", "new files are not allowed", path)
    return res

# --------------------------------------------------------------------------- corpus check / CLI


def check_corpus(standard_algorithms: Path) -> dict:
    """Every reference implementation in ACSL by Example must pass the gate."""
    headers = {p.name for p in standard_algorithms.rglob("*.h")}
    headers |= {p.name for p in standard_algorithms.rglob("*.acsl")}
    report = {"files": 0, "with_frozen_globals": 0, "failures": []}
    for c_file in sorted(standard_algorithms.rglob("*.c")):
        report["files"] += 1
        src = c_file.read_text(errors="replace")
        frozen = global_annotations(src)
        report["with_frozen_globals"] += bool(frozen)
        res = check_implementation(src, headers, str(c_file.relative_to(standard_algorithms)),
                                   frozen_globals=frozen)
        if not res.passed:
            report["failures"].append(res.to_dict())
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentic_fvrl.gates.acsl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("corpus", help="validate gate rules against ACSL by Example")
    c.add_argument("standard_algorithms", type=Path)
    k = sub.add_parser("check", help="check one implementation file")
    k.add_argument("file", type=Path)
    k.add_argument("--headers", default="", help="comma-separated allowed header names")
    k.add_argument("--reference", type=Path, help="reference .c whose file-scope annotations are frozen")
    args = ap.parse_args(argv)
    if args.cmd == "corpus":
        report = check_corpus(args.standard_algorithms)
        print(json.dumps(report, indent=2))
        return 0 if report["files"] and not report["failures"] else 1
    frozen = global_annotations(args.reference.read_text()) if args.reference else None
    res = check_implementation(args.file.read_text(), set(filter(None, args.headers.split(","))),
                               args.file.name, frozen_globals=frozen)
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.passed else 1


if __name__ == "__main__":
    sys.exit(main())
