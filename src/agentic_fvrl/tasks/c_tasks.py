"""C tasks from ACSL by Example, checked by Frama-C Eva and WP (+ cvc5).

Mode ``annotate`` (loop-invariant synthesis): the reference implementation
is given with every in-body annotation removed (loop invariants, assigns,
variants, assertions). The contract stays in the frozen header. The agent
rewrites the ``.c`` file -- the code plus the annotations it needs -- until
Eva reports no alarms and WP proves every goal with cvc5.

The whole ``.c`` file is one editable region, ``impl``; the ACSL gate decides
what may appear in it (no new contracts, lemmas, admits or builtins, the
task's own file-scope annotations unchanged).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from agentic_fvrl.gates import acsl as acsl_gate
from agentic_fvrl.gates.report import GateResult
from agentic_fvrl.tasks.base import EditError, Task
from agentic_fvrl.verifiers import harness as eva_harness

_QUOTE_INCLUDE = re.compile(r'(?m)^\s*#\s*include\s*"([^"]+)"')
_FUNC_DEF = re.compile(r"\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{")

C_MODES = {
    "annotate": {
        "impl": "the whole C file: implementation plus loop annotations (loop invariant/assigns/variant, assert)",
    },
}


def strip_body_annotations(src: str) -> tuple[str, int]:
    """Remove every annotation inside function bodies. Returns (new source, count)."""
    src = src.replace("\r\n", "\n")
    spans = [(a.start, a.end) for a in acsl_gate.lex(src).annotations if a.depth > 0]
    out, pos = [], 0
    for start, end in spans:
        out.append(src[pos:start])
        pos = end
    out.append(src[pos:])
    text = "".join(out)
    # Drop lines that became empty because they only held an annotation.
    cleaned: list[str] = []
    for ln in text.split("\n"):
        if ln.strip() == "" and cleaned and cleaned[-1].strip() == "":
            continue
        cleaned.append(ln.rstrip())
    return "\n".join(cleaned), len(spans)


def defined_functions(src: str) -> list[str]:
    """Names of functions defined (with a body) at file scope."""
    lx = acsl_gate.lex(src)
    names = []
    code = lx.code
    for m in _FUNC_DEF.finditer(code):
        depth = code.count("{", 0, m.start()) - code.count("}", 0, m.start())
        if depth == 0 and m.group(1) not in {"if", "for", "while", "switch", "return", "sizeof"}:
            names.append(m.group(1))
    return names


_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_NOT_CALLS = {"if", "for", "while", "switch", "return", "sizeof", "do", "else"}


def helper_sources(c_file: Path, c_index: dict[str, Path], h_index: dict[str, Path]) -> dict[str, str]:
    """Bodies of corpus functions called (transitively) by `c_file` but defined elsewhere.

    Eva analyses code, not contracts: without the body of a helper such as `swap`, it
    must use the helper's `assigns` clause, and ACSL by Example's clauses have no
    `\\from` part, which Eva rejects as unsound. These sources (and their headers) are
    added to Eva's hidden files only; WP stays modular and uses the contracts.
    """
    out: dict[str, str] = {}
    todo = [c_file]
    seen = {c_file.name}
    while todo:
        cur = todo.pop()
        src = cur.read_text(errors="replace").replace("\r\n", "\n")
        code = acsl_gate.lex(src).code
        defined = set(defined_functions(src))
        for name in sorted(set(_CALL.findall(code)) - defined - _NOT_CALLS):
            helper = c_index.get(name)
            if helper is None or helper.name in seen:
                continue
            seen.add(helper.name)
            out[helper.name] = helper.read_text(errors="replace").replace("\r\n", "\n")
            for hname, hpath in include_closure(helper, h_index).items():
                out.setdefault(hname, hpath.read_text(errors="replace").replace("\r\n", "\n"))
            todo.append(helper)
    return out


def include_closure(c_file: Path, index: dict[str, Path]) -> dict[str, Path]:
    """All headers/ACSL files reachable from `c_file` by quoted includes (by basename)."""
    found: dict[str, Path] = {}
    todo = [c_file]
    while todo:
        cur = todo.pop()
        for name in _QUOTE_INCLUDE.findall(cur.read_text(errors="replace")):
            base = Path(name).name
            if base in found or base in acsl_gate.SYSTEM_HEADERS:
                continue  # system headers come from Frama-C's own libc
            path = index.get(base)
            if path is None:
                raise FileNotFoundError(f"{cur.name}: include '{name}' not found in the corpus")
            found[base] = path
            todo.append(path)
    return found


@dataclass
class CTask(Task):
    reference: str = ""                                   # reference .c (for frozen globals)
    frozen_globals: tuple[tuple[str, str], ...] = ()

    def apply_edit(self, files: dict[str, str], region: str, content: str) -> dict[str, str]:
        if region not in self.regions:
            raise EditError(f"region '{region}' is not editable; editable: {sorted(self.regions)}")
        if len(content) > 100_000:
            raise EditError("file too large")
        new = dict(files)
        new[self.main_file] = content if content.endswith("\n") else content + "\n"
        return new

    def normalize(self, region: str, content: str) -> tuple[str, list[str]]:
        content, notes = super().normalize(region, content)
        # The file's #include lines are fixed (the gate allows no others); if the agent
        # wrote only the function, put them back instead of failing on unknown types.
        original = [ln for ln in self.files[self.main_file].splitlines() if ln.strip().startswith("#include")]
        missing = [ln for ln in original if ln.strip() not in {x.strip() for x in content.splitlines()}]
        if missing and not any(x.strip().startswith("#include") for x in content.splitlines()):
            content = "\n".join(missing) + "\n\n" + content.lstrip("\n")
            notes.append("restored the file's #include lines: " + ", ".join(x.strip() for x in missing))
        return content, notes

    def gate(self, files: dict[str, str]) -> GateResult:
        res = acsl_gate.check_frozen_files(
            {k: v.encode() for k, v in self.files.items()},
            {k: v.encode() for k, v in files.items()},
            editable={self.main_file},
        )
        headers = {p for p in self.files if p != self.main_file}
        res.merge(acsl_gate.check_implementation(files[self.main_file], headers, self.main_file,
                                                 frozen_globals=list(self.frozen_globals)))
        res.gate = "acsl.submission"
        return res

    @property
    def entry(self) -> str:
        return self.meta["entry"]


def load_acsl_task(c_file: Path, index: dict[str, Path], root: Path, mode: str = "annotate",
                   c_index: dict[str, Path] | None = None) -> CTask:
    if mode not in C_MODES:
        raise ValueError(f"unsupported C mode {mode!r}; supported: {sorted(C_MODES)}")
    reference = c_file.read_text(errors="replace").replace("\r\n", "\n")
    stripped, removed = strip_body_annotations(reference)
    funcs = defined_functions(reference)
    if not funcs:
        raise ValueError(f"{c_file.name}: no function definition")
    entry = c_file.stem if c_file.stem in funcs else funcs[-1]
    deps = include_closure(c_file, index)
    files = {name: p.read_text(errors="replace").replace("\r\n", "\n") for name, p in sorted(deps.items())}
    files[c_file.name] = stripped
    group = c_file.parent.name
    header = deps.get(f"{c_file.stem}.h")
    statement = (
        f"Make the C function `{entry}` provably correct against its ACSL contract"
        f"{f' in `{header.name}`' if header else ''} (from ACSL by Example, group {group}). "
        "The contract is frozen. Add the loop annotations (and fix the code if needed) so that "
        "Frama-C Eva reports no runtime-error alarms and Frama-C WP proves every goal "
        "(Alt-Ergo and cvc5).\n\n"
        "ACSL notes: put loop annotations in one comment right before the loop, never inside its body:\n"
        "  /*@ loop invariant 0 <= i <= n;\n"
        "      loop invariant \\forall integer k; 0 <= k < i ==> b[k] == a[k];\n"
        "      loop assigns i, b[0..n-1];\n      loop variant n - i; */\n"
        "  for (size_type i = 0; i < n; ++i) { ... }\n"
        "Quantifiers need the backslash, a logic type and `==>`: `\\forall integer k; P ==> Q`, "
        "`\\exists integer k; P && Q` (not `forall int k; P => Q`).\n"
        "Formulas cannot call C functions; use the logic functions and predicates the headers define. "
        "Do not add a contract (requires/ensures) or new #include lines; the contract in the header is the spec."
    )
    # Eva runs on a generated, frozen harness (bounded well-formed inputs); see verifiers/harness.py.
    headers = [n for n in files if n.endswith(".h")]
    decl_header = next((h for h in [f"{c_file.stem}.h", *headers]
                        if h in files and eva_harness.find_prototype([files[h]], entry)), None)
    harness = eva_harness.generate(decl_header, [files[decl_header]], entry) if decl_header else None
    helpers = {k: v for k, v in helper_sources(c_file, c_index or {}, index).items() if k not in files}
    checks = ("eva", "wp") if harness else ("wp",)
    return CTask(
        task_id=f"acsl/{group}/{c_file.stem}", family="c", mode=mode,
        files=files, main_file=c_file.name, regions=dict(C_MODES[mode]),
        checks=checks, statement=statement,
        meta={"entry": entry, "group": group, "annotations_removed": removed,
              "source": str(c_file.relative_to(root)), "eva_harness": harness,
              "eva_helpers": helpers},
        reference=reference, frozen_globals=tuple(acsl_gate.global_annotations(reference)),
    )


def corpus_c_index(standard_algorithms: Path) -> dict[str, Path]:
    """Function name -> the corpus .c file that defines it (by file stem)."""
    return {p.stem: p for p in sorted(standard_algorithms.rglob("*.c"))}


def corpus_index(standard_algorithms: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for pattern in ("*.h", "*.acsl"):
        for p in sorted(standard_algorithms.rglob(pattern)):
            index.setdefault(p.name, p)
    return index


def apply_calibration(task: CTask, calib: dict) -> CTask | None:
    """Keep a task only if its reference solution is fully accepted by WP; keep Eva only
    if the reference is alarm-free under the harness. Unreachable rewards make bad RL tasks."""
    entry = calib.get(task.task_id)
    if entry is None or not entry.get("wp", {}).get("ok"):
        return None
    if "eva" in task.checks and not entry.get("eva", {}).get("ok"):
        task.checks = tuple(k for k in task.checks if k != "eva")
    task.meta["calibrated"] = True
    return task


def load_acsl(standard_algorithms: Path, mode: str = "annotate", ids: list[str] | None = None,
              min_annotations: int = 1, calibration: Path | None = None) -> list[CTask]:
    """Load tasks; skip files without in-body annotations (nothing to synthesise).

    With a calibration file (``python -m agentic_fvrl.tasks.calibrate``), keep only tasks
    whose reference solution the verifiers fully accept.
    """
    index = corpus_index(standard_algorithms)
    c_index = corpus_c_index(standard_algorithms)
    calib = json.loads(calibration.read_text()) if calibration and calibration.exists() else None
    tasks = []
    for c_file in sorted(standard_algorithms.rglob("*.c")):
        tid = f"acsl/{c_file.parent.name}/{c_file.stem}"
        if ids and tid not in ids:
            continue
        task = load_acsl_task(c_file, index, standard_algorithms, mode, c_index)
        if task.meta["annotations_removed"] < min_annotations:
            continue
        if calib is not None:
            task = apply_calibration(task, calib)
            if task is None:
                continue
        tasks.append(task)
    return tasks


if __name__ == "__main__":  # pragma: no cover - quick corpus stats
    import sys
    tasks = load_acsl(Path(sys.argv[1]))
    for t in tasks:
        res = t.gate(t.files)
        print(f"{t.task_id:45s} entry={t.entry:28s} removed={t.meta['annotations_removed']:2d} "
              f"gate={'ok' if res.passed else res.violations}")
    print(len(tasks), "tasks")
