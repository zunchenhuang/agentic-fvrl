"""Lean 4 tasks from VERINA.

Mode ``proof``: the reference code and specification are given (frozen); the
agent writes the proof of ``<name>_spec_satisfied`` in the ``proof`` and
``proof_aux`` regions. Success = Lean accepts the file and ``#print axioms``
shows only the standard axioms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from agentic_fvrl.gates import lean as lean_gate
from agentic_fvrl.gates.report import GateResult
from agentic_fvrl.tasks.base import EditError, Task

_THEOREM = re.compile(r"(?m)^\s*theorem\s+([A-Za-z_][\w.']*)")

LEAN_MODES = {
    "proof": {
        "proof": "the tactic proof of the main theorem (replace `sorry`)",
        "proof_aux": "helper lemmas used by the proof (placed before the theorem)",
    },
}


# What the agent sees in each editable region at the start of an episode.
START = {"proof": "  sorry", "proof_aux": ""}


def has_proof(body: str) -> bool:
    """True if a region body is a real proof (not empty, not just `sorry`)."""
    code = lean_gate.strip_comments_and_strings(body).split()
    return bool(code) and code != ["sorry"]


def frozen_theorems(template: str) -> list[str]:
    """Theorem names declared in frozen text: the ones the agent must prove."""
    frozen = "".join(s.text for s in lean_gate.parse(template) if s.kind == "frozen")
    return _THEOREM.findall(lean_gate.strip_comments_and_strings(frozen))


@dataclass
class LeanTask(Task):
    template: str = ""

    def apply_edit(self, files: dict[str, str], region: str, content: str) -> dict[str, str]:
        if region not in self.regions:
            raise EditError(f"region '{region}' is not editable; editable: {sorted(self.regions)}")
        if "!benchmark" in content:
            raise EditError("content must not contain benchmark markers")
        new = dict(files)
        new[self.main_file] = lean_gate.fill(files[self.main_file], {region: content})
        return new

    def normalize(self, region: str, content: str) -> tuple[str, list[str]]:
        content, notes = super().normalize(region, content)
        if region != "proof":
            return content, notes
        lines = content.splitlines()
        # A restated theorem header: keep only what follows its `:= by`.
        head = "\n".join(lines[:6])
        m = re.match(r"\s*(?:theorem|lemma)\s+(\S+)[\s\S]*?:=\s*by[ \t]*\n?", head)
        if m and m.group(1) in self.theorems:
            content = content[m.end():]
            notes.append("removed the restated theorem header; the region is only the tactic block")
            lines = content.splitlines()
        # The region already follows `:= by`; a leading `by` is a syntax error.
        first = next((i for i, ln in enumerate(lines) if ln.strip()), None)
        if first is not None and re.match(r"^\s*by\b", lines[first]):
            rest = re.sub(r"^\s*by\b\s*", "", lines[first])
            lines = lines[:first] + ([("  " + rest)] if rest else []) + lines[first + 1:]
            content = "\n".join(lines)
            notes.append("removed a leading `by`: the region already follows `:= by`")
        return content, notes

    def gate(self, files: dict[str, str]) -> GateResult:
        return lean_gate.check_submission(self.template, files[self.main_file], self.mode)

    @property
    def theorems(self) -> list[str]:
        return self.meta["theorems"]


def load_verina_task(task_dir: Path, mode: str = "proof") -> LeanTask:
    if mode not in LEAN_MODES:
        raise ValueError(f"unsupported Lean mode {mode!r}; supported: {sorted(LEAN_MODES)}")
    template = (task_dir / "task.lean").read_text().replace("\r\n", "\n")
    desc_file = task_dir / "description.txt"
    description = desc_file.read_text() if desc_file.exists() else ""
    theorems = frozen_theorems(template)
    if not theorems:
        raise ValueError(f"{task_dir.name}: no frozen theorem to prove")
    fn = theorems[0].removesuffix("_spec_satisfied")
    statement = (
        f"{description.strip()}\n\nThe implementation and the specification are given. "
        f"Prove the theorem(s) {', '.join(f'`{t}`' for t in theorems)} in Lean 4 (Lean v4.24.0, Mathlib).\n\n"
        f"Lean notes: the `proof` region sits right after `:= by`, so write tactics only (no `by`, no theorem "
        f"header). The theorem's parameters and `h_precond` are already in scope; do not "
        f"`intro` them. A good start is `unfold {fn}_postcond {fn}` or `simp [{fn}_postcond, {fn}]`, then "
        f"close the goals (`simp`, `omega`, `decide`, `constructor`, `intro` for the goal's own ∀ and →, "
        f"`cases`/`induction` on lists). Lean 4 syntax: `rw [h]` with brackets, `·` for case bullets."
    )
    # VERINA ships reference proofs inside the editable regions for many tasks. The agent
    # must start from `sorry`; the reference is kept (hidden) for calibration only.
    reference = {s.name: s.text for s in lean_gate.regions(lean_gate.parse(template)) if s.name in START}
    start = lean_gate.fill(template, {r: START[r] for r in LEAN_MODES[mode]})
    return LeanTask(
        task_id=f"verina/{task_dir.name}", family="lean", mode=mode,
        files={"task.lean": start}, main_file="task.lean",
        regions=dict(LEAN_MODES[mode]), checks=("lean",), statement=statement,
        meta={"theorems": theorems, "source": str(task_dir.name), "reference": reference,
              "has_reference_proof": has_proof(reference.get("proof", ""))},
        template=template,
    )


def load_verina(verina_dir: Path, mode: str = "proof", ids: list[str] | None = None) -> list[LeanTask]:
    dirs = sorted(p for p in verina_dir.iterdir() if (p / "task.lean").is_file())
    if ids:
        wanted = {i.removeprefix("verina/") for i in ids}
        dirs = [d for d in dirs if d.name in wanted]
    return [load_verina_task(d, mode) for d in dirs]
