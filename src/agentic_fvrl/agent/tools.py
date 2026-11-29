"""The agent's tools: thin wrappers over the task (edits) and the verifiers (checks).

Every tool returns plain text for the model and a small structured record
for the trajectory. Edits are applied only through ``Task.apply_edit``, so
frozen text cannot change; the gate's verdict is shown right after each edit,
so the agent learns early that cheating constructs are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentic_fvrl.agent.protocol import ToolSpec

MAX_READ_LINES = 400


def tool_specs(regions: dict[str, str], checks: tuple[str, ...]) -> list[ToolSpec]:
    return [
        ToolSpec("list_files", "List the task's files and which regions you may edit."),
        ToolSpec("read_file", "Read a file with line numbers.", {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "file name from list_files"},
                "start_line": {"type": "integer", "description": "first line (1-based), optional"},
                "end_line": {"type": "integer", "description": "last line, optional"},
            },
            "required": ["path"],
        }),
        ToolSpec("write_region", "Replace the whole content of one editable region.", {
            "type": "object",
            "properties": {
                "region": {"type": "string", "enum": sorted(regions)},
                "content": {"type": "string", "description": "new full content of the region"},
            },
            "required": ["region", "content"],
        }),
        ToolSpec("check", "Run a verifier on the current files and get its diagnostics.", {
            "type": "object",
            "properties": {"verifier": {"type": "string", "enum": list(checks)}},
            "required": ["verifier"],
        }),
        ToolSpec("submit", "Submit the current files. Ends the episode; all verifiers and gates are re-run."),
    ]


@dataclass
class ToolOutcome:
    text: str                       # what the model sees
    ok: bool = True                 # the call itself was valid
    done: bool = False              # episode ends (submit)
    record: dict = field(default_factory=dict)


def numbered(text: str, start: int | None, end: int | None) -> str:
    lines = text.split("\n")
    s = max(1, start or 1)
    e = min(len(lines), end or len(lines), s + MAX_READ_LINES - 1)
    body = "\n".join(f"{i:4d}| {lines[i - 1]}" for i in range(s, e + 1))
    more = f"\n... ({len(lines) - e} more lines; use start_line)" if e < len(lines) else ""
    return body + more
