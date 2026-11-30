"""Text protocol between the agent loop and an open-weight model.

The model emits exactly one tool call per turn, in the Hermes/Qwen format
that Qwen3 is trained on:

    <tool_call>
    {"name": "check", "arguments": {"verifier": "wp"}}
    </tool_call>

Tool results come back as a user message wrapped in ``<tool_response>``.
We render the tool list into the system prompt and parse calls ourselves
instead of relying on a server-side tool parser. This works the same with
any chat model served by vLLM, and the raw text stays exactly what RL trains on.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_OPEN_THINK = re.compile(r"<think>(?:(?!</think>).)*$", re.DOTALL)
_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
# Fallback for models that put the call in a ```json fence without the tags.
_FENCED = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict = field(default_factory=lambda: {"type": "object", "properties": {}, "required": []})

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class Parsed:
    call: ToolCall | None
    error: str = ""          # why no valid call could be extracted
    extra_calls: int = 0     # calls after the first one (ignored)
    thinking: str = ""


def strip_thinking(text: str) -> tuple[str, str]:
    thinking = "".join(m.group(0) for m in _THINK.finditer(text))
    visible = _THINK.sub("", text)
    # An unclosed <think> (the model skipped </think>, or was cut off): drop the thinking
    # up to the first tool call, but keep the call itself.
    m = _OPEN_THINK.search(visible)
    if m:
        tail = m.group(0)
        cut = tail.find("<tool_call>")
        thinking += tail if cut < 0 else tail[:cut]
        visible = visible[: m.start()] + ("" if cut < 0 else tail[cut:])
    return visible, thinking


def parse_tool_call(text: str) -> Parsed:
    visible, thinking = strip_thinking(text)
    blocks = _CALL.findall(visible)
    if not blocks:
        blocks = [b for b in _FENCED.findall(visible) if '"name"' in b]
    if not blocks:
        return Parsed(None, "no <tool_call> block found", thinking=thinking)
    raw = blocks[0].strip()
    # Tolerate ```json fences inside the block.
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        obj = _loads_lenient(raw)
    except json.JSONDecodeError as e:
        return Parsed(None, f"tool call is not valid JSON: {e.msg} at char {e.pos}", len(blocks) - 1, thinking)
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return Parsed(None, 'tool call must be an object with a string "name"', len(blocks) - 1, thinking)
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return Parsed(None, '"arguments" must be a JSON object', len(blocks) - 1, thinking)
    if not isinstance(args, dict):
        return Parsed(None, '"arguments" must be a JSON object', len(blocks) - 1, thinking)
    return Parsed(ToolCall(obj["name"], args), "", len(blocks) - 1, thinking)


def _loads_lenient(raw: str):
    """json.loads, plus the one repair models need most: missing closing braces at the end
    (`{"name": ..., "arguments": {...}` with one `}` short). Nothing else is guessed."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError as first:
        for extra in ("}", "}}"):
            try:
                return json.loads(raw.rstrip() + extra)
            except json.JSONDecodeError:
                pass
        raise first


def render_system_prompt(tools: list[ToolSpec], rules: str) -> str:
    specs = "\n".join(json.dumps(t.schema(), ensure_ascii=False) for t in tools)
    return (
        "You are a verification engineer agent. You solve formal-verification tasks by calling tools.\n\n"
        "# Tools\n\nYou may call one function per turn. Function signatures are given in <tools></tools>:\n"
        f"<tools>\n{specs}\n</tools>\n\n"
        "To call a function, reply with your (brief) reasoning, then exactly one block:\n"
        "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>\n\n"
        "The result arrives in the next message inside <tool_response></tool_response>.\n\n"
        f"# Rules\n\n{rules.strip()}\n"
    )


def tool_response(name: str, content: str) -> str:
    return f"<tool_response>\n[{name}]\n{content}\n</tool_response>"
