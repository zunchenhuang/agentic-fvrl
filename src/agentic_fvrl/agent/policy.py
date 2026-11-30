"""Policies: what produces the assistant's next message.

* ``VLLMPolicy``      -- an open-weight model served by vLLM on the cluster
                         (OpenAI-compatible HTTP on a local port). No external API.
* ``ScriptedPolicy``  -- fixed replies; used by unit tests, CI and dry runs.

Stdlib only (urllib), so the agent harness has no client-library dependency.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class Generation:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    seconds: float = 0.0


class PolicyError(RuntimeError):
    """The policy could not produce a reply (server down, context overflow, ...)."""


class ContextOverflow(PolicyError):
    """The transcript no longer fits in the model's context window."""


_CTX = re.compile(r"maximum context length is (\d+) tokens.*?prompt contains at least (\d+) input tokens", re.S)


class Policy:
    name = "policy"

    def generate(self, messages: list[dict]) -> Generation:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class ScriptedPolicy(Policy):
    replies: list[str]
    name: str = "scripted"
    _i: int = field(default=0, init=False)

    def generate(self, messages: list[dict]) -> Generation:
        if self._i >= len(self.replies):
            raise PolicyError("scripted policy ran out of replies")
        text = self.replies[self._i]
        self._i += 1
        return Generation(text, completion_tokens=len(text.split()), finish_reason="stop")


@dataclass
class VLLMPolicy(Policy):
    base_url: str                     # e.g. http://127.0.0.1:8000/v1
    model: str                        # --served-model-name of the vLLM server
    temperature: float = 0.6
    top_p: float = 0.95
    max_tokens: int = 4096
    enable_thinking: bool = False     # Qwen3 chat-template switch
    timeout: float = 600.0
    retries: int = 3
    name: str = "vllm"

    def payload(self, messages: list[dict]) -> dict:
        return {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            # One tool call per turn: stop right after the closing tag (kept in the output).
            "stop": ["</tool_call>"],
            "include_stop_str_in_output": True,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }

    def generate(self, messages: list[dict]) -> Generation:
        payload = self.payload(messages)
        body = json.dumps(payload).encode()
        url = self.base_url.rstrip("/") + "/chat/completions"
        last = ""
        for attempt in range(self.retries):
            t0 = time.monotonic()
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read())
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code == 400:
                    ctx = _CTX.search(detail)
                    if ctx:
                        # Shrink the reply budget to what still fits; give up below 256 tokens.
                        room = int(ctx.group(1)) - int(ctx.group(2)) - 64
                        if room >= 256 and room < payload["max_tokens"]:
                            payload["max_tokens"] = room
                            body = json.dumps(payload).encode()
                            continue
                        raise ContextOverflow(f"context full: {detail[:200]}") from e
                    raise PolicyError(f"HTTP 400 from vLLM: {detail}") from e   # retrying will not help
                last = f"HTTP {e.code}: {detail}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = f"{type(e).__name__}: {e}"
            else:
                choice = data["choices"][0]
                text = choice["message"].get("content") or ""
                if "<tool_call>" in text and "</tool_call>" not in text and choice.get("finish_reason") == "stop":
                    text += "</tool_call>"   # servers that drop the stop string
                usage = data.get("usage", {})
                return Generation(text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                                  choice.get("finish_reason", ""), time.monotonic() - t0)
            time.sleep(min(2 ** attempt, 10))
        raise PolicyError(f"vLLM request failed after {self.retries} attempts: {last}")
