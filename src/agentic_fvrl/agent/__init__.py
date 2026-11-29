"""The agent loop: the core of agentic-fvrl.

protocol  -- tool-call text format (Hermes/Qwen <tool_call> blocks), parsing
tools     -- tool specs: list_files, read_file, write_region, check, submit
env       -- AgentEnv: budgets, tool dispatch, gate on every edit, reward at the end
policy    -- VLLMPolicy (open-weight model on a local vLLM server), ScriptedPolicy
loop      -- run_episode: one task -> one Episode (transcript + events + reward)
run       -- parallel, resumable runner writing runs/<id>/episodes.jsonl + summary.json
"""

from agentic_fvrl.agent.env import AgentEnv, Budget
from agentic_fvrl.agent.loop import Episode, run_episode
from agentic_fvrl.agent.policy import ScriptedPolicy, VLLMPolicy

__all__ = ["AgentEnv", "Budget", "Episode", "ScriptedPolicy", "VLLMPolicy", "run_episode"]
