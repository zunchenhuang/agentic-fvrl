/-! Shared helpers for task files. Kept tiny on purpose: everything a task
needs to be checked is in the task file itself, so checks are reproducible. -/

namespace AgenticFVRL

/-- Version tag printed by the smoke test, so logs show which workspace ran. -/
def workspaceVersion : String := "agentic-fvrl-lean 0.1.0 (Lean v4.24.0)"

end AgenticFVRL
