/-! Shared helpers for task files. Kept tiny on purpose: everything a task
needs to be checked is in the task file itself, so checks are reproducible. -/

namespace ProofRL

/-- Version tag printed by the smoke test, so logs show which workspace ran. -/
def workspaceVersion : String := "proofrl-lean 0.1.0 (Lean v4.24.0)"

end ProofRL
