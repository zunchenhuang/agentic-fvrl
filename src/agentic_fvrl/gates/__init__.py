"""Deterministic anti-cheating gates (stdlib only).

* ``agentic_fvrl.gates.lean`` -- VERINA-style Lean 4 submissions: frozen regions,
  forbidden constructs, axiom allowlist.
* ``agentic_fvrl.gates.acsl`` -- C implementations checked by Frama-C: frozen
  headers, no extra contracts/lemmas/admits, no analysis-changing builtins.

The threat model and the reason for every rule are in docs/gates.md.
"""

from agentic_fvrl.gates.report import GateResult, Violation

__all__ = ["GateResult", "Violation"]
