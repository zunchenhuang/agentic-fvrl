"""Deterministic anti-cheating gates (stdlib only).

* ``proofrl.gates.lean`` -- VERINA-style Lean 4 submissions: frozen regions,
  forbidden constructs, axiom allowlist.
* ``proofrl.gates.acsl`` -- C implementations checked by Frama-C: frozen
  headers, no extra contracts/lemmas/admits, no analysis-changing builtins.

The threat model and the reason for every rule are in docs/gates.md.
"""

from proofrl.gates.report import GateResult, Violation

__all__ = ["GateResult", "Violation"]
