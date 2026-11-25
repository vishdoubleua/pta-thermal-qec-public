"""Steane [[7,1,3]] code. Data qubits 0..6 (qubit q is column q+1 of the Hamming check matrix).

Stabilisers, in this order (so ancillas are 7..12):
  0-2: Z-type, supports {q: bit j of (q+1) set}   -> (0,2,4,6), (1,2,5,6), (3,4,5,6)
  3-5: X-type, same supports.
An X (Z) error on data qubit q flips Z-type (X-type) stabiliser j iff bit j of (q+1) is set.
Logical operators: Z_L = Z^{x7}, X_L = X^{x7}.

Logical state preparation: |0_L> is built by H on qubits 0, 1, 3 followed by CNOT fan-out.
|1_L> is prepared by applying X^{x7} AFTER |0_L>; |+_L> by applying H^{x7} AFTER |0_L>
(transversal gates, so these are two extra single-qubit layers, with noise like any other).

Syndrome extraction is NON-fault-tolerant: each stabiliser has its own single ancilla
(no flag qubits, no cat/Shor/Steane-type ancilla). A single fault on an ancilla partway
through its CNOT sequence can therefore spread to several data qubits; e.g. an X fault on
the ancilla of an X-type stabiliser after k of its 4 CNOTs produces X errors on the
remaining 4-k support qubits (weight 2 for k = 2). This is intentional (plain circuit-level
evaluation of the code as specified) and is exercised in tests/test_codes.py.
"""
from __future__ import annotations

from qiskit import QuantumCircuit

from .base import CodeCircuit, Stabilizer, assemble

SUPPORTS = [tuple(q for q in range(7) if (q + 1) >> j & 1) for j in range(3)]
# generator rows of |0_L> = uniform superposition over the span of the check rows;
# pivots 0, 1, 3 each appear in exactly one row.
_PIVOTS = {0: SUPPORTS[0], 1: SUPPORTS[1], 3: SUPPORTS[2]}


def steane(state: str, rounds: int = 3, inject=(), inject_mid=()) -> CodeCircuit:
    """Build the Steane code in logical `state` (see module docstring: non-FT extraction)."""
    if state not in ("0", "1", "+"):
        raise ValueError(f"steane state must be '0', '1' or '+', got {state!r}")
    stabs = [Stabilizer("Z", s) for s in SUPPORTS] + [Stabilizer("X", s) for s in SUPPORTS]

    def prep(qc: QuantumCircuit) -> None:
        for p in _PIVOTS:
            qc.h(p)
        for p, row in _PIVOTS.items():
            for q in row:
                if q != p:
                    qc.cx(p, q)           # now |0_L>
        if state == "1":
            for q in range(7):
                qc.x(q)                   # X_L |0_L>
        elif state == "+":
            for q in range(7):
                qc.h(q)                   # transversal H: |0_L> -> |+_L>

    basis = "X" if state == "+" else "Z"
    return assemble("steane", state, 7, stabs, prep, basis, tuple(range(7)),
                    1 if state == "1" else 0, rounds, inject, inject_mid)
