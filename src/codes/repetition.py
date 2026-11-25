"""Bit-flip and phase-flip repetition codes (d data qubits, d-1 ancillas, d odd).

The logical observable is the parity of ALL d data readout bits (Z^{x d} resp. X^{x d}); for odd d it equals
the logical value of the prepared state, and decoders correct it using the whole data register.
"""
from __future__ import annotations

from qiskit import QuantumCircuit

from .base import CodeCircuit, Stabilizer, assemble


def bitflip_rep(d: int, state: str, rounds: int = 3, inject=(), inject_mid=()) -> CodeCircuit:
    """Stabilisers Z_i Z_{i+1}; logical |0>=|0..0>, |1>=|1..1>; Z readout; Z_L = Z^{x d} (d odd)."""
    if state not in ("0", "1"):
        raise ValueError(f"bitflip_rep state must be '0' or '1', got {state!r}")
    if d % 2 == 0:
        raise ValueError("repetition code distance must be odd")
    stabs = [Stabilizer("Z", (i, i + 1)) for i in range(d - 1)]

    def prep(qc: QuantumCircuit) -> None:
        if state == "1":
            for i in range(d):
                qc.x(i)

    return assemble(f"bitflip_rep_d{d}", state, d, stabs, prep, "Z", tuple(range(d)), int(state), rounds, inject, inject_mid)


def phaseflip_rep(d: int, state: str, rounds: int = 3, inject=(), inject_mid=()) -> CodeCircuit:
    """Stabilisers X_i X_{i+1}; logical |+>=|+..+>, |->=|-..->; X readout; X_L = X^{x d} (d odd)."""
    if state not in ("+", "-"):
        raise ValueError(f"phaseflip_rep state must be '+' or '-', got {state!r}")
    if d % 2 == 0:
        raise ValueError("repetition code distance must be odd")
    stabs = [Stabilizer("X", (i, i + 1)) for i in range(d - 1)]

    def prep(qc: QuantumCircuit) -> None:
        for i in range(d):
            if state == "-":
                qc.x(i)
            qc.h(i)

    return assemble(f"phaseflip_rep_d{d}", state, d, stabs, prep, "X", tuple(range(d)),
                    0 if state == "+" else 1, rounds, inject, inject_mid)
