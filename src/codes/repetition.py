"""Bit-flip and phase-flip repetition codes (d data qubits, d-1 ancillas, d odd).

The logical observable is the parity of ALL d data readout bits (Z^{x d} resp. X^{x d}); for odd d it equals
the logical value of the prepared state, and decoders correct it using the whole data register.
"""
from __future__ import annotations

from qiskit import QuantumCircuit

from .base import CodeCircuit, Stabilizer, assemble


def parse_pattern(state: str, d: int) -> tuple[int, ...] | None:
    """Stage 5 generalised preparation: state 'p' + d bits (bit i = initial value x_i of data qubit i), e.g. 'p010'.
    Returns x, or None for the logical states '0' / '1'."""
    if not state.startswith("p"):
        return None
    bits = state[1:]
    if len(bits) != d or set(bits) - {"0", "1"}:
        raise ValueError(f"pattern state must be 'p' followed by {d} bits, got {state!r}")
    return tuple(int(b) for b in bits)


def pattern_state(x) -> str:
    return "p" + "".join(str(int(b)) for b in x)


def bitflip_rep(d: int, state: str, rounds: int = 3, inject=(), inject_mid=()) -> CodeCircuit:
    """Stabilisers Z_i Z_{i+1}; logical |0>=|0..0>, |1>=|1..1>; Z readout; Z_L = Z^{x d} (d odd).

    Stage 5: state 'p<x>' prepares the classical pattern x (X on every data qubit with x_i = 1). It is a codeword of the
    code with stabiliser signs (-1)^(x_i xor x_{i+1}); the two logical values are x and its complement, and the noiseless
    logical observable (parity of all data bits) is parity(x)."""
    if d % 2 == 0:
        raise ValueError("repetition code distance must be odd")
    x = parse_pattern(state, d)
    if x is None and state not in ("0", "1"):
        raise ValueError(f"bitflip_rep state must be '0', '1' or a pattern 'p<bits>', got {state!r}")
    stabs = [Stabilizer("Z", (i, i + 1)) for i in range(d - 1)]
    ones = tuple(i for i in range(d) if x[i]) if x is not None else (tuple(range(d)) if state == "1" else ())

    def prep(qc: QuantumCircuit) -> None:
        for i in ones:
            qc.x(i)

    logical = sum(x) % 2 if x is not None else int(state)
    return assemble(f"bitflip_rep_d{d}", state, d, stabs, prep, "Z", tuple(range(d)), logical, rounds, inject, inject_mid)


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
