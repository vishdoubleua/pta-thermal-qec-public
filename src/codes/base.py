"""Shared circuit assembly + metadata for all code builders.

Qubit layout:  data qubits 0..n_data-1, then one dedicated ancilla per stabiliser
(ancilla of stabiliser j is qubit n_data + j). No ancilla is shared between stabilisers.

Classical-bit layout: syndrome bit of stabiliser j in round r is clbit r*n_anc + j;
data readout of qubit i is clbit rounds*n_anc + i.

Round structure (all Z-type stabilisers first, then all X-type, so the relative gate
order on shared data qubits is the same for every overlapping X/Z pair):
  H on X-ancillas; CNOT(data->anc) for Z-stabs; CNOT(anc->data) for X-stabs;
  H on X-ancillas; BARRIER; measure all ancillas; reset all ancillas (every round except the
  last). The barrier makes every round end with exactly one measurement layer (see
  src/scheduler.py), and a second barrier precedes the final data readout, so a circuit has
  rounds + 1 measurement layers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from qiskit import QuantumCircuit


@dataclass(frozen=True)
class Stabilizer:
    kind: str                 # 'X' or 'Z'
    support: tuple[int, ...]  # data-qubit indices


@dataclass
class CodeCircuit:
    name: str
    state: str
    circuit: QuantumCircuit
    n_data: int
    rounds: int
    stabilizers: list[Stabilizer]
    syndrome_bits: list[list[int]]   # [round][stabiliser] -> clbit
    data_bits: list[int]             # data qubit i -> clbit
    readout_basis: str               # 'Z' or 'X' (basis of the final data readout)
    # Representative logical operator in the readout basis: raw logical bit = parity of
    # data_bits[i] for i in logical_support. Decoders decide the *corrected* value.
    logical_support: tuple[int, ...]
    expected_logical: int            # noiseless value of the logical observable
    # Stabilisers whose kind == readout_basis: only these can be recomputed from the final
    # data readout (final detection events) and only these detect logical-flipping errors.
    final_check_stabs: list[int] = field(default_factory=list)

    @property
    def n_anc(self) -> int:
        return len(self.stabilizers)

    @property
    def n_qubits(self) -> int:
        return self.n_data + self.n_anc

    @property
    def n_clbits(self) -> int:
        return self.circuit.num_clbits

    def ancilla(self, j: int) -> int:
        return self.n_data + j

    def split(self, bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(shots, n_clbits) -> syndromes (shots, rounds, n_anc), data (shots, n_data)."""
        syn = np.stack([bits[:, row] for row in self.syndrome_bits], axis=1)
        return syn, bits[:, self.data_bits]


def memory_to_bits(memory: Sequence[str], n_clbits: int) -> np.ndarray:
    """Aer/Qiskit memory strings -> uint8 array (shots, n_clbits) in CodeCircuit clbit order.

    Qiskit prints classical bits little-endian: clbit 0 is the RIGHTMOST character. Column i of
    the result is clbit i, i.e. the layout used by CodeCircuit.syndrome_bits / data_bits.
    """
    if len(memory) == 0:
        return np.zeros((0, n_clbits), dtype=np.uint8)
    joined = "".join(memory).replace(" ", "")
    if len(joined) != len(memory) * n_clbits:
        raise ValueError(f"memory strings are not {n_clbits} bits wide")
    chars = np.frombuffer(joined.encode("ascii"), dtype=np.uint8).reshape(len(memory), n_clbits)
    if ((chars != ord("0")) & (chars != ord("1"))).any():
        raise ValueError("memory strings must be binary")
    return (chars[:, ::-1] - ord("0")).astype(np.uint8)


def _inject(qc: QuantumCircuit, inject, rd: int) -> None:
    for (r, q, p) in inject:
        if r == rd:
            {"X": qc.x, "Y": qc.y, "Z": qc.z}[p](q)


def _inject_mid(qc: QuantumCircuit, inject_mid, r: int, j: int, k: int) -> None:
    for (rr, jj, kk, q, p) in inject_mid:
        if (rr, jj, kk) == (r, j, k):
            {"X": qc.x, "Y": qc.y, "Z": qc.z}[p](q)


def assemble(name: str, state: str, n_data: int, stabs: list[Stabilizer],
             prep: Callable[[QuantumCircuit], None], readout_basis: str,
             logical_support: tuple[int, ...], expected_logical: int,
             rounds: int, inject=(), inject_mid=()) -> CodeCircuit:
    """Build the full circuit (testing hooks only, never used in experiments):

    `inject` = [(round, data_qubit, 'X'|'Y'|'Z')] puts a Pauli just before that round's
    extraction (round == rounds: before the final readout).

    `inject_mid` = [(round, stab, k, qubit, 'X'|'Y'|'Z')] puts a Pauli on any qubit (typically
    the ancilla of stabiliser `stab`) in the middle of a round: after the first k CNOTs of
    that stabiliser's sequence (k = 0 is after the opening H, k = len(support) is after its
    last CNOT). Only gates on the ancilla follow its own sequence, so the placement is exact
    for an ancilla error regardless of how other stabilisers' gates are interleaved.
    """
    n_anc = len(stabs)
    for (r, q, p) in inject:
        if not (0 <= r <= rounds and 0 <= q < n_data and p in "XYZ"):
            raise ValueError(f"bad injection {(r, q, p)}")
    for (r, j, k, q, p) in inject_mid:
        if not (0 <= r < rounds and 0 <= j < n_anc and 0 <= k <= len(stabs[j].support)
                and 0 <= q < n_data + n_anc and p in "XYZ"):
            raise ValueError(f"bad mid-round injection {(r, j, k, q, p)}")
    qc = QuantumCircuit(n_data + n_anc, rounds * n_anc + n_data, name=f"{name}_{state}")
    prep(qc)
    x_anc = [n_data + j for j, s in enumerate(stabs) if s.kind == "X"]
    syndrome_bits = []
    for r in range(rounds):
        _inject(qc, inject, r)
        for a in x_anc:
            qc.h(a)
        for kind in ("Z", "X"):
            steps = max((len(s.support) for s in stabs if s.kind == kind), default=0)
            for j, s in enumerate(stabs):
                if s.kind == kind:
                    _inject_mid(qc, inject_mid, r, j, 0)
            for k in range(steps):
                for j, s in enumerate(stabs):
                    if s.kind == kind and k < len(s.support):
                        d, a = s.support[k], n_data + j
                        qc.cx(d, a) if kind == "Z" else qc.cx(a, d)
                        _inject_mid(qc, inject_mid, r, j, k + 1)
        for a in x_anc:
            qc.h(a)
        qc.barrier()      # all gates of the round finish before ANY ancilla is measured
        row = []
        for j in range(n_anc):
            qc.measure(n_data + j, r * n_anc + j)
            row.append(r * n_anc + j)
        syndrome_bits.append(row)
        if r < rounds - 1:
            for j in range(n_anc):
                qc.reset(n_data + j)
    _inject(qc, inject, rounds)
    if readout_basis == "X":
        for i in range(n_data):
            qc.h(i)
    qc.barrier()          # final data readout is its own layer, after the last round's measurement
    data_bits = []
    for i in range(n_data):
        qc.measure(i, rounds * n_anc + i)
        data_bits.append(rounds * n_anc + i)
    return CodeCircuit(
        name=name, state=state, circuit=qc, n_data=n_data, rounds=rounds, stabilizers=stabs,
        syndrome_bits=syndrome_bits, data_bits=data_bits, readout_basis=readout_basis,
        logical_support=logical_support, expected_logical=expected_logical,
        final_check_stabs=[j for j, s in enumerate(stabs) if s.kind == readout_basis])
