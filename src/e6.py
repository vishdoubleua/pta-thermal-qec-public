"""E6 (noise mix, bit-flip code): an Aer circuit built from the classical program, used only to validate the new noise
terms of src/classical.py (readout flips, finite temperature, two-qubit depolarising after CNOTs) against Aer.

The classical program reproduces the Aer emission order of scheduler.build_noisy_circuit (tests/test_classical.py), so
every step maps to one Aer instruction:
  noise   the relaxation channel of that location: for excitation = 0 the existing scheduler channel; otherwise the
          generalised amplitude damping Kraus operators (exact) or the Pauli twirl of them (PTA);
  rflip   an X error with probability r right before the measurement (the recorded bit is flipped; the post-measurement
          state is never used: ancillas are reset and data are measured last);
  flip2   a full two-qubit depolarising channel with parameter q (its Z parts do not act on the classical circuit);
  x, cx, meas (+ reset) as in the circuit.
"""
from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.quantum_info import Kraus
from qiskit_aer.noise import QuantumError, depolarizing_error, pauli_error

from . import classical, noise, scheduler


def aer_circuit(prog: classical.Program, channel: str, t2_over_t1: float = 1.0, excitation: float = 0.0,
                depol2: float = 0.0) -> QuantumCircuit:
    qc = QuantumCircuit(prog.n_qubits, prog.n_clbits)
    for s in prog.steps:
        if s.op == "noise":
            tau = prog.placements[s.placement].tau
            if excitation == 0.0:
                ins = scheduler.channel_instruction(channel, tau, t2_over_t1)
            else:
                p_gamma, _ = noise.p_gamma_phi(tau, 1.0, t2_over_t1)
                kr = classical.gad_kraus(p_gamma, excitation)
                if channel == "exact":
                    ins = QuantumError(Kraus(kr)).to_instruction()
                else:
                    tw = noise.pauli_twirl_probs(kr)
                    tot = sum(tw.values())
                    ins = pauli_error([(k, tw[k] / tot) for k in "IXYZ"]).to_instruction()
            qc.append(ins, [s.qubits[0]])
        elif s.op == "rflip":
            qc.append(pauli_error([("X", s.p_flip), ("I", 1 - s.p_flip)]).to_instruction(), [s.qubits[0]])
        elif s.op == "flip2":
            qc.append(depolarizing_error(depol2, 2).to_instruction(), list(s.qubits))
        elif s.op == "x":
            qc.x(s.qubits[0])
        elif s.op == "cx":
            qc.cx(*s.qubits)
        elif s.op == "meas":
            qc.measure(s.qubits[0], s.clbit)
            if s.reset_after:
                qc.reset(s.qubits[0])
        else:
            raise ValueError(s.op)
    return qc
