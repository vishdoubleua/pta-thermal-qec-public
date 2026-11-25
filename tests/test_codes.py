"""Step 4 tests: noiseless behaviour, textbook syndromes, structural invariants."""
from collections import Counter

import numpy as np
import pytest
from qiskit import transpile
from qiskit_aer import AerSimulator

from src import config
from src.codes import build_code, memory_to_bits

SIM = AerSimulator(method="statevector")
SHOTS = 8
ALL = [(n, s) for n, (_, states) in config.CODES.items() for s in sorted(states)]


def run(cc, shots=SHOTS, seed=1234):
    qc = transpile(cc.circuit, SIM, optimization_level=0)
    res = SIM.run(qc, shots=shots, memory=True, seed_simulator=seed).result()
    return memory_to_bits(res.get_memory(), cc.n_clbits)


def parity(bits, idx):
    return bits[:, list(idx)].sum(axis=1) % 2


def syndromes(cc, bits):
    """array (shots, rounds, n_anc)"""
    return np.stack([bits[:, row] for row in cc.syndrome_bits], axis=1)


# ---- independent (textbook) expectation of which stabilisers flip -----------------------
def expected_flips(name, q, pauli):
    x_comp, z_comp = pauli in "XY", pauli in "ZY"
    if name.startswith("bitflip_rep"):
        d = int(name.split("_d")[1])
        return [x_comp and q in (i, i + 1) for i in range(d - 1)]
    if name.startswith("phaseflip_rep"):
        d = int(name.split("_d")[1])
        return [z_comp and q in (i, i + 1) for i in range(d - 1)]
    assert name == "steane"  # Hamming: syndrome bit j = bit j of (q+1); Z-type stabs first
    return [x_comp and bool((q + 1) >> j & 1) for j in range(3)] + \
           [z_comp and bool((q + 1) >> j & 1) for j in range(3)]


# ------------------------------------------------------------------ registry / structure
def test_registry_matches_config():
    for name, (nq, states) in config.CODES.items():
        for s in states:
            cc = build_code(name, s)
            assert cc.n_qubits == nq, name
            assert cc.n_data + cc.n_anc == nq
            assert cc.rounds == 3


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        build_code("steane", "-")
    with pytest.raises(ValueError):
        build_code("bitflip_rep_d3", "+")
    with pytest.raises(ValueError):
        build_code("nope", "0")
    with pytest.raises(ValueError):
        build_code("steane", "0", inject=[(0, 7, "X")])
    with pytest.raises(ValueError):
        build_code("steane", "0", inject=[(4, 0, "X")])


@pytest.mark.parametrize("name,state", ALL)
def test_all_ancillas_dedicated_measured_and_reset_each_round(name, state):
    cc = build_code(name, state)
    qc, R = cc.circuit, cc.rounds
    qidx = {q: i for i, q in enumerate(qc.qubits)}
    meas, resets = Counter(), Counter()
    partners = {j: [] for j in range(cc.n_anc)}  # per ancilla, data partners per CX in order
    for inst in qc.data:
        op, qs = inst.operation.name, [qidx[q] for q in inst.qubits]
        if op == "measure":
            meas[qs[0]] += 1
        elif op == "reset":
            resets[qs[0]] += 1
        elif op == "cx":
            for q in qs:
                if q >= cc.n_data:
                    partners[q - cc.n_data].append(qs[0] if qs[1] == q else qs[1])
    for j, s in enumerate(cc.stabilizers):
        a = cc.ancilla(j)
        assert meas[a] == R and resets[a] == R - 1, (j, meas[a], resets[a])
        assert sorted(partners[j]) == sorted(list(s.support) * R)   # only its own data, every round
    for i in range(cc.n_data):
        assert meas[i] == 1 and resets[i] == 0
    # classical layout is a bijection
    assert sorted(sum(cc.syndrome_bits, []) + cc.data_bits) == list(range(cc.n_clbits))


def test_steane_stabilisers_commute_and_have_hamming_supports():
    cc = build_code("steane", "0")
    zs = [set(s.support) for s in cc.stabilizers if s.kind == "Z"]
    xs = [set(s.support) for s in cc.stabilizers if s.kind == "X"]
    assert zs == xs == [{0, 2, 4, 6}, {1, 2, 5, 6}, {3, 4, 5, 6}]
    assert all(len(a & b) % 2 == 0 for a in zs for b in xs)


# ------------------------------------------------------------------------- noiseless
@pytest.mark.parametrize("name,state", ALL)
def test_noiseless_zero_syndromes_and_correct_logical(name, state):
    cc = build_code(name, state)
    bits = run(cc)
    assert not syndromes(cc, bits).any()
    assert (parity(bits, [cc.data_bits[i] for i in cc.logical_support]) == cc.expected_logical).all()
    for j in cc.final_check_stabs:      # final data syndrome clean as well
        assert not parity(bits, [cc.data_bits[i] for i in cc.stabilizers[j].support]).any()
    if name.startswith(("bitflip", "phaseflip")):
        want = {"0": 0, "1": 1, "+": 0, "-": 1}[state]
        assert (bits[:, cc.data_bits] == want).all()   # every data qubit reads the logical value


def test_expected_logical_values():
    for name, state in ALL:
        want = 1 if state in ("1", "-") else 0
        assert build_code(name, state).expected_logical == want


def test_steane_logical_states_are_distinct_and_deterministic():
    # |0_L> and |1_L> differ in Z_L, |+_L> is X_L=+1: checked via all-shots-equal logical values
    for state in ("0", "1", "+"):
        cc = build_code("steane", state)
        bits = run(cc, shots=32)
        lg = parity(bits, [cc.data_bits[i] for i in cc.logical_support])
        assert len(set(lg.tolist())) == 1


def test_steane_data_readout_is_even_codeword_for_0_and_1():
    for state in ("0", "1"):
        cc = build_code("steane", state)
        bits = run(cc, shots=64)[:, cc.data_bits]
        for j in range(3):
            assert not parity(bits, SUPPORT(j)).any()


def SUPPORT(j):
    return [q for q in range(7) if (q + 1) >> j & 1]


# ------------------------------------------------------------ injected single errors
CASES = [(n, s, q, p, rd)
         for n, s in ALL
         for q in range(build_code(n, s).n_data)
         for p in "XYZ"
         for rd in (0, 1, 3)]


@pytest.mark.parametrize("name,state,q,pauli,rd", CASES,
                         ids=[f"{n}-{s}-q{q}{p}-r{rd}" for n, s, q, p, rd in CASES])
def test_single_error_textbook_syndrome(name, state, q, pauli, rd):
    cc = build_code(name, state, inject=[(rd, q, pauli)])
    bits = run(cc)
    flips = np.array(expected_flips(name, q, pauli), dtype=np.uint8)
    syn = syndromes(cc, bits)
    # rounds before injection are clean; the error is seen in every later round
    for r in range(cc.rounds):
        want = flips if r >= rd else np.zeros_like(flips)
        assert (syn[:, r, :] == want).all(), f"round {r}"
    # final data readout: checks in the readout basis see the error ...
    for j in cc.final_check_stabs:
        got = parity(bits, [cc.data_bits[i] for i in cc.stabilizers[j].support])
        assert (got == flips[j]).all(), f"final check {j}"
    # ... and the raw logical bit flips iff the readout-basis component hits its support
    comp = (pauli in "XY") if cc.readout_basis == "Z" else (pauli in "ZY")
    raw = parity(bits, [cc.data_bits[i] for i in cc.logical_support])
    assert (raw == (cc.expected_logical ^ int(comp and q in cc.logical_support))).all()


# ------------------------------------------- mid-round ancilla fault (non-FT extraction)
from qiskit.quantum_info import Statevector  # noqa: E402


def _final_state(cc):
    return Statevector.from_instruction(cc.circuit.remove_final_measurements(inplace=False))


@pytest.mark.parametrize("j", [3, 4, 5])        # the three X-type stabilisers of Steane
@pytest.mark.parametrize("k", [0, 1, 2, 3, 4])  # number of CNOTs done before the fault
def test_steane_xancilla_x_fault_spreads_to_remaining_support(j, k):
    """X on the ancilla of an X-type stabiliser after k of its 4 CNOTs == X on the remaining
    4-k support qubits (k=2: weight-2 data error). Compared as full 13-qubit states."""
    cc0 = build_code("steane", "0", rounds=1)
    supp = cc0.stabilizers[j].support
    assert cc0.stabilizers[j].kind == "X" and len(supp) == 4
    faulty = build_code("steane", "0", rounds=1, inject_mid=[(0, j, k, cc0.ancilla(j), "X")])
    spread = build_code("steane", "0", rounds=1, inject=[(1, q, "X") for q in supp[k:]])
    assert _final_state(faulty).equiv(_final_state(spread))
    assert len(supp[k:]) == 4 - k
    if k == 2:
        assert len(supp[k:]) == 2
    # k = 4: nothing left to spread to; k = 0: X on the whole support is the stabiliser itself,
    # which fixes the code state. Only k = 1, 2, 3 are genuine data errors.
    assert _final_state(faulty).equiv(_final_state(cc0)) == (k in (0, 4))


def test_steane_midround_fault_weight2_syndrome_through_simulator():
    j, k, rd = 3, 2, 0            # X-stab (0,2,4,6), fault after 2 CNOTs -> X on data 4 and 6
    cc = build_code("steane", "0", inject_mid=[(rd, j, k, 7 + j, "X")])
    bits = run(cc)
    syn = syndromes(cc, bits)
    want = np.array([((4 + 1) ^ (6 + 1)) >> b & 1 for b in range(3)] + [0, 0, 0], dtype=np.uint8)
    assert want.tolist() == [0, 1, 0, 0, 0, 0]
    assert not syn[:, 0, :].any()            # Z-type stabs of round 0 were measured before the fault
    for r in (1, 2):
        assert (syn[:, r, :] == want).all()
    for jj in cc.final_check_stabs:
        assert (parity(bits, [cc.data_bits[i] for i in cc.stabilizers[jj].support]) == want[jj]).all()


def test_midround_injection_validation():
    with pytest.raises(ValueError):
        build_code("steane", "0", inject_mid=[(0, 3, 5, 10, "X")])   # k > len(support)
    with pytest.raises(ValueError):
        build_code("steane", "0", inject_mid=[(3, 3, 0, 10, "X")])   # round out of range
    with pytest.raises(ValueError):
        build_code("steane", "0", inject_mid=[(0, 3, 0, 13, "X")])   # qubit out of range
