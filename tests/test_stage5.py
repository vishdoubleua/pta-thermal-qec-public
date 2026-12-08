"""Stage 5: pattern preparations of the bit-flip code, pattern enumeration, and the level-0 / level-1 predictors.
Hand-checkable cases (d = 3, mostly a single round); no exact B of a new pattern configuration is used."""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src import bitflip_exact as bx
from src import classical
from src import predictor as pr
from src.codes import build_code
from src.codes.repetition import parse_pattern, pattern_state

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------------------- pattern preparation
def test_pattern_preparation_and_logical_value():
    cc = build_code("bitflip_rep_d5", "p01101", 3)
    xs = [cc.circuit.find_bit(i.qubits[0]).index for i in cc.circuit.data if i.operation.name == "x"]
    assert xs == [1, 2, 4] and cc.expected_logical == 1 and cc.state == "p01101"
    assert build_code("bitflip_rep_d3", "p011", 3).expected_logical == 0
    assert parse_pattern("1", 3) is None and parse_pattern("p101", 3) == (1, 0, 1) and pattern_state((0, 1, 1)) == "p011"
    for bad in ("p01", "p0120", "2", "+"):
        with pytest.raises(ValueError):
            build_code("bitflip_rep_d3", bad, 3)


def test_all_ones_pattern_is_the_logical_one_circuit():
    a, b = build_code("bitflip_rep_d5", "1", 3), build_code("bitflip_rep_d5", "p11111", 3)
    assert [(i.operation.name, tuple(a.circuit.find_bit(q).index for q in i.qubits)) for i in a.circuit.data] == \
           [(i.operation.name, tuple(b.circuit.find_bit(q).index for q in i.qubits)) for i in b.circuit.data]


def test_signs_walls_complement():
    assert bx.stabiliser_signs((0, 1, 0, 0, 1)) == 0b1011 and bx.domain_walls((0, 1, 0, 0, 1)) == 3
    assert bx.complement_pattern((0, 1, 1)) == (1, 0, 0)
    assert bx.pattern_hypotheses((0, 1, 0)) == {1: "p010", 0: "p101"}


# --------------------------------------------------------------------------------------- pattern enumeration
@pytest.mark.parametrize("L", [0, 1])
def test_pattern_lers_reduce_to_stage2_for_logical_states(L):
    ref = bx.exact_lers(3, 4e-3)
    r = bx.pattern_lers(3, 4e-3, (L,) * 3)
    for ch in ("exact", "pta"):
        assert r["ler"][f"parity_pta|{ch}"] == pytest.approx(ref[f"parity_pta|{ch}|{L}"], rel=1e-12, abs=1e-300)
    assert r["total_probability"]["exact"] == pytest.approx(1.0) and r["total_probability"]["pta"] == pytest.approx(1.0)


STAGE2_D3 = ROOT / "results" / "processed" / "stage2" / "d3_lam0.004.json"


@pytest.mark.skipif(not STAGE2_D3.exists(), reason="Stage 2 results not present")
def test_pymatching_on_logical_one_matches_stage2():
    j = json.loads(STAGE2_D3.read_text())["ler"]
    cc = build_code("bitflip_rep_d3", "p111", 3)
    r = bx.pattern_lers(3, 4e-3, (1, 1, 1), pm_table=bx.pymatching_flip_table(cc, 4e-3, 3))
    for ch in ("exact", "pta"):
        assert r["ler"][f"pymatching|{ch}"] == pytest.approx(j[f"pymatching|{ch}|1"], rel=1e-12)


@pytest.mark.parametrize("x", [(0, 1, 0), (1, 0, 0), (1, 0, 1)])
def test_noiseless_record_decodes_to_the_prepared_value(x):
    """Both fixed decoders use the known initial signs: the noiseless record of every pattern is decoded correctly
    (without the shift of the first-round detectors, PyMatching would see a spurious syndrome)."""
    cc = build_code("bitflip_rep_d3", pattern_state(x), 3)
    r = bx.pattern_lers(3, 4e-3, x, pm_table=bx.pymatching_flip_table(cc, 4e-3, 3), keep_decisions=True)
    loc = pr.locations("bitflip_rep_d3", pattern_state(x), 4e-3)
    for n in ("parity_pta", "pymatching"):
        assert r["decisions"][n][loc.record0] == r["L"] == sum(x) % 2


# ------------------------------------------------------------------------------------------------ level 0
def test_level0_hand_values():
    assert pr.level0_B((1, 1, 1)) == pytest.approx(-2 * math.log10(2))            # B_naive, d = 3
    assert pr.level0_B((1,) * 7) == pytest.approx(-4 * math.log10(2))             # B_naive, d = 7
    assert pr.level0_B((1, 1, 0)) == pytest.approx(-math.log10(4 / 3))             # 2^2 * C(2,2)/C(3,2)
    assert pr.level0_B((1, 1, 1, 1, 0)) == pytest.approx(-math.log10(8 * 4 / 10))  # 2^3 * C(4,3)/C(5,3)
    assert pr.level0_B((1, 0, 0)) == math.inf and pr.level0_B((0, 0, 0)) == math.inf


# ------------------------------------------------------------------------------------------------ level 1
def _single_round(state, lam=4e-3):
    cc = build_code("bitflip_rep_d3", state, 1)
    return cc, pr.locations("bitflip_rep_d3", state, lam, rounds=1)


def test_clbit_weights_give_the_record_index():
    cc = build_code("bitflip_rep_d3", "p010", 3)
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=(50, cc.n_clbits)).astype(np.uint8)
    w = pr.clbit_weights(cc)
    assert ((bits.astype(np.int64) * w).sum(1) == bx.records_from_bits(cc, bits)).all()


def test_single_fault_effects_by_hand():
    """d = 3, one round, |0_L>: clbits 0, 1 = syndromes of Z0Z1, Z1Z2; 2, 3, 4 = data bits."""
    cc, loc = _single_round("0")
    w = pr.clbit_weights(cc)
    eff = lambda clbits: int(sum(int(w[c]) for c in clbits))                    # noqa: E731
    prog = classical.compile_program(cc, 4e-3, "exact")
    noise = [s for s in prog.steps if s.op == "noise"]
    first = {s.qubits[0]: k for k, s in reversed(list(enumerate(noise)))}       # first location of each qubit
    last = {s.qubits[0]: k for k, s in enumerate(noise)}                        # last location of each qubit
    # gate-layer channels follow the gates (layer 1: cx(0,a0), cx(1,a1); layer 2: cx(1,a0), cx(2,a1)):
    # qubit 0's first location is after its only CNOT -> data bit 0 only; qubit 1's first location is between its two
    # CNOTs -> syndrome 0 (via cx(1,a0)) and data bit 1; ancilla a1 after cx(1,a1) -> syndrome 1 only
    assert loc.effect[first[0]] == eff([2]) and loc.effect[first[1]] == eff([0, 3]) and loc.effect[first[4]] == eff([1])
    # final readout window: the data bit only; ancilla in the measurement window: its syndrome bit only
    assert loc.effect[last[0]] == eff([2]) and loc.effect[last[2]] == eff([4])
    assert loc.effect[last[3]] == eff([0]) and loc.effect[last[4]] == eff([1])


def test_populations_and_first_order_probabilities_by_hand():
    """Pattern 010: ancilla of Z0Z1 holds 0 after cx(0,a) and 1 after cx(1,a); the ancilla of Z1Z2 holds 1 after
    cx(1,a) and still 1 after cx(2,a); both are 1 in the measurement window (= the stabiliser signs)."""
    cc, loc = _single_round("p010")
    prog = classical.compile_program(cc, 4e-3, "exact")
    noise = [s for s in prog.steps if s.op == "noise"]
    last = {s.qubits[0]: k for k, s in enumerate(noise)}
    assert loc.value[last[3]] == 1 and loc.value[last[4]] == 1
    # data qubits 0 and 2 are never 1; qubit 1 is 1 after its preparation X
    assert loc.value[loc.qubit == 0].sum() == 0 and loc.value[loc.qubit == 2].sum() == 0
    assert loc.value[loc.qubit == 1][-1] == 1
    one = loc.value == 1
    assert np.allclose(loc.p_exact[one], 2 * loc.p_twirl[one]) and (loc.p_exact[~one] == 0).all()


def test_minimum_failing_weight_and_final_window_pairs():
    cc, loc = _single_round("0")
    r = bx.pattern_lers(3, 4e-3, (0, 0, 0), rounds=1, keep_decisions=True)
    dec = r["decisions"]["parity_pta"]
    assert pr.failing_sum(loc, dec, 0, loc.p_twirl, 1)[0] == 0.0                # distance 3: no single fault fails
    prog = classical.compile_program(cc, 4e-3, "pta")
    noise = [s for s in prog.steps if s.op == "noise"]
    last = {s.qubits[0]: k for k, s in enumerate(noise)}
    for a, b in itertools.combinations((0, 1, 2), 2):                           # two data flips just before readout
        assert dec[loc.record0 ^ loc.effect[last[a]] ^ loc.effect[last[b]]] == 1
    lo = pr.leading_order(loc, dec, 0, "twirl")
    assert lo["k"] == 2 and lo["p"] > 0


def test_all_zero_pattern_has_no_exact_fault_path():
    cc, loc = _single_round("0")
    r = bx.pattern_lers(3, 4e-3, (0, 0, 0), rounds=1, keep_decisions=True)
    out = pr.level1("bitflip_rep_d3", "0", 4e-3, r["decisions"]["parity_pta"], 0, rounds=1)
    assert loc.p_exact.sum() == 0 and out["exact"]["k"] is None and out["B"] == math.inf


@pytest.mark.parametrize("L", [0, 1])
def test_level1_is_the_leading_order_of_the_exact_rate(L):
    """Consistency of the enumeration (existing logical states only, one round): as lambda -> 0 the leading-order
    sums approach the enumerated rates of the same decoder."""
    lam = 1e-6
    r = bx.pattern_lers(3, lam, (L,) * 3, rounds=1, keep_decisions=True)
    out = pr.level1("bitflip_rep_d3", str(L), lam, r["decisions"]["parity_pta"], L, rounds=1)
    assert out["twirl"]["p"] / r["ler"]["parity_pta|pta"] == pytest.approx(1.0, rel=2e-3)
    if L == 1:
        assert out["exact"]["p"] / r["ler"]["parity_pta|exact"] == pytest.approx(1.0, rel=2e-3)


# ------------------------------------------------------------------------- secondary: reduced-state extension
@pytest.mark.parametrize("state", ["0", "1"])
def test_extension_reproduces_bitflip_level1_with_pymatching(state):
    """On the bit-flip code every relevant location is Z-basis-relevant with P1 = the classical value, so the stim
    extension (Pauli-frame propagation, tableau populations, project features + PyMatching) must give exactly the
    classical level-1 sums of the same decoder."""
    from src import predictor_ext as px
    lam, L = 4e-3, int(state)
    cc = build_code("bitflip_rep_d3", state, 3)
    r = bx.pattern_lers(3, lam, (L,) * 3, pm_table=bx.pymatching_flip_table(cc, lam, 3), keep_decisions=True)
    ref = pr.level1("bitflip_rep_d3", state, lam, r["decisions"]["pymatching"], L)
    ext = px.level1_ext("bitflip_rep_d3", state, lam)
    assert ext["kinds"]["mixed"] == 0 and ext["kinds"]["X"] == 0
    assert ext["twirl"]["k"] == ref["twirl"]["k"] and ext["twirl"]["p"] == pytest.approx(ref["twirl"]["p"], rel=1e-9)
    if L == 1:
        assert ext["exact"]["p"] == pytest.approx(ref["exact"]["p"], rel=1e-9) and ext["B1"] == pytest.approx(ref["B"], abs=1e-9)
    else:
        assert ext["exact"]["k"] is None and ref["exact"]["k"] is None


def test_extension_x_basis_weights_equal_the_twirl():
    """For an X eigenstate the exact channel's X-basis flip probability equals the PTA's p_y + p_z (Eq. 20)."""
    from src import noise
    for tau, r in [(4e-3, 1.0), (4e-2, 0.5), (1e-2, 1.7)]:
        p = noise.pta_probs(tau, 1.0, r)
        pg, pphi = noise.p_gamma_phi(tau, 1.0, r)
        assert (1 - math.sqrt(1 - pg) * (1 - 2 * pphi)) / 2 == pytest.approx(p["Y"] + p["Z"], rel=1e-12)


@pytest.mark.parametrize("state,P1", [("+", 0.0), ("-", 1.0)])
def test_extension_classifies_phaseflip_locations(state, P1):
    """Phase-flip: no mixed location; every X-basis-relevant location is an X eigenstate with exact weight = twirl
    weight; the data locations after the final H (readout window) are Z-basis-relevant with P1 = 0 for |+_L>
    (H|+> = |0>) and 1 for |-_L>."""
    from src import predictor_ext as px
    a = px.analyse("phaseflip_rep_d3", state, 4e-3)
    c = px.classify(a)
    assert (c["kind"] != "mixed").all() and (c["kind"] == "X").any()
    xr = c["kind"] == "X"
    assert (a["peek_x"][xr] != 0).all() and np.allclose(c["exact"][xr], c["twirl"][xr])
    last = [max(i for i in range(len(a["qubit"])) if a["qubit"][i] == q) for q in range(3)]
    for i in last:
        assert c["kind"][i] == "Z" and c["exact"][i] == pytest.approx(P1 * 2 * c["twirl"][i])


def test_extension_x_relevant_steane_locations_are_x_diagonal():
    """Steane |+_L>: X-basis-relevant locations are X eigenstates or maximally mixed (single-qubit marginals of the
    code state), never a pure non-X state, so the prediction is defined."""
    from src import predictor_ext as px
    a = px.analyse("steane", "+", 4e-3)
    c = px.classify(a)
    xr = c["kind"] == "X"
    assert xr.any() and not np.isnan(c["exact"][xr]).any() and np.allclose(c["exact"][xr], c["twirl"][xr])
