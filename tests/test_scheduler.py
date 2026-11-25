"""Step 5 tests: layering, noise placement, channel wiring in Aer."""
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from src import config, noise, scheduler as S, timing
from src.codes import build_code, memory_to_bits

SIM = AerSimulator(method="statevector")
ALL = [(n, s) for n, (_, states) in config.CODES.items() for s in sorted(states)]
LAM = 1e-3
CHANNELS = ["exact", "pta", "reset"]
MODES = ["all_ops", "meas_only"]


def run(circuit, n_clbits, shots, seed=99):
    r = SIM.run(circuit, shots=shots, memory=True, seed_simulator=seed).result()
    assert r.success
    return memory_to_bits(r.get_memory(), n_clbits)


def parity(bits, idx):
    return bits[:, list(idx)].sum(axis=1) % 2


def noise_label(inst):
    lab = getattr(inst.operation, "label", None)
    if lab and lab.startswith("noise|"):
        _, layer, q, role, tau = lab.split("|")
        return int(layer), int(q), role, float(tau)
    return None


def per_qubit_stream(circuit):
    """qubit -> list of ('noise', layer, qubit, role, tau) | ('gate', name)  in circuit order."""
    qidx = {q: i for i, q in enumerate(circuit.qubits)}
    out = {i: [] for i in range(circuit.num_qubits)}
    for inst in circuit.data:
        nl = noise_label(inst)
        for q in inst.qubits:
            out[qidx[q]].append(("noise",) + nl if nl else ("gate", inst.operation.name))
    return out


# ---------------------------------------------------------------------- layering
@pytest.mark.parametrize("name,state", ALL)
@pytest.mark.parametrize("jit", [True, False])
def test_layering_is_a_faithful_homogeneous_schedule(name, state, jit):
    cc = build_code(name, state)
    layers = S.layerize(cc, LAM, jit_1q=jit)
    d = timing.durations(LAM)
    # per-qubit operation order equals the circuit's (reset fused into its measure)
    qidx = {q: i for i, q in enumerate(cc.circuit.qubits)}
    want = {i: [] for i in range(cc.n_qubits)}
    for inst in cc.circuit.data:
        if inst.operation.name not in ("reset", "barrier"):
            for q in inst.qubits:
                want[qidx[q]].append(inst.operation.name)
    got = {i: [] for i in range(cc.n_qubits)}
    for L in layers:
        assert len(L.qubits) == sum(len(o.qubits) for o in L.ops)    # no qubit twice in a layer
        is_meas = [o.kind == "meas" for o in L.ops]
        assert all(is_meas) or not any(is_meas)            # measurements never mix with gates
        if L.kind != "meas":                               # 1q and 2q gates run in parallel
            assert L.kind == ("2q" if any(o.kind == "2q" for o in L.ops) else "1q")
            assert L.duration == max(d.of(o.kind) for o in L.ops)
        assert L.duration == d.of(L.kind)
        for o in L.ops:
            for q in o.qubits:
                got[q].append(o.name)
    assert got == want
    assert [L.index for L in layers] == list(range(len(layers)))
    # every op exactly once; resets fused: one per original reset
    ops = [o for L in layers for o in L.ops]
    assert len({o.idx for o in ops}) == len(ops)
    assert sum(o.reset_after for o in ops) == sum(i.operation.name == "reset" for i in cc.circuit.data)
    assert sum(o.name == "measure" for o in ops) == cc.n_anc * cc.rounds + cc.n_data
    assert all(o.name == "measure" for L in layers if L.kind == "meas" for o in L.ops)


def test_measure_reset_is_one_10lam_layer():
    cc = build_code("steane", "0")
    layers = S.layerize(cc, LAM)
    fused = [o for L in layers for o in L.ops if o.reset_after]
    assert len(fused) == cc.n_anc * (cc.rounds - 1)
    assert all(L.duration == pytest.approx(10 * LAM) for L in layers if L.kind == "meas")


def test_reset_must_follow_measure():
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.reset(0)
    cc = build_code("bitflip_rep_d3", "0")
    cc.circuit = qc
    with pytest.raises(ValueError):
        S.layerize(cc, LAM)


@pytest.mark.parametrize("name,state", [("steane", "0"), ("bitflip_rep_d5", "1"), ("phaseflip_rep_d3", "+")])
def test_jit_places_1q_gates_right_before_their_next_op(name, state):
    cc = build_code(name, state)
    for jit in (True, False):
        layers = S.layerize(cc, LAM, jit_1q=jit)
        mom, nxt = {}, {}
        for L in layers:
            for o in L.ops:
                mom[o.idx] = L.moment
        seq = {}
        for L in layers:
            for o in L.ops:
                for q in o.qubits:
                    seq.setdefault(q, []).append(o)
        gaps = []
        for q, s in seq.items():
            for a, b in zip(s, s[1:]):
                if a.kind == "1q":
                    gaps.append(mom[b.idx] - mom[a.idx])
        if jit:
            assert gaps and all(g == 1 for g in gaps)
        elif name == "steane":
            assert max(gaps) > 1        # ASAP leaves X-ancillas idling in |+>; JIT does not


# ------------------------------------------------------------- placement identity
@pytest.mark.parametrize("name,state", ALL)
@pytest.mark.parametrize("mode", MODES)
def test_identical_placement_across_channels(name, state, mode):
    cc = build_code(name, state)
    ncs = {ch: S.build_noisy_circuit(cc, LAM, ch, mode) for ch in CHANNELS}
    ref = ncs["exact"]
    retired = S.retirement(ref.layers)

    def live(L):   # qubits that have not yet had their final measurement before layer L
        return sum(1 for q in range(cc.n_qubits) if q not in retired or L.index <= retired[q])

    want = sum(live(L) for L in ref.layers if mode == "all_ops" or L.kind == "meas")
    streams = {}
    for ch, nc in ncs.items():
        labels = [noise_label(i) for i in nc.circuit.data if noise_label(i)]
        assert len(labels) == want == len(nc.placements)
        gates = [(i.operation.name, tuple(nc.circuit.find_bit(q).index for q in i.qubits))
                 for i in nc.circuit.data if not noise_label(i)]
        streams[ch] = (labels, gates, [p.label for p in nc.placements])
        assert [i.operation.label for i in nc.circuit.data if noise_label(i)] == streams[ch][2]
    assert streams["pta"] == streams["exact"] == streams["reset"]


def test_meas_only_has_no_gate_layer_noise():
    cc = build_code("steane", "0")
    nc = S.build_noisy_circuit(cc, LAM, "exact", "meas_only")
    kinds = {L.index: L.kind for L in nc.layers}
    assert nc.placements and all(kinds[p.layer] == "meas" and p.role != "post" for p in nc.placements)
    na = S.build_noisy_circuit(cc, LAM, "exact", "all_ops")
    assert {p.role for p in na.placements} == {"post", "pre_meas", "idle_meas"}
    assert len(na.placements) > len(nc.placements)


def test_unknown_options_rejected():
    cc = build_code("bitflip_rep_d3", "0")
    with pytest.raises(ValueError):
        S.build_noisy_circuit(cc, LAM, "bogus")
    with pytest.raises(ValueError):
        S.build_noisy_circuit(cc, LAM, "exact", "everything")


# --------------------------------------------------- measurement-layer noise rules
@pytest.mark.parametrize("name,state", ALL)
@pytest.mark.parametrize("mode", MODES)
def test_channel_precedes_every_measurement_and_nothing_follows_reset(name, state, mode):
    cc = build_code(name, state)
    nc = S.build_noisy_circuit(cc, LAM, "exact", mode)
    streams = per_qubit_stream(nc.circuit)
    meas_layers = {L.index: L for L in nc.layers if L.kind == "meas"}
    n_meas = 0
    for q, st in streams.items():
        for pos, item in enumerate(st):
            if item == ("gate", "measure"):
                n_meas += 1
                prev = st[pos - 1]
                assert prev[0] == "noise" and prev[3] == "pre_meas", (q, pos, prev)
                assert prev[1] in meas_layers and q in meas_layers[prev[1]].qubits
                assert prev[4] == pytest.approx(10 * LAM)          # full measurement duration
            if item == ("gate", "reset"):
                # the measurement layer's own channel is the one before the measure (st[pos-2]);
                # nothing of that layer may follow the reset. Later layers legitimately apply
                # idle noise to the (fresh |0>) ancilla, but only with a strictly later layer index.
                assert st[pos - 1] == ("gate", "measure")
                meas_layer = st[pos - 2][1]
                for later in st[pos + 1:]:
                    if later[0] == "noise":
                        assert later[1] > meas_layer, (q, pos, later)
    assert n_meas == cc.n_anc * cc.rounds + cc.n_data
    # no channel of a meas layer sits after any measure/reset of that layer
    seen_measure_in_layer = set()
    qidx = {q: i for i, q in enumerate(nc.circuit.qubits)}
    cur = None
    for inst in nc.circuit.data:
        nl = noise_label(inst)
        if nl:
            assert not (nl[0] in meas_layers and nl[0] in seen_measure_in_layer)
        elif inst.operation.name == "measure":
            q = qidx[inst.qubits[0]]
            layer = next(L.index for L in meas_layers.values()
                         if any(o.qubits == (q,) and o.clbits[0] == nc.circuit.find_bit(inst.clbits[0]).index
                                for o in L.ops))
            seen_measure_in_layer.add(layer)


@pytest.mark.parametrize("name,state", [("steane", "0"), ("bitflip_rep_d3", "1")])
def test_idle_qubits_in_meas_layer_get_full_duration(name, state):
    cc = build_code(name, state)
    nc = S.build_noisy_circuit(cc, LAM, "pta", "all_ops")
    idle = [p for p in nc.placements if p.role == "idle_meas"]
    assert idle, "expected idle qubits in some measurement layer"
    assert all(p.tau == pytest.approx(10 * LAM) for p in idle)
    for p in nc.placements:
        L = nc.layers[p.layer]
        assert p.tau == pytest.approx(L.duration)
        assert (p.role == "pre_meas") == (p.qubit in L.qubits and L.kind == "meas")


# ------------------------------------------------------------ lambda -> 0 and sanity
@pytest.mark.parametrize("name,state", ALL)
@pytest.mark.parametrize("channel", CHANNELS)
def test_lambda_to_zero_equals_noiseless(name, state, channel):
    cc = build_code(name, state)
    shots = 200
    clean = run(cc.circuit, cc.n_clbits, shots)
    nc = S.build_noisy_circuit(cc, 1e-12, channel, "all_ops")
    noisy = run(nc.circuit, cc.n_clbits, shots)
    for bits in (clean, noisy):
        syn = np.stack([bits[:, r] for r in cc.syndrome_bits])
        assert not syn.any()
        assert (parity(bits, [cc.data_bits[i] for i in cc.logical_support]) == cc.expected_logical).all()
    if name.startswith(("bitflip", "phaseflip")):
        assert (noisy == clean).all()           # deterministic circuits: bit-for-bit identical


@pytest.mark.parametrize("name,state", ALL)
def test_noiseless_layered_circuit_equals_original(name, state):
    cc = build_code(name, state)
    nc = S.build_noisy_circuit(cc, LAM, None)
    assert nc.placements == [] and nc.channel is None
    a = run(cc.circuit, cc.n_clbits, 64)
    b = run(nc.circuit, cc.n_clbits, 64)
    for bits in (a, b):
        assert not np.stack([bits[:, r] for r in cc.syndrome_bits]).any()
    if name.startswith(("bitflip", "phaseflip")):
        assert (a == b).all()


def test_noise_actually_acts_and_exact_leaves_all_zero_untouched():
    """|0...0> is a fixed point of exact thermal relaxation but PTA flips it (X, Y terms)."""
    cc = build_code("bitflip_rep_d3", "0")
    lam, shots = 0.05, 2000
    n_exact = S.build_noisy_circuit(cc, lam, "exact")
    n_pta = S.build_noisy_circuit(cc, lam, "pta")
    be = run(n_exact.circuit, cc.n_clbits, shots)
    bp = run(n_pta.circuit, cc.n_clbits, shots)
    assert not be.any()
    assert np.stack([bp[:, r] for r in cc.syndrome_bits]).any(axis=(0, 2)).mean() > 0.2
    # |1> decays under the exact channel: syndromes fire
    c1 = build_code("bitflip_rep_d3", "1")
    b1 = run(S.build_noisy_circuit(c1, lam, "exact").circuit, c1.n_clbits, shots)
    assert np.stack([b1[:, r] for r in c1.syndrome_bits]).any(axis=(1, 2)).mean() > 0.2
    # meas_only injects strictly less noise than all_ops
    m1 = run(S.build_noisy_circuit(c1, lam, "exact", "meas_only").circuit, c1.n_clbits, shots)
    f_all = np.stack([b1[:, r] for r in c1.syndrome_bits]).any(axis=(1, 2)).mean()
    f_meas = np.stack([m1[:, r] for r in c1.syndrome_bits]).any(axis=(1, 2)).mean()
    assert f_meas < f_all


# ----------------------------------------------- Aer wiring of each channel (1 qubit)
def _kraus(channel, tau, ratio):
    return {"exact": noise.exact_kraus, "pta": noise.pta_kraus,
            "reset": noise.reset_approx_kraus}[channel](tau, 1.0, ratio)


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("ratio", [1.0, 1.5])
@pytest.mark.parametrize("prep", ["one", "plus", "tilt"])
def test_channel_instruction_reproduces_analytic_statistics(channel, ratio, prep):
    tau, shots = 0.35, 40000
    qc = QuantumCircuit(1, 1)
    rho = {"one": np.diag([0, 1]).astype(complex),
           "plus": np.full((2, 2), 0.5, dtype=complex),
           "tilt": np.array([[math.cos(.5) ** 2, math.cos(.5) * math.sin(.5)],
                             [math.cos(.5) * math.sin(.5), math.sin(.5) ** 2]], dtype=complex)}[prep]
    {"one": lambda: qc.x(0), "plus": lambda: qc.h(0), "tilt": lambda: qc.ry(1.0, 0)}[prep]()
    qc.append(S.channel_instruction(channel, tau, ratio), [0])
    xbasis = prep != "one"
    if xbasis:
        qc.h(0)
    qc.measure(0, 0)
    out = noise.apply_kraus(_kraus(channel, tau, ratio), rho)
    p0 = (0.5 * (out[0, 0] + out[1, 1] + 2 * out[0, 1].real) if xbasis else out[0, 0]).real
    got = (run(qc, 1, shots, seed=5)[:, 0] == 0).mean()
    assert abs(got - p0) < 5 * math.sqrt(p0 * (1 - p0) / shots) + 1e-9, (got, p0)


# ----------------------------------------------- measurement layers per round (barriers)
@pytest.mark.parametrize("name,state", ALL)
@pytest.mark.parametrize("rounds", [1, 2, 3, 4])
@pytest.mark.parametrize("jit", [True, False])
def test_exactly_rounds_plus_one_measurement_layers(name, state, rounds, jit):
    cc = build_code(name, state, rounds=rounds)
    assert sum(i.operation.name == "barrier" for i in cc.circuit.data) == rounds + 1
    layers = S.layerize(cc, LAM, jit_1q=jit)
    meas = [L for L in layers if L.kind == "meas"]
    assert len(meas) == rounds + 1
    anc = set(range(cc.n_data, cc.n_qubits))
    for r, L in enumerate(meas[:rounds]):                # one ancilla layer at the end of each round
        assert L.qubits == anc and len(L.ops) == cc.n_anc
        assert all(o.reset_after for o in L.ops) == (r < rounds - 1)
        assert sorted(c for o in L.ops for c in o.clbits) == sorted(cc.syndrome_bits[r])
    assert meas[-1].qubits == set(range(cc.n_data))      # then one final data readout layer
    assert sorted(c for o in meas[-1].ops for c in o.clbits) == sorted(cc.data_bits)
    # every round's extraction (CNOT layers) sits wholly between its neighbouring measurement layers
    bounds = [-1] + [L.index for L in meas[:rounds]]
    for lo, hi in zip(bounds, bounds[1:]):
        assert any(lo < L.index < hi and any(o.kind == "2q" for o in L.ops) for L in layers)
    cx_layers = [L.index for L in layers if any(o.kind == "2q" for o in L.ops)]
    assert not any(c > meas[rounds - 1].index for c in cx_layers)   # no CNOT after the last syndrome layer


def test_gate_layers_are_parallel_with_max_duration():
    cc = build_code("steane", "0")
    layers = S.layerize(cc, LAM)
    gate = [L for L in layers if L.kind != "meas"]
    mixed = [L for L in gate if {o.kind for o in L.ops} == {"1q", "2q"}]
    assert mixed, "expected 1q and 2q gates sharing a layer (e.g. ancilla H next to CNOTs)"
    assert all(L.duration == pytest.approx(LAM) for L in mixed)
    assert all(L.duration == pytest.approx(0.5 * LAM) for L in gate if L.kind == "1q")
    assert all(L.duration == pytest.approx(LAM) for L in gate if L.kind == "2q")
    # a layer never exceeds the longest gate in it, so total time beats the old serialised split
    total = sum(L.duration for L in layers)
    serial = sum(sum(timing.durations(LAM).of(k) for k in {o.kind for o in L.ops}) for L in layers)
    assert total < serial


# ------------------------------------------------------------------ retired qubits
@pytest.mark.parametrize("name,state", ALL)
@pytest.mark.parametrize("mode", MODES)
def test_nothing_acts_on_a_qubit_after_its_final_measurement(name, state, mode):
    cc = build_code(name, state)
    nc = S.build_noisy_circuit(cc, LAM, "exact", mode)
    streams = per_qubit_stream(nc.circuit)
    retired = S.retirement(nc.layers)
    assert set(retired) == set(range(cc.n_qubits))       # every qubit ends in a measurement
    for q, st in streams.items():
        assert st[-1] == ("gate", "measure"), (q, st[-3:])      # no channel, gate or reset after it
        assert st.count(("gate", "reset")) == (cc.rounds - 1 if q >= cc.n_data else 0)
    # last-round ancillas are retired before the final readout: only data qubits are noisy there
    final = max(L.index for L in nc.layers if L.kind == "meas")
    assert {p.qubit for p in nc.placements if p.layer == final} == set(range(cc.n_data))
    # while earlier in the circuit they are still live (channels continue between rounds)
    assert any(p.qubit >= cc.n_data and p.layer < final for p in nc.placements)


# ------------------------------------------- channel representations (Aer forms)
from qiskit.quantum_info import Kraus, SuperOp  # noqa: E402

TAUS_F = [1e-9, 1e-5, 1e-3, 0.04, 0.3, 2.0]
RATIOS_F = [0.25, 0.5, 1.0, 1.5, 2.0]


def _superop(err):
    return SuperOp(err.to_quantumchannel()).data


@pytest.mark.parametrize("tau", TAUS_F)
@pytest.mark.parametrize("ratio", RATIOS_F)
@pytest.mark.parametrize("form", ["auto", "kraus"])
def test_exact_channel_superoperator_equal_for_every_form(tau, ratio, form):
    want = SuperOp(Kraus(noise.exact_kraus(tau, 1.0, ratio))).data
    got = _superop(S.channel_error("exact", tau, ratio, form))
    assert np.abs(got - want).max() < 1e-12


@pytest.mark.parametrize("tau", TAUS_F)
@pytest.mark.parametrize("ratio", RATIOS_F)
@pytest.mark.parametrize("form", ["auto", "kraus"])
def test_pta_and_reset_superoperators_equal_for_every_form(tau, ratio, form):
    for ch, kr in (("pta", noise.pta_kraus), ("reset", noise.reset_approx_kraus)):
        want = SuperOp(Kraus(kr(tau, 1.0, ratio))).data
        assert np.abs(_superop(S.channel_error(ch, tau, ratio, form)) - want).max() < 1e-12, ch


def _branches(err):
    return [[i.operation.name for i in c.data] for c in err.circuits]


def test_exact_channel_representation_follows_t2_over_t1():
    # T2 = T1: just {I, reset}; T2 < T1: {I, Z, reset} (Eq. 28-29); T2 > T1: Kraus only.
    assert _branches(S.channel_error("exact", 0.3, 1.0)) == [["id"], ["reset"]]
    assert _branches(S.channel_error("exact", 0.3, 0.5)) == [["id"], ["z"], ["reset"]]
    assert _branches(S.channel_error("exact", 0.3, 1.5)) == [["kraus"]]
    assert _branches(S.channel_error("exact", 0.3, 2.0)) == [["kraus"]]
    assert _branches(S.channel_error("exact", 0.3, 1.0, "kraus")) == [["kraus"]]
    # mixture weights are exactly q+, q-, p_gamma
    e = S.channel_error("exact", 0.3, 0.5)
    w = noise.decomposition_weights(0.3, 1.0, 0.5)
    assert np.allclose(e.probabilities, [w["I"], w["Z"], w["Reset"]], atol=1e-14)
    # PTA is an Aer Pauli mixture, reset approximation a {I, reset} mixture
    assert sorted(b[0] for b in _branches(S.channel_error("pta", 0.3, 1.0))) == ["id", "x", "y", "z"]
    assert _branches(S.channel_error("reset", 0.3, 1.5)) == [["id"], ["reset"]]
    with pytest.raises(ValueError):
        S.channel_error("exact", 0.3, 1.0, "bogus")


def test_forms_do_not_change_placement():
    cc = build_code("steane", "0")
    a = S.build_noisy_circuit(cc, LAM, "exact", form="auto")
    b = S.build_noisy_circuit(cc, LAM, "exact", form="kraus")
    assert [p.label for p in a.placements] == [p.label for p in b.placements]
    assert [(i.operation.name, noise_label(i)) for i in a.circuit.data] == \
           [(i.operation.name, noise_label(i)) for i in b.circuit.data]
