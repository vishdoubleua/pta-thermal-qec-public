"""Step 6 tests: bit-order conversion, as-built execution, seeds, parallelism, storage."""
import os

import numpy as np
import pytest
import qiskit
import qiskit.compiler

from qiskit.quantum_info import Kraus, SuperOp

from src import config, noise, scheduler as S, simulator as M
from src.codes import build_code, memory_to_bits

LAM = 1e-3
NOISY = M.RunConfig("bitflip_rep_d3", "1", 0.05, "exact")     # noisy enough that shots differ


# ------------------------------------------------------------ bit-string conversion
def test_memory_to_bits_is_little_endian():
    bits = memory_to_bits(["00001", "10000", "10101", "00110"], 5)
    assert bits.tolist() == [[1, 0, 0, 0, 0],      # clbit 0 is the RIGHTMOST character
                             [0, 0, 0, 0, 1],
                             [1, 0, 1, 0, 1],
                             [0, 1, 1, 0, 0]]
    assert bits.dtype == np.uint8


def test_memory_to_bits_matches_naive_loop_and_validates():
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 2, size=(300, 25))
    strings = ["".join(map(str, row)) for row in raw]
    naive = np.array([[int(c) for c in s[::-1]] for s in strings], dtype=np.uint8)
    assert (memory_to_bits(strings, 25) == naive).all()
    assert (memory_to_bits([s[:10] + " " + s[10:] for s in strings], 25) == naive).all()   # register gaps
    assert memory_to_bits([], 7).shape == (0, 7)
    with pytest.raises(ValueError):
        memory_to_bits(["0101"], 5)
    with pytest.raises(ValueError):
        memory_to_bits(["01x01"], 5)


@pytest.mark.parametrize("name,state", [("steane", "0"), ("bitflip_rep_d5", "1"), ("phaseflip_rep_d3", "-")])
def test_split_follows_clbit_layout(name, state):
    cc = build_code(name, state)
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, size=(20, cc.n_clbits)).astype(np.uint8)
    syn, data = cc.split(bits)
    assert syn.shape == (20, cc.rounds, cc.n_anc) and data.shape == (20, cc.n_data)
    for r in range(cc.rounds):
        for j in range(cc.n_anc):
            assert (syn[:, r, j] == bits[:, r * cc.n_anc + j]).all()
    for i in range(cc.n_data):
        assert (data[:, i] == bits[:, cc.rounds * cc.n_anc + i]).all()


# ------------------------------- injected errors through scheduler + Aer + conversion
def expected_flips(name, q, pauli):
    x_comp, z_comp = pauli in "XY", pauli in "ZY"
    if name.startswith("bitflip_rep"):
        return [x_comp and q in (i, i + 1) for i in range(int(name.split("_d")[1]) - 1)]
    if name.startswith("phaseflip_rep"):
        return [z_comp and q in (i, i + 1) for i in range(int(name.split("_d")[1]) - 1)]
    return [x_comp and bool((q + 1) >> j & 1) for j in range(3)] + \
           [z_comp and bool((q + 1) >> j & 1) for j in range(3)]


CASES = ([(n, s, q, p, rd) for n, s in [("bitflip_rep_d3", "0"), ("bitflip_rep_d5", "1"), ("bitflip_rep_d7", "0"),
                                        ("phaseflip_rep_d3", "+"), ("phaseflip_rep_d5", "-"), ("steane", "+")]
          for q in range(config.CODES[n][0] // 2 + 1 if n != "steane" else 7)
          for p in "XZ" for rd in (0, 1)]
         + [("steane", "0", q, p, rd) for q in range(7) for p in "XYZ" for rd in (0, 1, 3)])


@pytest.mark.parametrize("name,state,q,pauli,rd", CASES,
                         ids=[f"{n}-{s}-q{q}{p}-r{rd}" for n, s, q, p, rd in CASES])
def test_injected_error_lands_on_expected_round_and_stabiliser(name, state, q, pauli, rd):
    cc = build_code(name, state, inject=[(rd, q, pauli)])
    nc = S.build_noisy_circuit(cc, LAM, None)                  # scheduled, noiseless
    bits = M.simulate(nc, 8, seed=11)
    syn, data = cc.split(bits)
    flips = np.array(expected_flips(name, q, pauli), dtype=np.uint8)
    for r in range(cc.rounds):                                  # exact (round, stabiliser) position
        want = flips if r >= rd else np.zeros_like(flips)
        assert (syn[:, r, :] == want).all(), f"round {r}: got {syn[0, r]} want {want}"
    if name.startswith(("bitflip", "phaseflip")):               # deterministic data readout too
        base = {"0": 0, "1": 1, "+": 0, "-": 1}[state]
        comp = (pauli in "XY") if cc.readout_basis == "Z" else (pauli in "ZY")
        want = np.full(cc.n_data, base, dtype=np.uint8)
        want[q] ^= int(comp)
        assert (data == want).all()


def test_endianness_would_be_caught():
    """Steane X error on qubit 6 must give Z-syndrome (1,1,1) and qubit 0 -> (1,0,0): not palindromic,
    so a reversed clbit order (or reversed round order) cannot pass the test above."""
    for q, want in ((0, [1, 0, 0]), (1, [0, 1, 0]), (3, [0, 0, 1]), (6, [1, 1, 1])):
        cc = build_code("steane", "0", inject=[(1, q, "X")])
        syn, _ = cc.split(M.simulate(S.build_noisy_circuit(cc, LAM, None), 4, seed=3))
        assert (syn[:, 0, :] == 0).all()
        assert (syn[:, 1, :3] == want).all() and (syn[:, 2, :3] == want).all() and (syn[:, :, 3:] == 0).all()


# --------------------------------------------------- executed circuit == scheduled one
@pytest.mark.parametrize("channel,ratio", [("exact", 1.0), ("exact", 0.5), ("exact", 1.5),
                                           ("pta", 1.0), ("reset", 1.5)])
def test_executed_circuit_is_exactly_the_scheduled_circuit(monkeypatch, channel, ratio):
    rc = M.RunConfig("steane", "0", LAM, channel, t2_over_t1=ratio)
    cc, nc = M.prepare(rc)
    backend = M.make_backend()
    seen = {}
    orig = backend._compile

    def spy(circuits, **kw):
        out = orig(circuits, **kw)
        seen["in"], seen["out"], seen["noise_model"], seen["kw"] = circuits, out[0], out[1], kw
        return out

    def no_transpile(*a, **k):
        raise AssertionError("transpile must not be called")

    monkeypatch.setattr(backend, "_compile", spy)
    monkeypatch.setattr(qiskit, "transpile", no_transpile)
    monkeypatch.setattr(qiskit.compiler, "transpile", no_transpile)
    M.simulate(nc, 20, seed=5, backend=backend)

    assert len(seen["in"]) == 1 and seen["in"][0] is nc.circuit        # the very object we scheduled
    (sent,) = seen["out"]

    def fingerprint(circ, i):
        inst = circ.data[i]
        return (inst.operation.name, tuple(circ.find_bit(q).index for q in inst.qubits),
                tuple(circ.find_bit(c).index for c in inst.clbits))

    assert len(sent.data) == len(nc.circuit.data)                      # identical instruction count
    nm = seen["noise_model"]
    assert nm is not None and not nm._local_quantum_errors             # only label-keyed channel errors
    expect = {"exact": noise.exact_kraus, "pta": noise.pta_kraus, "reset": noise.reset_approx_kraus}[channel]
    n_channels = 0
    for k, ours in enumerate(nc.circuit.data):
        theirs = sent.data[k]
        if ours.operation.name == "quantum_channel":
            # Aer lowers each labelled channel to a 'qerror_loc' carrying the SAME qubit; the error
            # registered under that id must be the channel we scheduled (type and duration).
            n_channels += 1
            layer, q, role, tau = ours.operation.label.split("|")[1:]
            assert theirs.operation.name == "qerror_loc"
            assert fingerprint(sent, k)[1] == fingerprint(nc.circuit, k)[1] == (int(q),)
            err = nm._default_quantum_errors[theirs.operation.label]
            want = SuperOp(Kraus(expect(float(tau), 1.0, rc.t2_over_t1)))
            assert np.abs(SuperOp(err.to_quantumchannel()).data - want.data).max() < 1e-12
        else:
            assert fingerprint(sent, k) == fingerprint(nc.circuit, k)  # every other instruction untouched
    assert n_channels == len(nc.placements) > 0
    assert [i.operation.name for i in sent.data].count("qerror_loc") == len(nc.placements)
    assert set(seen["kw"]) <= {"shots", "memory", "seed_simulator"}    # no extra run options
    o = backend.options
    assert o.fusion_enable is False and o.enable_truncation is False   # no Aer-side rewriting


def test_simulator_module_never_transpiles():
    import ast
    tree = ast.parse(open(M.__file__).read())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} |             {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} |             {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert "transpile" not in names and "optimization_level" not in names


# ----------------------------------------------------------------------------- seeds
def test_batch_seed_deterministic_and_wide():
    h = NOISY.hash
    assert M.batch_seed(h, 0) == M.batch_seed(h, 0)
    assert M.batch_seed(h, 0) != M.batch_seed(h, 1)
    assert M.batch_seed(h, 3) != M.batch_seed("other", 3)
    assert all(0 <= M.batch_seed(h, i) < 2 ** M.SEED_BITS for i in range(100))
    with pytest.raises(ValueError):
        M.batch_seed(h, -1)


def test_train_and_test_roles_get_different_seeds():
    a = M.RunConfig("steane", "0", LAM, "exact", role="test")
    b = M.RunConfig("steane", "0", LAM, "exact", role="train")
    assert a.hash != b.hash
    assert all(M.batch_seed(a.hash, i) != M.batch_seed(b.hash, i) for i in range(50))


def test_run_config_hash_stable_and_sensitive():
    a = M.RunConfig("steane", "0", LAM, "exact")
    assert a.hash == M.RunConfig("steane", "0", LAM, "exact").hash
    for other in (M.RunConfig("steane", "1", LAM, "exact"), M.RunConfig("steane", "0", 2 * LAM, "exact"),
                  M.RunConfig("steane", "0", LAM, "pta"), M.RunConfig("steane", "0", LAM, "exact", t2_over_t1=1.5),
                  M.RunConfig("steane", "0", LAM, "exact", noise_mode="meas_only")):
        assert other.hash != a.hash


def test_seed_ranges_do_not_collide():
    """Aer seeds shot i with seed+i, so batches need seeds >= shots apart: check 40k of them."""
    seeds = sorted(M.batch_seed(f"cfg{c}", b) for c in range(400) for b in range(100))
    assert len(set(seeds)) == len(seeds)
    assert min(b - a for a, b in zip(seeds, seeds[1:])) > 10 ** 7      # >> batch_size = 1e4


def test_aer_seeds_shots_additively():
    """Documents why batch seeds must be far apart: shot i of seed s+1 is shot i+1 of seed s."""
    _, nc = M.prepare(NOISY)
    a = M.simulate(nc, 100, seed=4242)
    b = M.simulate(nc, 100, seed=4243)
    assert (b[:-1] == a[1:]).all() and not (a == b).all()


def test_same_seed_same_bits_different_seed_different_bits():
    _, nc = M.prepare(NOISY)
    a, a2 = M.simulate(nc, 400, seed=17), M.simulate(nc, 400, seed=17)
    b = M.simulate(nc, 400, seed=10 ** 9 + 17)
    assert (a == a2).all()
    assert (a != b).any() and (a != b).mean() > 0.01


def test_run_batch_reproducible_per_batch_index():
    x0, y0 = M.run_batch(NOISY, 0, 300), M.run_batch(NOISY, 0, 300)
    x1 = M.run_batch(NOISY, 1, 300)
    assert (x0.bits == y0.bits).all() and x0.seed == y0.seed == M.batch_seed(NOISY.hash, 0)
    assert x1.seed != x0.seed and (x1.bits != x0.bits).any()
    assert x0.shots == 300 and x0.wall_time > 0 and x0.shots_per_s > 0


# --------------------------------------------------------------------- parallelism
def test_uses_all_cores_for_shots_and_result_is_core_count_independent():
    _, nc = M.prepare(NOISY)
    n = os.cpu_count()
    backend = M.make_backend()
    assert backend.options.max_parallel_shots == n and backend.options.max_parallel_threads == n
    res = backend.run(nc.circuit, shots=max(200, 4 * n), memory=True, seed_simulator=3).result()
    assert res.results[0].metadata["parallel_shots"] == n            # Aer really ran n shots at once
    ref = M.simulate(nc, 300, seed=99, backend=backend)
    for w in (1, 3):
        assert (M.simulate(nc, 300, seed=99, backend=M.make_backend(w)) == ref).all()


# ----------------------------------------------------------------------------- storage
def test_save_load_roundtrip_random_bits(tmp_path):
    rng = np.random.default_rng(5)
    for n in (1, 7, 8, 9, 25, 57):                   # not multiples of 8 on purpose
        bits = rng.integers(0, 2, size=(123, n)).astype(np.uint8)
        b = M.Batch(NOISY, 4, 1234567890123, bits, 1.5)
        p = M.save_batch(tmp_path / f"b{n}.npz", b)
        back = M.load_batch(p)
        assert back.bits.dtype == np.uint8 and (back.bits == bits).all()
        assert back.rc == NOISY and back.batch_index == 4 and back.seed == 1234567890123
        assert back.wall_time == 1.5 and back.shots == 123


def test_save_load_roundtrip_real_batch_and_layout(tmp_path):
    batch = M.run_batch(NOISY, 2, 500)
    path = M.save_batch(M.batch_path(tmp_path, NOISY, 2), batch)
    assert path.name == f"{NOISY.hash}_b00002.npz"
    assert sorted(f.name for f in tmp_path.iterdir()) == [path.name]       # no temp file left behind
    back = M.load_batch(path)
    assert (back.bits == batch.bits).all() and back.seed == batch.seed
    cc, _ = M.prepare(back.rc)                                              # config alone rebuilds the layout
    syn, data = cc.split(back.bits)
    assert (syn == cc.split(batch.bits)[0]).all() and syn.shape == (500, 3, 2)
    with np.load(path) as z:
        assert z["packed"].shape == (500, (cc.n_clbits + 7) // 8)           # bit-packed
        assert {"seed", "batch_index", "config_hash", "config_json", "versions", "wall_time"} <= set(z.files)


def test_storage_is_compressed_and_paths_unique(tmp_path):
    zeros = M.Batch(NOISY, 0, 1, np.zeros((10000, 25), dtype=np.uint8), 1.0)
    p = M.save_batch(tmp_path / "z.npz", zeros)
    assert p.stat().st_size < 10000 * 4 / 10                                # << 1 bit/clbit raw (31 kB)
    paths = {M.batch_path(tmp_path, rc, b) for rc in (NOISY, M.RunConfig("steane", "0", LAM, "pta")) for b in range(5)}
    assert len(paths) == 10
