"""noise_mode 'no_final_readout' (exploratory mechanism check): the final data-readout layer carries no channel.

Everything else must be unchanged, and adding the mode must not change any existing configuration."""
import json
from pathlib import Path

import numpy as np
import pytest

from src import config, runner as R, scheduler, simulator
from src.codes import build_code
from src.decoders.stim_circuit import pta_stim_circuit

import regression_support as rs

CASES = rs.CIRCUIT_CASES
GOLDEN = Path(__file__).resolve().parent / "golden_modes.json"


# ------------------------------------------------------------------------------------------- regression
def test_existing_configs_keep_identical_hashes_circuits_and_stim_circuits():
    golden = json.loads(GOLDEN.read_text())
    now = rs.snapshot()                                                      # all_ops and meas_only only
    assert set(now["hashes"]) == set(golden["hashes"]) and set(now["circuits"]) == set(golden["circuits"])
    bad_h = [k for k in golden["hashes"] if now["hashes"][k] != golden["hashes"][k]]
    bad_c = [k for k in golden["circuits"] if now["circuits"][k] != golden["circuits"][k]]
    assert not bad_h, f"config hashes changed: {bad_h[:3]}"
    assert not bad_c, f"circuits changed: {bad_c[:3]}"
    assert len(golden["hashes"]) == 592 and len(golden["circuits"]) == 156          # 296 campaign configs x 2 roles; 78 x 2 modes


def test_the_new_mode_has_its_own_hash_and_is_validated():
    base = dict(code="bitflip_rep_d3", state="1", lam=1e-3, channel="exact")
    h = {m: simulator.RunConfig(**base, noise_mode=m).hash for m in ("all_ops", "meas_only", "no_final_readout")}
    assert len(set(h.values())) == 3
    assert "no_final_readout" in config.NOISE_MODES and "no_final_readout" in scheduler.NOISE_MODES
    with pytest.raises(ValueError, match="unknown noise_mode"):
        scheduler.noise_placement([], 1, "nope")


# ------------------------------------------------------------------------------------------- placement
@pytest.mark.parametrize("code,state", CASES)
def test_only_the_final_readout_placements_are_removed(code, state):
    cc = build_code(code, state, 3)
    layers = scheduler.layerize(cc, 1e-3, True)
    meas = [L.index for L in layers if L.kind == "meas"]
    assert len(meas) == 4                                                    # rounds + 1 measurement layers
    final = meas[-1]
    full = scheduler.noise_placement(layers, cc.n_qubits, "all_ops")
    cut = scheduler.noise_placement(layers, cc.n_qubits, "no_final_readout")
    removed = [p for p in full if p not in cut]
    assert removed and all(p.layer == final for p in removed)
    assert [p for p in full if p.layer != final] == cut                      # same placements, same order, nothing else
    assert all(p.layer != final for p in cut)
    assert {p.role for p in removed} <= {"pre_meas", "idle_meas"} and any(p.role == "pre_meas" for p in removed)
    meas_only = scheduler.noise_placement(layers, cc.n_qubits, "meas_only")
    assert [p for p in meas_only if p.layer != final] == [p for p in cut if p.role != "post"]   # 'post' = gate layers only


@pytest.mark.parametrize("code,state", [CASES[0], CASES[5], CASES[-1]])
def test_circuit_is_all_ops_minus_the_final_layer_channels(code, state):
    cc = build_code(code, state, 3)
    for channel, ratio in rs.CHANNEL_CASES[:4]:
        a = scheduler.build_noisy_circuit(cc, 1e-3, channel, "all_ops", ratio)
        b = scheduler.build_noisy_circuit(cc, 1e-3, channel, "no_final_readout", ratio)
        final = max(L.index for L in a.layers if L.kind == "meas")
        rows = lambda nc: [(i.operation.name, tuple(nc.circuit.find_bit(q).index for q in i.qubits),
                            tuple(nc.circuit.find_bit(c).index for c in i.clbits), getattr(i.operation, "label", None))
                           for i in nc.circuit.data]
        ra, rb = rows(a), rows(b)
        kept = [r for r in ra if not (r[3] and r[3].startswith(f"noise|{final}|"))]
        assert rb == kept and len(rb) < len(ra)
        assert all(not (r[3] or "").startswith(f"noise|{final}|") for r in rb)
        assert b.total_time == a.total_time                          # the readout still takes its 10 lambda


@pytest.mark.parametrize("code,state", CASES)
def test_noise_free_circuit_is_identical_in_every_mode(code, state):
    cc = build_code(code, state, 3)
    fp = {m: rs.fingerprint_circuit(scheduler.build_noisy_circuit(cc, 1e-3, None, m).circuit)
          for m in ("all_ops", "meas_only", "no_final_readout")}
    assert len(set(fp.values())) == 1


def test_no_channel_precedes_the_final_data_measurements():
    cc = build_code("phaseflip_rep_d3", "+", 3)
    nc = scheduler.build_noisy_circuit(cc, 1e-3, "exact", "no_final_readout")
    final = max(L.index for L in nc.layers if L.kind == "meas")
    data = nc.circuit.data
    first_final = next(i for i, inst in enumerate(data) if inst.operation.name == "measure"
                       and nc.circuit.find_bit(inst.clbits[0]).index >= cc.n_anc * cc.rounds)
    prev_label = getattr(data[first_final - 1].operation, "label", None) or ""
    # what precedes the readout is the post-noise of the readout-Hadamard GATE layer (earlier layer), never a layer-`final` channel
    assert prev_label.startswith("noise|") and int(prev_label.split("|")[1]) < final and prev_label.split("|")[3] == "post"
    assert not any((getattr(i.operation, "label", None) or "").startswith(f"noise|{final}|") for i in data)


def test_stim_dem_circuit_of_the_mode_has_fewer_noise_instructions():
    cc = build_code("phaseflip_rep_d3", "+", 3)
    count = lambda mode: str(pta_stim_circuit(cc, 1e-3, mode, 1.0)[0]).count("PAULI_CHANNEL")
    assert 0 < count("no_final_readout") < count("all_ops")
    assert count("meas_only") < count("all_ops")


# --------------------------------------------------------------------------------------- simulation
def test_aer_final_readout_window_reduces_the_ones_by_exactly_exp_minus_ten_lambda():
    """Bit-flip |1_L>: before the final readout every data qubit sits in |1> with some probability P. In all_ops the 10-lambda
    window multiplies it by exp(-10 lambda) (a diagonal channel on a population); with the final layer noiseless it stays P.
    Everything before the readout is identically distributed, so mean(ones | all_ops) = exp(-10 lambda) * mean(ones | no_final)."""
    lam = 2e-2
    cc = build_code("bitflip_rep_d3", "1", 3)
    ones = {}
    for mode in ("all_ops", "no_final_readout"):
        bits = simulator.simulate(scheduler.build_noisy_circuit(cc, lam, "exact", mode), 20000, seed=777)
        _, data = cc.split(bits)
        ones[mode] = float(data.mean())
    ratio = ones["all_ops"] / ones["no_final_readout"]
    sigma = np.sqrt((1 - ones["all_ops"]) / (ones["all_ops"] * 3 * 20000) + (1 - ones["no_final_readout"]) / (ones["no_final_readout"] * 3 * 20000))
    assert abs(ratio - np.exp(-10 * lam)) < 4 * sigma * ratio + 0.01
    assert ones["no_final_readout"] - ones["all_ops"] > 0.05                     # an unmistakable effect (about 0.09)


def test_end_to_end_run_in_the_new_mode(tmp_path):
    s = R.Settings(batch_size=1000, shot_cap=3000, training_shots=2000, failure_target=10_000, rounds=3,
                   out_dir=tmp_path, runs_csv=tmp_path / "runs.csv")
    cache = R.GroupCache()
    from src import campaign
    rows = [R.run_config(campaign.CampaignConfig("phaseflip_rep_d3", "+", 8e-3, ch, 1.0, "no_final_readout"), s, cache,
                         experiment="E4-mechanism") for ch in ("exact", "pta")]
    assert all(r["status"] != "skipped" and r["shots"] > 0 for r in rows) and all(r["noise_mode"] == "no_final_readout" for r in rows)
    again = R.run_config(campaign.CampaignConfig("phaseflip_rep_d3", "+", 8e-3, "exact", 1.0, "no_final_readout"), s, cache)
    assert again["status"] == "skipped"                                         # resumable like every other mode
