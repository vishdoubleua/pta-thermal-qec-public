"""Fingerprints of config hashes and of the scheduled noisy circuits, for the no_final_readout regression test.

The golden file tests/golden_modes.json was generated BEFORE the no_final_readout mode was added (commit that adds
this file); the regression test recomputes the snapshot with the current code and demands that it is identical, so that
adding a mode can never change an existing configuration's hash or circuit.
"""
import hashlib
import json

from src import campaign, runner, scheduler, simulator
from src.codes import build_code
from src.decoders.stim_circuit import pta_stim_circuit

CIRCUIT_CASES = [(code, state) for code, states in (
    ("bitflip_rep_d3", ("0", "1")), ("bitflip_rep_d5", ("0", "1")), ("bitflip_rep_d7", ("0", "1")),
    ("phaseflip_rep_d3", ("+", "-")), ("phaseflip_rep_d5", ("+", "-")), ("steane", ("0", "1", "+"))) for state in states]
EXISTING_MODES = ("all_ops", "meas_only")
CHANNEL_CASES = (("exact", 1.0), ("exact", 2.0), ("pta", 1.0), ("reset", 1.5), (None, 1.0))
LAM = 1e-3


def fingerprint_circuit(qc) -> str:
    """sha256 over the ordered instruction list: name, qubits, clbits, label, params."""
    h = hashlib.sha256()
    for inst in qc.data:
        op = inst.operation
        row = (op.name, tuple(qc.find_bit(q).index for q in inst.qubits), tuple(qc.find_bit(c).index for c in inst.clbits),
               getattr(op, "label", None), repr(getattr(op, "params", ())))
        h.update(repr(row).encode())
    return h.hexdigest()


def snapshot(modes=EXISTING_MODES) -> dict:
    settings = runner.Settings.from_common()
    hashes = {}
    for exp, c in campaign.enumerate_by_experiment():
        for role in ("test", "train"):
            hashes[f"{exp}|{c.code}|{c.state}|{c.lam}|{c.channel}|{c.t2_over_t1}|{c.noise_mode}|{role}"] = \
                runner.make_run_config(c, settings, role).hash
    circuits = {}
    for code, state in CIRCUIT_CASES:
        cc = build_code(code, state, 3)
        for mode in modes:
            for channel, ratio in CHANNEL_CASES:
                nc = scheduler.build_noisy_circuit(cc, LAM, channel, mode, ratio)
                circuits[f"{code}|{state}|{mode}|{channel}|{ratio}"] = fingerprint_circuit(nc.circuit)
            circuits[f"{code}|{state}|{mode}|stim_pta"] = hashlib.sha256(
                str(pta_stim_circuit(cc, LAM, mode, 1.0)[0]).encode()).hexdigest()
    return {"hashes": hashes, "circuits": circuits}


if __name__ == "__main__":                      # one-off generation of the golden file, run before the mode exists
    import sys
    out = sys.argv[1]
    json.dump(snapshot(), open(out, "w"), indent=0, sort_keys=True)
    print("wrote", out)
