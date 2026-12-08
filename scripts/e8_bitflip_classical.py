"""E8, bit-flip part: data-only and ancilla-only noise with the classical simulator (protocol: docs/decisions.md, E7/E8
entry of 2026-12-08).

    python scripts/e8_bitflip_classical.py

Same pipeline as the Aer runner: per configuration (code, state, lambda, mode) one PTA and one exact training set of
`training_shots` classical shots (role 'train'), per-state PTA-trained and exact-trained lookup tables with the PyMatching
fallback (PTA DEM of the same mode's circuit), test batches of `batch_size` until the PTA-trained table has
`failure_target` failures or `shot_cap` shots. Seeds from (configuration hash, batch index) in the classical namespace.
Batches are saved under results/raw/classical/ (bit-packed .npz, the classical hash in the file name and contents), one
row per configuration in results/raw/runs_classical.csv; completed configurations are skipped (marker files).
Also: exact B (PTA prior) of the full-record and parity-feature MAP decoders for the same modes (enumeration).
Outputs: results/processed/E8_bitflip.csv, E8_bitflip_exact.csv.
"""
from __future__ import annotations

import csv
import datetime
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import bitflip_exact as bx  # noqa: E402
from src import classical, runner, simulator, stats  # noqa: E402
from src.decoders import failures, features, make_decoders  # noqa: E402

RAW = ROOT / "results" / "raw" / "classical"
RUNS = ROOT / "results" / "raw" / "runs_classical.csv"
PROC = ROOT / "results" / "processed"
CODES = ("bitflip_rep_d3", "bitflip_rep_d5")
STATES = ("0", "1")
LAMS = (4e-3, 8e-3)
MODES = ("data_only", "ancilla_only")
N_BOOT = 4000


def path_for(rc, b):
    return RAW / f"{classical.classical_hash(rc)}_b{b:05d}.npz"


def save(rc, b, seed, bits, wall):
    RAW.mkdir(parents=True, exist_ok=True)
    p = path_for(rc, b)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, packed=np.packbits(bits, axis=1), n_clbits=np.int64(bits.shape[1]), shots=np.int64(bits.shape[0]),
                        seed=np.int64(seed), batch_index=np.int64(b), wall_time=np.float64(wall),
                        config_hash=np.array(classical.classical_hash(rc)),
                        config_json=np.array(json.dumps({**rc.as_dict(), "simulator": "classical"}, sort_keys=True)))
    os.replace(tmp, p)


def load(rc, b):
    with np.load(path_for(rc, b)) as z:
        assert str(z["config_hash"]) == classical.classical_hash(rc)
        return int(z["seed"]), np.unpackbits(z["packed"], axis=1, count=int(z["n_clbits"]))


def batch(rc, b, n):
    if path_for(rc, b).exists():
        return load(rc, b)
    seed = classical.batch_seed(rc, b)
    t = time.perf_counter()
    bits = classical.run(classical.program_for(rc), n, np.random.default_rng(seed))
    save(rc, b, seed, bits, time.perf_counter() - t)
    return seed, bits


def training(rc, settings):
    cc, _ = simulator.prepare(rc)
    parts, iv = [], []
    for b in range(math.ceil(settings.training_shots / settings.batch_size)):
        seed, bits = batch(rc, b, settings.batch_size)
        parts.append(bits)
        iv.append((seed, seed + bits.shape[0]))
    return features(cc, np.concatenate(parts), "relevant", rc.role, iv)


def run_config(code, state, lam, mode, channel, settings, decoders):
    rc = simulator.RunConfig(code, state, lam, channel, 1.0, mode, settings.rounds, True, "test")
    marker = RAW / f"{classical.classical_hash(rc)}.done.json"
    if marker.exists():
        return json.loads(marker.read_text()), None
    cc, _ = simulator.prepare(rc)
    bits_f = {k: [] for k in decoders}
    fb = {k: 0.0 for k in ("pta_table", "exact_table")}
    shots, b = 0, 0
    while True:
        seed, bits = batch(rc, b, settings.batch_size)
        f = features(cc, bits, "relevant", "test", [(seed, seed + bits.shape[0])])
        for k, dec in decoders.items():
            flip, info = dec.predict(f)
            bits_f[k].append(failures(f, flip))
            if k in fb:
                fb[k] += info["fallback_fraction"] * f.shots
        shots += f.shots
        b += 1
        reason = runner.should_stop(int(np.concatenate(bits_f["pta_table"]).sum()), shots, settings.failure_target, settings.shot_cap)
        if reason:
            break
    row = {"classical_hash": classical.classical_hash(rc), "experiment": "E8", "simulator": "classical", "code": code,
           "state": state, "lam": lam, "channel": channel, "t2_over_t1": 1.0, "noise_mode": mode, "rounds": settings.rounds,
           "git_commit": runner.git_info()[0], "n_batches": b, "batch_size": settings.batch_size, "shots": shots,
           "stop_reason": reason, "failure_target": settings.failure_target, "shot_cap": settings.shot_cap,
           "failures_pta_table": int(np.concatenate(bits_f["pta_table"]).sum()),
           "failures_exact_table": int(np.concatenate(bits_f["exact_table"]).sum()),
           "failures_matching": int(np.concatenate(bits_f["reference"]).sum()),
           "fallback_pta_table": fb["pta_table"] / shots, "fallback_exact_table": fb["exact_table"] / shots,
           "train_shots": settings.training_shots, "timestamp": datetime.datetime.now().isoformat(timespec="seconds")}
    marker.write_text(json.dumps(row))
    new = not RUNS.exists()
    with open(RUNS, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    return row, None


def failure_bits(code, state, lam, mode, channel, settings, decoders, n_batches):
    rc = simulator.RunConfig(code, state, lam, channel, 1.0, mode, settings.rounds, True, "test")
    cc, _ = simulator.prepare(rc)
    out = {k: [] for k in decoders}
    for b in range(n_batches):
        seed, bits = load(rc, b)
        f = features(cc, bits, "relevant", "test", [(seed, seed + bits.shape[0])])
        for k, dec in decoders.items():
            out[k].append(failures(f, dec.predict(f)[0]))
    return {k: np.concatenate(v) for k, v in out.items()}


def main() -> int:
    settings = runner.Settings.from_common()
    rows = []
    for code in CODES:
        for state in STATES:
            for lam in LAMS:
                for mode in MODES:
                    train = {ch: training(simulator.RunConfig(code, state, lam, ch, 1.0, mode, settings.rounds, True, "train"), settings)
                             for ch in ("pta", "exact")}
                    cc, _ = simulator.prepare(simulator.RunConfig(code, state, lam, "exact", 1.0, mode))
                    decs = make_decoders(cc, lam, train["pta"], train["exact"], mode, 1.0)
                    res = {}
                    for ch in ("exact", "pta"):
                        row, _ = run_config(code, state, lam, mode, ch, settings, decs)
                        res[ch] = failure_bits(code, state, lam, mode, ch, settings, decs, int(row["n_batches"]))
                    sd = zlib.crc32(repr(("E8", code, state, lam, mode)).encode()) % (2 ** 31)
                    B = stats.channel_effect(res["pta"]["pta_table"], res["exact"]["pta_table"], N_BOOT, sd)
                    D = stats.decoder_effect(res["exact"]["pta_table"], res["exact"]["exact_table"], True, N_BOOT, sd + 1)
                    E = stats.log10_ratio_bootstrap(res["pta"]["pta_table"], res["exact"]["exact_table"], False, N_BOOT, sd + 2)
                    Br = stats.channel_effect(res["pta"]["reference"], res["exact"]["reference"], N_BOOT, sd + 3)
                    r = {"code": code, "state": state, "lam": lam, "noise_mode": mode}
                    for ch in ("pta", "exact"):
                        for k in ("pta_table", "exact_table", "reference"):
                            rt = stats.rate(res[ch][k])
                            r[f"p_{ch}_test_{k}"], r[f"k_{ch}_test_{k}"] = rt.p, rt.k
                        r[f"n_{ch}_test"] = res[ch]["pta_table"].size
                    for nm, e in (("B", B), ("D", D), ("B_plus_D", E), ("B_reference", Br)):
                        r[nm], r[f"{nm}_flag"], r[f"{nm}_low_count"] = e.estimate, e.flag, e.low_count
                        r[f"{nm}_lo"], r[f"{nm}_hi"] = e.ci if e.ci is not None else (None, None)
                    rows.append(r)
                    print(f"{code} |{state}> lam={lam:g} {mode}: B={B.estimate} {B.ci} low={B.low_count}; D={D.estimate}", flush=True)
    pd.DataFrame(rows).to_csv(PROC / "E8_bitflip.csv", index=False)
    ex = []
    for code in CODES:
        d = int(code[-1])
        for lam in LAMS:
            for mode in MODES:
                ler = bx.exact_lers(d, lam, noise_mode=mode)
                for st in ("0", "1"):
                    for fam in ("full", "parity"):
                        pp, pe, ee = (ler[f"{fam}_pta|pta|{st}"], ler[f"{fam}_pta|exact|{st}"], ler[f"{fam}_exact|exact|{st}"])
                        lg = lambda a, b: math.log10(a / b) if a > 0 and b > 0 else None  # noqa: E731
                        ex.append({"code": code, "state": st, "lam": lam, "noise_mode": mode, "family": fam,
                                   "B": lg(pp, pe), "D": lg(pe, ee), "B_plus_D": lg(pp, ee)})
    pd.DataFrame(ex).to_csv(PROC / "E8_bitflip_exact.csv", index=False)
    print("wrote E8_bitflip.csv and E8_bitflip_exact.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
