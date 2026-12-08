"""Stage 2: exact decoders and exact logical error rates for the bit-flip code (every E1 bit-flip configuration).

    python scripts/stage2_exact_decoders.py [--workers 4] [--mc-shots-d7 10000000] [--mc-shots 2000000]

For d = 3, 5, 7, lambda in the E1 grid, both logical states, both test channels:
  * FULL ENUMERATION of every measurement record (src/bitflip_exact.py) gives the exact logical error rate of every
    decoder: full-record MAP and parity-feature MAP, each with a PTA and an exact prior (uniform prior over the logical
    value), the parity-feature ORACLE (prepared state known; never a headline number), majority vote and 'any data bit
    reads 1' on the raw data, and PyMatching (the existing reference decoder of the state's circuit, decoded for every
    detection history). Ties count one half.
  * CLOSED FORMS for 'any1' and majority (independent data qubits) for both channels; checked against enumeration.
  * MONTE CARLO with the classical simulator (own seeds, role 'stage2_mc'): 1e7 shots per (channel, state) for d = 7
    (as specified) and 2e6 for d = 3, 5, decoded with the exact MAP decisions; checked against enumeration; for d = 7
    the channel, decoder and end-to-end effects also get bootstrap intervals from the Monte Carlo failure bits.
Effects (per decoder family full / parity, per state and state-averaged):
  B = log10(p[PTA test, PTA prior] / p[exact test, PTA prior]); D = log10(p[exact test, PTA prior] / p[exact test,
  exact prior]); end-to-end B + D = log10(p[PTA test, PTA prior] / p[exact test, exact prior]).
Outputs: results/processed/stage2/*.json (one per (d, lambda)), stage2_rates.csv, stage2_summary.json,
stage2_report.md. Nothing is written to results/raw.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats as sps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import bitflip_exact as bx  # noqa: E402
from src import classical, simulator, stats  # noqa: E402
from src.codes import build_code  # noqa: E402
from src.decoders import Features, reference_decoder  # noqa: E402

OUT = ROOT / "results" / "processed" / "stage2"
LAMS = (2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3)
DISTS = (3, 5, 7)
CHANNELS = ("exact", "pta")
MAIN = ("full_exact", "full_pta", "parity_exact", "parity_pta", "majority", "any1", "pymatching")
MC_DECODERS = ("full_exact", "full_pta", "parity_exact", "parity_pta", "majority", "any1", "pymatching")


def pymatching_flips(cc, lam: float, d: int, chunk: int = 1 << 20) -> np.ndarray:
    """Flip predicted by the existing reference decoder (PyMatching, PTA DEM of this state's circuit) for every
    detection history (all 2^(4(d-1)) keys)."""
    dec = reference_decoder(cc, lam)
    n_det = 4 * (d - 1)
    out = np.empty(1 << n_det, dtype=np.uint8)
    for a in range(0, 1 << n_det, chunk):
        keys = np.arange(a, min(a + chunk, 1 << n_det), dtype=np.int64)
        ev = ((keys[:, None] >> np.arange(n_det)) & 1).astype(np.uint8)
        f = Features(ev, keys, np.zeros(len(keys), np.int64), np.zeros(len(keys), np.uint8), "test", [], n_det, "relevant")
        out[a:a + len(keys)] = dec.predict(f)[0]
    return out


def run_task(d: int, lam: float, mc_shots: int) -> dict:
    t0 = time.perf_counter()
    code = f"bitflip_rep_d{d}"
    S, X, R = 1 << (d - 1), 1 << d, 3
    cc = {L: build_code(code, str(L), R) for L in (0, 1)}
    models = {(ch, h): bx.model_for(code, str(h), lam, ch) for ch in CHANNELS for h in (0, 1)}
    pm = {L: pymatching_flips(cc[L], lam, d) for L in (0, 1)}
    t_pm = time.perf_counter() - t0
    n_rec = bx.n_records(d, R)
    per_chunk = n_rec // S
    keep = {name: np.empty(n_rec, dtype=np.uint8) for name in ("full_exact", "full_pta", "parity_exact", "parity_pta")}
    par = bx._parity(np.arange(X), d)
    ones = sum((np.arange(X) >> i) & 1 for i in range(d))
    s1g, s2g, xg = np.meshgrid(np.arange(S), np.arange(S), np.arange(X), indexing="ij")
    ler: dict[str, float] = {}
    ties: dict[str, float] = {}
    disagree = {}
    total = {}

    def acc(dct, key, val):
        dct[key] = dct.get(key, 0.0) + float(val)

    gens = {k: bx.likelihood_chunks(m) for k, m in models.items()}
    for s0 in range(S):
        lik = {}
        for k, g in gens.items():
            s0_, arr = next(g)
            assert s0_ == s0
            lik[k] = arr
        dec = bx.decisions_chunk(lik, d)
        for name in keep:
            keep[name][s0 * per_chunk:(s0 + 1) * per_chunk] = dec[name].ravel()
        keys = bx.pymatching_keys([np.full_like(s1g, s0), s1g, s2g], xg, d)
        for L in (0, 1):
            dec[f"pymatching_{L}"] = (par[xg] ^ pm[L][keys]).astype(np.uint8)
        for ch in CHANNELS:
            for L in (0, 1):
                w = lik[(ch, L)]
                acc(total, f"{ch}|{L}", w.sum())
                for name in ("full_exact", "full_pta", "parity_exact", "parity_pta", "majority", "any1"):
                    acc(ler, f"{name}|{ch}|{L}", (w * bx.failure_weight(dec[name], L)).sum())
                    acc(ties, f"{name}|{ch}|{L}", (w * (dec[name] == 2)).sum())
                acc(ler, f"pymatching|{ch}|{L}", (w * bx.failure_weight(dec[f"pymatching_{L}"], L)).sum())
                for prior in CHANNELS:
                    o = dec[f"oracle_parity_{prior}_{L}"]
                    acc(ler, f"oracle_parity_{prior}|{ch}|{L}", (w * bx.failure_weight(o, L)).sum())
                    acc(ties, f"oracle_parity_{prior}|{ch}|{L}", (w * (o == 2)).sum())
                a, b = dec["full_exact"], dec["any1"]
                dis = np.where((a == 2) | (b == 2), 0.5, (a != b).astype(float))
                acc(disagree, f"full_exact_vs_any1|{ch}|{L}", (w * dis).sum())
    t_enum = time.perf_counter() - t0 - t_pm

    closed = {f"{dname}|{ch}|{L}": bx.closed_form_ler(code, str(L), lam, ch, dname)
              for dname in ("any1", "majority") for ch in CHANNELS for L in (0, 1)}

    # ---------------------------------------------------------------- Monte Carlo with exact MAP decisions
    mc, mc_bits = {}, {}
    for ch in CHANNELS:
        for L in (0, 1):
            rc = simulator.RunConfig(code, str(L), lam, ch, role="stage2_mc")
            fails = {n: [] for n in MC_DECODERS}
            n_shots = 0
            for b, seed, bits in classical.sample(rc, mc_shots, batch_size=1_000_000):
                rng = np.random.default_rng([seed, 1])                     # tie-breaking stream of this batch
                rec = bx.records_from_bits(cc[L], bits)
                x = rec % X
                syn, _ = cc[L].split(bits)
                w_s = 1 << np.arange(d - 1, dtype=np.int64)
                s_list = [(syn[:, r, :].astype(np.int64) * w_s).sum(1) for r in range(R)]
                est = {n: keep[n][rec] for n in keep}
                est["majority"] = (ones[x] > d // 2).astype(np.uint8)
                est["any1"] = (ones[x] > 0).astype(np.uint8)
                est["pymatching"] = (par[x] ^ pm[L][bx.pymatching_keys(s_list, x, d)]).astype(np.uint8)
                for n in MC_DECODERS:
                    e = est[n]
                    f = e != L
                    tie = e == 2
                    if tie.any():
                        f[tie] = rng.random(int(tie.sum())) < 0.5
                    fails[n].append(f)
                n_shots += bits.shape[0]
            for n in MC_DECODERS:
                fb = np.concatenate(fails[n])
                k = int(fb.sum())
                p_enum = ler[f"{n}|{ch}|{L}"]
                lo, hi = stats.wilson(k, n_shots)
                # agreement with the exact rate: two-sided exact binomial test
                p_agree = float(sps.binomtest(k, n_shots, min(max(p_enum, 1e-300), 1.0)).pvalue) if p_enum > 0 else (1.0 if k == 0 else 0.0)
                mc[f"{n}|{ch}|{L}"] = {"k": k, "n": n_shots, "rate": k / n_shots, "wilson95": [lo, hi],
                                       "enumerated": p_enum, "p_agree": p_agree}
                if n in ("full_exact", "full_pta", "parity_exact", "parity_pta"):
                    mc_bits[(n, ch, L)] = fb
    effects_mc = {}
    if d == 7:
        for fam in ("full", "parity"):
            for L in (0, 1):
                b = stats.channel_effect(mc_bits[(f"{fam}_pta", "pta", L)], mc_bits[(f"{fam}_pta", "exact", L)], seed=11)
                dd = stats.decoder_effect(mc_bits[(f"{fam}_pta", "exact", L)], mc_bits[(f"{fam}_exact", "exact", L)], seed=12)
                e = stats.log10_ratio_bootstrap(mc_bits[(f"{fam}_pta", "pta", L)], mc_bits[(f"{fam}_exact", "exact", L)],
                                                paired=False, seed=13)
                effects_mc[f"{fam}|{L}"] = {"B": b.as_dict(), "D": dd.as_dict(), "end_to_end": e.as_dict()}
    return {"d": d, "lam": lam, "code": code, "ler": ler, "ties": ties, "total_probability": total,
            "disagree": disagree, "closed_form": closed, "mc": mc, "mc_effects_d7": effects_mc, "mc_shots": mc_shots,
            "seconds": {"pymatching_tables": t_pm, "enumeration": t_enum, "total": time.perf_counter() - t0}}


def _task(args):
    d, lam, shots, out = args
    path = out / f"d{d}_lam{lam:g}.json"
    if path.exists():
        return json.loads(path.read_text())
    res = run_task(d, lam, shots)
    path.write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mc-shots-d7", type=int, default=10_000_000)
    ap.add_argument("--mc-shots", type=int, default=2_000_000)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [(d, lam, args.mc_shots_d7 if d == 7 else args.mc_shots, args.out) for d in (7, 5, 3) for lam in LAMS]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_task, tasks):
            print(f"d={res['d']} lam={res['lam']:g}: {res['seconds']['total']:.0f} s", flush=True)
    print("all tasks done; run scripts/stage2_report.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
