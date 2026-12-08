"""Stage 5: exact B of the bit-flip code for pattern preparations, and the level-0 / level-1 predictions.

    python scripts/stage5_patterns.py [--workers 6] [--list]

Pattern set (fixed in docs/decisions.md before any exact B of a new pattern was computed): d = 3, 5, 7; for every
h = 0..d the pattern with the smallest and the one with the largest number of domain walls w (one pattern when they
coincide, h = 0 and h = d):
    smallest w: 1^h 0^(d-h)  (w = 1; w = 0 for h = 0, d);
    largest w:  the minority value isolated at odd positions: h <= (d-1)/2 -> ones at 1, 3, ..., 2h-1 (w = 2h);
                h > (d-1)/2 -> zeros at 1, 3, ..., 2(d-h)-1 (w = 2(d-h)).
lambda: the six Stage 2 values. Per (d, pattern, lambda):
    exact rates of the fixed decoders (parity-feature MAP with the PTA prior; PyMatching with the PTA DEM of the
    pattern's circuit, first-round detectors relative to the known signs) under both channels (enumeration), their B;
    level 0 (src/predictor.level0_B) and level 1 (src/predictor.level1) for both decoders.
Results: results/processed/stage5/<d>_<pattern>_lam<lambda>.json (resumable), results/processed/stage5_patterns.csv.
PyMatching flip tables are cached in results/raw/stage5_pm/ keyed by a hash of the detector error model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import bitflip_exact as bx, predictor as pr  # noqa: E402
from src.codes import build_code  # noqa: E402
from src.codes.repetition import pattern_state  # noqa: E402

OUT = ROOT / "results" / "processed" / "stage5"
PM = ROOT / "results" / "raw" / "stage5_pm"
LAMS = (2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3)
DISTS = (3, 5, 7)


def pattern_set(d: int) -> list[dict]:
    out = []
    for h in range(d + 1):
        lo = tuple([1] * h + [0] * (d - h))
        if h <= (d - 1) // 2:
            hi = tuple(1 if (i % 2 == 1 and i <= 2 * h - 1) else 0 for i in range(d))
        else:
            hi = tuple(0 if (i % 2 == 1 and i <= 2 * (d - h) - 1) else 1 for i in range(d))
        assert sum(lo) == h and sum(hi) == h
        pats = [("min", lo)] + ([("max", hi)] if hi != lo else [])
        for kind, x in pats:
            out.append({"d": d, "h": h, "w": bx.domain_walls(x), "w_kind": kind if len(pats) == 2 else "only",
                        "pattern": pattern_state(x), "x": x})
    return out


def dem_key(d: int, state: str, lam: float) -> str:
    from src.decoders import MatchingDecoder
    dec = MatchingDecoder(build_code(f"bitflip_rep_d{d}", state, 3), lam)
    return hashlib.sha256(str(dec.dem).encode()).hexdigest()[:16]


def pm_path(d, lam, key):
    return PM / f"d{d}_lam{lam:g}_{key}.npz"


def make_pm(d, state, lam, key):
    p = pm_path(d, lam, key)
    if not p.exists():
        PM.mkdir(parents=True, exist_ok=True)
        t = bx.pymatching_flip_table(build_code(f"bitflip_rep_d{d}", state, 3), lam, d)
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(tmp, table=t, dem_key=np.array(key))
        tmp.replace(p)
    return str(p)


def lg(a, b):
    if a > 0 and b > 0:
        return math.log10(a / b)
    return math.inf if a > 0 else (-math.inf if b > 0 else math.nan)


def task(d, x, lam, key) -> dict:
    state = pattern_state(x)
    path = OUT / f"d{d}_{state}_lam{lam:g}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.perf_counter()
    with np.load(pm_path(d, lam, key)) as z:
        assert str(z["dem_key"]) == key
        pm = z["table"]
    r = bx.pattern_lers(d, lam, x, pm_table=pm, keep_decisions=True)
    t_enum = time.perf_counter() - t0
    L = r["L"]
    res = {"d": d, "pattern": state, "h": int(sum(x)), "w": bx.domain_walls(x), "lam": lam, "L": L,
           "total_probability": r["total_probability"], "level0_B": pr.level0_B(x)}
    for dec in ("parity_pta", "pymatching"):
        pe, pp = r["ler"][f"{dec}|exact"], r["ler"][f"{dec}|pta"]
        l1 = pr.level1(f"bitflip_rep_d{d}", state, lam, r["decisions"][dec], L)
        res[dec] = {"p_exact": pe, "p_pta": pp, "B": lg(pp, pe), "level1_B": l1["B"], "level1": l1}
    res["seconds"] = {"enumeration": t_enum, "total": time.perf_counter() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=float))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--list", action="store_true", help="print the pattern set and exit")
    args = ap.parse_args(argv)
    pats = [p for d in DISTS for p in pattern_set(d)]
    if args.list:
        for p in pats:
            print(p["d"], p["h"], p["w"], p["w_kind"], p["pattern"])
        print(len(pats), "patterns")
        return 0
    t0 = time.perf_counter()
    keys = {(p["d"], p["pattern"], lam): dem_key(p["d"], p["pattern"], lam) for p in pats for lam in LAMS}
    uniq = {}
    for (d, st, lam), k in keys.items():
        uniq.setdefault((d, lam, k), st)
    print(f"{len(uniq)} PyMatching tables ({sum(1 for (d, lam, k) in uniq if pm_path(d, lam, k).exists())} cached)", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(make_pm, *zip(*[(d, st, lam, k) for (d, lam, k), st in uniq.items()])))
    print(f"tables done ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    jobs = sorted(((p["d"], p["x"], lam, keys[(p["d"], p["pattern"], lam)]) for p in pats for lam in LAMS),
                  key=lambda j: -j[0])
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(task, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            print(f"[{i}/{len(jobs)}] d={r['d']} {r['pattern']} lam={r['lam']:g}: B={r['parity_pta']['B']:+.3f} "
                  f"L1={r['parity_pta']['level1_B']:+.3f} L0={r['level0_B']:+.3f} ({(time.perf_counter() - t0) / 60:.1f} min)",
                  flush=True)
    flat = []
    for r in rows:
        row = {k: r[k] for k in ("d", "pattern", "h", "w", "lam", "L", "level0_B")}
        for dec in ("parity_pta", "pymatching"):
            for k in ("p_exact", "p_pta", "B", "level1_B"):
                row[f"{dec}_{k}"] = r[dec][k]
            for ch in ("twirl", "exact"):
                row[f"{dec}_level1_{ch}_k"] = r[dec]["level1"][ch]["k"]
                row[f"{dec}_level1_{ch}_p"] = r[dec]["level1"][ch]["p"]
        flat.append(row)
    pd.DataFrame(flat).sort_values(["d", "h", "w", "lam"]).to_csv(ROOT / "results" / "processed" / "stage5_patterns.csv", index=False)
    print("wrote stage5_patterns.csv", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
