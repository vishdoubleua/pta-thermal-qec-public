"""Stage 5, secondary (out of sample, clearly labelled, no adjustments): level 1 with the reduced-state rule
(src/predictor_ext.py) on the existing phase-flip and Steane configurations.

    python scripts/stage5_secondary.py

Configurations: every phase-flip and Steane all_ops pair of results/processed/stage3_pairs.csv (E1-E3; measured B of the
reference decoder and of the PTA-trained table) and the E7 T2/T1 values != 1 (results/processed/E7_results.csv; measured
B of the PTA-trained table only). Agreement is reported with the P8 tolerance max(0.1, 0.2 |B|) and with the 95% interval,
for measured values with >= 30 failures in each rate; nothing here is a verdict.
Output: results/processed/stage5_secondary.csv.
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import predictor_ext as px  # noqa: E402

PROC = ROOT / "results" / "processed"


def configs() -> pd.DataFrame:
    s3 = pd.read_csv(PROC / "stage3_pairs.csv", dtype={"state": str})
    s3 = s3[s3.code.str.startswith(("phaseflip", "steane")) & (s3.noise_mode == "all_ops")]
    a = s3[["experiment", "code", "state", "lam", "t2_over_t1", "B", "B_lo", "B_hi", "B_low_count",
            "B_reference", "B_reference_lo", "B_reference_hi", "B_reference_low_count"]].copy()
    e7 = pd.read_csv(PROC / "E7_results.csv", dtype={"state": str})
    e7 = e7[(e7.t2_over_t1 - 1.0).abs() > 1e-12].copy()
    ci = e7.B_ci.apply(lambda c: json.loads(c) if isinstance(c, str) else None)
    b = pd.DataFrame({"experiment": "E7", "code": e7.code, "state": e7.state, "lam": e7.lam, "t2_over_t1": e7.t2_over_t1,
                      "B": e7.B, "B_lo": ci.apply(lambda c: c[0] if c else math.nan),
                      "B_hi": ci.apply(lambda c: c[1] if c else math.nan), "B_low_count": e7.B_low_count})
    out = pd.concat([a, b], ignore_index=True)
    return out.drop_duplicates(["code", "state", "lam", "t2_over_t1"]).reset_index(drop=True)


def one(args):
    code, state, lam, r = args
    return px.level1_ext(code, state, lam, r)


def main() -> int:
    cf = configs()
    jobs = list(zip(cf.code, cf.state, cf.lam, cf.t2_over_t1))
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(one, jobs))
    rows = []
    for (_, c), r in zip(cf.iterrows(), res):
        row = c.to_dict()
        row.update({"B1": r["B1"], "undefined": r["undefined"], "n_Z_relevant": r["kinds"]["Z"],
                    "n_X_relevant": r["kinds"]["X"], "n_irrelevant": r["kinds"]["none"], "n_mixed": r["kinds"]["mixed"],
                    "k_twirl": r.get("twirl", {}).get("k"), "k_exact": r.get("exact", {}).get("k"),
                    "p1_twirl": r.get("twirl", {}).get("p"), "p1_exact": r.get("exact", {}).get("p")})
        for col, lo, hi, low in (("B_reference", "B_reference_lo", "B_reference_hi", "B_reference_low_count"),
                                 ("B", "B_lo", "B_hi", "B_low_count")):
            m = row.get(col)
            ok = m is not None and not pd.isna(m) and not bool(row.get(low)) and math.isfinite(r["B1"])
            row[f"{col}_tol_ok"] = (abs(r["B1"] - m) <= max(0.1, 0.2 * abs(m))) if ok else None
            row[f"{col}_in_ci"] = (row[lo] <= r["B1"] <= row[hi]) if ok and not pd.isna(row.get(lo)) else None
        rows.append(row)
        print(f"{c.code} |{c.state}> lam={c.lam:g} T2/T1={c.t2_over_t1:g}: B1={r['B1']:+.3f}  B_ref={row.get('B_reference')}  "
              f"B_tbl={row['B']}", flush=True)
    pd.DataFrame(rows).to_csv(PROC / "stage5_secondary.csv", index=False)
    print("wrote stage5_secondary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
