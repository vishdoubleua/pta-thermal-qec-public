"""Stage 5 validation: pattern preparations of the bit-flip code, Aer vs the exact enumerated record distribution.

    python scripts/stage5_aer_validation.py

d = 3, every pattern x in {0,1}^3, exact channel and PTA, lambda = 0.02 (large, so that many records are populated),
3 rounds, all operations. Per (x, channel): N Aer shots of the scheduled noisy circuit (fixed seed), records mapped to the
record index, and a chi-square goodness-of-fit test against the enumerated probabilities of src/bitflip_exact (records
with expected count < 5 pooled into one bin). Gate: every p-value > 0.01 / (number of tests) (Bonferroni).
Output: results/processed/stage5_aer_validation.json.
"""
from __future__ import annotations

import itertools
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import stats as sps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import bitflip_exact as bx, scheduler, simulator  # noqa: E402
from src.codes import build_code  # noqa: E402
from src.codes.repetition import pattern_state  # noqa: E402

D, LAM, SHOTS, ROUNDS = 3, 0.02, 40_000, 3


def gof(cc, model, bits) -> dict:
    p = bx.all_likelihoods(model)
    rec = bx.records_from_bits(cc, bits)
    obs = np.bincount(rec, minlength=p.size).astype(float)
    exp = p * len(rec)
    keep = exp >= 5
    o = np.append(obs[keep], obs[~keep].sum())
    e = np.append(exp[keep], exp[~keep].sum())
    if e[-1] == 0:
        o, e = o[:-1], e[:-1]
    stat = float(((o - e) ** 2 / e).sum())
    dof = len(o) - 1
    # one bin (a deterministic record, e.g. pattern 000 under the exact channel): pass iff every shot is in it
    pval = float(sps.chi2.sf(stat, dof)) if dof > 0 else (1.0 if np.array_equal(o, e) else 0.0)
    return {"chi2": stat, "dof": dof, "p": pval, "bins": int(len(o)),
            "pooled_observed": float(obs[~keep].sum()), "pooled_expected": float(exp[~keep].sum()),
            "total_probability": float(p.sum())}


def check(x, channel, shots=SHOTS, lam=LAM, rounds=ROUNDS) -> dict:
    state = pattern_state(x)
    cc = build_code(f"bitflip_rep_d{len(x)}", state, rounds)
    nc = scheduler.build_noisy_circuit(cc, lam, channel, "all_ops")
    seed = zlib.crc32(repr(("stage5-aer", state, channel, lam)).encode()) % (2 ** 31)
    bits = simulator.simulate(nc, shots, seed=seed)
    model = bx.model_for(cc.name, state, lam, channel, rounds=rounds)
    return {"pattern": state, "channel": channel, "lam": lam, "shots": shots, "seed": seed, **gof(cc, model, bits)}


def main() -> int:
    rows = [check(x, ch) for x in itertools.product((0, 1), repeat=D) for ch in ("exact", "pta")]
    thr = 0.01 / len(rows)
    out = {"threshold_bonferroni": thr, "min_p": min(r["p"] for r in rows), "pass": all(r["p"] > thr for r in rows),
           "rows": rows}
    (ROOT / "results" / "processed" / "stage5_aer_validation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in rows:
        print(f"{r['pattern']} {r['channel']:5s} chi2={r['chi2']:.1f} dof={r['dof']} p={r['p']:.3f}")
    print("PASS" if out["pass"] else "FAIL", f"min p = {out['min_p']:.3g}, threshold {thr:.3g}")
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
