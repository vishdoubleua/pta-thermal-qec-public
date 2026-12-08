"""Stage 4 report: E7 (phase-flip T2/T1 sweep, P3) and E8 (data-only / ancilla-only noise, P5).

    python scripts/stage4_report.py

E7: B (PTA-trained table, as in the paper) of every (d, state, lambda, T2/T1) from the saved Aer runs (T2/T1 = 1.0 = E1),
the reset-approximation deviation at T2/T1 = 1.5, 2.0, and the P3 verdict per the rule logged on 2026-12-08: per series
(d, lambda, state), |B| strictly increasing in T2/T1 over the four values (point estimates, all B defined); holds / fails /
mixed over the testable series. 'Depends on T2/T1' (some pair with non-overlapping 95% intervals) is reported separately.
E8: Steane (Aer) B, D, B+D per (state, lambda, mode) next to all_ops (E1); bit-flip (classical, E8_bitflip.csv) and the
P5 verdict: bit-flip |1_L>, d = 3 and 5: data_only B < 0 and ancilla_only B > 0, each judged at every lambda with >= 30
failures (95% interval excluding zero on the predicted side); a part with no such lambda is 'not testable'.
Outputs: results/processed/E7_results.csv, E8_steane.csv, stage4_summary.json, stage4_report.md.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import e1_report as e1  # noqa: E402
import e2e3_report as e23  # noqa: E402
from src import runner  # noqa: E402

PROC = ROOT / "results" / "processed"
RATIOS = (0.5, 1.0, 1.5, 2.0)


def ci_of(e):
    return None if e is None or e.ci is None else [float(e.ci[0]), float(e.ci[1])]


def e7(settings):
    rows, series = [], []
    for code in ("phaseflip_rep_d3", "phaseflip_rep_d5"):
        for state in ("+", "-"):
            for lam in (1e-3, 4e-3):
                ser = {}
                for r in RATIOS:
                    res = e23.evaluate_setting(code, state, lam, r, "all_ops", settings)
                    if res is None:
                        raise RuntimeError(f"incomplete: {code} {state} {lam} {r}")
                    B, D = res["B"], res["D"]
                    row = {"code": code, "state": state, "lam": lam, "t2_over_t1": r, "B": B.estimate, "B_ci": ci_of(B),
                           "B_low_count": B.low_count, "D": D.estimate, "D_ci": ci_of(D), "headline": res["headline"]}
                    if "reset_vs_exact" in res:
                        rv = res["reset_vs_exact"]
                        row.update({"reset_dev": rv.estimate, "reset_dev_ci": ci_of(rv), "reset_dev_low_count": rv.low_count})
                    rows.append(row)
                    ser[r] = B
                vals = [ser[r].estimate for r in RATIOS]
                testable = all(v is not None for v in vals)
                holds = testable and all(abs(a) < abs(b) for a, b in zip(vals, vals[1:]))
                dep = [(a, b) for i, a in enumerate(RATIOS) for b in RATIOS[i + 1:]
                       if ser[a].ci is not None and ser[b].ci is not None and not e23.ci_overlap(ser[a], ser[b])]
                series.append({"code": code, "state": state, "lam": lam, "B": vals, "testable": testable,
                               "abs_B_strictly_increasing": holds if testable else None,
                               "non_overlapping_pairs": dep, "low_count_any": any(ser[r].low_count for r in RATIOS)})
    n_t = sum(s["testable"] for s in series)
    n_ok = sum(bool(s["abs_B_strictly_increasing"]) for s in series)
    verdict = "not testable" if n_t == 0 else ("holds" if n_ok == n_t else ("fails" if n_ok == 0 else "mixed"))
    return rows, series, {"verdict": verdict, "n_holds": n_ok, "n_testable": n_t, "n_series": len(series)}


def e8_steane(settings):
    rows = []
    for state in ("0", "1"):
        for lam in (4e-3, 8e-3):
            for mode in ("all_ops", "data_only", "ancilla_only"):
                ce, cp = e23.cfg("steane", state, lam, "exact", 1.0, mode), e23.cfg("steane", state, lam, "pta", 1.0, mode)
                if not (e23.is_complete(ce, settings) and e23.is_complete(cp, settings)):
                    raise RuntimeError(f"incomplete: steane {state} {lam} {mode}")
                r = e1.evaluate_pair(ce, cp, settings, seed=e23.seed_for("E8", "steane", state, lam, mode))
                rows.append({"state": state, "lam": lam, "noise_mode": mode, "B": r["B"].estimate, "B_ci": ci_of(r["B"]),
                             "B_low_count": r["B"].low_count, "D": r["D"].estimate, "D_ci": ci_of(r["D"]),
                             "p_pta_test_pta_table": r["sets"]["pta"]["pta_table"].p, "p_exact_test_pta_table": r["sets"]["exact"]["pta_table"].p,
                             "p_exact_test_exact_table": r["sets"]["exact"]["exact_table"].p})
    return rows


def p5():
    d = pd.read_csv(PROC / "E8_bitflip.csv", dtype={"state": str})
    out = {}
    for mode, sign in (("data_only", -1), ("ancilla_only", +1)):
        items = []
        for code in ("bitflip_rep_d3", "bitflip_rep_d5"):
            for lam in (4e-3, 8e-3):
                x = d[(d.code == code) & (d.state == "1") & ((d.lam - lam).abs() < 1e-12) & (d.noise_mode == mode)].iloc[0]
                judged = not bool(x.B_low_count) and not pd.isna(x.B)
                ok = None
                if judged:
                    ok = bool(x.B_hi < 0) if sign < 0 else bool(x.B_lo > 0)
                items.append({"code": code, "lam": lam, "B": None if pd.isna(x.B) else float(x.B),
                              "ci": None if pd.isna(x.B_lo) else [float(x.B_lo), float(x.B_hi)],
                              "flag": None if pd.isna(x.B_flag) else x.B_flag, "judged": judged, "ok": ok,
                              "failures_pta_test": int(x.k_pta_test_pta_table), "failures_exact_test": int(x.k_exact_test_pta_table),
                              "shots": [int(x.n_pta_test), int(x.n_exact_test)]})
        judged = [i for i in items if i["judged"]]
        v = "not testable" if not judged else ("holds" if all(i["ok"] for i in judged) else
                                               ("fails" if not any(i["ok"] for i in judged) else "mixed"))
        out[mode] = {"verdict": v, "items": items, "n_judged": len(judged)}
    return out


def f3(v):
    return "undef." if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.3f}"


def cis(c):
    return "" if not c else f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def main() -> int:
    settings = runner.Settings.from_common()
    rows7, series7, v3 = e7(settings)
    pd.DataFrame(rows7).to_csv(PROC / "E7_results.csv", index=False)
    rows8 = e8_steane(settings)
    pd.DataFrame(rows8).to_csv(PROC / "E8_steane.csv", index=False)
    v5 = p5()
    ex = pd.read_csv(PROC / "E8_bitflip_exact.csv", dtype={"state": str})
    summary = {"P3": {**v3, "series": series7}, "P5": v5}
    (PROC / "stage4_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    L = ["# Stage 4: E7 (phase-flip T2/T1 sweep) and E8 (data-only / ancilla-only noise)", "",
         "Aer runs with the existing runner and settings (per-state lookup tables; B uses the PTA-trained table on both test "
         "sets, as in the paper). E7 at T2/T1 = 1.0 = E1. Rules: docs/decisions.md (2026-12-08). * = fewer than 30 failures in a rate.", "",
         f"## E7 and P3: {v3['verdict'].upper()} ({v3['n_holds']} of {v3['n_testable']} testable series)", "",
         "| d | state | λ | B at T2/T1 = 0.5 | 1.0 | 1.5 | 2.0 | |B| strictly increasing | pairs with non-overlapping CIs |",
         "|---|---|---|---|---|---|---|---|---|"]
    byk = {(r["code"], r["state"], r["lam"], r["t2_over_t1"]): r for r in rows7}
    for s in series7:
        cells = []
        for r in RATIOS:
            x = byk[(s["code"], s["state"], s["lam"], r)]
            cells.append(f"{f3(x['B'])}{'*' if x['B_low_count'] else ''} {cis(x['B_ci'])}")
        L.append(f"| {s['code'][-1]} | {s['state']} | {s['lam']:g} | " + " | ".join(cells) +
                 f" | {'n/t' if s['abs_B_strictly_increasing'] is None else ('yes' if s['abs_B_strictly_increasing'] else 'no')} | "
                 + (", ".join(f"{a:g}-{b:g}" for a, b in s["non_overlapping_pairs"]) or "none") + " |")
    L += ["", "Reset approximation, log10(p_reset / p_exact) with the PTA-trained table:", "",
          "| d | state | λ | T2/T1 = 1.5 | T2/T1 = 2.0 |", "|---|---|---|---|---|"]
    for s in series7:
        c = []
        for r in (1.5, 2.0):
            x = byk[(s["code"], s["state"], s["lam"], r)]
            c.append(f"{f3(x.get('reset_dev'))}{'*' if x.get('reset_dev_low_count') else ''} {cis(x.get('reset_dev_ci'))}")
        L.append(f"| {s['code'][-1]} | {s['state']} | {s['lam']:g} | " + " | ".join(c) + " |")
    L += ["", "## E8, Steane (Aer)", "", "| state | λ | mode | B | D | p[PTA test, PTA tbl] | p[exact test, PTA tbl] | p[exact test, exact tbl] |",
          "|---|---|---|---|---|---|---|---|"]
    for x in rows8:
        L.append(f"| {x['state']} | {x['lam']:g} | {x['noise_mode']} | {f3(x['B'])}{'*' if x['B_low_count'] else ''} {cis(x['B_ci'])} | "
                 f"{f3(x['D'])} {cis(x['D_ci'])} | {x['p_pta_test_pta_table']:.3e} | {x['p_exact_test_pta_table']:.3e} | {x['p_exact_test_exact_table']:.3e} |")
    L += ["", "## E8, bit-flip (classical simulator, same pipeline) and P5", ""]
    for mode in ("data_only", "ancilla_only"):
        v = v5[mode]
        L += [f"### {mode}: {v['verdict'].upper()} ({v['n_judged']} judged)", "",
              "| d | λ | B (\\|1_L>) | 95% CI | failures PTA / exact test (PTA table) | judged | on the predicted side |", "|---|---|---|---|---|---|---|"]
        for i in v["items"]:
            L.append(f"| {i['code'][-1]} | {i['lam']:g} | {f3(i['B'])} | {cis(i['ci'])} | {i['failures_pta_test']} / {i['failures_exact_test']} | "
                     f"{'yes' if i['judged'] else 'no'} | {'' if i['ok'] is None else ('yes' if i['ok'] else 'no')} |")
        L.append("")
    L += ["Exact enumeration (classical model, uniform-prior MAP decoders, PTA prior for B; not part of the verdict), |1_L>:", "",
          "| d | λ | mode | family | B | D | B + D |", "|---|---|---|---|---|---|---|"]
    for x in ex[ex.state == "1"].itertuples():
        L.append(f"| {x.code[-1]} | {x.lam:g} | {x.noise_mode} | {x.family} | {f3(x.B)} | {f3(x.D)} | {f3(x.B_plus_D)} |")
    (PROC / "stage4_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps({"P3": v3, "P5": {m: v5[m]["verdict"] for m in v5}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
