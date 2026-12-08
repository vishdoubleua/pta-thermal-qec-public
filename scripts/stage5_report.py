"""Stage 5 report: P8-P10 verdicts per the rules logged in docs/decisions.md (Stage 5 entry, commit f470ec1), the
predicted-vs-exact B table, a draft figure, the PyMatching check (same rules, not a verdict) and the secondary
phase-flip / Steane comparison.

    python scripts/stage5_report.py

Inputs: results/processed/stage5_patterns.csv, stage5_secondary.csv (optional).
Outputs: results/processed/stage5_summary.json, stage5_report.md, figures/stage5_predicted_vs_exact.pdf (draft).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC = ROOT / "results" / "processed"
FIG = ROOT / "figures" / "stage5_predicted_vs_exact.pdf"
KNOWN = {"p" + "0" * d for d in (3, 5, 7)} | {"p" + "1" * d for d in (3, 5, 7)}      # = existing |0_L>, |1_L>


def tol(B):
    return max(0.1, 0.2 * abs(B))


def err(pred, B):
    return abs(pred - B) if math.isfinite(pred) else math.inf


def per_config(df: pd.DataFrame, dec: str) -> pd.DataFrame:
    rows = []
    for (d, pat), g in df.groupby(["d", "pattern"], sort=False):
        pe, B = g[f"{dec}_p_exact"], g[f"{dec}_B"]
        el = g[(pe > 0) & (pe < 0.1) & np.isfinite(B)]
        e1 = [err(a, b) for a, b in zip(el[f"{dec}_level1_B"], el[f"{dec}_B"])]
        e0 = [err(a, b) for a, b in zip(el.level0_B, el[f"{dec}_B"])]
        agree = all(e <= tol(b) for e, b in zip(e1, el[f"{dec}_B"])) if len(el) else None
        m1 = float(np.mean(e1)) if len(el) else None
        m0 = float(np.mean(e0)) if len(el) else None
        win = None if not len(el) else (m1 < m0 if math.isfinite(m1) else False)
        rows.append({"d": d, "pattern": pat, "h": int(g.h.iloc[0]), "w": int(g.w.iloc[0]), "known": pat in KNOWN,
                     "n_eligible": len(el), "eligible_lams": [float(x) for x in el.lam], "agree_P8": agree,
                     "max_err_level1": max(e1) if e1 else None, "mean_err_level1": m1, "mean_err_level0": m0,
                     "level1_beats_level0": win})
    return pd.DataFrame(rows)


def verdict80(series) -> dict:
    s = [bool(x) for x in series if x is not None]
    n, k = len(s), sum(s)
    return {"n_testable": n, "n_yes": k, "fraction": (k / n) if n else None,
            "verdict": "not testable" if n == 0 else ("holds" if k >= 0.8 * n else "fails")}


def p10(df: pd.DataFrame, dec: str) -> tuple[list, dict]:
    pairs = []
    for d in sorted(df.d.unique()):
        for h in range(1, d):
            g = df[(df.d == d) & (df.h == h)]
            wmin, wmax = g.w.min(), g.w.max()
            lo, hi = g[g.w == wmin], g[g.w == wmax]
            pts = []
            for lam in sorted(g.lam.unique()):
                a, b = lo[lo.lam == lam].iloc[0], hi[hi.lam == lam].iloc[0]
                ok = all(0 < x[f"{dec}_p_exact"] < 0.1 and math.isfinite(x[f"{dec}_B"]) for x in (a, b))
                if ok:
                    pts.append({"lam": float(lam), "B_min_w": float(a[f"{dec}_B"]), "B_max_w": float(b[f"{dec}_B"]),
                                "lower": bool(b[f"{dec}_B"] < a[f"{dec}_B"])})
            holds = None if not pts else all(p["lower"] for p in pts)
            pairs.append({"d": int(d), "h": h, "pattern_min_w": lo.pattern.iloc[0], "w_min": int(wmin),
                          "pattern_max_w": hi.pattern.iloc[0], "w_max": int(wmax), "points": pts, "holds": holds})
    t = [p for p in pairs if p["holds"] is not None]
    k = sum(p["holds"] for p in t)
    v = "not testable" if not t else ("holds" if k == len(t) else ("fails" if k == 0 else "mixed"))
    return pairs, {"verdict": v, "n_holds": k, "n_testable": len(t), "n_pairs": len(pairs)}


def figure(df: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    sys.path.insert(0, str(ROOT / "analysis"))
    import e1_figures as ef
    ef._style()
    dec = "parity_pta"
    el = df[(df[f"{dec}_p_exact"] > 0) & (df[f"{dec}_p_exact"] < 0.1) & np.isfinite(df[f"{dec}_B"])]
    fig, ax = plt.subplots(figsize=(ef.WIDTH_IN, 3.1))
    allv = list(el[f"{dec}_B"]) + [v for v in el[f"{dec}_level1_B"] if math.isfinite(v)] + \
        [v for v in el.level0_B if math.isfinite(v)]
    lo, hi = min(allv) - 0.15, max(allv) + 0.15
    xs = np.linspace(lo, hi, 200)
    band = np.maximum(0.1, 0.2 * np.abs(xs))
    ax.fill_between(xs, xs - band, xs + band, color=ef.GRID, alpha=0.6, lw=0)
    ax.plot(xs, xs, color=ef.SECONDARY, lw=0.7)
    n_inf0 = 0
    for i, d in enumerate((3, 5, 7)):
        g = el[el.d == d]
        c = ef.COLORS[i]
        f1 = np.isfinite(g[f"{dec}_level1_B"])
        ax.plot(g[f"{dec}_B"][f1], g[f"{dec}_level1_B"][f1], ls="none", marker="o", ms=3.4, mfc=c, mec="white", mew=0.4)
        f0 = np.isfinite(g.level0_B)
        n_inf0 += int((~f0).sum())
        ax.plot(g[f"{dec}_B"][f0], g.level0_B[f0], ls="none", marker="s", ms=3.4, mfc="white", mec=c, mew=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("exact $B$ (enumeration)")
    ax.set_ylabel("predicted $B$")
    ax.grid(True)
    h = [Line2D([], [], ls="none", marker="o", ms=4, mfc=ef.COLORS[i], mec=ef.COLORS[i]) for i in range(3)]
    h += [Line2D([], [], ls="none", marker="o", ms=4, mfc=ef.SECONDARY, mec=ef.SECONDARY),
          Line2D([], [], ls="none", marker="s", ms=4, mfc="white", mec=ef.SECONDARY)]
    ax.legend(h, ["d = 3", "d = 5", "d = 7", "level 1", "level 0"], loc="upper left", frameon=False, ncol=2,
              handletextpad=0.3, columnspacing=0.8)
    ax.set_title(f"Draft: parity-feature MAP; level 0 undefined at {n_inf0} points", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def f3(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "undef."
    return "+inf" if v == math.inf else ("-inf" if v == -math.inf else f"{v:+.3f}")


def main() -> int:
    df = pd.read_csv(PROC / "stage5_patterns.csv")
    summary, L = {}, ["# Stage 5: population-based predictor of B (bit-flip pattern preparations)", "",
                      "Exact enumeration, 3 rounds, all operations, T2/T1 = 1. Rules and pattern set: docs/decisions.md "
                      "(Stage 5 entry, commit f470ec1, logged before any new exact B). Verdicts use the parity-feature MAP "
                      "with the PTA prior; PyMatching is a check with the same rules. Eligible = exact LER in (0, 0.1). "
                      "'known' = h = 0 or h = d (the existing |0_L>, |1_L>, exact B known beforehand).", ""]
    for dec in ("parity_pta", "pymatching"):
        pc = per_config(df, dec)
        v8, v9 = verdict80(pc.agree_P8), verdict80(pc.level1_beats_level0)
        new = pc[~pc.known]
        v8n, v9n = verdict80(new.agree_P8), verdict80(new.level1_beats_level0)
        pairs, v10 = p10(df, dec)
        summary[dec] = {"P8": v8, "P9": v9, "P8_new_patterns_only": v8n, "P9_new_patterns_only": v9n, "P10": v10,
                        "P10_pairs": pairs, "configs": json.loads(pc.to_json(orient="records"))}
        tag = "VERDICTS" if dec == "parity_pta" else "CHECK (PyMatching, not a verdict)"
        L += [f"## {tag}: {dec}", "",
              f"- P8: **{v8['verdict'].upper()}**: {v8['n_yes']} of {v8['n_testable']} testable configurations agree "
              f"({100 * (v8['fraction'] or 0):.0f}%; 24 new patterns only: {v8n['n_yes']} of {v8n['n_testable']})",
              f"- P9: **{v9['verdict'].upper()}**: level 1 beats level 0 in {v9['n_yes']} of {v9['n_testable']} "
              f"({100 * (v9['fraction'] or 0):.0f}%; new only: {v9n['n_yes']} of {v9n['n_testable']})",
              f"- P10: **{v10['verdict'].upper()}**: B(max w) < B(min w) in {v10['n_holds']} of {v10['n_testable']} testable pairs", "",
              "| d | pattern | h | w | known | eligible λ | max \\|B1 − B\\| | P8 agree | mean err L1 | mean err L0 | L1 beats L0 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in pc.itertuples():
            L.append(f"| {r.d} | {r.pattern[1:]} | {r.h} | {r.w} | {'yes' if r.known else ''} | {r.n_eligible} | "
                     f"{f3(r.max_err_level1)} | {'' if r.agree_P8 is None else ('yes' if r.agree_P8 else 'no')} | "
                     f"{f3(r.mean_err_level1)} | {f3(r.mean_err_level0)} | "
                     f"{'' if r.level1_beats_level0 is None else ('yes' if r.level1_beats_level0 else 'no')} |")
        L += ["", "P10 pairs (B at the λ eligible for both patterns):", "",
              "| d | h | min-w pattern | max-w pattern | λ: B(min w) → B(max w) | holds |", "|---|---|---|---|---|---|"]
        for p in pairs:
            pts = "; ".join(f"{x['lam']:g}: {x['B_min_w']:+.3f} → {x['B_max_w']:+.3f}" for x in p["points"]) or "none"
            L.append(f"| {p['d']} | {p['h']} | {p['pattern_min_w'][1:]} (w={p['w_min']}) | {p['pattern_max_w'][1:]} (w={p['w_max']}) | "
                     f"{pts} | {'n/t' if p['holds'] is None else ('yes' if p['holds'] else 'no')} |")
        L.append("")
    L += ["## Predicted vs exact B (parity-feature MAP; every pattern and λ)", "",
          "| d | pattern | h | w | λ | p_exact | p_PTA | B exact | B level 1 | k twirl / exact | B level 0 | PyMatching B | PyMatching L1 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        kt, ke = r.parity_pta_level1_twirl_k, r.parity_pta_level1_exact_k
        ks = f"{'' if pd.isna(kt) else int(kt)} / {'—' if pd.isna(ke) else int(ke)}"
        L.append(f"| {r.d} | {r.pattern[1:]} | {r.h} | {r.w} | {r.lam:g} | {r.parity_pta_p_exact:.3e} | {r.parity_pta_p_pta:.3e} | "
                 f"{f3(r.parity_pta_B)} | {f3(r.parity_pta_level1_B)} | {ks} | {f3(r.level0_B)} | {f3(r.pymatching_B)} | "
                 f"{f3(r.pymatching_level1_B)} |")
    sec = PROC / "stage5_secondary.csv"
    if sec.exists():
        s = pd.read_csv(sec, dtype={"state": str})
        summary["secondary"] = json.loads(s.to_json(orient="records"))
        L += ["", "## SECONDARY (out of sample, no adjustments): level 1, reduced-state rule, phase-flip and Steane", "",
              "Failing sets with the reference decoder (PyMatching / textbook Hamming). Agreement with the P8 tolerance and "
              "with the 95% interval, only where the measured rates have >= 30 failures. Not a verdict.", "",
              "| exp | code | state | λ | T2/T1 | B1 | k tw/ex | B reference (95% CI) | tol | in CI | B PTA table (95% CI) | tol | in CI |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        yn = lambda v: "" if pd.isna(v) or v is None else ("yes" if v in (True, "True") else "no")  # noqa: E731
        for r in s.sort_values(["code", "state", "t2_over_t1", "lam"]).itertuples():
            bref = "" if pd.isna(r.B_reference) else f"{r.B_reference:+.3f}{'*' if r.B_reference_low_count in (True, 'True') else ''} [{r.B_reference_lo:+.2f}, {r.B_reference_hi:+.2f}]"
            btab = "" if pd.isna(r.B) else f"{r.B:+.3f}{'*' if r.B_low_count in (True, 'True') else ''}" + ("" if pd.isna(r.B_lo) else f" [{r.B_lo:+.2f}, {r.B_hi:+.2f}]")
            kk = f"{'' if pd.isna(r.k_twirl) else int(r.k_twirl)}/{'' if pd.isna(r.k_exact) else int(r.k_exact)}"
            L.append(f"| {r.experiment} | {r.code} | {r.state} | {r.lam:g} | {r.t2_over_t1:g} | {f3(r.B1)} | {kk} | {bref} | "
                     f"{yn(r.B_reference_tol_ok)} | {yn(r.B_reference_in_ci)} | {btab} | {yn(r.B_tol_ok)} | {yn(r.B_in_ci)} |")
        for col in ("B_reference", "B"):
            t = s[f"{col}_tol_ok"].dropna()
            c = s[f"{col}_in_ci"].dropna()
            summary.setdefault("secondary_counts", {})[col] = {
                "within_tolerance": int((t.astype(str) == "True").sum()), "n_tol": int(len(t)),
                "in_ci": int((c.astype(str) == "True").sum()), "n_ci": int(len(c))}
        L += ["", "Counts: " + "; ".join(f"{k}: within tolerance {v['within_tolerance']}/{v['n_tol']}, in 95% CI {v['in_ci']}/{v['n_ci']}"
                                          for k, v in summary["secondary_counts"].items())]
    figure(df, FIG)
    (PROC / "stage5_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    (PROC / "stage5_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps({dec: {k: summary[dec][k]["verdict"] for k in ("P8", "P9", "P10")} for dec in ("parity_pta", "pymatching")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
