"""Stage 2 report: exact decoders for the bit-flip code, the 2x2 tables, effects, and the P1, P2, P4 verdicts.

    python scripts/stage2_report.py

Reads results/processed/stage2/*.json (scripts/stage2_exact_decoders.py), E1_summary.csv, results/raw/runs.csv and the
saved E2 bit-flip batches (decoded again, nothing simulated). Writes stage2_rates.csv, stage2_effects.csv,
stage2_summary.json and stage2_report.md in results/processed/.

Verdict rules: docs/decisions.md, entries of 2026-12-08 (P1-P5 and the slope-fit addition).
  P1  (a) the exact MAP decoder (full record, uniform prior) agrees with 'any data qubit reads 1' on >= 99.9 % of shots,
          for every configuration (probability of agreement under the exact channel, exact by enumeration);
      (b) log-log slope of its |1_L> rate under the exact channel is 'about d': within 0.5 of d and closer to d than to
          (d+1)/2; (c) slope of the PTA-optimal decoder's |1_L> rate under PTA noise is 'about (d+1)/2' (same rule).
          Fits use the lambda values where the rate is below 0.1 and is exact (enumeration) or has >= 30 failures.
  P2  end-to-end bias log10(p[PTA noise, PTA-optimal] / p[exact noise, exact-optimal]) > 0 at every lambda (exact values;
      no interval needed), and it grows with d (d=5 > d=3 and d=7 > d=5 at every lambda); mixed if it holds at some
      lambda only. Judged for |1_L> and for the state average (|0_L> under the exact channel has rate 0 exactly, so its
      ratio is undefined).
  P4  holds if the classical model is identical for every T2/T1 (all likelihoods equal) and the existing Aer E2 bit-flip
      series have pairwise overlapping B intervals across T2/T1.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import bitflip_exact as bx  # noqa: E402
from src import runner  # noqa: E402

PROC = ROOT / "results" / "processed"
LAMS = (2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3)
DISTS = (3, 5, 7)
DECODERS = ("full_exact", "full_pta", "parity_exact", "parity_pta", "majority", "any1", "pymatching",
            "oracle_parity_exact", "oracle_parity_pta")


def load():
    res = {}
    for d in DISTS:
        for lam in LAMS:
            p = PROC / "stage2" / f"d{d}_lam{lam:g}.json"
            if not p.exists():
                raise FileNotFoundError(p)
            res[(d, lam)] = json.loads(p.read_text())
    return res


def lg(a, b):
    return math.log10(a / b) if a > 0 and b > 0 else None


def rates(r, name, test, state):
    if state == "avg":
        return 0.5 * (r["ler"][f"{name}|{test}|0"] + r["ler"][f"{name}|{test}|1"])
    return r["ler"][f"{name}|{test}|{state}"]


def effects(r, fam, state):
    """2x2 table and B, D, B+D for decoder family 'full' or 'parity' (exact values)."""
    p = {(t, pr): rates(r, f"{fam}_{pr}", t, state) for t in ("pta", "exact") for pr in ("pta", "exact")}
    B = lg(p[("pta", "pta")], p[("exact", "pta")])
    D = lg(p[("exact", "pta")], p[("exact", "exact")])
    E = lg(p[("pta", "pta")], p[("exact", "exact")])
    return p, B, D, E


def slope_rule(value, target, other):
    return abs(value - target) <= 0.5 and abs(value - target) < abs(value - other)


def p4_aer():
    """B of the saved E2 bit-flip d=5 series (PTA-trained table), recomputed from the saved batches, and pairwise
    interval overlap across T2/T1 for every (state, lambda) with B defined."""
    import e1_report as e1
    import e2e3_report as e23
    settings = runner.Settings.from_common()
    out = []
    for state in ("0", "1"):
        for lam in e23.LAMS:
            series = {}
            for ratio in e23.RATIOS:
                ce, cp = e23.cfg("bitflip_rep_d5", state, lam, "exact", ratio), e23.cfg("bitflip_rep_d5", state, lam, "pta", ratio)
                if not (e23.is_complete(ce, settings) and e23.is_complete(cp, settings)):
                    continue
                rr = e1.evaluate_pair(ce, cp, settings, seed=e23.seed_for("bitflip_rep_d5", state, lam, ratio, "all_ops"))
                series[ratio] = rr["B"]
            defined = {k: v for k, v in series.items() if v.estimate is not None and v.ci is not None}
            ks = sorted(defined)
            overlaps = [(a, b, e23.ci_overlap(defined[a], defined[b])) for i, a in enumerate(ks) for b in ks[i + 1:]]
            out.append({"state": state, "lam": lam,
                        "B": {str(k): (None if v.estimate is None else [v.estimate, list(v.ci) if v.ci else None]) for k, v in series.items()},
                        "pairs": [[a, b, ok] for a, b, ok in overlaps],
                        "all_overlap": (all(ok for *_, ok in overlaps) if overlaps else None)})
    return out


def p4_models():
    """Exact equality of the classical models (round matrices and readout matrix) across T2/T1."""
    worst = 0.0
    for d in DISTS:
        for lam in LAMS:
            for ch in ("exact", "pta"):
                for h in ("0", "1"):
                    ref = bx.model_for(f"bitflip_rep_d{d}", h, lam, ch, t2_over_t1=1.0)
                    for r in (0.5, 1.5, 2.0):
                        m = bx.model_for(f"bitflip_rep_d{d}", h, lam, ch, t2_over_t1=r)
                        for a, b in zip(ref.T + [ref.F], m.T + [m.F]):
                            worst = max(worst, float(np.abs(a - b).max()))
    return worst


def fmt(v, nd=3):
    if v is None:
        return "undef."
    return f"{v:+.{nd}f}"


def sci(v):
    return "0" if v == 0 else f"{v:.3e}"


def main() -> int:
    res = load()
    # ------------------------------------------------------------------ rates table
    rows = []
    for (d, lam), r in res.items():
        for name in DECODERS:
            for test in ("exact", "pta"):
                for L in (0, 1):
                    key = f"{name}|{test}|{L}"
                    mc = r["mc"].get(key)
                    cf = r["closed_form"].get(key)
                    rows.append({"d": d, "lam": lam, "decoder": name, "oracle": name.startswith("oracle"), "test_channel": test,
                                 "state": L, "ler_exact_enumeration": r["ler"][key], "tie_probability": r["ties"].get(key, 0.0),
                                 "closed_form": "" if cf is None else cf,
                                 "mc_failures": "" if mc is None else mc["k"], "mc_shots": "" if mc is None else mc["n"],
                                 "mc_rate": "" if mc is None else mc["rate"],
                                 "mc_wilson_lo": "" if mc is None else mc["wilson95"][0],
                                 "mc_wilson_hi": "" if mc is None else mc["wilson95"][1],
                                 "mc_vs_enumeration_p": "" if mc is None else mc["p_agree"]})
    pd.DataFrame(rows).to_csv(PROC / "stage2_rates.csv", index=False)
    # ------------------------------------------------------------------ checks: enumeration vs closed form and MC
    cf_dev = max(abs(r["ler"][k] - v) / max(v, 1e-300) for r in res.values() for k, v in r["closed_form"].items() if v > 0)
    tot_dev = max(abs(v - 1) for r in res.values() for v in r["total_probability"].values())
    mc_p = [m["p_agree"] for r in res.values() for m in r["mc"].values()]
    n_mc = len(mc_p)
    mc_min = min(mc_p)
    mc_below = sum(p < 0.05 for p in mc_p)
    # ------------------------------------------------------------------ effects
    eff_rows = []
    for (d, lam), r in sorted(res.items()):
        for fam in ("full", "parity"):
            for st in ("1", "0", "avg"):
                p, B, D, E = effects(r, fam, st)
                eff_rows.append({"d": d, "lam": lam, "family": fam, "state": st,
                                 "p_pta_test_pta_prior": p[("pta", "pta")], "p_pta_test_exact_prior": p[("pta", "exact")],
                                 "p_exact_test_pta_prior": p[("exact", "pta")], "p_exact_test_exact_prior": p[("exact", "exact")],
                                 "B": B, "D": D, "B_plus_D": E})
        pB = lg(rates(r, "pymatching", "pta", "1"), rates(r, "pymatching", "exact", "1"))
        eff_rows.append({"d": d, "lam": lam, "family": "pymatching", "state": "1",
                         "p_pta_test_pta_prior": rates(r, "pymatching", "pta", "1"), "p_pta_test_exact_prior": "",
                         "p_exact_test_pta_prior": rates(r, "pymatching", "exact", "1"), "p_exact_test_exact_prior": "",
                         "B": pB, "D": "", "B_plus_D": ""})
    eff = pd.DataFrame(eff_rows)
    eff.to_csv(PROC / "stage2_effects.csv", index=False)
    # ------------------------------------------------------------------ existing lookup tables (Aer, E1): B, D, fallbacks
    e1s = pd.read_csv(PROC / "E1_summary.csv", dtype={"state": str})
    runs = pd.read_csv(ROOT / "results" / "raw" / "runs.csv", dtype={"state": str})
    runs = runs[(runs.experiment == "E1") & runs.code.str.startswith("bitflip")]
    fb = runs.groupby(["code", "lam", "state", "channel"])[["fallback_pta_table", "fallback_exact_table"]].first()
    # ------------------------------------------------------------------ P1
    p1a = []
    for (d, lam), r in sorted(res.items()):
        for L in (0, 1):
            agree = 1 - r["disagree"][f"full_exact_vs_any1|exact|{L}"]
            p1a.append({"d": d, "lam": lam, "state": L, "agreement": agree})
    p1a_ok = all(x["agreement"] >= 0.999 for x in p1a)
    p1a_fail = [x for x in p1a if x["agreement"] < 0.999]
    slopes = {}
    for d in DISTS:
        for label, name, test, target, other in (("exact_map_exact_noise", "full_exact", "exact", d, (d + 1) / 2),
                                                  ("pta_map_pta_noise", "full_pta", "pta", (d + 1) / 2, d)):
            pts = [(lam, res[(d, lam)]["ler"][f"{name}|{test}|1"]) for lam in LAMS]
            used = [(lam, v) for lam, v in pts if 0 < v < 0.1]          # all exact (enumeration)
            s = bx.loglog_slope([u[0] for u in used], [u[1] for u in used]) if len(used) >= 2 else None
            slopes[f"{label}|d{d}"] = {"slope": s, "target": target, "other": other, "lams_used": [u[0] for u in used],
                                       "holds": None if s is None else slope_rule(s, target, other),
                                       "points": pts}
    p1b_ok = all(slopes[f"exact_map_exact_noise|d{d}"]["holds"] for d in DISTS)
    p1c_ok = all(slopes[f"pta_map_pta_noise|d{d}"]["holds"] for d in DISTS)
    # extra (not a verdict): the reduction the exact MAP actually makes
    any_bit = []
    for (d, lam), r in sorted(res.items()):
        any_bit.append({"d": d, "lam": lam, "map_exact_1": r["ler"]["full_exact|exact|1"], "any1_closed": r["closed_form"]["any1|exact|1"]})
    # ------------------------------------------------------------------ P2
    p2 = {}
    for st in ("1", "avg"):
        sub = eff[(eff.family == "full") & (eff.state == st)]
        pos = {(int(x.d), float(x.lam)): x.B_plus_D for x in sub.itertuples()}
        pos_ok = {k: (v is not None and not (isinstance(v, float) and math.isnan(v)) and v > 0) for k, v in pos.items()}
        grow = {}
        for lam in LAMS:
            for a, b in ((3, 5), (5, 7)):
                va, vb = pos[(a, lam)], pos[(b, lam)]
                grow[f"{a}->{b}@{lam:g}"] = (va is not None and vb is not None and vb > va)
        n_pos, n_grow = sum(pos_ok.values()), sum(grow.values())
        verdict_pos = "holds" if n_pos == len(pos_ok) else ("fails" if n_pos == 0 else "mixed")
        verdict_grow = "holds" if n_grow == len(grow) else ("fails" if n_grow == 0 else "mixed")
        p2[st] = {"positive": verdict_pos, "n_positive": n_pos, "n": len(pos_ok), "grows_with_d": verdict_grow,
                  "n_grow": n_grow, "n_grow_comparisons": len(grow),
                  "values": {f"d{k[0]}@{k[1]:g}": v for k, v in pos.items()},
                  "growth": grow}
    # ------------------------------------------------------------------ P4
    worst = p4_models()
    aer = p4_aer()
    aer_ok = all(x["all_overlap"] in (True, None) for x in aer)
    p4_ok = worst == 0.0 and aer_ok
    # ------------------------------------------------------------------ MC effects for d = 7 (bootstrap intervals)
    mc7 = {f"{lam:g}|{k}": v for (d, lam), r in res.items() if d == 7 for k, v in r["mc_effects_d7"].items()}
    summary = {
        "checks": {"max_relative_deviation_enumeration_vs_closed_form": cf_dev,
                   "max_total_probability_deviation": tot_dev,
                   "mc_vs_enumeration": {"n_tests": n_mc, "n_p_below_0.05": mc_below, "min_p": mc_min,
                                         "bonferroni_min_p": min(1.0, mc_min * n_mc)}},
        "P1": {"a_agreement_99_9": p1a_ok, "a_failures": p1a_fail, "a_all": p1a,
               "b_slope_exact_map": p1b_ok, "c_slope_pta_map": p1c_ok, "slopes": slopes,
               "verdict": "holds" if (p1a_ok and p1b_ok and p1c_ok) else ("fails" if not (p1a_ok or p1b_ok or p1c_ok) else "mixed")},
        "P2": p2,
        "P4": {"classical_models_max_abs_difference_across_T2_T1": worst, "aer_E2_bitflip_d5": aer, "aer_all_overlap": aer_ok,
               "verdict": "holds" if p4_ok else "fails"},
        "mc_effects_d7": mc7,
        "any_bit_vs_any_data_bit": any_bit,
    }
    (PROC / "stage2_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    write_md(res, eff, summary, e1s, fb)
    print(json.dumps({"P1": summary["P1"]["verdict"], "P1a": p1a_ok, "P1b": p1b_ok, "P1c": p1c_ok,
                      "P2_|1>": p2["1"]["positive"] + "/" + p2["1"]["grows_with_d"],
                      "P2_avg": p2["avg"]["positive"] + "/" + p2["avg"]["grows_with_d"],
                      "P4": summary["P4"]["verdict"], "checks": summary["checks"]}, indent=1))
    return 0


def write_md(res, eff, s, e1s, fb):
    L = ["# Stage 2: exact decoders for the bit-flip code", "",
         "All rates are EXACT (full enumeration of every measurement record, src/bitflip_exact.py) unless marked MC. "
         "Uniform prior over the logical value for every decoder except the ORACLE rows (prepared state known; never a "
         "headline number). Ties count one half. Verdict rules: docs/decisions.md, 2026-12-08.", "",
         "## Checks", "",
         f"- Enumeration vs closed form ('any1', majority; both channels, both states, all configurations): max relative deviation {s['checks']['max_relative_deviation_enumeration_vs_closed_form']:.1e}.",
         f"- Total record probability: max |sum - 1| = {s['checks']['max_total_probability_deviation']:.1e}.",
         f"- Monte Carlo (classical simulator, 1e7 shots per channel and state for d = 7, 2e6 for d = 3, 5) vs enumeration: "
         f"{s['checks']['mc_vs_enumeration']['n_tests']} exact binomial tests, {s['checks']['mc_vs_enumeration']['n_p_below_0.05']} with p < 0.05, "
         f"smallest p {s['checks']['mc_vs_enumeration']['min_p']:.3g} (Bonferroni-adjusted {s['checks']['mc_vs_enumeration']['bonferroni_min_p']:.3g}).", ""]
    L += ["## Logical error rates of |1_L> (exact)", ""]
    for d in DISTS:
        L += [f"### d = {d}", "",
              "| λ | test | full MAP, exact prior | full MAP, PTA prior | parity MAP, exact prior | parity MAP, PTA prior | majority | any data bit = 1 | PyMatching | oracle parity, exact prior | oracle parity, PTA prior |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for lam in LAMS:
            r = res[(d, lam)]
            for t in ("exact", "pta"):
                L.append(f"| {lam:g} | {t} | " + " | ".join(sci(r["ler"][f"{n}|{t}|1"]) for n in DECODERS) + " |")
        L.append("")
    L += ["## Logical error rates of |0_L> (exact)", "",
          "Under the exact channel |0_L> produces the all-zero record with probability one, so every decoder that outputs 0 "
          "for it has rate 0.", "",
          "| d | λ | test | full MAP, exact prior | full MAP, PTA prior | parity MAP, exact prior | parity MAP, PTA prior | majority | any data bit = 1 | PyMatching |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for d in DISTS:
        for lam in LAMS:
            r = res[(d, lam)]
            L.append(f"| {d} | {lam:g} | pta | " + " | ".join(sci(r["ler"][f"{n}|pta|0"]) for n in DECODERS[:7]) + " |")
    L.append("")
    L += ["## Effects: 2x2 table (training/prior noise x test noise), B, D and B + D", "",
          "Family 'full' = full-record MAP, 'parity' = parity-feature MAP. B = log10(p[PTA test, PTA prior] / p[exact test, "
          "PTA prior]); D = log10(p[exact test, PTA prior] / p[exact test, exact prior]); B + D = end-to-end. 'avg' = mean of "
          "the |0_L> and |1_L> rates (the quantity a uniform-prior decoder minimises).", ""]
    for fam in ("full", "parity"):
        for st in ("1", "avg"):
            L += [f"### {fam}, state {st}", "",
                  "| d | λ | p[PTA test, PTA prior] | p[PTA test, exact prior] | p[exact test, PTA prior] | p[exact test, exact prior] | B | D | B + D |",
                  "|---|---|---|---|---|---|---|---|---|"]
            sub = eff[(eff.family == fam) & (eff.state == st)]
            for x in sub.itertuples():
                L.append(f"| {x.d} | {x.lam:g} | {sci(x.p_pta_test_pta_prior)} | {sci(x.p_pta_test_exact_prior)} | "
                         f"{sci(x.p_exact_test_pta_prior)} | {sci(x.p_exact_test_exact_prior)} | {fmt(x.B)} | {fmt(x.D)} | {fmt(x.B_plus_D)} |")
            L.append("")
    L += ["### Existing lookup tables (Aer, E1) next to the exact decoders, |1_L>", "",
          "B and D of the existing PTA-/exact-trained lookup tables (E1_summary.csv, Aer data, trained per logical state) "
          "and their fallback fractions on the exact and PTA test sets (runs.csv), against the exact parity-feature MAP "
          "(the decoder the tables approximate, uniform prior) and its per-state ORACLE.", "",
          "| d | λ | B tables (Aer) | D tables (Aer) | B parity MAP | D parity MAP | fallback PTA table (exact / PTA test) | fallback exact table (exact / PTA test) |",
          "|---|---|---|---|---|---|---|---|"]
    for d in DISTS:
        code = f"bitflip_rep_d{d}"
        for lam in LAMS:
            g = e1s[(e1s.code == code) & (e1s.state == "1") & ((e1s.lam - lam).abs() < 1e-12)]
            bt = g[g.kind == "B"].estimate.values
            dt = g[g.kind == "D"].estimate.values
            sub = eff[(eff.family == "parity") & (eff.state == "1") & (eff.d == d) & ((eff.lam - lam).abs() < 1e-12)].iloc[0]
            fe, fp = fb.loc[(code, lam, "1", "exact")], fb.loc[(code, lam, "1", "pta")]
            ffmt = lambda v: f"{100 * v:.2f}%"  # noqa: E731
            btv = fmt(float(bt[0])) if len(bt) and not pd.isna(bt[0]) else "undef."
            dtv = fmt(float(dt[0])) if len(dt) and not pd.isna(dt[0]) else "undef."
            L.append(f"| {d} | {lam:g} | {btv} | {dtv} | {fmt(sub.B)} | {fmt(sub.D)} | "
                     f"{ffmt(fe.fallback_pta_table)} / {ffmt(fp.fallback_pta_table)} | {ffmt(fe.fallback_exact_table)} / {ffmt(fp.fallback_exact_table)} |")
    L.append("")
    # ---- verdicts
    P1 = s["P1"]
    L += ["## Verdicts", "", f"### P1: {P1['verdict'].upper()}", "",
          f"- (a) Agreement of the exact MAP decoder with 'any data qubit reads 1' >= 99.9 % in every configuration: "
          f"**{'holds' if P1['a_agreement_99_9'] else 'fails'}**; it fails in {len(P1['a_failures'])} of {len(P1['a_all'])} (d, λ, state) cases; "
          f"lowest agreement {min(x['agreement'] for x in P1['a_all']):.5f}.", ""]
    L += ["| d | λ | agreement, |0_L> | agreement, |1_L> |", "|---|---|---|---|"]
    ag = {(x["d"], x["lam"], x["state"]): x["agreement"] for x in P1["a_all"]}
    for d in DISTS:
        for lam in LAMS:
            L.append(f"| {d} | {lam:g} | {ag[(d, lam, 0)]:.6f} | {ag[(d, lam, 1)]:.6f} |")
    L += ["", "- (b) / (c) slopes (log10 rate vs log10 λ, |1_L>, λ with rate < 0.1, all exact):", "",
          "| d | decoder / noise | slope | target | other | λ used | holds |", "|---|---|---|---|---|---|---|"]
    for d in DISTS:
        for label, nm in (("exact_map_exact_noise", "exact MAP / exact"), ("pta_map_pta_noise", "PTA MAP / PTA")):
            v = P1["slopes"][f"{label}|d{d}"]
            lu = v["lams_used"]
            L.append(f"| {d} | {nm} | {v['slope']:.3f} | {v['target']:g} | {v['other']:g} | {lu[0]:g} to {lu[-1]:g} ({len(lu)}) | {'yes' if v['holds'] else 'no'} |")
    L += ["", f"(b) {'holds' if P1['b_slope_exact_map'] else 'fails'}; (c) {'holds' if P1['c_slope_pta_map'] else 'fails'}.", ""]
    for st, lab in (("1", "|1_L>"), ("avg", "state average")):
        v = s["P2"][st]
        L += [f"### P2 ({lab}): positive {v['positive'].upper()} ({v['n_positive']} of {v['n']}), grows with d {v['grows_with_d'].upper()} ({v['n_grow']} of {v['n_grow_comparisons']})", ""]
    L += ["End-to-end B + D of the full-record MAP decoders: see the 'full' tables above. "
          "For d = 7 the Monte Carlo bootstrap intervals are in stage2_summary.json (mc_effects_d7).", ""]
    P4 = s["P4"]
    L += [f"### P4: {P4['verdict'].upper()}", "",
          f"- Classical model (all round and readout matrices) for T2/T1 = 0.5, 1.5, 2.0 vs 1.0, every d, λ, channel and state: "
          f"max |difference| = {P4['classical_models_max_abs_difference_across_T2_T1']:g} (identical).",
          f"- Existing Aer E2 bit-flip d = 5 series (B of the PTA-trained table, recomputed from the saved batches): pairwise "
          f"95 % intervals overlap across T2/T1 in every series with B defined: {'yes' if P4['aer_all_overlap'] else 'no'}.", "",
          "| state | λ | B by T2/T1 (estimate [95% CI]) | all pairs overlap |", "|---|---|---|---|"]
    for x in P4["aer_E2_bitflip_d5"]:
        cells = "; ".join(f"{k}: " + ("undef." if v is None else f"{v[0]:+.3f} [{v[1][0]:+.3f}, {v[1][1]:+.3f}]") for k, v in x["B"].items())
        L.append(f"| {x['state']} | {x['lam']:g} | {cells} | {x['all_overlap']} |")
    L.append("")
    (PROC / "stage2_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
