"""Paper macros for the Phase 1 revision results (Stage 2, Stage 3, E6, E7, E8, Stage 5), loaded by scripts/make_all.py.
Every number in the rewritten paper that comes from these stages is one of these macros (project rule: no hand-typed numbers).

Inputs (results/processed/): stage2_summary.json, stage2_effects.csv, stage3_pairs.csv, stage3_state_avg.csv,
stage3_summary.json, E6_effects.csv, E6_summary.json, stage4_summary.json, E7_results.csv, E8_bitflip.csv,
E8_bitflip_exact.csv, E8_steane.csv, stage5_summary.json, stage5_patterns.csv, stage5_aer_validation.json,
stage5_secondary.csv, classical_validation.json.

Naming (letters only): prefixes Stwo (Stage 2), Sthree (Stage 3), Esix, Eseven, Eeight, Sfive (Stage 5), Sone (Stage 1);
distances DThree / DFive / DSeven; states One (|1_L>) / Avg (state average). Definitions are in the docstring of each
block below. Signed values are typeset like make_all.tex_number ($+0.123$); counts and percentages as plain digits.
"""
from __future__ import annotations

import json
import re
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "results" / "processed"
DN = {3: "DThree", 5: "DFive", 7: "DSeven"}


def sgn(v: float, digits: int = 2) -> str:
    return f"${v:+.{digits}f}$".replace("-", "-")


def num(v: float, digits: int = 2) -> str:
    return f"{v:.{digits}f}"


def lam_tex(lam: float) -> str:
    m, e = f"{lam:.1e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return f"${m} \\times 10^{{{int(e)}}}$" if m != "1" else f"$10^{{{int(e)}}}$"


def _headline(df, col="B"):
    return df[df[col].notna() & ~df[f"{col}_low_count"].astype(bool)]


# ----------------------------------------------------------------------------------------------- Stage 1
def stage1() -> dict:
    """Classical simulator validation (E1 configurations, Bonferroni chi-square)."""
    v = json.loads((PROC / "classical_validation.json").read_text())
    e1 = v["E1"]
    return {"SoneNConfigs": str(v["n_configs"]["E1"]), "SoneNComparisons": str(e1["n_comparisons"]),
            "SoneBonferroniMinP": num(e1["bonferroni_min_p"], 2)}


# ----------------------------------------------------------------------------------------------- Stage 2
def stage2() -> dict:
    """Exact enumeration, bit-flip, 3 rounds, all operations, six lambda.
    Slopes: log-log fit of the exact LER of the full-record MAP (exact prior, exact noise) and (PTA prior, PTA noise).
    Full family: B + D = log10(p[PTA noise, PTA-prior MAP] / p[exact noise, exact-prior MAP]) (|1_L> and state average);
    its maximum over lambda, the lambda of the maximum, and the value at lambda = 1e-3. Parity family: B, D, B + D ranges."""
    s = json.loads((PROC / "stage2_summary.json").read_text())["P1"]
    out = {}
    for d in (3, 5, 7):
        out[f"StwoSlopeExact{DN[d]}"] = num(s["slopes"][f"exact_map_exact_noise|d{d}"]["slope"])
        out[f"StwoSlopePta{DN[d]}"] = num(s["slopes"][f"pta_map_pta_noise|d{d}"]["slope"])
    out["StwoPOneAMinAgreePct"] = num(100 * min(a["agreement"] for a in s["a_all"]), 1)
    out["StwoPOneANFail"] = str(len(s["a_failures"]))
    e = pd.read_csv(PROC / "stage2_effects.csv", dtype={"state": str})
    full, par = e[e.family == "full"], e[e.family == "parity"]
    for st, sn in (("1", "One"), ("avg", "Avg")):
        for d in (3, 5, 7):
            g = full[(full.d == d) & (full.state == st)]
            i = g.B_plus_D.idxmax()
            out[f"StwoFullBDMax{DN[d]}{sn}"] = num(g.B_plus_D.max(), 1)
            if d == 7:
                out[f"StwoFullBDMaxLam{sn}"] = lam_tex(float(g.loc[i, "lam"]))
                out[f"StwoFullBDLamOne{DN[d]}{sn}"] = num(float(g[np.isclose(g.lam, 1e-3)].B_plus_D.iloc[0]), 1)
            gp = par[(par.d == d) & (par.state == st)]
            out[f"StwoParityBMin{DN[d]}{sn}"] = sgn(gp.B.min())
            out[f"StwoParityBMax{DN[d]}{sn}"] = sgn(gp.B.max())
            out[f"StwoParityBDMin{DN[d]}{sn}"] = sgn(gp.B_plus_D.min())
            out[f"StwoParityBDMax{DN[d]}{sn}"] = sgn(gp.B_plus_D.max())
    out["StwoFullDMin"], out["StwoFullDMax"] = num(full.D.min(), 1), num(full.D.max(), 1)
    out["StwoParityDMin"], out["StwoParityDMax"] = num(par.D.min(), 2), num(par.D.max(), 2)
    out["StwoFullBDMaxAll"] = num(full.B_plus_D.max(), 1)
    return out


# ----------------------------------------------------------------------------------------------- Stage 3
def stage3() -> dict:
    """Re-decoding of the saved E1-E3 pairs: count, Steane |B| maximum over every headline pair (PTA-trained table,
    E1-E3 and E8), state-averaged B of bit-flip d = 7, the largest fallback of the exact-trained table of bit-flip |0_L>."""
    p = pd.read_csv(PROC / "stage3_pairs.csv", dtype={"state": str})
    out = {"SthreeNPairs": str(len(p))}
    st = _headline(p[(p.code == "steane")])
    e8 = pd.read_csv(PROC / "E8_steane.csv", dtype={"state": str})
    m = max(st.B.abs().max(), e8.B.abs().max())
    out["SthreeSteaneAbsBMax"] = num(m, 3)
    out["SthreeSteaneAbsBMaxPct"] = num(100 * (10 ** m - 1), 1)          # one decimal: the claim is 'below 20%' 
    i = st.B.abs().idxmax()
    out["SthreeSteaneAbsBMaxHi"] = num(float(max(abs(st.loc[i, "B_lo"]), abs(st.loc[i, "B_hi"]))), 3)
    out["SthreeSteaneAbsBMaxHiPct"] = str(round(100 * (10 ** float(max(abs(st.loc[i, "B_lo"]), abs(st.loc[i, "B_hi"]))) - 1)))
    bf0 = p[(p.code.str.startswith("bitflip")) & (p.state == "0")]
    out["SthreeFallbackZeroMaxPct"] = str(round(100 * bf0.fallback_exact_table_on_pta.max()))
    sa = pd.read_csv(PROC / "stage3_state_avg.csv")
    s7 = sa[(sa.code == "bitflip_rep_d7") & (sa.noise_mode == "all_ops") & sa.B.notna() & np.isfinite(sa.B_lo)]
    out["SthreeAvgBMinDSeven"] = sgn(s7.B.min())
    e1 = _headline(p[(p.code == "bitflip_rep_d7") & (p.state == "1") & (p.noise_mode == "all_ops")])
    out["SthreeTableBMinDSevenOne"] = sgn(e1.B.min())
    return out


# ----------------------------------------------------------------------------------------------- E6
def e6() -> dict:
    """E6 (exact enumeration, d = 3, 5, 7, lambda = 1e-3, 4e-3). Fraction of the r = 0 full-record B + D removed by a
    mechanism value, 1 - (B+D)(value) / (B+D)(0), minimum over the d = 5, 7 cases (lambda x {|1_L>, average});
    parity-family end-to-end B + D extremes (|1_L>, average) over every mechanism and value; |0_L> sign counts."""
    e = pd.read_csv(PROC / "E6_effects.csv", dtype={"state": str})
    out = {}
    full = e[(e.family == "full") & e.d.isin([5, 7]) & e.state.isin(["1", "avg"])]
    for mech, v, name in (("readout", 1e-4, "ReadoutMinusFour"), ("readout", 1e-3, "ReadoutMinusThree"),
                          ("excitation", 1e-3, "ExcitationMinusThree"), ("readout", 1e-2, "ReadoutMinusTwo")):
        fr = []
        for _, g in full.groupby(["d", "lam", "state"]):
            b0 = g[g.value == 0].B_plus_D.iloc[0]
            b = g[(g.mechanism == mech) & np.isclose(g.value, v)].B_plus_D.iloc[0]
            fr.append(1 - b / b0)
        out[f"EsixRemoved{name}MinPct"] = str(math.floor(100 * min(fr)))
        out[f"EsixRemoved{name}MaxPct"] = str(math.floor(100 * max(fr)))
    fr2 = e[(e.family == "full") & (e.mechanism == "readout") & np.isclose(e.value, 1e-2) & e.state.isin(["1", "avg"])]
    out["EsixFullBDReadoutMinusTwoMin"], out["EsixFullBDReadoutMinusTwoMax"] = sgn(fr2.B_plus_D.min()), sgn(fr2.B_plus_D.max())
    par = e[e.family == "parity"]
    for st, sn in (("1", "One"), ("avg", "Avg")):
        g = par[par.state == st]
        out[f"EsixParityBDMax{sn}"] = sgn(g.B_plus_D.max())
        out[f"EsixParityBDMin{sn}"] = sgn(g.B_plus_D.min())
        out[f"EsixParityNeg{sn}"] = str(int((g.B_plus_D < 0).sum()))
        out[f"EsixParityN{sn}"] = str(len(g))
    z = par[par.state == "0"]
    out["EsixParityPosZero"], out["EsixParityNZero"] = str(int((z.B_plus_D > 0).sum())), str(int(z.B_plus_D.notna().sum()))
    return out


# ----------------------------------------------------------------------------------------------- E7 / E8
def e7e8() -> dict:
    """E7: P3 verdict counts and the number of series in which B depends on T2/T1 (non-overlapping 95% intervals).
    E8: data-only vs all-operations B of bit-flip |1_L> (PTA-trained table), largest absolute difference; Steane E8 |B|
    maximum; ancilla-only failures."""
    s = json.loads((PROC / "stage4_summary.json").read_text())
    out = {"EsevenPThreeHeld": str(s["P3"]["n_holds"]), "EsevenPThreeTestable": str(s["P3"]["n_testable"]),
           "EsevenNSeries": str(s["P3"]["n_series"]),
           "EsevenNDepend": str(sum(1 for x in s["P3"]["series"] if x["non_overlapping_pairs"]))}
    head = [x for x in s["P3"]["series"] if x["testable"] and not x["low_count_any"]]       # headline rule: >= 30 failures
    out["EsevenPThreeHeadlineHeld"] = str(sum(bool(x["abs_B_strictly_increasing"]) for x in head))
    out["EsevenPThreeHeadlineTestable"] = str(len(head))
    fail = [x for x in s["P3"]["series"] if x["testable"] and not x["abs_B_strictly_increasing"]]
    if len(fail) == 1:
        out["EsevenFailAbsB"] = ", ".join(f"{abs(v):.3f}" for v in fail[0]["B"])
    p = pd.read_csv(PROC / "stage3_pairs.csv", dtype={"state": str})
    b8 = pd.read_csv(PROC / "E8_bitflip.csv", dtype={"state": str})
    diffs = []
    for d in (3, 5):
        for lam, ln in ((4e-3, "LamFour"), (8e-3, "LamEight")):
            a = p[(p.code == f"bitflip_rep_d{d}") & (p.state == "1") & (p.noise_mode == "all_ops") & np.isclose(p.lam, lam)
                  & (p.experiment == "E1")].B.iloc[0]
            b = b8[(b8.code == f"bitflip_rep_d{d}") & (b8.state == "1") & np.isclose(b8.lam, lam) & (b8.noise_mode == "data_only")].B.iloc[0]
            out[f"EeightAllOps{DN[d]}{ln}"], out[f"EeightDataOnly{DN[d]}{ln}"] = sgn(a), sgn(b)
            diffs.append(abs(a - b))
    out["EeightDataAllMaxDiff"] = num(max(diffs), 2)
    anc = b8[(b8.noise_mode == "ancilla_only")]
    out["EeightAncillaFailures"] = str(int(anc.k_pta_test_pta_table.sum() + anc.k_exact_test_pta_table.sum()))
    st = pd.read_csv(PROC / "E8_steane.csv", dtype={"state": str})
    out["EeightSteaneBMin"], out["EeightSteaneBMax"] = sgn(st.B.min(), 3), sgn(st.B.max(), 3)
    return out


# ----------------------------------------------------------------------------------------------- Stage 5
def stage5() -> dict:
    """Population model on pattern preparations (parity-feature MAP, PTA prior): P8/P9/P10 counts, sign agreement of
    level 1 with the exact B over eligible points (exact LER in (0, 0.1), level 1 finite), configurations within
    tolerance per distance, the ratio of the level-1 twirl sum to the exact p_PTA at lambda = 1e-3 (d = 5, 7, all-ones),
    level-1 direction of the w-dependence per pair, the number of patterns with zero exact LER, the Aer validation."""
    s = json.loads((PROC / "stage5_summary.json").read_text())["parity_pta"]
    out = {"SfivePEightYes": str(s["P8"]["n_yes"]), "SfivePEightN": str(s["P8"]["n_testable"]),
           "SfivePEightNewYes": str(s["P8_new_patterns_only"]["n_yes"]), "SfivePEightNewN": str(s["P8_new_patterns_only"]["n_testable"]),
           "SfivePNineYes": str(s["P9"]["n_yes"]), "SfivePNineN": str(s["P9"]["n_testable"]),
           "SfivePTenYes": str(s["P10"]["n_holds"]), "SfivePTenN": str(s["P10"]["n_testable"]),
           "SfivePTenPairs": str(s["P10"]["n_pairs"])}
    out["SfivePEightPct"] = str(round(100 * s["P8"]["fraction"]))
    out["SfivePNinePct"] = str(round(100 * s["P9"]["fraction"]))
    cf = pd.DataFrame(s["configs"])
    for d in (3, 5, 7):
        g = cf[(cf.d == d) & cf.agree_P8.notna()]
        out[f"SfiveAgree{DN[d]}"], out[f"SfiveTestable{DN[d]}"] = str(int(g.agree_P8.astype(bool).sum())), str(len(g))
    out["SfiveNZeroPatterns"] = str(int((cf.n_eligible == 0).sum()))
    out["SfiveNPatterns"] = str(len(cf))
    df = pd.read_csv(PROC / "stage5_patterns.csv")
    el = df[(df.parity_pta_p_exact > 0) & (df.parity_pta_p_exact < 0.1) & np.isfinite(df.parity_pta_B)
            & np.isfinite(df.parity_pta_level1_B)]
    out["SfiveSignAgree"] = str(int((np.sign(el.parity_pta_level1_B) == np.sign(el.parity_pta_B)).sum()))
    out["SfiveSignN"] = str(len(el))
    for d in (3, 5, 7):
        g = el[el.d == d]
        out[f"SfiveSignAgree{DN[d]}"] = str(int((np.sign(g.parity_pta_level1_B) == np.sign(g.parity_pta_B)).sum()))
        out[f"SfiveSignN{DN[d]}"] = str(len(g))
    for d in (5, 7):
        r = df[(df.d == d) & (df.pattern == "p" + "1" * d) & np.isclose(df.lam, 1e-3)].iloc[0]
        out[f"SfiveLeadingRatio{DN[d]}"] = str(round(r.parity_pta_p_pta / r.parity_pta_level1_twirl_p))
        out[f"SfiveKTwirl{DN[d]}"] = str(int(r.parity_pta_level1_twirl_k))
    right = 0
    for pr in s["P10_pairs"]:
        if pr["holds"] is None:
            continue
        a = df[df.pattern == pr["pattern_min_w"]].sort_values("lam").parity_pta_level1_B.to_numpy()
        b = df[df.pattern == pr["pattern_max_w"]].sort_values("lam").parity_pta_level1_B.to_numpy()
        right += int(np.all(b < a))
    out["SfiveLOneDirectionPairs"] = str(right)
    v = json.loads((PROC / "stage5_aer_validation.json").read_text())
    out["SfiveAerN"], out["SfiveAerMinP"] = str(len(v["rows"])), num(v["min_p"], 2)
    sec = pd.read_csv(PROC / "stage5_secondary.csv", dtype={"state": str})
    for code, name in (("steane", "Steane"), ("phaseflip_rep_d3", "PhaseflipDThree"), ("phaseflip_rep_d5", "PhaseflipDFive")):
        g = sec[sec.code == code]
        col = "B_tol_ok"
        t = g[col].dropna().astype(str)
        out[f"SfiveSec{name}Ok"], out[f"SfiveSec{name}N"] = str(int((t == "True").sum())), str(len(t))
    return out


def phase1_macros() -> dict[str, str]:
    out = {}
    for f in (stage1, stage2, stage3, e6, e7e8, stage5, extra, abstract_macros, date_macros):
        out.update(f())
    return out


# ----------------------------------------------------------------------------------------------- further text numbers
def extra() -> dict:
    """Numbers used in the running text beyond the blocks above.
    Stage 2: P1(a) agreement count, the worst ratio of 'any data qubit reads 1' to the exact MAP (|1_L>, exact noise),
    P2 counts, enumeration checks (MC tests), number of records at d = 7.
    E6: P6 / P7 counts. E8 Steane: ratio of data-only to ancilla-only exact-test logical error rate (PTA-trained table).
    E1 state averages: range of the state-averaged B per code over the lambda at which every averaged rate has >= 30
    failures (summed over the states). Stage 5: range over the testable P10 pairs of the mean shift B(min w) - B(max w)."""
    out = {}
    s = json.loads((PROC / "stage2_summary.json").read_text())
    a = s["P1"]["a_all"]
    out["StwoPOneAAgree"] = str(sum(1 for x in a if x["agreement"] >= 0.999))
    out["StwoPOneACases"] = str(len(a))
    r = pd.read_csv(PROC / "stage2_rates.csv", dtype={"state": str})
    x = r[(r.test_channel == "exact") & (r.state == "1")]
    ratio = (x[x.decoder == "any1"].set_index(["d", "lam"]).ler_exact_enumeration
             / x[x.decoder == "full_exact"].set_index(["d", "lam"]).ler_exact_enumeration)
    out["StwoAnyDataWorstRatio"] = str(int(round(ratio.max(), -1)))
    p2 = s["P2"]["1"]
    out["StwoPTwoPos"], out["StwoPTwoN"] = str(p2["n_positive"]), str(p2["n"])
    out["StwoPTwoGrow"], out["StwoPTwoGrowN"] = str(p2["n_grow"]), str(p2["n_grow_comparisons"])
    c = s["checks"]
    out["StwoMcTests"] = str(c["mc_vs_enumeration"]["n_tests"])
    out["StwoMcBonferroniMinP"] = num(c["mc_vs_enumeration"]["bonferroni_min_p"], 1)
    out["StwoNRecordsDSevenMillion"] = num((1 << 6) ** 3 * (1 << 7) / 1e6, 1)
    e = json.loads((PROC / "E6_summary.json").read_text())
    out["EsixPSixOk"], out["EsixPSixN"] = str(e["P6"]["n_ok"]), str(e["P6"]["n"])
    p7 = [i for v in e["P7"].values() if isinstance(v, dict) for i in v.get("items", [])]
    out["EsixPSevenOk"], out["EsixPSevenN"] = str(sum(bool(i["ok"]) for i in p7)), str(len(p7))
    st = pd.read_csv(PROC / "E8_steane.csv", dtype={"state": str})
    rat = []
    for _, g in st.groupby(["state", "lam"]):
        dd = g[g.noise_mode == "data_only"].p_exact_test_pta_table.iloc[0]
        aa = g[g.noise_mode == "ancilla_only"].p_exact_test_pta_table.iloc[0]
        rat.append(dd / aa)
    out["EeightSteaneDataAncRatioMin"], out["EeightSteaneDataAncRatioMax"] = num(min(rat), 1), num(max(rat), 1)
    p = pd.read_csv(PROC / "stage3_pairs.csv", dtype={"state": str})
    sa = pd.read_csv(PROC / "stage3_state_avg.csv")
    names = {"bitflip_rep_d3": "BitflipDThree", "bitflip_rep_d5": "BitflipDFive", "bitflip_rep_d7": "BitflipDSeven",
             "phaseflip_rep_d3": "PhaseflipDThree", "phaseflip_rep_d5": "PhaseflipDFive", "steane": "Steane"}
    for code, nm in names.items():
        q = p[(p.code == code) & (p.experiment == "E1") & (p.noise_mode == "all_ops")]
        states = ("+", "-") if code.startswith("phaseflip") else ("0", "1")
        ok = [lam for lam, g in q.groupby("lam")
              if g[g.state.isin(states)].k_pta_test_pta_table.sum() >= 30 and g[g.state.isin(states)].k_exact_test_pta_table.sum() >= 30]
        v = sa[(sa.code == code) & (sa.noise_mode == "all_ops") & np.isclose(sa.t2_over_t1, 1.0)
               & sa.lam.apply(lambda l: any(np.isclose(l, o) for o in ok))].B
        out[f"SthreeAvgBRangeMin{nm}"] = sgn(v.min()) if len(v) else "--"
        out[f"SthreeAvgBRangeMax{nm}"] = sgn(v.max()) if len(v) else "--"
    s5 = json.loads((PROC / "stage5_summary.json").read_text())["parity_pta"]["P10_pairs"]
    shifts = [float(np.mean([pt["B_min_w"] - pt["B_max_w"] for pt in pr["points"]])) for pr in s5 if pr["holds"] is not None]
    out["SfivePTenShiftMin"], out["SfivePTenShiftMax"] = num(min(shifts), 2), num(max(shifts), 2)
    return out


# ----------------------------------------------------------------------------------------------- generated tables
def _c(v):
    return "--" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"${v:+.2f}$"


def _bold_row(row: str) -> str:
    """A header row in bold: text cells in \\textbf, maths cells in \\boldsymbol (journal version)."""
    def cell(c: str) -> str:
        c = c.strip()
        if not c:
            return c
        m = re.fullmatch(r"\\multicolumn\{(\d+)\}\{([^}]*)\}\{(.*)\}", c)
        if m:
            return f"\\multicolumn{{{m.group(1)}}}{{{m.group(2)}}}{{{cell(m.group(3))}}}"
        if c.startswith("$") and c.endswith("$"):
            return "$\\boldsymbol{" + c[1:-1] + "}$"
        return "\\textbf{" + c + "}"
    body, end = row.rsplit("\\\\", 1)
    return " & ".join(cell(c) for c in re.split(r"(?<!\\)&", body)) + " \\\\" + end


_COLTOKEN = re.compile(r"(?:>\{[^{}]*\})?(?:[pmbL]\{[^{}]*\}|[lcr])")


def grid_tabular(text: str) -> str:
    r"""A booktabs tabular redrawn in the grid style of the 6-page version (journal version): | between and around every
    column, \hline after every row (also the header), \cmidrule -> \cline (a grouped header keeps its grouping), no
    \toprule/\midrule/\bottomrule. Cells are not changed."""
    lines = text.split("\n")
    out = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        m = re.match(r"\\begin\{tabular\}\{(.*)\}$", s)
        if m:
            toks = _COLTOKEN.findall(m.group(1))
            assert "".join(toks) == m.group(1), m.group(1)
            out.append(r"\begin{tabular}{|" + "|".join(toks) + "|}")
        elif s == r"\toprule":
            out.append(r"\hline")
        elif s in (r"\midrule", r"\bottomrule"):
            pass
        elif s.startswith(r"\cmidrule"):
            raise ValueError("\\cmidrule without a preceding row: " + s)
        elif s.endswith("\\\\") and not s.startswith("%"):

            def mc(mm):
                lead = "|" if mm.start() == len(ln) - len(ln.lstrip()) else ""
                return "\\multicolumn{" + mm.group(1) + "}{" + lead + mm.group(2) + "|}"
            ln = re.sub(r"\\multicolumn\{(\d+)\}\{([lcr])\}", mc, ln)
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if nxt.startswith(r"\cmidrule"):
                ln += " " + re.sub(r"\\cmidrule(\([lr]*\))?\{(\d+-\d+)\}", r"\\cline{\2}", nxt)
                i += 1
            else:
                ln += r" \hline"
            out.append(ln)
        else:
            out.append(ln)
        i += 1
    return "\n".join(out)


def table_families(lam: float = 4e-3, bold_header: bool = False) -> str:
    """T5: B, D and B + D of the parity-feature and full-record MAP families (PTA prior for B, exact prior for D) at
    lambda = 4e-3, r = 0 and r = 1e-2 (E6_effects.csv; r = 0 equals Stage 2). bold_header: header rows in bold (journal)."""
    e = pd.read_csv(PROC / "E6_effects.csv", dtype={"state": str})
    e = e[(e.mechanism == "readout") & np.isclose(e.lam, lam)]
    rows = []
    for d in (3, 5, 7):
        for st, lab in (("1", r"$\ket{1_L}$"), ("avg", "average")):
            cells = []
            for fam in ("parity", "full"):
                for rr in (0.0, 1e-2):
                    g = e[(e.d == d) & (e.state == st) & (e.family == fam) & np.isclose(e.value, rr)].iloc[0]
                    cells += [_c(float(g.B)), _c(float(g.D)), _c(float(g.B_plus_D))]
            rows.append(f"{d} & {lab} & " + " & ".join(cells) + r" \\")
    head = [r"% Generated by scripts/make_all.py (scripts/phase1_macros.py) from results/processed/E6_effects.csv. DO NOT EDIT.",
            r"\begin{tabular}{cl" + "rrr" * 4 + "}", r"\toprule",
            r" & & \multicolumn{6}{c}{Parity-feature MAP} & \multicolumn{6}{c}{Full-record MAP} \\",
            r"\cmidrule(lr){3-8}\cmidrule(lr){9-14}",
            r" & & \multicolumn{3}{c}{$r = 0$} & \multicolumn{3}{c}{$r = 10^{-2}$} & \multicolumn{3}{c}{$r = 0$} & \multicolumn{3}{c}{$r = 10^{-2}$} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}",
            r"$d$ & State & $B$ & $D$ & $B{+}D$ & $B$ & $D$ & $B{+}D$ & $B$ & $D$ & $B{+}D$ & $B$ & $D$ & $B{+}D$ \\", r"\midrule"]
    if bold_header:
        head = [_bold_row(h) if h.rstrip().endswith("\\\\") else h for h in head]
    return "\n".join(head + rows + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def table_families_col(lam: float = 4e-3) -> str:
    """The table of table_families() reformatted for the 6-page conference version: 9 columns, single-column width, grid
    lines. Same data (E6_effects.csv, readout mechanism, lambda = 4e-3), same rounding (_c). One B column: the PTA-prior
    channel effect at r = 0, which is the same for both decoder families (checked)."""
    e = pd.read_csv(PROC / "E6_effects.csv", dtype={"state": str})
    e = e[(e.mechanism == "readout") & np.isclose(e.lam, lam)]

    def cell(d, st, fam, r, col):
        g = e[(e.d == d) & (e.state == st) & (e.family == fam) & np.isclose(e.value, r)].iloc[0]
        return _c(float(g[col]))

    rows = []
    for d in (3, 5, 7):
        for st, lab in (("1", r"$\ket{1_L}$"), ("avg", "avg.")):
            b = cell(d, st, "parity", 0.0, "B")
            if b != cell(d, st, "full", 0.0, "B"):
                raise RuntimeError(f"B differs between the families at d = {d}, {st}: one B column is not enough")
            cells = [b, cell(d, st, "parity", 0.0, "D"), cell(d, st, "parity", 0.0, "B_plus_D"),
                     cell(d, st, "full", 0.0, "D"), cell(d, st, "full", 0.0, "B_plus_D"),
                     cell(d, st, "parity", 1e-2, "B_plus_D"), cell(d, st, "full", 1e-2, "B_plus_D")]
            rows.append(f"{d} & {lab} & " + " & ".join(cells) + r" \\ \hline")
    head = [r"% Reformatted from tab_families.tex (values copied programmatically, not retyped).",
            r"\begin{tabular}{|c|c|c|c|c|c|c|c|c|}", r"\hline",
            r"\multirow{2}{*}{$d$} & \multirow{2}{*}{State} & \multicolumn{5}{c|}{No readout error} & \multicolumn{2}{c|}{$r=10^{-2}$} \\ \cline{3-9}",
            r" & & $B$ & $D_{\mathrm{par}}$ & $(B{+}D)_{\mathrm{par}}$ & $D_{\mathrm{full}}$ & $(B{+}D)_{\mathrm{full}}$ & $(B{+}D)_{\mathrm{par}}$ & $(B{+}D)_{\mathrm{full}}$ \\ \hline"]
    return "\n".join(head + rows + [r"\end{tabular}"]) + "\n"


PREDICTIONS = (   # (id, abridged statement, opening words of its definition in docs/decisions.md)
    ("P1", r"Exact MAP (full record) $\approx$ `any data qubit reads 1' ($\ge$99.9\% agreement); its $\ket{1_L}$ rate scales as $\lambda^{d}$, the PTA MAP under PTA noise as $\lambda^{(d+1)/2}$", "P{n}. "),
    ("P2", r"End-to-end $B{+}D$ of the full-record MAP decoders is positive and grows with $d$", "P{n}. "),
    ("P3", r"Phase-flip: $B$ depends on $T_2/T_1$, $|B|$ decreasing as $T_2/T_1$ decreases", "P{n}. "),
    ("P4", r"Bit-flip: $B$ exactly independent of $T_2/T_1$", "P{n}. "),
    ("P5", r"Bit-flip $\ket{1_L}$: data-only noise gives $B<0$, ancilla-only noise $B>0$", "P{n}. "),
    ("P6", r"Full-record $D$ and $B{+}D$ shrink monotonically as any $0\to1$ mechanism is added", "P{n}. "),
    ("P7", r"Readout error $10^{-2}$ lowers the full-record $B{+}D$ by at least one decade ($d = 5, 7$)", "P{n}. "),
    ("P8", r"Level-1 model within $\max(0.1, 0.2|B|)$ of the exact $B$ for $\ge$80\% of pattern configurations", "P{n}. "),
    ("P9", r"Level 1 more accurate than level 0 for $\ge$80\% of pattern configurations", "P{n}. "),
    ("P10", r"At fixed $h$, more domain walls $w$ lower $B$", "P{n}. "),
)


def _past(v: str) -> str:
    return {"holds": "held", "fails": "failed"}.get(v, v)


def prediction_verdicts() -> dict[str, str]:
    s2 = json.loads((PROC / "stage2_summary.json").read_text())
    s4 = json.loads((PROC / "stage4_summary.json").read_text())
    e6 = json.loads((PROC / "E6_summary.json").read_text())
    s5 = json.loads((PROC / "stage5_summary.json").read_text())["parity_pta"]
    m = extra()
    p3, p5 = s4["P3"], s4["P5"]
    p1 = s2["P1"]
    return {
        "P1": "mixed: agreement failed in " + f"{len(p1['a_failures'])}/{len(p1['a_all'])} cases; slopes held",
        "P2": f"held ({m['StwoPTwoPos']}/{m['StwoPTwoN']} positive, {m['StwoPTwoGrow']}/{m['StwoPTwoGrowN']} growing)",
        "P3": f"{p3['verdict']} ({p3['n_holds']}/{p3['n_testable']} testable series)",
        "P4": "held (classical model identical)" if s2["P4"]["classical_models_max_abs_difference_across_T2_T1"] == 0 else "failed",
        "P5": f"data-only {_past(p5['data_only']['verdict'])}; ancilla-only {p5['ancilla_only']['verdict']}",
        "P6": f"{e6['P6']['verdict']} ({e6['P6']['n_ok']}/{e6['P6']['n']})",
        "P7": (f"held ({m['EsixPSevenOk']}/{m['EsixPSevenN']})" if m["EsixPSevenOk"] == m["EsixPSevenN"]
               else f"mixed ({m['EsixPSevenOk']}/{m['EsixPSevenN']})"),
        "P8": f"{_past(s5['P8']['verdict'])} ({s5['P8']['n_yes']}/{s5['P8']['n_testable']})",
        "P9": f"{_past(s5['P9']['verdict'])} ({s5['P9']['n_yes']}/{s5['P9']['n_testable']})",
        "P10": f"{_past(s5['P10']['verdict'])} ({s5['P10']['n_holds']}/{s5['P10']['n_testable']} testable pairs)"}


DECISIONS = ROOT / "docs" / "decisions.md"
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December")


def prediction_dates() -> dict[str, str]:
    """{P1: '2026-12-08', ...}: the date of the decision-log entry that first defines each prediction ('P<n>. ...')."""
    text = DECISIONS.read_text(encoding="utf-8")
    out = {}
    for pid, _, key in PREDICTIONS:
        i = text.find(key.format(n=pid[1:]))
        if i < 0:
            raise RuntimeError(f"{pid} is not defined in {DECISIONS}")
        row = text[text.rfind("\n|", 0, i) + 2:]
        out[pid] = row.split("|")[0].strip().split()[0]
    return out


def long_date(iso: str) -> str:
    y, m, d = (int(x) for x in iso.split("-"))
    return f"{d} {MONTHS[m - 1]} {y}"


def date_macros() -> dict[str, str]:
    """Recording dates of the prediction groups for the running text (P1-P5, P6-P7, P8-P10); each group must share
    one date."""
    dt = prediction_dates()
    out = {}
    for name, ids in (("PredDatePOneToFive", ("P1", "P2", "P3", "P4", "P5")), ("PredDatePSixSeven", ("P6", "P7")),
                      ("PredDatePEightToTen", ("P8", "P9", "P10"))):
        ds = {dt[i] for i in ids}
        if len(ds) != 1:
            raise RuntimeError(f"{ids} were recorded on different dates: {ds}")
        out[name] = long_date(ds.pop())
    every = set(dt.values())
    if len(every) == 1:                         # the text says 'P1-P10 were all recorded on <date>'
        out["PredDateAll"] = long_date(every.pop())
    return out


def table_predictions(bold_header: bool = False) -> str:
    v = prediction_verdicts()
    dt = prediction_dates()
    rows = [f"{pid} & {txt} & {dt[pid]} & {v[pid]} \\\\" for pid, txt, _ in PREDICTIONS]
    head = [r"% Generated by scripts/make_all.py (scripts/phase1_macros.py) from the summaries in results/processed and the dates in docs/decisions.md. DO NOT EDIT.",
            r"\begin{tabular}{p{0.6cm}p{9.0cm}p{1.5cm}p{4.5cm}}", r"\toprule",
            r"ID & Prediction (abridged; full text and verdict rules in the decision log) & Recorded & Outcome \\", r"\midrule"]
    if bold_header:
        head = [_bold_row(h) if h.rstrip().endswith("\\\\") else h for h in head]
        head = [h.replace("p{", r">{\raggedright\arraybackslash}p{") if h.startswith(r"\begin{tabular}") else h for h in head]
    return "\n".join(head + rows + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def write_tables(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, text in (("tab_families.tex", table_families()), ("tab_families_col.tex", table_families_col()),
                       ("tab_predictions.tex", table_predictions()),
                       # journal version: bold header rows, grid lines as in the 6-page version
                       ("tab_families_journal.tex", grid_tabular(table_families(bold_header=True))),
                       ("tab_predictions_journal.tex", grid_tabular(table_predictions(bold_header=True)))):
        p = out_dir / name
        p.write_text(text, encoding="utf-8")
        paths.append(p)
    return paths


# ----------------------------------------------------------------------------------------------- abstract
_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def abstract_macros() -> dict:
    """Every number of the approved abstract, derived from the results (docs/claims.md maps each sentence):
      AbsDistMin / AbsDistMax       distances of the repetition codes studied
      AbsParityOrderPhrase          'an order of magnitude' if the most negative headline table B of bit-flip |1_L>, d = 7,
                                    rounds to -1 (|B| in [0.5, 1.5)); raises otherwise
      AbsSteanePct                  the largest Steane |B| as a percentage, rounded to the nearest 10 ('about 20%')
      AbsFullDecadesWord            max full-record B+D at d = 7 (|1_L>, r = 0), rounded to an integer, as a word
      AbsReadoutValue, AbsReadoutPhrase       r = 1e-3 and 'more than half' if the minimum removed fraction over the
                                    d = 5, 7 cases exceeds 50% (raises otherwise)
      AbsExcitationPct, AbsExcitationPhrase   n = 1e-3 as a percentage and 'about half' if the minimum removed fraction
                                    lies within 45-55% ('more than half' above 55%).
      AbsReadoutWords, AbsExcitationWords     r = 1e-3 and n = 1e-3 in words ('one in a thousand', the wording of the
                                    6-page abstract); used only by the journal abstract, which contains no maths."""
    out = {"AbsDistMin": "3", "AbsDistMax": "7"}
    m5 = stage5()
    good = [d for d in (3, 5, 7) if int(m5[f"SfiveTestable{DN[d]}"]) and
            int(m5[f"SfiveAgree{DN[d]}"]) >= 0.5 * int(m5[f"SfiveTestable{DN[d]}"])]
    if good != [3]:
        raise RuntimeError(f"population model agrees at d = {good}: the abstract's 'at distance 3' no longer applies")
    out["AbsModelDist"] = "3"
    p = pd.read_csv(PROC / "stage3_pairs.csv", dtype={"state": str})
    e1 = _headline(p[(p.code == "bitflip_rep_d7") & (p.state == "1") & (p.noise_mode == "all_ops")])
    b = abs(e1.B.min())
    if not 0.5 <= b < 1.5:
        raise RuntimeError(f"bit-flip d = 7 |1_L> table B = {-b}: 'an order of magnitude' no longer applies")
    out["AbsParityOrderPhrase"] = "an order of magnitude"
    st = _headline(p[p.code == "steane"])
    e8 = pd.read_csv(PROC / "E8_steane.csv", dtype={"state": str})
    pct = 100 * (10 ** max(st.B.abs().max(), e8.B.abs().max()) - 1)
    out["AbsSteanePct"] = str(int(round(pct, -1)))
    e = pd.read_csv(PROC / "stage2_effects.csv", dtype={"state": str})
    mx = e[(e.family == "full") & (e.d == 7) & (e.state == "1")].B_plus_D.max()
    out["AbsFullDecadesWord"] = _WORDS[int(round(mx))]
    m = e6()
    r3, n3 = int(m["EsixRemovedReadoutMinusThreeMinPct"]), int(m["EsixRemovedExcitationMinusThreeMinPct"])
    if r3 <= 50:
        raise RuntimeError("readout 1e-3 no longer removes more than half")
    out["AbsReadoutValue"], out["AbsReadoutPhrase"] = "$10^{-3}$", "more than half"
    out["AbsExcitationPct"] = "0.1"
    out["AbsExcitationPhrase"] = "about half" if 45 <= n3 <= 55 else ("more than half" if n3 > 55 else None)
    if out["AbsExcitationPhrase"] is None:
        raise RuntimeError("excitation 1e-3 removes less than 45%")
    out["AbsReadoutWords"] = out["AbsExcitationWords"] = "one in a thousand"   # r = n = 1e-3, as above
    return out


if __name__ == "__main__":
    for k, v in phase1_macros().items():
        print(k, v)
