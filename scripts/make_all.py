"""Generate everything in paper/ that carries a number (project rule: no hand-typed numbers).

    python scripts/make_all.py [--macros-only]

Currently writes paper/generated/results_macros.tex: one LaTeX macro per headline number, recomputed from the saved
batches in results/raw (fixed bootstrap seed, so the file is reproducible). Tables and figures are added in Step 13.

Macro naming (LaTeX command names may contain only letters):
  \\EzeroB<State><Lam><Est|Lo|Hi>   E0 channel effect B (Steane, T2/T1 = 2.0, all_ops) and its 95% bootstrap CI
      <State> = Zero | One | Plus      <Lam> = LamOne (lambda = 1e-3) | LamFour (lambda = 4e-3)
  \\EzeroThreshold, \\EzeroNPass, \\EzeroNConfigs   the pre-registered threshold and the gate outcome
  \\Eone<Count>   E1 counts: NPairs, NPairsZero (B or D undefined), NPairsHeadline (computable and no low_count flag)
  \\EoneB<Min|Max><Code>, \\EoneD<Min|Max><Code>, \\EoneN<Code>   range of B (D) over the HEADLINE configs of a code
      (docs/decisions.md: claims use only configs where every rate has >= 30 failures) and how many there are;
      <Code> = BitflipDThree | PhaseflipDThree | BitflipDFive | PhaseflipDFive | BitflipDSeven | Steane
  \\EoneBLargest<Est|Lo|Hi|Code|State|Lam>, \\EoneDLargest<...>   the headline config with the largest |B| (|D|) and its CI
Numbers are typeset as text with a true minus sign in math mode, e.g. $+0.038$.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import runner  # noqa: E402

STATE_NAME = {"0": "Zero", "1": "One", "+": "Plus"}
LAM_NAME = {1e-3: "LamOne", 4e-3: "LamFour"}
MACRO_PATH = ROOT / "paper" / "generated" / "results_macros.tex"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tex_number(v: float, digits: int = 3) -> str:
    """Signed decimal with a mathematical minus: '$+0.038$' / '$-0.017$' ('$+\\infty$' for open-ended bounds)."""
    if v == float("inf"):
        return "$+\\infty$"
    if v == float("-inf"):
        return "$-\\infty$"
    return f"${v:+.{digits}f}$"


def pct_change(b: float) -> str:
    """Percentage by which a ratio 10**b differs from 1, rounded half up to an integer string ('3' for b = 0.011)."""
    return str(int(math.floor((10 ** b - 1) * 100 + 0.5)))


def tex_lam(lam: float) -> str:
    """lambda in math mode as mantissa times ten to the exponent, e.g. 4 x 10^-3 (mantissa omitted when it is 1)."""
    exp = math.floor(math.log10(lam) + 1e-9)
    mant = lam / 10 ** exp
    m = f"{mant:g}"
    return f"${'' if m == '1' else m + chr(92) + 'times'}10^{{{exp}}}$"


def e0_macros(settings, pairs=None, n_boot=None) -> dict[str, str]:
    """name -> value for the six E0 B values and CIs (+ gate outcome), straight from the finished E0 runs."""
    e0 = _load("e0_report")
    pairs = pairs if pairs is not None else e0.e0_pairs()
    out = {}
    n_pass = 0
    results = []
    for ce, cp in pairs:
        r = e0.evaluate_pair(ce, cp, settings)
        results.append(r)
        b = r["B"]
        n_pass += bool(r["passed"])
        if b.estimate is None:
            raise RuntimeError(f"E0 B not computed for {ce}: no macro can be written")
        base = f"EzeroB{STATE_NAME[ce.state]}{LAM_NAME[ce.lam]}"
        out[base + "Est"] = tex_number(b.estimate)
        out[base + "Lo"] = tex_number(b.ci[0])
        out[base + "Hi"] = tex_number(b.ci[1])
    out["EzeroThreshold"] = f"{e0.THRESHOLD:g}"
    out["EzeroThresholdPct"] = pct_change(e0.THRESHOLD)
    out["EzeroNPass"] = str(n_pass)
    out["EzeroNConfigs"] = str(len(pairs))
    out["EzeroMinFailures"] = str(min(x.k for r in results for ch in ("exact", "pta") for t in ("pta_table", "exact_table")
                                      for x in [r["sets"][ch]["decoders"][t]]))
    ests = [r["B"].estimate for r in results]
    out["EzeroPctMin"], out["EzeroPctMax"] = pct_change(min(ests)), pct_change(max(ests))
    return out


CODE_NAME = {"bitflip_rep_d3": "BitflipDThree", "phaseflip_rep_d3": "PhaseflipDThree", "bitflip_rep_d5": "BitflipDFive",
             "phaseflip_rep_d5": "PhaseflipDFive", "bitflip_rep_d7": "BitflipDSeven", "steane": "Steane"}
E1_SUMMARY = ROOT / "results" / "processed" / "E1_summary.csv"
DIST_NAME = {"bitflip_rep_d3": "DThree", "bitflip_rep_d5": "DFive", "bitflip_rep_d7": "DSeven"}


def tex_text(v: str) -> str:
    return {"0": "$|0_L\\rangle$", "1": "$|1_L\\rangle$", "+": "$|+_L\\rangle$", "-": "$|-_L\\rangle$"}.get(v, v)


def e1_macros(csv_path=E1_SUMMARY) -> dict[str, str]:
    """Headline E1 numbers from E1_summary.csv. Headline = B (D) computable and no low_count flag on the config."""
    import pandas as pd
    df = pd.read_csv(csv_path, dtype={"state": str})
    out = {}
    pairs = df[df.kind == "B"]
    out["EoneNPairs"] = str(len(pairs))
    out["EoneNPairsZero"] = str(int(pairs.zero.sum()))
    out["EoneNPairsHeadline"] = str(int(((pairs.zero == 0) & (pairs.low_count == 0)).sum()))
    for kind in ("B", "D"):
        k = df[df.kind == kind]
        head = k[(k.zero == 0) & (k.low_count == 0) & k.estimate.notna()]
        for code, name in CODE_NAME.items():
            h = head[head.code == code]
            if kind == "B":
                out[f"EoneN{name}"] = str(len(h))
            if h.empty:
                continue
            out[f"Eone{kind}Min{name}"] = tex_number(float(h.estimate.min()))
            out[f"Eone{kind}Max{name}"] = tex_number(float(h.estimate.max()))
        if not head.empty:
            r = head.loc[head.estimate.abs().idxmax()]
            base = f"Eone{kind}Largest"
            out[base + "Est"], out[base + "Lo"], out[base + "Hi"] = (tex_number(float(r[c])) for c in ("estimate", "ci_lo", "ci_hi"))
            out[base + "Code"] = CODE_NAME[r.code]
            out[base + "State"] = tex_text(r.state)
            out[base + "Lam"] = f"{float(r.lam):g}"
            out[base + "LamTex"] = tex_lam(float(r.lam))
            if r.code != "steane":
                out[base + "Dist"] = r.code.rsplit("d", 1)[1]
            if kind == "B":
                out[base + "Factor"] = str(int(math.floor(10 ** abs(float(r.estimate)) + 0.5)))     # exact / PTA rate ratio
            else:
                out[base + "Reduction"] = str(int(math.floor((1 - 10 ** -float(r.estimate)) * 100 + 0.5)))   # percent
    # ---- counts (all pairs, not only headline)
    b_all = df[df.kind == "B"]
    defined = b_all.estimate.notna()
    out["EoneNConfigs"] = str(2 * len(b_all))
    out["EoneNPairsBDefined"] = str(int(defined.sum()))
    out["EoneNPairsLowCount"] = str(int((defined & (b_all.low_count == 1)).sum()))      # B computable but a rate < 30 failures
    # ---- zero-failure pairs: bit-flip |0> (exact channel cannot flip it) and the rest
    zero = b_all[b_all.zero == 1]
    bf0 = zero[zero.code.str.startswith("bitflip_rep") & (zero.state == "0")]
    rates = df[(df.kind == "rate") & (df.decoder == "pta_table")]
    fails = {(r.code, r.state, r.lam, r.set): int(r.failures) for r in rates.itertuples()}
    exact_none = sum(fails[(c.code, c.state, c.lam, "exact")] == 0 for c in bf0.itertuples())
    pta_pred = sum(fails[(c.code, c.state, c.lam, "pta")] > 0 for c in bf0.itertuples())
    out["EoneNZeroBitflipZero"] = str(len(bf0))
    out["EoneNZeroBitflipExactNone"] = str(exact_none)           # text: no failure under the exact channel in all of them
    out["EoneNZeroPtaPredicted"] = str(pta_pred)                 # of those, pairs where the PTA does produce failures
    out["EoneNZeroPtaNone"] = str(len(bf0) - pta_pred)
    out["EoneNZeroOther"] = str(len(zero) - len(bf0))
    # ---- families: min / max of the headline B over the distances of a code family
    head_b = b_all[(b_all.zero == 0) & (b_all.low_count == 0) & b_all.estimate.notna()]
    for fam, prefix in (("Bitflip", "bitflip_rep"), ("Phaseflip", "phaseflip_rep")):
        h = head_b[head_b.code.str.startswith(prefix)]
        if not h.empty:
            out[f"EoneBMin{fam}"], out[f"EoneBMax{fam}"] = tex_number(float(h.estimate.min())), tex_number(float(h.estimate.max()))
    if "EoneBMaxSteane" in out:
        out["EoneSteaneBMaxPct"] = pct_change(float(head_b[head_b.code == "steane"].estimate.max()))
    # ---- phase-flip codes: B depends on the logical state (headline configs only)
    for st, nm in (("+", "Plus"), ("-", "Minus")):
        h = head_b[head_b.code.str.startswith("phaseflip_rep") & (head_b.state == st)]
        if h.empty:
            continue
        if not ((h.estimate > 0).all() if st == "+" else (h.estimate < 0).all()):
            raise RuntimeError(f"phase-flip |{st}>: B does not have one sign over the headline configs; the paper text claims it does")
        out[f"EonePhaseflip{nm}N"] = str(len(h))
        out[f"EonePhaseflip{nm}NIncl"] = str(int(((h.ci_lo <= 0) & (h.ci_hi >= 0)).sum()))      # intervals that include zero
        out[f"EonePhaseflip{nm}BMin"], out[f"EonePhaseflip{nm}BMax"] = tex_number(float(h.estimate.min())), tex_number(float(h.estimate.max()))
        for code, dn in (("phaseflip_rep_d3", "DThree"), ("phaseflip_rep_d5", "DFive")):
            hc = h[h.code == code]
            if not hc.empty:
                big = float(hc.estimate.loc[hc.estimate.abs().idxmax()])
                out[f"EonePhaseflip{nm}{dn}Factor"] = f"{10 ** abs(big):.1f}"                   # exact/PTA ratio at the largest |B|
    # ---- B_naive and the measured offsets, bit-flip |1> (headline configs only, no averaging)
    bn = df[(df.kind == "B") & df.b_naive.notna()]
    codes3 = ("bitflip_rep_d3", "bitflip_rep_d5", "bitflip_rep_d7")
    if not all((bn.code == c).any() for c in codes3):              # partial table (tests, early campaign): no B_naive block
        return out
    for code in codes3:
        out[f"EoneBnaive{DIST_NAME[code]}"] = tex_number(
            float(bn[bn.code == code].b_naive.iloc[0]))
    out["EoneBnaiveSlope"] = f"{math.log10(2):.2f}"
    out["EoneBnaiveInc"] = tex_number(-math.log10(2))
    for lam, lname in ((4e-3, "LamFour"), (8e-3, "LamEight")):
        offs = []
        for code in ("bitflip_rep_d3", "bitflip_rep_d5", "bitflip_rep_d7"):
            r = bn[(bn.code == code) & (abs(bn.lam - lam) < 1e-12)]
            if len(r) != 1:
                raise RuntimeError(f"no B row for {code} at lambda {lam}")
            r = r.iloc[0]
            if r.zero == 1 or r.low_count == 1 or pd.isna(r.estimate) or not (math.isfinite(r.ci_lo) and math.isfinite(r.ci_hi)):
                raise RuntimeError(f"{code} at lambda {lam} is not a headline config: the offset macro would break the rule")
            base = f"EoneOff{lname}{DIST_NAME[code]}"
            off = float(r.estimate - r.b_naive)
            offs.append(off)
            out[base + "Est"], out[base + "Lo"], out[base + "Hi"] = (tex_number(float(r[c]) - float(r.b_naive))
                                                                    for c in ("estimate", "ci_lo", "ci_hi"))
        out[f"EoneOff{lname}Min"], out[f"EoneOff{lname}Max"] = tex_number(min(offs)), tex_number(max(offs))
    return out


E2E3_NUMBERS = ROOT / "results" / "processed" / "E2E3_numbers.json"
MECH_NUMBERS = ROOT / "results" / "processed" / "mechanism_numbers.json"
LAM_TAG = {"0.004": "LamFour", "0.008": "LamEight"}


def _pct(x: float) -> str:
    return str(int(math.floor(100 * x + 0.5)))


def e2e3_macros(path=E2E3_NUMBERS) -> dict[str, str]:
    """E2/E3 headline numbers from E2E3_numbers.json (written by scripts/e2e3_report.py from the saved runs)."""
    import json
    n = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "EtwoNIndepTestable": str(n["indep_testable"]), "EtwoNIndepHeld": str(n["indep_held"]),
        "EtwoNIndepUntestable": str(n["indep_untestable"]),
        "EtwoVarN": str(n["var_n"]), "EtwoVarHeld": str(n["var_held"]),
        "EtwoSecN": str(n["secvar_comparisons"]), "EtwoSecK": str(n["secvar_excluding_zero"]),
        "EtwoSecExpected": f"{n['secvar_expected_by_chance']:.1f}", "EtwoSecPAny": _pct(n["secvar_p_at_least_one"]),
        "EtwoResetNegMin": tex_number(n["reset_neg_min"]), "EtwoResetNegMax": tex_number(n["reset_neg_max"]),
        "EtwoResetPlusMin": tex_number(n["reset_pos_min"]), "EtwoResetPlusMax": tex_number(n["reset_pos_max"]),
        "EtwoResetGrowN": str(n["reset_grow_series"]),
        "EtwoSteaneAbsBMin": f"{n['steane_absB_min']:.2f}", "EtwoSteaneAbsBMax": f"{n['steane_absB_max']:.2f}",
        "EthreeNTestable": str(n["mode_testable"]), "EthreeNHeld": str(n["mode_held"]),
        "EthreeNUntestable": str(n["mode_untestable"]),
        "EthreeMeasBMin": tex_number(n["meas_B_min"]), "EthreeMeasBMax": tex_number(n["meas_B_max"]),
        "EthreeAllBMin": tex_number(n["all_B_min"]), "EthreeAllBMax": tex_number(n["all_B_max"]),
        "EthreeLerFracMin": _pct(n["meas_ler_fraction_min"]), "EthreeLerFracMax": _pct(n["meas_ler_fraction_max"]),
    }


def mechanism_macros(path=MECH_NUMBERS) -> dict[str, str]:
    """Exploratory mechanism-check numbers from mechanism_numbers.json (written by scripts/mechanism_check.py)."""
    import json
    n = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {"EmechNSettings": str(n["n_settings"]), "EmechNRuns": str(n["n_runs"])}
    for lam, tag in LAM_TAG.items():
        out[f"EmechBaseDiff{tag}"] = tex_number(n[f"baseline_diff_{lam}"])
        for key, name in ((f"diff_{lam}", "Diff"), (f"B_plus_{lam}", "BPlus"), (f"B_minus_{lam}", "BMinus")):
            est, lo, hi = n[key]
            out[f"Emech{name}{tag}Est"], out[f"Emech{name}{tag}Lo"], out[f"Emech{name}{tag}Hi"] = (tex_number(v) for v in (est, lo, hi))
    return out


DIAGNOSTICS = ROOT / "results" / "processed" / "diagnostics.csv"
MUTATION_SUMMARY = ROOT / "results" / "processed" / "mutation_summary.json"
PRETTY_CODE = {"bitflip_rep_d3": "bit-flip $d=3$", "bitflip_rep_d5": "bit-flip $d=5$", "bitflip_rep_d7": "bit-flip $d=7$",
               "phaseflip_rep_d3": "phase-flip $d=3$", "phaseflip_rep_d5": "phase-flip $d=5$", "steane": "Steane"}


def version_macros() -> dict[str, str]:
    """Versions of the software that produced the results, read from the installed packages (they equal requirements.txt)."""
    from importlib.metadata import version
    return {"VerPython": sys.version.split()[0], "VerQiskit": version("qiskit"), "VerAer": version("qiskit-aer"),
            "VerStim": version("stim"), "VerPyMatching": version("pymatching")}


def mutation_macros(path=MUTATION_SUMMARY) -> dict[str, str]:
    """Number of deliberate faults that the scripted mutation checks inject and catch (scripts/mutation_check*.py)."""
    import json
    n = json.loads(Path(path).read_text(encoding="utf-8"))
    total = sum(v["total"] for v in n.values())
    caught = sum(v["caught"] for v in n.values())
    if caught != total:
        raise RuntimeError(f"mutation checks missed or skipped faults: {n}")
    return {"EmutN": str(total), "EmutNScheduler": str(n["scheduler_builders"]["total"]), "EmutNDecoders": str(n["decoders"]["total"])}


def e1_zero_and_diagnostic_macros(e1_csv=E1_SUMMARY, diag_csv=DIAGNOSTICS) -> dict[str, str]:
    """(i) the E1 zero-failure configurations other than bit-flip |0>, listed per channel; (ii) the headline D < 0 configurations
    with the disagreement and fallback fractions of the diagnostics; (iii) the fallback of the PTA-trained table for d = 7."""
    import pandas as pd
    df = pd.read_csv(e1_csv, dtype={"state": str})
    dg = pd.read_csv(diag_csv, dtype={"state": str})
    out = {}
    # ---- zero-failure pairs other than bit-flip |0>: zero under a channel = no failure with either table on that test set
    b = df[(df.kind == "B") & (df.zero == 1)]
    other = b[~(b.code.str.startswith("bitflip_rep") & (b.state == "0"))]
    rates = df[(df.kind == "rate") & df.decoder.isin(["pta_table", "exact_table"])]
    items, counts = [], {"exact": 0, "pta": 0, "both": 0}
    for r in other.itertuples():
        q = rates[(rates.code == r.code) & (rates.state == r.state) & ((rates.lam - r.lam).abs() < 1e-12)]
        none = {ch: int(q[q.set == ch].failures.sum()) == 0 for ch in ("exact", "pta")}
        which = "both" if all(none.values()) else ("exact" if none["exact"] else ("pta" if none["pta"] else None))
        if which is None:
            raise RuntimeError(f"{r.code} |{r.state}> lam={r.lam}: a zero pair without a zero channel (B or D undefined for another reason)")
        counts[which] += 1
        label = {"both": "under both channels", "exact": "under the exact channel only", "pta": "under the PTA only"}[which]
        items.append(f"{PRETTY_CODE[r.code]}, {tex_text(r.state)}, $\\lambda =$ {tex_lam(float(r.lam))} ({label})")
    out["EoneZeroOtherExactOnly"], out["EoneZeroOtherPtaOnly"], out["EoneZeroOtherBoth"] = (str(counts[k]) for k in ("exact", "pta", "both"))
    out["EoneZeroOtherList"] = "; ".join(items)
    # ---- D < 0 among the headline D configurations
    dd = df[(df.kind == "D") & (df.zero == 0) & (df.low_count == 0) & df.estimate.notna()]
    neg = dd[dd.estimate < 0]
    excl = neg[neg.ci_hi < 0]
    out["EoneDHeadN"], out["EoneDNegN"], out["EoneDNegExclN"] = str(len(dd)), str(len(neg)), str(len(excl))
    out["EoneDNegExclExpected"] = f"{0.025 * len(dd):.1f}"
    if len(excl) == 1:
        f = excl.iloc[0]
        row = dg[(dg.set == "exact") & (dg.code == f.code) & (dg.state == f.state) & ((dg.lam - f.lam).abs() < 1e-12)].iloc[0]
        out["EdiagFlagDist"] = f.code.rsplit("d", 1)[1]
        out["EdiagFlagState"] = tex_text(f.state)
        out["EdiagFlagLamTex"] = tex_lam(float(f.lam))
        out["EdiagFlagEst"], out["EdiagFlagLo"], out["EdiagFlagHi"] = (tex_number(float(f[c])) for c in ("estimate", "ci_lo", "ci_hi"))
        out["EdiagFlagDisagree"] = f"{100 * row.disagree_frac:.3f}"
        out["EdiagFlagFbPta"], out["EdiagFlagFbExact"] = f"{100 * row.fallback_pta_table:.1f}", f"{100 * row.fallback_exact_table:.1f}"
    else:
        raise RuntimeError(f"expected exactly one headline D<0 configuration with a CI excluding 0, found {len(excl)}")
    # ---- fallback of the PTA-trained table for bit-flip d = 7 (exact test set)
    d7 = dg[(dg.set == "exact") & (dg.code == "bitflip_rep_d7")]
    out["EdiagFallbackDSevenMax"] = f"{100 * d7.fallback_pta_table.max():.1f}"
    return out


E1_INCREMENT_LAMBDAS = ((4e-3, "LamFour"),)


def e1_increment_macros(settings, n_boot: int = 4000) -> dict[str, str]:
    """B(d=5) - B(d=3) and B(d=7) - B(d=5) for bit-flip |1>, with bootstrap CIs, at lambda = 4e-3 (headline configs).

    B of different distances come from independent test sets, so they are bootstrapped with DIFFERENT seeds and the
    interval is that of the replicate-wise difference (stats.effect_difference). Needs the saved batches."""
    from src import campaign, stats
    e1 = _load("e1_report")
    out = {}
    for lam, lname in E1_INCREMENT_LAMBDAS:
        B = {}
        for d in (3, 5, 7):
            code = f"bitflip_rep_d{d}"
            ce = campaign.CampaignConfig(code, "1", lam, "exact", 1.0, "all_ops")
            cp = campaign.CampaignConfig(code, "1", lam, "pta", 1.0, "all_ops")
            r = e1.evaluate_pair(ce, cp, settings, seed=1000 + d, n_boot=n_boot)
            if r["zero"] or r["low_count"] or r["B"].estimate is None:
                raise RuntimeError(f"{code} at lambda {lam} is not a headline config")
            B[d] = r["B"]
        for a, b, name in ((5, 3, "DThreeToFive"), (7, 5, "DFiveToSeven")):
            ch = stats.effect_difference(B[a], B[b])
            if ch.change is None or ch.n_undefined:
                raise RuntimeError(f"increment {name} has undefined bootstrap replicates")
            out[f"EoneInc{lname}{name}Est"] = tex_number(ch.change)
            out[f"EoneInc{lname}{name}Lo"], out[f"EoneInc{lname}{name}Hi"] = tex_number(ch.ci[0]), tex_number(ch.ci[1])
    return out


_NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
# count macros that appear in running text; each gets a spelled-out twin '<name>W' (numbers below ten as words)
WORD_COUNTS = ("EzeroNPass", "EzeroNConfigs", "EoneNPairsLowCount", "EoneNZeroPtaNone", "EoneNZeroOther",
               "EoneZeroOtherExactOnly", "EoneZeroOtherPtaOnly", "EoneZeroOtherBoth", "EoneDNegN", "EoneDNegExclN",
               "EtwoNIndepUntestable", "EtwoResetGrowN", "EthreeNTestable", "EthreeNUntestable", "EmechNSettings",
               "EmechNRuns", "EmutN", "EmutNScheduler", "EmutNDecoders")


def number_word(n: int) -> str:
    """Numbers below ten are spelled out in running text, larger ones stay digits."""
    return _NUMBER_WORDS[n] if 0 <= n < 10 else str(n)


def _all_or_k_of_n(k: int, n: int, noun: str) -> str:
    """'all six <noun>' (k == n), 'none of the six <noun>' (k == 0), otherwise 'k of the n <noun>' (numbers below ten spelled out)."""
    if k == n:
        return f"all {number_word(n)} {noun}"
    return f"none of the {number_word(n)} {noun}" if k == 0 else f"{number_word(k)} of the {number_word(n)} {noun}"


def text_macros(macros: dict[str, str]) -> dict[str, str]:
    """Spelled-out counts and ready-made phrases (all six, neither, one of six) derived from the numeric macros."""
    out = {f"{k}W": number_word(int(macros[k])) for k in WORD_COUNTS if k in macros}

    def ints(*names):
        return [int(macros[k]) for k in names] if all(k in macros for k in names) else None
    if (v := ints("EzeroNPass", "EzeroNConfigs")):
        out["EzeroMetPhrase"] = _all_or_k_of_n(*v, "configurations").capitalize()
    if (v := ints("EoneNZeroBitflipExactNone", "EoneNZeroBitflipZero")):
        out["EoneBitflipZeroPhrase"] = _all_or_k_of_n(*v, "configurations")
    if (v := ints("EtwoNIndepHeld", "EtwoNIndepTestable")):
        out["EtwoIndepHeldPhrase"] = _all_or_k_of_n(*v, "testable series")
    if (v := ints("EtwoVarHeld", "EtwoVarN")):
        k, n = v
        out["EtwoVarHeldPhrase"] = ("neither noise strength" if (k, n) == (0, 2) else f"none of the {number_word(n)} noise strengths" if k == 0
                                    else "both noise strengths" if (k, n) == (2, 2) else _all_or_k_of_n(k, n, "noise strengths"))
    if (v := ints("EtwoSecK", "EtwoSecN")):
        out["EtwoSecMetPhrase"] = f"{number_word(v[0])} of {number_word(v[1])} comparisons"
    for sign in ("Plus", "Minus"):
        if (v := ints(f"EonePhaseflip{sign}NIncl", f"EonePhaseflip{sign}N")):
            out[f"EonePhaseflip{sign}InclPhrase"] = _all_or_k_of_n(*v, "configurations")
    if (v := ints("EthreeNHeld", "EthreeNTestable")):
        out["EthreeHeldPhrase"] = _all_or_k_of_n(*v, "testable noise strengths")
    return out


def render_macros(macros: dict[str, str]) -> str:
    lines = ["% Generated by scripts/make_all.py from results/raw. DO NOT EDIT BY HAND.",
             "% One macro per headline number; see the docstring of scripts/make_all.py for the naming scheme."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    return "\n".join(lines) + "\n"


def write_macros(path: Path, macros: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_macros(macros), encoding="utf-8")


# ------------------------------------------------------------------------------------------ LaTeX compile
def find_tectonic() -> str | None:
    """$TECTONIC, then the project-local .tools/tectonic/tectonic[.exe], then PATH."""
    cands = [os.environ.get("TECTONIC"), str(ROOT / ".tools" / "tectonic" / "tectonic.exe"),
             str(ROOT / ".tools" / "tectonic" / "tectonic")]
    for c in cands:
        if c and Path(c).exists():
            return c
    return shutil.which("tectonic")


def parse_tex_log(log: str) -> dict:
    """Problems in the LAST TeX pass of a Tectonic/LaTeX log: undefined references or citations, errors, overfull boxes.
    (Earlier passes legitimately contain undefined labels; only what survives the final pass counts.)"""
    last = log.split("Rerunning TeX")[-1] if "Rerunning TeX" in log else log
    return {"undefined": re.findall(r"(?:Reference|Citation) `([^']+)'[^\n]*undefined", last),
            "errors": re.findall(r"^!.*$", last, flags=re.M),
            "overfull": re.findall(r"Overfull \\[hv]box \(([\d.]+)pt too (?:wide|high)\)", last)}


def compile_paper(main_tex: Path | None = None, tectonic: str | None = None, log=print) -> dict:
    """Compile paper/main.tex with Tectonic into paper/build/. Raises on a failed build, undefined references/citations or
    TeX errors; overfull boxes are reported (they are layout, not content). Returns the parsed log summary."""
    main_tex = main_tex or ROOT / "paper" / "main.tex"
    tectonic = tectonic or find_tectonic()
    if tectonic is None:
        raise RuntimeError("Tectonic not found (set TECTONIC or install it under .tools/tectonic): cannot compile the paper")
    out = main_tex.parent / "build"
    out.mkdir(exist_ok=True)
    for f in out.glob("*"):
        f.unlink()
    proc = subprocess.run([tectonic, "-X", "compile", main_tex.name, "--outdir", "build", "--keep-logs"], cwd=main_tex.parent,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    logfile = out / (main_tex.stem + ".log")
    summary = parse_tex_log(logfile.read_text(encoding="utf-8", errors="replace") if logfile.exists() else proc.stdout + proc.stderr)
    if proc.returncode != 0 or not (out / (main_tex.stem + ".pdf")).exists():
        raise RuntimeError(f"Tectonic failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}")
    if summary["errors"] or summary["undefined"]:
        raise RuntimeError(f"LaTeX problems: errors={summary['errors']} undefined={sorted(set(summary['undefined']))}")
    log(f"compiled {main_tex.name} -> {out / (main_tex.stem + '.pdf')}; overfull boxes: {summary['overfull'] or 'none'}")
    return summary


def export_overleaf(log=print):
    """Build dist/overleaf.zip (main.tex, macros, only the figures main.tex includes) and compile the exported copy."""
    return _load("export_overleaf").export(log=log)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--macros-only", action="store_true", help="(default behaviour for now; tables/figures come in Step 13)")
    ap.add_argument("--out", type=Path, default=MACRO_PATH)
    ap.add_argument("--no-compile", action="store_true", help="skip the LaTeX compile of paper/main.tex")
    ap.add_argument("--no-export", action="store_true", help="skip building dist/overleaf.zip")
    ap.add_argument("--compile-only", action="store_true", help="only compile paper/main.tex (macros and figures as they are)")
    args = ap.parse_args(argv)
    if args.compile_only:
        compile_paper()
        if not args.no_export:
            export_overleaf()
        return 0
    macros = e0_macros(runner.Settings.from_common())
    if E1_SUMMARY.exists():
        macros.update(e1_macros(E1_SUMMARY))
        macros.update(e1_increment_macros(runner.Settings.from_common()))
        if E2E3_NUMBERS.exists():
            macros.update(e2e3_macros())
        if MECH_NUMBERS.exists():
            macros.update(mechanism_macros())
        if DIAGNOSTICS.exists():
            macros.update(e1_zero_and_diagnostic_macros())
        if MUTATION_SUMMARY.exists():
            macros.update(mutation_macros())
        if (ROOT / "results" / "processed" / "stage5_summary.json").exists():
            p1 = _load("phase1_macros")
            macros.update(p1.phase1_macros())                          # Stage 2, 3, E6, E7, E8, Stage 5
            p1.write_tables(args.out.parent)                           # generated/tab_families.tex, tab_predictions.tex
            spec1 = importlib.util.spec_from_file_location("phase1_figures", ROOT / "analysis" / "phase1_figures.py")
            f1 = importlib.util.module_from_spec(spec1)
            spec1.loader.exec_module(f1)
            print(f"wrote {len(f1.make_phase1_figures(ROOT / 'figures'))} Phase 1 figures to figures/")
        macros.update(version_macros())
        macros.update(text_macros(macros))
        spec =importlib.util.spec_from_file_location("e1_figures", ROOT / "analysis" / "e1_figures.py")
        figs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(figs)
        written = figs.make_e1_figures(E1_SUMMARY, ROOT / "figures")
        print(f"wrote {len(written)} E1 figures to figures/")
    write_macros(args.out, macros)
    print(f"wrote {args.out} ({len(macros)} macros)")
    if not args.no_compile and (ROOT / "paper" / "main.tex").exists():
        compile_paper()
        if not args.no_export:
            export_overleaf()
    return 0


if __name__ == "__main__":
    sys.exit(main())
