"""E2/E3 report: channel effect B against T2/T1 (E2) and noise placement (E3), judged against the pre-registered predictions.

    python scripts/e2e3_report.py [--out results/processed/E2E3_report.md]

Predictions (docs/decisions.md, logged 2026-11-24 before any E2/E3 run; PRIMARY and SECONDARY are judged and reported separately):
  (a) PRIMARY   B for bit-flip d5 and Steane |0>, |1> is approximately independent of T2/T1: for every T2/T1 the 95% CI of
                B overlaps that of B(T2/T1 = 1.0), or |B| is within a factor of 2 of |B(1.0)| with the same sign.
      SECONDARY (a') |B(T2/T1) - B(1.0)| <= 0.1, or the two 95% CIs overlap, for every T2/T1 (added after E2 began).
  (b) PRIMARY   B for Steane |+> varies with T2/T1: at least one pair of T2/T1 values has non-overlapping 95% CIs.
      SECONDARY (b') at least one T2/T1 gives a B difference from T2/T1 = 1.0 whose 95% CI (independent bootstraps) excludes 0.
  (c) E3        B for bit-flip d5 |1> in meas_only mode has the sign of its all_ops value and |B| within a factor of 2 of it.
Only headline configurations (>= 30 failures in every rate, B computable) are judged; the others are listed as not testable.
T2/T1 = 1.0 and the all_ops side of E3 are the E1 configs (same runs, reused). Nothing is simulated here.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import math
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import campaign, runner, stats  # noqa: E402

_spec = importlib.util.spec_from_file_location("e1_report", ROOT / "scripts" / "e1_report.py")
e1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e1)

E2_SERIES = (("bitflip_rep_d5", "0"), ("bitflip_rep_d5", "1"), ("steane", "0"), ("steane", "1"), ("steane", "+"))
RATIOS = (0.5, 1.0, 1.5, 2.0)
RESET_RATIOS = (1.5, 2.0)
LAMS = (1e-3, 4e-3)
E3_LAMS = (2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3)      # the full lambda grid
FACTOR2 = math.log10(2)
STRICT_DELTA = 0.1
N_BOOT = 4000
NUMBERS = ROOT / "results" / "processed" / "E2E3_numbers.json"


def cfg(code, state, lam, channel, ratio, mode="all_ops"):
    return campaign.CampaignConfig(code, state, lam, channel, float(ratio), mode)


def seed_for(*key) -> int:
    """Distinct, reproducible bootstrap seed per setting: B of different settings must use independent resampling noise."""
    return zlib.crc32(repr(key).encode()) % (2 ** 31)


def is_complete(c, settings):
    return runner.done_path(settings, runner.make_run_config(c, settings)).exists()


def evaluate_setting(code, state, lam, ratio, mode, settings, n_boot=N_BOOT):
    """B and D of one setting (exact vs PTA) and, for T2/T1 > 1 with a reset config, the reset-approximation rate. None if the
    exact/PTA pair is incomplete."""
    ce, cp = cfg(code, state, lam, "exact", ratio, mode), cfg(code, state, lam, "pta", ratio, mode)
    if not (is_complete(ce, settings) and is_complete(cp, settings)):
        return None
    r = e1.evaluate_pair(ce, cp, settings, seed=seed_for(code, state, lam, ratio, mode), n_boot=n_boot)
    r["headline"] = e1.is_headline(r)
    cr = cfg(code, state, lam, "reset", ratio, mode)
    if ratio in RESET_RATIOS and mode == "all_ops" and is_complete(cr, settings):
        group = runner.build_group(ce, settings)
        bits_reset = runner.per_shot_failures(cr, settings, group)["pta_table"]
        bits_exact = runner.per_shot_failures(ce, settings, group)["pta_table"]
        r["reset"] = stats.rate(bits_reset)
        r["reset_vs_exact"] = stats.log10_ratio_bootstrap(bits_reset, bits_exact, paired=False, n_boot=n_boot,
                                                          seed=seed_for("reset", code, state, lam, ratio))
    return r


# ------------------------------------------------------------------------------------------------ decision rules
def ci_overlap(a, b) -> bool:
    return a.ci is not None and b.ci is not None and a.ci[0] <= b.ci[1] and b.ci[0] <= a.ci[1]


def within_factor2(b, ref) -> bool:
    """Same sign and |B| within a factor of 2 of the reference (both non-zero)."""
    return b.estimate * ref.estimate > 0 and abs(math.log10(abs(b.estimate) / abs(ref.estimate))) <= FACTOR2


def primary_independence(series: dict):
    """(a) for one (code, state, lambda): series maps T2/T1 -> result (with 'B', 'headline'). Returns (verdict, details)
    where verdict is True / False / None (not testable), details the per-ratio checks."""
    ref = series.get(1.0)
    if ref is None or not ref["headline"]:
        return None, []
    rows = []
    for r in sorted(series):
        if r == 1.0 or not series[r]["headline"]:
            continue
        b, b1 = series[r]["B"], ref["B"]
        rows.append((r, ci_overlap(b, b1), within_factor2(b, b1)))
    if not rows:
        return None, []
    return all(o or f for _, o, f in rows), rows


def secondary_independence(series: dict):
    """(a') |B - B(1.0)| <= 0.1 or overlapping CIs for every other T2/T1."""
    ref = series.get(1.0)
    if ref is None or not ref["headline"]:
        return None, []
    rows = []
    for r in sorted(series):
        if r == 1.0 or not series[r]["headline"]:
            continue
        b, b1 = series[r]["B"], ref["B"]
        d = b.estimate - b1.estimate
        rows.append((r, d, ci_overlap(b, b1), abs(d) <= STRICT_DELTA or ci_overlap(b, b1)))
    if not rows:
        return None, []
    return all(ok for *_, ok in rows), rows


def primary_variation(series: dict):
    """(b) at least one pair of T2/T1 values with non-overlapping 95% CIs. Returns (verdict, [(r1, r2)...])."""
    ok = {r: v for r, v in series.items() if v["headline"]}
    if len(ok) < 2:
        return None, []
    pairs = [(r1, r2) for i, r1 in enumerate(sorted(ok)) for r2 in sorted(ok)[i + 1:] if not ci_overlap(ok[r1]["B"], ok[r2]["B"])]
    return bool(pairs), pairs


def secondary_variation(series: dict, n_boot=N_BOOT):
    """(b') a difference from T2/T1 = 1.0 whose CI (replicate-wise, independent bootstraps) excludes 0. Returns
    (verdict, [(ratio, change, ci)...])."""
    ref = series.get(1.0)
    if ref is None or not ref["headline"]:
        return None, []
    rows = []
    for r in sorted(series):
        if r == 1.0 or not series[r]["headline"]:
            continue
        ch = stats.effect_difference(series[r]["B"], ref["B"])
        if ch.change is None or ch.n_undefined:
            continue
        rows.append((r, ch.change, ch.ci, not (ch.ci[0] <= 0 <= ch.ci[1])))
    if not rows:
        return None, []
    return any(x[3] for x in rows), rows


def mode_check(meas, allops):
    """(c) meas_only B keeps the sign of the all_ops B, |B| within a factor of 2. None if either is not a headline config."""
    if meas is None or allops is None or not (meas["headline"] and allops["headline"]):
        return None
    return within_factor2(meas["B"], allops["B"])


# ------------------------------------------------------------------------------------------------------ formatting
def _yn(v):
    return "not testable" if v is None else ("**yes**" if v else "**no**")


def fmt(r):
    est, ci = e1.fmt_effect(r["B"])
    return f"{est} {ci}"


def series_of(results, code, state, lam):
    return {r: results[(code, state, lam, r, "all_ops")] for r in RATIOS if results.get((code, state, lam, r, "all_ops")) is not None}


def summary(results, n_boot=N_BOOT) -> dict:
    """Plain numbers behind the prose of the paper (written to E2E3_numbers.json; make_all.py turns them into macros).
    Raises if a statement the paper makes about the reset approximation (sign per state, growth with T2/T1) is not true."""
    out = {}
    ind = [primary_independence(series_of(results, c, st, lam))[0] for c, st in E2_SERIES if st != "+" for lam in LAMS]
    out["indep_testable"] = sum(v is not None for v in ind)
    out["indep_held"] = sum(v is True for v in ind)
    out["indep_untestable"] = sum(v is None for v in ind)
    # |B| of the Steane |0> and |1> series over all T2/T1 (headline configs only): shows how little the independence test can detect
    sb = [abs(v["B"].estimate) for st in ("0", "1") for lam in LAMS for v in series_of(results, "steane", st, lam).values() if v["headline"]]
    out["steane_absB_min"], out["steane_absB_max"] = min(sb), max(sb)
    var = [primary_variation(series_of(results, "steane", "+", lam))[0] for lam in LAMS]
    out["var_n"], out["var_held"] = sum(v is not None for v in var), sum(v is True for v in var)
    rows = [row for lam in LAMS for row in secondary_variation(series_of(results, "steane", "+", lam), n_boot)[1]]
    out["secvar_comparisons"] = len(rows)
    out["secvar_excluding_zero"] = sum(bool(r[3]) for r in rows)
    out["secvar_expected_by_chance"] = 0.05 * len(rows)
    out["secvar_p_at_least_one"] = 1 - 0.95 ** len(rows)
    # reset approximation: log10(p_reset / p_exact), only configs with >= 30 failures in the reset and the exact rate
    neg, pos, grow = [], [], 0
    for code, state in E2_SERIES:
        for lam in LAMS:
            vals = {}
            for ratio in RESET_RATIOS:
                r = results.get((code, state, lam, ratio, "all_ops"))
                if r is None or "reset" not in r or r["reset_vs_exact"].estimate is None:
                    continue
                if r["reset"].k < stats.LOW_COUNT or r["reset_vs_exact"].y.k < stats.LOW_COUNT:
                    continue
                vals[ratio] = r["reset_vs_exact"].estimate
            if len(vals) != 2:
                continue
            (pos if (code, state) == ("steane", "+") else neg).extend(vals.values())
            if abs(vals[2.0]) <= abs(vals[1.5]):
                raise RuntimeError(f"reset deviation does not grow from T2/T1 = 1.5 to 2.0 for {code} |{state}> lam={lam}")
            grow += 1
    if not neg or not pos or max(neg) >= 0 or min(pos) <= 0:
        raise RuntimeError("reset deviation is not negative for the bit-flip code / Steane |0>,|1> and positive for Steane |+>")
    out.update(reset_neg_min=min(neg), reset_neg_max=max(neg), reset_pos_min=min(pos), reset_pos_max=max(pos), reset_grow_series=grow)
    # E3 (c): bit-flip d5 |1>, meas_only vs all_ops at every lambda
    checks, bm, ba, frac = [], [], [], []
    for lam in E3_LAMS:
        a, m = results.get(("bitflip_rep_d5", "1", lam, 1.0, "all_ops")), results.get(("bitflip_rep_d5", "1", lam, 1.0, "meas_only"))
        v = mode_check(m, a)
        checks.append(v)
        if v is not None:
            bm.append(m["B"].estimate)
            ba.append(a["B"].estimate)
            frac.append(m["sets"]["exact"]["pta_table"].p / a["sets"]["exact"]["pta_table"].p)
    out.update(mode_testable=sum(v is not None for v in checks), mode_held=sum(v is True for v in checks),
               mode_untestable=sum(v is None for v in checks), meas_B_min=min(bm), meas_B_max=max(bm),
               all_B_min=min(ba), all_B_max=max(ba), meas_ler_fraction_min=min(frac), meas_ler_fraction_max=max(frac))
    return out


def build_report(settings, n_boot=N_BOOT, log=print):
    results = {}
    for code, state in E2_SERIES:
        for lam in LAMS:
            for ratio in RATIOS:
                results[(code, state, lam, ratio, "all_ops")] = evaluate_setting(code, state, lam, ratio, "all_ops", settings, n_boot)
    for lam in E3_LAMS:
        for code, state in E2_SERIES:
            results[(code, state, lam, 1.0, "meas_only")] = evaluate_setting(code, state, lam, 1.0, "meas_only", settings, n_boot)
            if (code, state, lam, 1.0, "all_ops") not in results:                       # E1 run, not yet evaluated above
                results[(code, state, lam, 1.0, "all_ops")] = evaluate_setting(code, state, lam, 1.0, "all_ops", settings, n_boot)
    commit, dirty = runner.git_info()
    md = ["# E2/E3 report: T2/T1 sweep and noise placement", "",
          f"Generated {datetime.datetime.now().isoformat(timespec='seconds')}, git {commit[:10]}{' (dirty)' if dirty else ''}.", "",
          "B = log10(p_PTA / p_exact), PTA-trained table on both test sets (as in E1); 95% bootstrap CI. Headline rule: only "
          "configs with >= 30 failures in every rate are judged; hollow = low_count. T2/T1 = 1.0 and all_ops are the E1 runs.", ""]
    # ---------------------------------------------------------------- E2 table
    md += ["## E2: B versus T2/T1 (all_ops)", "", "| code | state | λ | " + " | ".join(f"T2/T1 = {r:g}" for r in RATIOS) + " |",
           "|---|---|---|" + "---|" * len(RATIOS)]
    for code, state in E2_SERIES:
        for lam in LAMS:
            cells = []
            for ratio in RATIOS:
                r = results[(code, state, lam, ratio, "all_ops")]
                cells.append("pending" if r is None else fmt(r) + ("" if r["headline"] else " (low/zero)"))
            md.append(f"| {code} | \\|{state}⟩ | {lam:g} | " + " | ".join(cells) + " |")
    md.append("")
    series = lambda code, state, lam: {r: results[(code, state, lam, r, "all_ops")] for r in RATIOS
                                       if results[(code, state, lam, r, "all_ops")] is not None}
    # ---------------------------------------------------------------- predictions
    md += ["## Pre-registered predictions: PRIMARY", "",
           "### (a) B approximately independent of T2/T1 (bit-flip d5, Steane |0⟩ and |1⟩)", "",
           "Rule: every T2/T1 has a CI overlapping that of T2/T1 = 1.0, or the same sign and |B| within a factor 2.", "",
           "| code | state | λ | holds | per T2/T1: (overlap, factor-2) |", "|---|---|---|---|---|"]
    for code, state in E2_SERIES:
        if state == "+":
            continue
        for lam in LAMS:
            v, rows = primary_independence(series(code, state, lam))
            md.append(f"| {code} | \\|{state}⟩ | {lam:g} | {_yn(v)} | " + "; ".join(f"{r:g}: ({int(o)}, {int(f)})" for r, o, f in rows) + " |")
    md += ["", "### (b) B for Steane |+⟩ varies with T2/T1", "",
           "Rule: at least one pair of T2/T1 values with non-overlapping 95% CIs.", "",
           "| λ | holds | non-overlapping pairs |", "|---|---|---|"]
    for lam in LAMS:
        v, pairs = primary_variation(series("steane", "+", lam))
        md.append(f"| {lam:g} | {_yn(v)} | " + ", ".join(f"({a:g}, {b:g})" for a, b in pairs) + " |")
    md += ["", "### (c) E3: bit-flip d5 |1⟩ keeps the sign and roughly the magnitude of B in meas_only mode", "",
           "Rule: same sign and |B| within a factor 2 of the all_ops value (E1, T2/T1 = 1.0).", "",
           "| λ | all_ops B | meas_only B | holds |", "|---|---|---|---|"]
    for lam in E3_LAMS:
        a, m = results.get(("bitflip_rep_d5", "1", lam, 1.0, "all_ops")), results.get(("bitflip_rep_d5", "1", lam, 1.0, "meas_only"))
        md.append(f"| {lam:g} | {'pending' if a is None else fmt(a) + ('' if a['headline'] else ' (low/zero)')} | "
                  f"{'pending' if m is None else fmt(m) + ('' if m['headline'] else ' (low/zero)')} | {_yn(mode_check(m, a))} |")
    md += ["", "## Pre-registered predictions: SECONDARY (added after E2 began; exploratory)", "",
           "### (a') |B - B(1.0)| <= 0.1 or overlapping CIs, for every T2/T1", "",
           "| code | state | λ | holds | per T2/T1: ΔB (overlap) |", "|---|---|---|---|---|"]
    for code, state in E2_SERIES:
        if state == "+":
            continue
        for lam in LAMS:
            v, rows = secondary_independence(series(code, state, lam))
            md.append(f"| {code} | \\|{state}⟩ | {lam:g} | {_yn(v)} | " + "; ".join(f"{r:g}: {d:+.3f} ({int(o)})" for r, d, o, _ in rows) + " |")
    md += ["", "### (b') Steane |+⟩: some T2/T1 difference from 1.0 has a CI excluding 0", "",
           "| λ | holds | ΔB [95% CI] per T2/T1 |", "|---|---|---|"]
    for lam in LAMS:
        v, rows = secondary_variation(series("steane", "+", lam), n_boot)
        md.append(f"| {lam:g} | {_yn(v)} | " + "; ".join(f"{r:g}: {c:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]" for r, c, ci, _ in rows) + " |")
    # ---------------------------------------------------------------- reset
    md += ["", "## Reset approximation (T2/T1 = 1.5, 2.0)", "",
           "log10(p_reset / p_exact), PTA-trained table on both test sets.", "",
           "| code | state | λ | T2/T1 | rate (reset) | log10(p_reset / p_exact) [95% CI] |", "|---|---|---|---|---|---|"]
    for code, state in E2_SERIES:
        for lam in LAMS:
            for ratio in RESET_RATIOS:
                r = results[(code, state, lam, ratio, "all_ops")]
                if r is None or "reset" not in r:
                    continue
                est, ci = e1.fmt_effect(r["reset_vs_exact"])
                md.append(f"| {code} | \\|{state}⟩ | {lam:g} | {ratio:g} | {r['reset'].p:.5f} ({r['reset'].k}) | {est} {ci} |")
    # ---------------------------------------------------------------- E3 extra
    md += ["", "## E3: meas_only versus all_ops, every λ (T2/T1 = 1.0)", "",
           "| code | state | λ | all_ops B | meas_only B |", "|---|---|---|---|---|"]
    for (code, state, lam, ratio, mode), m in sorted(results.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        if mode != "meas_only":
            continue
        a = results.get((code, state, lam, 1.0, "all_ops"))
        md.append(f"| {code} | \\|{state}⟩ | {lam:g} | {'pending' if a is None else fmt(a)} | {'pending' if m is None else fmt(m)} |")
    return "\n".join(md) + "\n", results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "processed" / "E2E3_report.md")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    text, results = build_report(runner.Settings.from_common())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    if all(v is not None for v in results.values()):                 # complete campaign: write the numbers used by make_all.py
        NUMBERS.write_text(json.dumps(summary(results), indent=1, sort_keys=True), encoding="utf-8")
        print(f"wrote {NUMBERS}")
    print(f"wrote {args.out} ({sum(v is not None for v in results.values())} of {len(results)} settings complete)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
