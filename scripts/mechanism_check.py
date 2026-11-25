"""EXPLORATORY mechanism check (docs/decisions.md, pre-registered 2026-11-24 before implementation or any run).

    python scripts/mechanism_check.py            # run the 8 configs (resumable) and write the report
    python scripts/mechanism_check.py --report-only

Phase-flip repetition d = 3, |+_L> and |-_L>, lambda in {4e-3, 8e-3}, T2/T1 = 1.0, exact and PTA channels, noise_mode
'no_final_readout' (noise on all operations except the final data-readout layer). Hypothesis: most of the state dependence of B
in the phase-flip codes arises in the final readout window.

  PRIMARY    |B(+) - B(-)| <= 0.1, or the 95% CI of B(+) - B(-) includes 0, at BOTH lambda (E1 baseline about 0.35).
  SECONDARY  any remaining B has the same sign for both states (point estimates; sign agreement of B(+) and B(-)).

B(+) - B(-) uses two independently bootstrapped channel effects (stats.effect_difference, different seeds). Only headline
configurations (>= 30 failures in every rate) are judged; a verdict on others is shown but marked not testable. Results are
exploratory and are labelled so in the paper. Writes results/processed/mechanism_check_report.md.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import campaign, runner, stats  # noqa: E402

_spec = importlib.util.spec_from_file_location("e1_report", ROOT / "scripts" / "e1_report.py")
e1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e1)

CODE = "phaseflip_rep_d3"
STATES = ("+", "-")
LAMS = (4e-3, 8e-3)
MODE = "no_final_readout"
PRIMARY_DELTA = 0.1
N_BOOT = 4000
NUMBERS = ROOT / "results" / "processed" / "mechanism_numbers.json"


def cfg(state, lam, channel, mode):
    return campaign.CampaignConfig(CODE, state, lam, channel, 1.0, mode)


def mechanism_configs():
    """The 8 configs, ordered so that the exact and PTA configs of a decoder group are adjacent."""
    return [cfg(s, lam, ch, MODE) for lam in LAMS for s in STATES for ch in ("exact", "pta")]


def seed_for(*key) -> int:
    return zlib.crc32(repr(("mechanism",) + key).encode()) % (2 ** 31)


def run(settings, log=print):
    cache = runner.GroupCache()
    for c in mechanism_configs():
        row = runner.run_config(c, settings, cache, None, "E4-mechanism", log)
        if row["status"] != "skipped":
            log(f"{c.state} lam={c.lam:g} {c.channel}: {row['shots']} shots ({row['stop_reason']}), failures PTA-table "
                f"{row['failures_pta_table']} / exact-table {row['failures_exact_table']}, low_count {row['low_count']}")


def evaluate_mode(settings, mode, n_boot=N_BOOT):
    """{(state, lam): e1.evaluate_pair result with 'headline'} for one noise mode (None when incomplete)."""
    out = {}
    for lam in LAMS:
        for s in STATES:
            ce, cp = cfg(s, lam, "exact", mode), cfg(s, lam, "pta", mode)
            if not (e1.is_complete(ce, settings) and e1.is_complete(cp, settings)):
                out[(s, lam)] = None
                continue
            r = e1.evaluate_pair(ce, cp, settings, seed=seed_for(mode, s, lam), n_boot=n_boot)
            r["headline"] = e1.is_headline(r)
            out[(s, lam)] = r
    return out


def contrast(res_plus, res_minus):
    """B(+) - B(-) with an independent-bootstrap CI, or None if either B is undefined."""
    if res_plus is None or res_minus is None or res_plus["B"].estimate is None or res_minus["B"].estimate is None:
        return None
    return stats.effect_difference(res_plus["B"], res_minus["B"])


def primary_holds(ch):
    """|B(+) - B(-)| <= 0.1 or the CI of the difference includes 0."""
    if ch is None or ch.change is None:
        return None
    return abs(ch.change) <= PRIMARY_DELTA or ch.ci[0] <= 0 <= ch.ci[1]


def secondary_holds(res_plus, res_minus):
    """B(+) and B(-) have the same sign (point estimates)."""
    if res_plus is None or res_minus is None or res_plus["B"].estimate is None or res_minus["B"].estimate is None:
        return None
    return res_plus["B"].estimate * res_minus["B"].estimate > 0


def _yn(v):
    return "not testable" if v is None else ("**yes**" if v else "**no**")


def _b(r):
    if r is None:
        return "pending"
    est, ci = e1.fmt_effect(r["B"])
    return f"{est} {ci}" + ("" if r["headline"] else " (low/zero)")


def build_report(settings, n_boot=N_BOOT):
    new = evaluate_mode(settings, MODE, n_boot)
    base = evaluate_mode(settings, "all_ops", n_boot)
    commit, dirty = runner.git_info()
    md = ["# Exploratory mechanism check: phase-flip d=3 with a noiseless final readout layer", "",
          f"Generated {datetime.datetime.now().isoformat(timespec='seconds')}, git {commit[:10]}{' (dirty)' if dirty else ''}.", "",
          "**EXPLORATORY.** Pre-registered in docs/decisions.md before implementation. Hypothesis: most of the state dependence of "
          "B in the phase-flip codes arises in the final readout window. B = log10(p_PTA / p_exact), PTA-trained table on both test "
          "sets; `all_ops` rows are the E1 runs (same T2/T1 = 1.0).", "",
          "## B per state", "", "| λ | state | B, all_ops (E1) | B, no_final_readout | failures (exact set, PTA-trained table) |",
          "|---|---|---|---|---|"]
    for lam in LAMS:
        for s in STATES:
            r = new[(s, lam)]
            k = "pending" if r is None else f"{r['sets']['exact']['pta_table'].k} / {r['sets']['exact']['pta_table'].n}"
            md.append(f"| {lam:g} | \\|{s}_L⟩ | {_b(base[(s, lam)])} | {_b(r)} | {k} |")
    md += ["", "## PRIMARY: |B(+) − B(−)| ≤ 0.1, or its 95% CI includes 0, at both λ", "",
           "| λ | B(+) − B(−), all_ops (E1) | B(+) − B(−), no_final_readout [95% CI] | holds |", "|---|---|---|---|"]
    verdicts = []
    for lam in LAMS:
        cb, cn = contrast(base[("+", lam)], base[("-", lam)]), contrast(new[("+", lam)], new[("-", lam)])
        testable = all(r is not None and r["headline"] for r in (new[("+", lam)], new[("-", lam)]))
        v = primary_holds(cn) if testable else None
        verdicts.append(v)
        md.append(f"| {lam:g} | {'n/a' if cb is None else f'{cb.change:+.3f}'} | "
                   f"{'pending' if cn is None else f'{cn.change:+.3f} [{cn.ci[0]:+.3f}, {cn.ci[1]:+.3f}]'} | {_yn(v)} |")
    overall = None if any(v is None for v in verdicts) else all(verdicts)
    md += ["", f"**Primary prediction (both λ): {'not testable' if overall is None else ('yes' if overall else 'no')}**", "",
           "## SECONDARY: any remaining B has the same sign for both states", "",
           "| λ | B(+) | B(−) | same sign | CI of B(+) − B(−) excludes 0 |", "|---|---|---|---|---|"]
    for lam in LAMS:
        rp, rm = new[("+", lam)], new[("-", lam)]
        cn = contrast(rp, rm)
        testable = all(r is not None and r["headline"] for r in (rp, rm))
        v = secondary_holds(rp, rm) if testable else None
        md.append(f"| {lam:g} | {_b(rp)} | {_b(rm)} | {_yn(v)} | "
                  f"{'n/a' if cn is None else ('yes' if not cn.ci[0] <= 0 <= cn.ci[1] else 'no')} |")
    return "\n".join(md) + "\n", new, base


def numbers(new, base) -> dict:
    """Plain numbers behind the paper text (mechanism_numbers.json; make_all.py turns them into macros). Raises unless every
    config is complete and headline, since the paper quotes them as results."""
    out = {"n_settings": len(new), "n_runs": 2 * len(new)}
    for lam in LAMS:
        for s in STATES:
            r = new[(s, lam)]
            if r is None or not r["headline"]:
                raise RuntimeError(f"mechanism check {s} lam={lam:g} is missing or not a headline config")
            key = f"{'plus' if s == '+' else 'minus'}_{lam:g}"
            out[f"B_{key}"] = [r["B"].estimate, r["B"].ci[0], r["B"].ci[1]]
        cn, cb = contrast(new[("+", lam)], new[("-", lam)]), contrast(base[("+", lam)], base[("-", lam)])
        if cb is None:
            raise RuntimeError("E1 baseline is missing")
        out[f"diff_{lam:g}"] = [cn.change, cn.ci[0], cn.ci[1]]
        out[f"baseline_diff_{lam:g}"] = cb.change
        out[f"primary_{lam:g}"] = bool(primary_holds(cn))
        out[f"secondary_{lam:g}"] = bool(secondary_holds(new[("+", lam)], new[("-", lam)]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "processed" / "mechanism_check_report.md")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    settings = runner.Settings.from_common()
    if not args.report_only:
        run(settings)
    text, new, base = build_report(settings)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    NUMBERS.write_text(json.dumps(numbers(new, base), indent=1, sort_keys=True), encoding="utf-8")
    print(text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
