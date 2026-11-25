"""E0 gate report: channel effect B for Steane at T2/T1 = 2.0, all_ops, from the finished runs.

    python scripts/e0_report.py [--out results/processed/E0_report.md] [--no-meas-only]

Criterion (docs/decisions.md, logged before the runs): for lambda in {1e-3, 4e-3} and states |0>, |1>, |+>, the channel
effect B = log10(p_PTA / p_exact) -- the PTA-trained table decoding both test sets, unpaired bootstrap -- satisfies
|B| <= 0.1; PASS/FAIL is judged on the point estimate and the 95 % bootstrap CI is reported. A failing config is also
run in meas_only mode (new runner configs, same T2/T1 and lambda) and reported. Reads the saved batches of the runner
(nothing is re-simulated for the all_ops configs); needs the 12 E0 configs to be complete.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import campaign, runner, stats  # noqa: E402

STATES = ("0", "1", "+")
LAMS = (1e-3, 4e-3)
RATIO = 2.0
THRESHOLD = 0.1
N_BOOT = 4000


def e0_pairs(noise_mode="all_ops", states=STATES, lams=LAMS, ratio=RATIO):
    """(exact config, PTA config) for every state and lambda."""
    return [(campaign.CampaignConfig("steane", s, lam, "exact", ratio, noise_mode),
             campaign.CampaignConfig("steane", s, lam, "pta", ratio, noise_mode)) for lam in lams for s in states]


def evaluate_pair(c_exact, c_pta, settings, threshold=THRESHOLD, seed=0):
    for c in (c_exact, c_pta):
        if not runner.done_path(settings, runner.make_run_config(c, settings)).exists():
            raise RuntimeError(f"{c} is not complete: run the runner first")
    group = runner.build_group(c_exact, settings)                          # training sets are read from the saved batches
    bits = {ch: runner.per_shot_failures(c, settings, group)
            for ch, c in (("exact", c_exact), ("pta", c_pta))}
    b = stats.channel_effect(bits["pta"]["pta_table"], bits["exact"]["pta_table"], N_BOOT, seed)
    rows = {}
    for ch, c in (("exact", c_exact), ("pta", c_pta)):
        marker = json.loads(runner.done_path(settings, runner.make_run_config(c, settings)).read_text())
        rows[ch] = {"stop_reason": marker["stop_reason"], "shots": int(marker["shots"]),
                    "decoders": {name: stats.rate(bits[ch][name]) for name in ("pta_table", "exact_table", "reference")}}
    passed = b.estimate is not None and abs(b.estimate) <= threshold
    return {"config": c_exact, "B": b, "passed": passed, "sets": rows}


def fmt_b(b):
    if b.estimate is None:
        return f"not computed ({b.flag})", "n/a"
    enc = lambda v: "-inf" if v == float("-inf") else ("+inf" if v == float("inf") else f"{v:+.3f}")
    return f"{b.estimate:+.3f}", f"[{enc(b.ci[0])}, {enc(b.ci[1])}]"


def render_section(title, results, threshold):
    lines = [f"### {title}", "", "| state | λ | B = log10(p_PTA / p_exact) | 95% bootstrap CI | \\|B\\| ≤ "
             f"{threshold:g} | low_count | CI open-ended |", "|---|---|---|---|---|---|---|"]
    for r in results:
        c, b = r["config"], r["B"]
        est, ci = fmt_b(b)
        lines.append(f"| \\|{c.state}⟩ | {c.lam:g} | {est} | {ci} | **{'PASS' if r['passed'] else 'FAIL'}** | "
                     f"{'yes' if b.low_count else 'no'} | {'yes' if b.open_ended else 'no'} |")
    lines += ["", "Per-decoder rates on each test set (Wilson 95% intervals; the criterion uses only the PTA-trained table):", "",
              "| state | λ | test set | decoder | failures | shots | LER | Wilson 95% | low_count | stop |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    names = {"pta_table": "PTA-trained table", "exact_table": "exact-trained table", "reference": "textbook (reference)"}
    for r in results:
        c = r["config"]
        for ch in ("exact", "pta"):
            s = r["sets"][ch]
            for key in ("pta_table", "exact_table", "reference"):
                x = s["decoders"][key]
                lines.append(f"| \\|{c.state}⟩ | {c.lam:g} | {ch} | {names[key]} | {x.k} | {x.n} | {x.p:.5f} | "
                             f"[{x.ci[0]:.5f}, {x.ci[1]:.5f}] | {'yes' if x.low_count else 'no'} | {s['stop_reason']} |")
    return lines


def build_report(settings, pairs, meas_only=True, threshold=THRESHOLD, log=print):
    results = [evaluate_pair(ce, cp, settings, threshold) for ce, cp in pairs]
    failing = [r for r in results if not r["passed"]]
    extra = []
    if failing and meas_only:
        cache = runner.GroupCache()
        for r in failing:
            c = r["config"]
            for ch in ("exact", "pta"):
                cm = campaign.CampaignConfig("steane", c.state, c.lam, ch, c.t2_over_t1, "meas_only")
                log(f"E0 FAIL for |{c.state}> lam={c.lam:g}: running {ch} meas_only")
                runner.run_config(cm, settings, cache, experiment="E0-meas_only", log=log)
            extra.append(evaluate_pair(campaign.CampaignConfig("steane", c.state, c.lam, "exact", c.t2_over_t1, "meas_only"),
                                       campaign.CampaignConfig("steane", c.state, c.lam, "pta", c.t2_over_t1, "meas_only"),
                                       settings, threshold))
    commit, dirty = runner.git_info()
    gate = "PASS" if not failing else "FAIL"
    md = ["# E0 validation gate: Steane at T2/T1 = 2.0 (pure amplitude damping)", "",
          f"Generated {datetime.datetime.now().isoformat(timespec='seconds')}, git {commit[:10]}{' (dirty)' if dirty else ''}.", "",
          f"**Gate: {gate}** ({len(results) - len(failing)} of {len(results)} configs pass).", "",
          "## Criterion (logged in docs/decisions.md before any E0 run)", "",
          f"Steane, T2/T1 = 2.0, λ ∈ {{1e-3, 4e-3}}, states |0⟩, |1⟩, |+⟩, all_ops, runner settings: shot cap "
          f"{settings.shot_cap}, training shots {settings.training_shots} per channel, failure target "
          f"{settings.failure_target}. Channel effect B = log10(p_PTA / p_exact) with the PTA-trained table decoding "
          f"both test sets (unpaired bootstrap, {N_BOOT} replicates); PASS iff |B| ≤ {threshold:g} on the point estimate; "
          "the 95% CI is reported. `low_count` = fewer than 30 failures in either rate (informational).", "",
          "## Result (all_ops)", ""]
    md += render_section("all_ops", results, threshold)
    if extra:
        md += ["", "## Failing configs re-run in meas_only mode", "",
               "Same T2/T1 and λ, noise only in the measurement layers; new configs (training sets generated for them)."]
        md += [""] + render_section("meas_only", extra, threshold)
    elif failing:
        md += ["", "(meas_only re-runs were skipped: --no-meas-only)"]
    md += [""]
    return "\n".join(md), results, extra


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "processed" / "E0_report.md")
    ap.add_argument("--no-meas-only", action="store_true")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")                               # the report has λ, ≤, ⟩ (Windows default is cp1252)
    settings = runner.Settings.from_common()
    text, results, extra = build_report(settings, e0_pairs(), meas_only=not args.no_meas_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
