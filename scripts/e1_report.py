"""E1 report: LER vs lambda per code and state, exact vs PTA, both tables, channel effect B and decoder effect D.

    python scripts/e1_report.py [--out results/processed/E1_report.md] [--csv results/processed/E1_summary.csv]

For every complete (exact, PTA) pair of E1 (T2/T1 = 1.0, all_ops) the saved batches of the runner are re-decoded (nothing
is simulated) and the report tabulates, per code and state, over lambda:
  * p_exact and p_PTA (the logical error rate on the exact and on the PTA test set) for BOTH tables,
    the PTA-trained (Pauli-prior) and the exact-trained (learned) table, with failure counts;
  * B = log10(p_PTA / p_exact), the PTA-trained table on both test sets (channel effect), 95% bootstrap CI;
  * D = log10(p[PTA-trained table] / p[exact-trained table]) on the exact test set (decoder effect), paired bootstrap CI;
  * low_count flags (fewer than 30 failures in any rate or in either ratio).
Configs where B or D cannot be computed (a zero failure count) are NOT in the main tables: they are listed in their own
section with the Wilson 95% upper bounds of all four rates. Pairs not yet complete are listed as pending, so the report
can be produced while the campaign is running. Definitions follow docs/conventions.md (Statistics).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import campaign, notes, runner, stats  # noqa: E402

N_BOOT = 4000
CODE_ORDER = ("bitflip_rep_d3", "phaseflip_rep_d3", "bitflip_rep_d5", "phaseflip_rep_d5", "bitflip_rep_d7", "steane")
TABLES = (("pta_table", "PTA-trained"), ("exact_table", "exact-trained"))


def b_naive(code, state):
    """Scaling estimate B_naive = -log10(2) * (d + 1) / 2 for bit-flip |1> (d = code distance), for comparison with B. A scaling estimate, NOT a fit to these data and not derived here. None for
    every other code/state."""
    if state != "1" or not code.startswith("bitflip_rep_d"):
        return None
    return -math.log10(2) * (int(code.rsplit("d", 1)[1]) + 1) / 2


def e1_pairs(items=None):
    """(exact config, PTA config) for every E1 (code, state, lambda), ordered by code, state, lambda."""
    items = items if items is not None else campaign.enumerate_by_experiment()
    by = {}
    for exp, c in items:
        if exp == "E1":
            by.setdefault((c.code, c.state, c.lam), {})[c.channel] = c
    rank = {c: i for i, c in enumerate(CODE_ORDER)}
    keys = sorted(by, key=lambda k: (rank.get(k[0], len(rank)), k[0], k[1], k[2]))
    return [(by[k]["exact"], by[k]["pta"]) for k in keys]


def is_complete(c, settings):
    return runner.done_path(settings, runner.make_run_config(c, settings)).exists()


def evaluate_pair(c_exact, c_pta, settings, seed=0, n_boot=N_BOOT):
    for c in (c_exact, c_pta):
        if not is_complete(c, settings):
            raise RuntimeError(f"{c} is not complete: run the runner first")
    group = runner.build_group(c_exact, settings)
    bits = {ch: runner.per_shot_failures(c, settings, group) for ch, c in (("exact", c_exact), ("pta", c_pta))}
    b = stats.channel_effect(bits["pta"]["pta_table"], bits["exact"]["pta_table"], n_boot, seed)
    d = stats.decoder_effect(bits["exact"]["pta_table"], bits["exact"]["exact_table"], paired=True, n_boot=n_boot, seed=seed)
    sets = {ch: {name: stats.rate(bits[ch][name]) for name in ("pta_table", "exact_table", "reference")}
            for ch in ("exact", "pta")}
    rates = [sets[ch][t] for ch in ("exact", "pta") for t, _ in TABLES]
    low = any(r.low_count for r in rates) or b.low_count or d.low_count
    zero = b.estimate is None or d.estimate is None
    return {"config": c_exact, "B": b, "D": d, "sets": sets, "low_count": low, "zero": zero,
            "any_zero_rate": any(r.k == 0 for r in rates)}


def collect(settings, pairs, log=print, seed=0, n_boot=N_BOOT):
    done, pending = [], []
    for ce, cp in pairs:
        if is_complete(ce, settings) and is_complete(cp, settings):
            done.append(evaluate_pair(ce, cp, settings, seed, n_boot))
        else:
            pending.append(ce)
    return done, pending


# ------------------------------------------------------------------------------------------------ formatting
def _enc(v):
    return "-inf" if v == float("-inf") else ("+inf" if v == float("inf") else f"{v:+.3f}")


def fmt_effect(e):
    """('+0.038', '[-0.017, +0.096]') or ('not computed', 'n/a')."""
    if e.estimate is None:
        return "not computed", "n/a"
    return f"{e.estimate:+.3f}", f"[{_enc(e.ci[0])}, {_enc(e.ci[1])}]"


def fmt_rate(r):
    return f"{r.p:.5f} ({r.k})"


def _state(s):
    return f"\\|{s}⟩"


def main_table(code, state, rows):
    bn = b_naive(code, state)
    lines = [f"### {code}, |{state}⟩", "",
             "Rates are LER (failures). `p_exact` = exact test set, `p_PTA` = PTA test set.", "",
             "| λ | shots (exact / PTA) | p_exact PTA-tbl | p_exact exact-tbl | p_PTA PTA-tbl | p_PTA exact-tbl | "
             "B | B 95% CI | D | D 95% CI | low_count |" + (" B_naive (scaling estimate) |" if bn is not None else ""),
             "|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if bn is not None else "")]
    for r in rows:
        s = r["sets"]
        b, bci = fmt_effect(r["B"])
        d, dci = fmt_effect(r["D"])
        lines.append(f"| {r['config'].lam:g} | {s['exact']['pta_table'].n} / {s['pta']['pta_table'].n} | "
                     f"{fmt_rate(s['exact']['pta_table'])} | {fmt_rate(s['exact']['exact_table'])} | "
                     f"{fmt_rate(s['pta']['pta_table'])} | {fmt_rate(s['pta']['exact_table'])} | {b} | {bci} | {d} | {dci} | "
                     f"{'yes' if r['low_count'] else 'no'} |" + (f" {bn:+.3f} |" if bn is not None else ""))
    if bn is not None:
        lines += ["", "B_naive = -log10(2)·(d+1)/2 is a scaling estimate, not a fit to these data."]
    return lines + [""]


DIAGNOSTICS_CSV = ROOT / "results" / "processed" / "diagnostics.csv"


def diagnostic_fallbacks(path=DIAGNOSTICS_CSV):
    """(code, state, lam, PTA-trained table fallback fraction) on the exact test set, from diagnostics.csv ([] if absent)."""
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [(r["code"], r["state"], float(r["lam"]), float(r["fallback_pta_table"])) for r in csv.DictReader(f)
                if r["set"] == "exact"]


def is_headline(r):
    """Headline rule (docs/decisions.md): B computable and every rate has >= 30 failures (no low_count flag)."""
    return r["B"].estimate is not None and not r["zero"] and not r["low_count"]


def naive_comparison_section(done):
    """Measured B vs B_naive for bit-flip |1>, at each lambda where d = 3, 5 and 7 ALL meet the headline rule (no averaging)."""
    by = {}
    for r in done:
        c = r["config"]
        if b_naive(c.code, c.state) is not None and is_headline(r):
            by.setdefault(c.lam, {})[c.code] = r
    codes = ("bitflip_rep_d3", "bitflip_rep_d5", "bitflip_rep_d7")
    lams = sorted(lam for lam, d in by.items() if all(c in d for c in codes))
    lines = ["## Measured B vs B_naive, bit-flip |1⟩", "",
             "Only λ at which d = 3, 5 and 7 all meet the headline rule (B computable, no `low_count`); each row is one config, "
             "nothing is averaged. B_naive = -log10(2)·(d+1)/2 is a scaling estimate, not a fit.", ""]
    if not lams:
        return lines + ["No λ has all three distances in the headline set.", ""]
    lines += ["| λ | d | B | B 95% CI | B_naive | B − B_naive |", "|---|---|---|---|---|---|"]
    for lam in lams:
        for code in codes:
            r = by[lam][code]
            est, ci = fmt_effect(r["B"])
            bn = b_naive(code, "1")
            lines.append(f"| {lam:g} | {code.rsplit('d', 1)[1]} | {est} | {ci} | {bn:+.3f} | {r['B'].estimate - bn:+.3f} |")
    return lines + [""]


def zero_section(rows):
    lines = ["## Zero-rate configs (B or D not computed)", "",
             "A zero failure count makes a ratio undefined. B and D are not computed; the Wilson 95% upper bound of each "
             "rate is reported instead (docs/conventions.md, Statistics).", "",
             "| code | state | λ | test set | decoder | failures | shots | LER | Wilson 95% upper bound | B | D |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["config"]
        b, _ = fmt_effect(r["B"])
        d, _ = fmt_effect(r["D"])
        for ch in ("exact", "pta"):
            for key, name in TABLES:
                x = r["sets"][ch][key]
                lines.append(f"| {c.code} | \\|{c.state}⟩ | {c.lam:g} | {ch} | {name} table | {x.k} | {x.n} | {x.p:.5f} | "
                             f"{x.ci[1]:.5f} | {b} | {d} |")
    return lines + [""]


def build_report(settings, pairs, log=print, n_boot=N_BOOT):
    done, pending = collect(settings, pairs, log, n_boot=n_boot)
    main = [r for r in done if not r["zero"]]
    zero = [r for r in done if r["zero"]]
    commit, dirty = runner.git_info()
    md = ["# E1 report: exact vs PTA thermal relaxation, T2/T1 = 1.0, all_ops", "",
          f"Generated {datetime.datetime.now().isoformat(timespec='seconds')}, git {commit[:10]}{' (dirty)' if dirty else ''}.", "",
          f"{len(done)} of {len(pairs)} (code, state, λ) pairs complete: {len(main)} in the tables, {len(zero)} zero-rate, "
          f"{len(pending)} pending. Runner settings: shot cap {settings.shot_cap}, training shots {settings.training_shots} "
          f"per channel, failure target {settings.failure_target}.", "",
          "## Definitions", "",
          f"- **B** = log10(p_PTA / p_exact): the PTA-trained (Pauli-prior) table decoding the PTA and the exact test set "
          f"(channel effect; unpaired bootstrap, {n_boot} replicates).",
          "- **D** = log10(p[PTA-trained table] / p[exact-trained table]) on the exact test set (decoder effect; paired bootstrap).",
          "- Both are positive when the Pauli-noise assumption (in the channel or in the decoder) pessimises the logical error rate.",
          "- `low_count` = fewer than 30 failures in any of the four table rates or in either ratio (informational).", ""]
    if pending:
        md += [f"Pending (not complete): {len(pending)} pairs, first {pending[0].code}|{pending[0].state} λ={pending[0].lam:g}.", ""]
    md += ["## Notes on interpretation", ""]
    caution = notes.fallback_caution(diagnostic_fallbacks())
    md += caution + [""] if caution else []
    n_d = sum(r["D"].estimate is not None for r in done)
    n_flag = sum(r["D"].estimate is not None and r["D"].estimate < 0 and r["D"].ci[1] < 0 for r in done)
    md += ["**Negative D.** " + notes.chance_note(n_flag, n_d) + " (Flagged configs: results/processed/diagnostics.md.)", ""]
    md += naive_comparison_section(done)
    md += ["## Tables", ""]
    order = []
    for r in main:
        key = (r["config"].code, r["config"].state)
        if key not in order:
            order.append(key)
    for code, state in order:
        md += main_table(code, state, [r for r in main if (r["config"].code, r["config"].state) == (code, state)])
    if zero:
        md += zero_section(zero)
    else:
        md += ["## Zero-rate configs", "", "None among the completed pairs.", ""]
    return "\n".join(md), done, pending



def write_csv(path, done):
    """Long format: one row per (config, test set, decoder) plus B and D rows, for make_all.py."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["code", "state", "lam", "kind", "set", "decoder", "failures", "shots", "estimate", "ci_lo", "ci_hi",
                    "low_count", "zero", "b_naive"])
        for r in done:
            c = r["config"]
            for ch in ("exact", "pta"):
                for key in ("pta_table", "exact_table", "reference"):
                    x = r["sets"][ch][key]
                    w.writerow([c.code, c.state, c.lam, "rate", ch, key, x.k, x.n, x.p, x.ci[0], x.ci[1], int(x.low_count),
                                int(r["zero"]), ""])
            for kind in ("B", "D"):
                e = r[kind]
                w.writerow([c.code, c.state, c.lam, kind, "", "", "", "", "" if e.estimate is None else e.estimate,
                            "" if e.ci is None else e.ci[0], "" if e.ci is None else e.ci[1], int(e.low_count), int(r["zero"]),
                            "" if kind != "B" or b_naive(c.code, c.state) is None else b_naive(c.code, c.state)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "processed" / "E1_report.md")
    ap.add_argument("--csv", type=Path, default=ROOT / "results" / "processed" / "E1_summary.csv")
    args = ap.parse_args(argv)
    settings = runner.Settings.from_common()
    text, done, pending = build_report(settings, e1_pairs())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    write_csv(args.csv, done)
    print(f"wrote {args.out} ({len(done)} complete pairs, {len(pending)} pending) and {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
