"""E6: noise mix for the bit-flip code (exact enumeration with the classical model; no Aer data).

    python scripts/e6_noise_mix.py [--workers 4]

Protocol, predictions P6 / P7 and verdict rules: docs/decisions.md (2026-12-08, E6 entry). Each mechanism is added alone
to the E1 baseline (T2/T1 = 1, all operations): readout flip r, excited-state fraction n (generalised amplitude damping and
its Pauli twirl), bit-flip part of two-qubit depolarising q after every CNOT. For d = 3, 5, 7, lambda = 1e-3 and 4e-3, both
states and both test channels, the exact logical error rates of the full-record and parity-feature MAP decoders (PTA and
exact prior, uniform logical prior) give B, D and B + D. The full-record end-to-end bias is also followed on an extended
grid, and a sign change is located by bisection in log10 of the mixing value (2 % relative).

Outputs: results/processed/E6/cache/*.json (one per evaluation), results/processed/E6_effects.csv, E6_summary.json,
E6_report.md.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import bitflip_exact as bx  # noqa: E402

PROC = ROOT / "results" / "processed"
CACHE = PROC / "E6" / "cache"
DISTS = (3, 5, 7)
LAMS = (1e-3, 4e-3)
MAIN = {"readout": (0.0, 1e-4, 1e-3, 1e-2), "excitation": (0.0, 1e-3, 1e-2), "depol2": (0.0, 1e-4, 1e-3)}
EXTENDED = {"readout": (3e-2, 1e-1), "excitation": (3e-2, 1e-1), "depol2": (3e-3, 1e-2)}
LOWEST = 1e-7
REL_TOL = 0.02
SIDE_R = (0.0, 1e-3, 1e-2)
LABEL = {"readout": "readout flip r", "excitation": "excited fraction n", "depol2": "2q depolarising q"}


def key(d, lam, mech, v):
    return f"d{d}_lam{lam:g}_{mech}_{v:.6g}"


def evaluate(args):
    d, lam, mech, v = args
    path = CACHE / f"{key(d, lam, mech, v)}.json"
    if path.exists():
        return json.loads(path.read_text())
    kw = {} if v == 0.0 else {mech: v}
    res = {"d": d, "lam": lam, "mech": mech, "value": v, "ler": bx.exact_lers(d, lam, **kw)}
    path.write_text(json.dumps(res))
    return res


def lg(a, b):
    return math.log10(a / b) if a > 0 and b > 0 else None


def rate(ler, name, test, state):
    if state == "avg":
        return 0.5 * (ler[f"{name}|{test}|0"] + ler[f"{name}|{test}|1"])
    return ler[f"{name}|{test}|{state}"]


def effects(ler, fam, state):
    pp, pe = rate(ler, f"{fam}_pta", "pta", state), rate(ler, f"{fam}_pta", "exact", state)
    ee = rate(ler, f"{fam}_exact", "exact", state)
    return lg(pp, pe), lg(pe, ee), lg(pp, ee), (pp, rate(ler, f"{fam}_exact", "pta", state), pe, ee)


def e2e(ler, state):
    return effects(ler, "full", state)[2]


def bisect(d, lam, mech, state, lo, hi, f_lo):
    """Sign change of the full-record end-to-end bias between mixing values lo < hi (log10 bisection)."""
    a, b = math.log10(lo), math.log10(hi)
    sa = f_lo > 0
    n_eval = 0
    while 10 ** b / 10 ** a - 1 > REL_TOL:
        m = (a + b) / 2
        v = e2e(evaluate((d, lam, mech, 10 ** m))["ler"], state)
        n_eval += 1
        if v is not None and (v > 0) == sa:
            a = m
        else:
            b = m
    return 10 ** ((a + b) / 2), n_eval


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)
    grid = sorted({(d, lam, m, v) for d in DISTS for lam in LAMS for m in MAIN for v in MAIN[m] + EXTENDED[m]},
                  key=lambda t: (-t[0], t[1], t[2], t[3]))
    grid = [(d, lam, m, v) if v != 0.0 else (d, lam, "readout", 0.0) for d, lam, m, v in grid]   # one shared baseline
    grid = list(dict.fromkeys(grid))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(evaluate, grid))
    by = {(r["d"], r["lam"], r["mech"], r["value"]): r["ler"] for r in res}

    def get(d, lam, m, v):
        return by[(d, lam, "readout", 0.0)] if v == 0.0 else by[(d, lam, m, v)]

    rows = []
    for d in DISTS:
        for lam in LAMS:
            for m in MAIN:
                for v in MAIN[m] + EXTENDED[m]:
                    ler = get(d, lam, m, v)
                    for fam in ("full", "parity"):
                        for st in ("1", "0", "avg"):
                            B, D, E, p = effects(ler, fam, st)
                            rows.append({"d": d, "lam": lam, "mechanism": m, "value": v, "main_grid": v in MAIN[m],
                                         "family": fam, "state": st, "p_pta_test_pta_prior": p[0], "p_pta_test_exact_prior": p[1],
                                         "p_exact_test_pta_prior": p[2], "p_exact_test_exact_prior": p[3], "B": B, "D": D, "B_plus_D": E})
    df = pd.DataFrame(rows)
    df.to_csv(PROC / "E6_effects.csv", index=False)

    # ---------------------------------------------------------------- P6
    p6 = {"sequences": [], "n_ok": 0, "n": 0}
    for m in MAIN:
        for d in DISTS:
            for lam in LAMS:
                for st in ("1", "avg"):
                    for q in ("D", "B_plus_D"):
                        vals = [effects(get(d, lam, m, v), "full", st)[1 if q == "D" else 2] for v in MAIN[m]]
                        ok = all(a is not None and b is not None and b < a for a, b in zip(vals, vals[1:]))
                        p6["sequences"].append({"mechanism": m, "d": d, "lam": lam, "state": st, "quantity": q, "values": vals, "strictly_decreasing": ok})
                        p6["n"] += 1
                        p6["n_ok"] += ok
    p6["verdict"] = "holds" if p6["n_ok"] == p6["n"] else ("fails" if p6["n_ok"] == 0 else "mixed")
    # ---------------------------------------------------------------- P7
    p7 = {}
    for st in ("1", "avg"):
        items = []
        for d in (5, 7):
            for lam in LAMS:
                e0, e1 = e2e(get(d, lam, "readout", 0.0), st), e2e(get(d, lam, "readout", 1e-2), st)
                drop = None if (e0 is None or e1 is None) else e0 - e1
                items.append({"d": d, "lam": lam, "e2e_r0": e0, "e2e_r1e-2": e1, "drop": drop, "ok": drop is not None and drop >= 1.0})
        n_ok = sum(x["ok"] for x in items)
        p7[st] = {"items": items, "verdict": "holds" if n_ok == len(items) else ("fails" if n_ok == 0 else "mixed"), "n_ok": n_ok, "n": len(items)}
    # ---------------------------------------------------------------- sign changes of the full-record end-to-end bias
    sign = []
    for m in MAIN:
        vals_all = MAIN[m] + EXTENDED[m]
        for d in DISTS:
            for lam in LAMS:
                for st in ("1", "avg"):
                    seq = [(v, e2e(get(d, lam, m, v), st)) for v in vals_all]
                    entry = {"mechanism": m, "d": d, "lam": lam, "state": st, "sequence": seq, "crossing": None, "n_bisection_evals": 0}
                    for (v0, e0), (v1, e1) in zip(seq, seq[1:]):
                        if e0 is None or e1 is None or (e0 > 0) == (e1 > 0):
                            continue
                        lo = v0 if v0 > 0 else LOWEST
                        f_lo = e0 if v0 > 0 else e2e(evaluate((d, lam, m, LOWEST))["ler"], st)
                        if (f_lo > 0) == (e1 > 0):
                            entry["note"] = "sign changes below 1e-7"
                            break
                        x, n = bisect(d, lam, m, st, lo, v1, f_lo)
                        entry["crossing"], entry["n_bisection_evals"] = x, n
                        break
                    if entry["crossing"] is None and "note" not in entry:
                        entry["note"] = f"no sign change up to {vals_all[-1]:g}"
                    sign.append(entry)
    # ---------------------------------------------------------------- both decoder families side by side at realistic readout error
    side = []
    for d in DISTS:
        for lam in LAMS:
            for st in ("0", "1", "avg"):
                row = {"d": d, "lam": lam, "state": st}
                for r in SIDE_R:
                    ler = get(d, lam, "readout", r)
                    row[f"full_r{r:g}"] = effects(ler, "full", st)[2]
                    row[f"parity_r{r:g}"] = effects(ler, "parity", st)[2]
                side.append(row)
    summary = {"P6": p6, "P7": p7, "sign_changes": sign, "readout_side_by_side": side}
    (PROC / "E6_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    write_md(df, summary)
    print(json.dumps({"P6": f"{p6['verdict']} ({p6['n_ok']}/{p6['n']})",
                      "P7_|1>": f"{p7['1']['verdict']} ({p7['1']['n_ok']}/{p7['1']['n']})",
                      "P7_avg": f"{p7['avg']['verdict']} ({p7['avg']['n_ok']}/{p7['avg']['n']})"}, indent=1))
    return 0


def f3(v):
    return "undef." if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.3f}"


def write_md(df, s):
    L = ["# E6: noise mix for the bit-flip code (exact enumeration)", "",
         "Each mechanism is added alone to the E1 baseline (T2/T1 = 1, all operations), identically to both channels except "
         "finite temperature, where the exact channel becomes generalised amplitude damping and the PTA its Pauli twirl (the "
         "twirl's flip probability p_x + p_y = p_gamma/2 does not depend on n, so only the exact channel changes). All rates "
         "are exact. Full = full-record MAP, parity = parity-feature MAP; PTA prior and exact prior; uniform logical prior. "
         "B = log10(p[PTA test, PTA prior]/p[exact test, PTA prior]), D = log10(p[exact test, PTA prior]/p[exact test, exact "
         "prior]), B + D = end-to-end. Protocol and rules: docs/decisions.md (E6 entry).", ""]
    for m in MAIN:
        L += [f"## {LABEL[m]}", ""]
        for st in ("1", "avg"):
            L += [f"### state {st}", "", "| d | λ | value | full B | full D | full B + D | parity B | parity D | parity B + D |",
                  "|---|---|---|---|---|---|---|---|---|"]
            sub = df[(df.mechanism == m) & (df.state == st)]
            for d in DISTS:
                for lam in LAMS:
                    for v in MAIN[m] + EXTENDED[m]:
                        f = sub[(sub.d == d) & (sub.lam == lam) & (sub.value == v) & (sub.family == "full")].iloc[0]
                        p = sub[(sub.d == d) & (sub.lam == lam) & (sub.value == v) & (sub.family == "parity")].iloc[0]
                        tag = "" if v in MAIN[m] else " (ext.)"
                        L.append(f"| {d} | {lam:g} | {v:g}{tag} | {f3(f.B)} | {f3(f.D)} | {f3(f.B_plus_D)} | {f3(p.B)} | {f3(p.D)} | {f3(p.B_plus_D)} |")
            L.append("")
    L += ["## Sign changes of the full-record end-to-end bias", "", "| mechanism | d | λ | state | crossing | note |", "|---|---|---|---|---|---|"]
    for e in s["sign_changes"]:
        cross = "" if e["crossing"] is None else f"{e['crossing']:.3g}"
        L.append(f"| {LABEL[e['mechanism']]} | {e['d']} | {e['lam']:g} | {e['state']} | {cross} | {e.get('note', '')} |")
    L += ["", "## End-to-end B + D at realistic readout error: both decoder families side by side", "",
          "Full-record MAP and parity-feature MAP (PTA prior on the PTA test set vs exact prior on the exact test set), "
          "readout flip r = 0, 1e-3, 1e-2. |0_L> at r = 0 is undefined (the exact-prior decoder never fails).", "",
          "| d | λ | state | full, r = 0 | full, r = 1e-3 | full, r = 1e-2 | parity, r = 0 | parity, r = 1e-3 | parity, r = 1e-2 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for x in s["readout_side_by_side"]:
        L.append(f"| {x['d']} | {x['lam']:g} | {x['state']} | " + " | ".join(f3(x[f"{fam}_r{r:g}"]) for fam in ("full", "parity") for r in SIDE_R) + " |")
    p6, p7 = s["P6"], s["P7"]
    L += ["", f"## P6: {p6['verdict'].upper()} ({p6['n_ok']} of {p6['n']} sequences strictly decreasing)", "",
          "Full-record family, D and B + D along the main grid of each mechanism, for |1_L> and the state average.", "",
          "| mechanism | d | λ | state | quantity | values along the grid | strictly decreasing |", "|---|---|---|---|---|---|---|"]
    for x in p6["sequences"]:
        L.append(f"| {LABEL[x['mechanism']]} | {x['d']} | {x['lam']:g} | {x['state']} | {x['quantity']} | "
                 + ", ".join(f3(v) for v in x["values"]) + f" | {'yes' if x['strictly_decreasing'] else 'no'} |")
    L += [""]
    for st in ("1", "avg"):
        v = p7[st]
        L += [f"## P7 ({'|1_L>' if st == '1' else 'state average'}): {v['verdict'].upper()} ({v['n_ok']} of {v['n']})", "",
              "| d | λ | B + D at r = 0 | B + D at r = 1e-2 | drop (decades) | >= 1 |", "|---|---|---|---|---|---|"]
        for x in v["items"]:
            L.append(f"| {x['d']} | {x['lam']:g} | {f3(x['e2e_r0'])} | {f3(x['e2e_r1e-2'])} | {f3(x['drop'])} | {'yes' if x['ok'] else 'no'} |")
        L.append("")
    (PROC / "E6_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
