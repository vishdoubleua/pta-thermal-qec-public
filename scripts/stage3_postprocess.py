"""Stage 3: post-processing of the configurations of E1, E2, E3 and the mechanism check (no new simulation; saved
batches are decoded again).

    python scripts/stage3_postprocess.py

For every saved (exact, PTA) pair (E1, E2, E3, the mechanism check; plus the reset-approximation configurations of E2):
  * the 2x2 table: PTA-trained / exact-trained lookup table x PTA / exact test set (rates, Wilson 95%);
  * B = log10(p[PTA test, PTA table] / p[exact test, PTA table]) (unpaired bootstrap), D = log10(p[exact test, PTA table]
    / p[exact test, exact table]) (paired), B + D = log10(p[PTA test, PTA table] / p[exact test, exact table]) (unpaired);
  * the same per state and STATE-AVERAGED over the basis pair (|0>, |1>) and (|+>, |->) where both exist (Steane: only
    |0>, |1>; its |+> has no |-> partner), with a bootstrap over the averaged rates (paired within each state for D);
  * PyMatching (repetition codes) / textbook Hamming (Steane) on both test sets, and its B;
  * the fallback fractions of both tables on both test sets (recomputed, and checked against runs.csv);
  * detection-event rates of every detector on both test sets and their ratio PTA / exact;
  * whether the lookup tables were trained per logical state (training hashes and the state stored in the training
    batches).
Outputs: results/processed/stage3_pairs.csv, stage3_state_avg.csv, stage3_detection_rates.csv, stage3_summary.json,
stage3_report.md. Bootstrap seeds are fixed (crc32 of the configuration key).
"""
from __future__ import annotations

import json
import math
import sys
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import campaign, runner, simulator, stats  # noqa: E402
from src.decoders import failures, features  # noqa: E402

PROC = ROOT / "results" / "processed"
N_BOOT = 4000
PARTNER = {"0": "1", "1": "0", "+": "-", "-": "+"}


def seed_for(*key) -> int:
    return zlib.crc32(repr(key).encode()) % (2 ** 31)


STAGE3_EXPERIMENTS = ("E1", "E2", "E3", "E4-mechanism")    # the scope logged for Stage 3; E7 and E8 are evaluated by
                                                            # scripts/stage4_report.py


def markers(settings):
    out = {}
    for f in settings.out_dir.glob("*.done.json"):
        m = json.loads(f.read_text())
        if m.get("experiment") not in STAGE3_EXPERIMENTS:
            continue
        c = campaign.CampaignConfig(m["code"], m["state"], float(m["lam"]), m["channel"], float(m["t2_over_t1"]), m["noise_mode"])
        out[c] = m
    return out


def decode_config(c, settings, group, marker):
    """Per-shot failure bits of the group's decoders and the per-detector event counts, from the saved test batches."""
    rc = runner.make_run_config(c, settings)
    cc, _ = simulator.prepare(rc)
    parts = {k: [] for k in group.decoders}
    fb = {k: 0 for k in ("pta_table", "exact_table")}
    ev_sum, n = None, 0
    for b in range(int(marker["n_batches"])):
        batch = simulator.load_batch(simulator.batch_path(settings.out_dir, rc, b))
        f = features(cc, batch.bits, "relevant", "test", [(batch.seed, batch.seed + batch.shots)])
        for name, dec in group.decoders.items():
            flip, info = dec.predict(f)
            parts[name].append(failures(f, flip))
            if name in fb:
                fb[name] += info["fallback_fraction"] * f.shots
        s = f.events.sum(axis=0).astype(np.int64)
        ev_sum = s if ev_sum is None else ev_sum + s
        n += f.shots
    return {k: np.concatenate(v) for k, v in parts.items()}, {k: v / n for k, v in fb.items()}, ev_sum, n


def ratio_from_reps(est_num, est_den, reps_num, reps_den):
    est = math.log10(est_num / est_den) if est_num > 0 and est_den > 0 else None
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log10(reps_num / reps_den)
    r[(reps_den == 0) & (reps_num > 0)] = np.inf
    r[(reps_num == 0) & (reps_den > 0)] = -np.inf
    r[(reps_num == 0) & (reps_den == 0)] = np.nan
    ci = stats._percentile_interval(r, 0.05) if est is not None else None
    return est, ci


def state_avg_effects(per_state: dict, seed: int):
    """per_state[state] = {'pta': bits dict, 'exact': bits dict}. Averaged-rate bootstrap: independent test sets are
    resampled binomially, the two tables on one exact test set jointly (paired)."""
    rng = np.random.default_rng(seed)
    num_B = den_B = num_D = den_D = num_E = den_E = 0.0
    rB_num = np.zeros(N_BOOT); rB_den = np.zeros(N_BOOT); rD_num = np.zeros(N_BOOT); rD_den = np.zeros(N_BOOT)
    rE_den = np.zeros(N_BOOT)
    k = len(per_state)
    for st, b in per_state.items():
        pp, pe, ee = b["pta"]["pta_table"], b["exact"]["pta_table"], b["exact"]["exact_table"]
        npp, ne = pp.size, pe.size
        num_B += pp.mean() / k; den_B += pe.mean() / k
        num_D += pe.mean() / k; den_D += ee.mean() / k
        rB_num += rng.binomial(npp, pp.mean(), N_BOOT) / npp / k
        sums = stats.joint_resample_sums([pe, ee], N_BOOT, rng) / ne
        rB_den += sums[:, 0] / k
        rD_num += sums[:, 0] / k
        rD_den += sums[:, 1] / k
        rE_den += sums[:, 1] / k
    num_E, den_E = num_B, den_D
    B = ratio_from_reps(num_B, den_B, rB_num, rB_den)
    D = ratio_from_reps(num_D, den_D, rD_num, rD_den)
    E = ratio_from_reps(num_E, den_E, rB_num, rE_den)
    return {"p_pta_test_pta_table": num_B, "p_exact_test_pta_table": den_B, "p_exact_test_exact_table": den_D,
            "B": B, "D": D, "B_plus_D": E}


def main() -> int:
    settings = runner.Settings.from_common()
    mk = markers(settings)
    pairs = sorted({(c.code, c.state, c.lam, c.t2_over_t1, c.noise_mode) for c in mk if c.channel == "exact"
                    and replace(c, channel="pta") in mk})
    rows, det_rows, train_rows = [], [], []
    bits_store = {}
    groups_done = 0
    for code, state, lam, r, mode in sorted(pairs, key=lambda t: (t[0], t[2], t[3], t[4], t[1])):
        ce = campaign.CampaignConfig(code, state, lam, "exact", r, mode)
        cp = replace(ce, channel="pta")
        for ch in ("pta", "exact"):                      # never simulate here: every training batch must be saved
            trc = runner.make_run_config(replace(ce, channel=ch), settings, role="train")
            nb = math.ceil(settings.training_shots / settings.batch_size)
            if not all(simulator.batch_path(settings.out_dir, trc, i).exists() for i in range(nb)):
                raise RuntimeError(f"training batches of {ce} ({ch}) are missing; refusing to simulate")
        group = runner.build_group(ce, settings, log=lambda *_: None)
        groups_done += 1
        res = {}
        for ch, c in (("exact", ce), ("pta", cp)):
            res[ch] = decode_config(c, settings, group, mk[c])
        cr = replace(ce, channel="reset")
        if cr in mk:
            res["reset"] = decode_config(cr, settings, group, mk[cr])
        bits = {ch: v[0] for ch, v in res.items()}
        bits_store[(code, state, lam, r, mode)] = {"pta": bits["pta"], "exact": bits["exact"]}
        key = (code, state, lam, r, mode)
        sd = seed_for(*key)
        B = stats.channel_effect(bits["pta"]["pta_table"], bits["exact"]["pta_table"], N_BOOT, sd)
        D = stats.decoder_effect(bits["exact"]["pta_table"], bits["exact"]["exact_table"], True, N_BOOT, sd + 1)
        E = stats.log10_ratio_bootstrap(bits["pta"]["pta_table"], bits["exact"]["exact_table"], False, N_BOOT, sd + 2)
        Bx = stats.channel_effect(bits["pta"]["exact_table"], bits["exact"]["exact_table"], N_BOOT, sd + 3)
        Br = stats.channel_effect(bits["pta"]["reference"], bits["exact"]["reference"], N_BOOT, sd + 4)
        exp = next(mk[c]["experiment"] for c in (ce,))
        row = {"experiment": exp, "code": code, "state": state, "lam": lam, "t2_over_t1": r, "noise_mode": mode}
        for ch in bits:
            for dec in ("pta_table", "exact_table", "reference"):
                rt = stats.rate(bits[ch][dec])
                row[f"p_{ch}_test_{dec}"] = rt.p
                row[f"k_{ch}_test_{dec}"] = rt.k
                row[f"n_{ch}_test"] = rt.n
            for dec in ("pta_table", "exact_table"):
                row[f"fallback_{dec}_on_{ch}"] = res[ch][1][dec]
                if ch in ("exact", "pta"):
                    row[f"fallback_{dec}_on_{ch}_runs_csv"] = mk[ce if ch == "exact" else cp][f"fallback_{dec}"]
        for name, e in (("B", B), ("D", D), ("B_plus_D", E), ("B_exact_table", Bx), ("B_reference", Br)):
            row[name] = e.estimate
            row[f"{name}_lo"], row[f"{name}_hi"] = (e.ci if e.ci is not None else (None, None))
            row[f"{name}_flag"] = e.flag
            row[f"{name}_low_count"] = e.low_count
        # detection rates
        ev_e, n_e = res["exact"][2], res["exact"][3]
        ev_p, n_p = res["pta"][2], res["pta"][3]
        re, rp = ev_e / n_e, ev_p / n_p
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = rp / re
        for j in range(len(re)):
            det_rows.append({"code": code, "state": state, "lam": lam, "t2_over_t1": r, "noise_mode": mode, "detector": j,
                             "rate_exact": re[j], "rate_pta": rp[j], "ratio_pta_over_exact": ratio[j]})
        fin = np.isfinite(ratio) & (re > 0)
        row["det_ratio_mean_log10"] = float(np.log10(ratio[fin]).mean()) if fin.any() else None
        row["det_ratio_min"] = float(ratio[fin].min()) if fin.any() else None
        row["det_ratio_max"] = float(ratio[fin].max()) if fin.any() else None
        row["det_exact_all_zero"] = bool((ev_e == 0).all())
        # per-state training: hashes and the state stored in the training batches
        for ch in ("pta", "exact"):
            h = mk[ce][f"train_hash_{ch}"]
            z = np.load(settings.out_dir / f"{h}_b00000.npz")
            cfgj = json.loads(str(z["config_json"]))
            train_rows.append({"code": code, "state": state, "lam": lam, "t2_over_t1": r, "noise_mode": mode, "table": ch,
                               "train_hash": h, "train_state": cfgj["state"], "train_role": cfgj["role"],
                               "train_channel": cfgj["channel"]})
        rows.append(row)
        print(f"[{len(rows)}/{len(pairs)}] {exp} {code} |{state}> lam={lam:g} T2/T1={r:g} {mode}: B={B.estimate} D={D.estimate}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(PROC / "stage3_pairs.csv", index=False)
    pd.DataFrame(det_rows).to_csv(PROC / "stage3_detection_rates.csv", index=False)
    tr = pd.DataFrame(train_rows)
    # ---------------------------------------------------------------- state averages
    avg_rows = []
    for (code, state, lam, r, mode), b in bits_store.items():
        partner = PARTNER[state]
        if (code, partner, lam, r, mode) not in bits_store or state not in ("0", "+"):
            continue
        per = {state: b, partner: bits_store[(code, partner, lam, r, mode)]}
        out = state_avg_effects(per, seed_for("avg", code, lam, r, mode))
        avg_rows.append({"code": code, "states": f"{state},{partner}", "lam": lam, "t2_over_t1": r, "noise_mode": mode,
                         "p_pta_test_pta_table": out["p_pta_test_pta_table"], "p_exact_test_pta_table": out["p_exact_test_pta_table"],
                         "p_exact_test_exact_table": out["p_exact_test_exact_table"],
                         **{f"{n}": out[n][0] for n in ("B", "D", "B_plus_D")},
                         **{f"{n}_lo": (out[n][1][0] if out[n][1] else None) for n in ("B", "D", "B_plus_D")},
                         **{f"{n}_hi": (out[n][1][1] if out[n][1] else None) for n in ("B", "D", "B_plus_D")}})
    avg = pd.DataFrame(avg_rows)
    avg.to_csv(PROC / "stage3_state_avg.csv", index=False)
    # ---------------------------------------------------------------- per-state training check
    per_state = bool((tr.train_state == tr.state).all())
    distinct = tr.groupby(["code", "lam", "t2_over_t1", "noise_mode", "table"]).train_hash.nunique()
    nstates = tr.groupby(["code", "lam", "t2_over_t1", "noise_mode", "table"]).state.nunique()
    per_state_hash = bool((distinct == nstates).all())
    fb_dev = max(abs(df[f"fallback_{d}_on_{ch}"] - df[f"fallback_{d}_on_{ch}_runs_csv"]).max()
                 for d in ("pta_table", "exact_table") for ch in ("exact", "pta"))
    summary = {"n_pairs": len(df), "n_groups": groups_done, "n_state_avg": len(avg),
               "tables_trained_per_logical_state": per_state and per_state_hash,
               "training_batches_carry_the_config_state": per_state, "one_training_set_per_state": per_state_hash,
               "max_fallback_deviation_vs_runs_csv": float(fb_dev)}
    (PROC / "stage3_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    write_md(df, avg, summary)
    print(json.dumps(summary, indent=1))
    return 0


def f3(v):
    return "undef." if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.3f}"


def ci(lo, hi):
    if lo is None or hi is None or (isinstance(lo, float) and math.isnan(lo)):
        return ""
    g = lambda v: "-inf" if v == -math.inf else ("+inf" if v == math.inf else f"{v:+.3f}")  # noqa: E731
    return f"[{g(lo)}, {g(hi)}]"


def write_md(df, avg, s):
    L = ["# Stage 3: post-processing of every existing configuration", "",
         "No new simulation: every saved test batch is decoded again with the configuration's own decoder group. "
         "B = log10(p[PTA test, PTA table] / p[exact test, PTA table]); D = log10(p[exact test, PTA table] / p[exact test, "
         "exact table]) (paired); B + D = log10(p[PTA test, PTA table] / p[exact test, exact table]); B(exact table) uses "
         "the exact-trained table on both test sets; B(reference) uses PyMatching (repetition) or textbook Hamming (Steane). "
         "95% percentile bootstrap intervals (4000 replicates). Low-count configurations (< 30 failures in a rate) are "
         "included and marked with *.", "",
         "## Training of the lookup tables", "",
         f"- Tables trained per logical state: **{'yes' if s['tables_trained_per_logical_state'] else 'no'}**. Every "
         "configuration's two training sets (PTA and exact) carry the configuration's own logical state in their stored "
         f"configuration ({'all' if s['training_batches_carry_the_config_state'] else 'not all'}), and each state of a (code, λ, "
         f"T2/T1, noise mode) has its own training set ({'all' if s['one_training_set_per_state'] else 'not all'}). The decoder "
         "group key is (code, state, λ, T2/T1, noise mode) (src/runner.py, group_key). A table therefore learns the "
         "distribution of the prepared state only: it is the per-state (oracle) decoder of Stage 2, not a uniform-prior decoder.",
         f"- Fallback fractions recomputed here agree with runs.csv to {s['max_fallback_deviation_vs_runs_csv']:.1e}.", "",
         f"## Per configuration ({s['n_pairs']} exact/PTA pairs)", "",
         "| exp | code | state | λ | T2/T1 | mode | 2x2: p[PTA test: PTA tbl, exact tbl] | p[exact test: PTA tbl, exact tbl] | B | D | B + D | B (exact tbl) | B (reference) | p_ref PTA / exact | fallback PTA tbl (exact / PTA test) | fallback exact tbl (exact / PTA test) | det. ratio PTA/exact (mean log10; min-max) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    sci = lambda v: "0" if v == 0 else f"{v:.2e}"  # noqa: E731
    for x in df.itertuples():
        star = lambda n: "*" if getattr(x, f"{n}_low_count") else ""  # noqa: E731
        dr = "" if x.det_ratio_mean_log10 is None or (isinstance(x.det_ratio_mean_log10, float) and math.isnan(x.det_ratio_mean_log10)) else f"{x.det_ratio_mean_log10:+.3f}; {x.det_ratio_min:.2f}-{x.det_ratio_max:.2f}"
        if x.det_exact_all_zero:
            dr = "exact: no events"
        L.append(f"| {x.experiment} | {x.code} | {x.state} | {x.lam:g} | {x.t2_over_t1:g} | {x.noise_mode} | "
                 f"{sci(x.p_pta_test_pta_table)}, {sci(x.p_pta_test_exact_table)} | {sci(x.p_exact_test_pta_table)}, {sci(x.p_exact_test_exact_table)} | "
                 f"{f3(x.B)}{star('B')} {ci(x.B_lo, x.B_hi)} | {f3(x.D)}{star('D')} {ci(x.D_lo, x.D_hi)} | {f3(x.B_plus_D)}{star('B_plus_D')} {ci(x.B_plus_D_lo, x.B_plus_D_hi)} | "
                 f"{f3(x.B_exact_table)}{star('B_exact_table')} | {f3(x.B_reference)}{star('B_reference')} | {sci(x.p_pta_test_reference)} / {sci(x.p_exact_test_reference)} | "
                 f"{100 * x.fallback_pta_table_on_exact:.2f}% / {100 * x.fallback_pta_table_on_pta:.2f}% | {100 * x.fallback_exact_table_on_exact:.2f}% / {100 * x.fallback_exact_table_on_pta:.2f}% | {dr} |")
    L += ["", f"## State-averaged effects ({s['n_state_avg']} basis pairs)", "",
          "Averaged rates over the two states of a basis ((|0>,|1>) or (|+>,|->)); Steane |+> has no |-> partner.", "",
          "| code | states | λ | T2/T1 | mode | B | D | B + D |", "|---|---|---|---|---|---|---|---|"]
    for x in avg.itertuples():
        L.append(f"| {x.code} | {x.states} | {x.lam:g} | {x.t2_over_t1:g} | {x.noise_mode} | {f3(x.B)} {ci(x.B_lo, x.B_hi)} | "
                 f"{f3(x.D)} {ci(x.D_lo, x.D_hi)} | {f3(x.B_plus_D)} {ci(x.B_plus_D_lo, x.B_plus_D_hi)} |")
    (PROC / "stage3_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
