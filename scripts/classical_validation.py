"""Stage 1 gate: the classical bit-flip simulator against every saved Aer bit-flip configuration.

    python scripts/classical_validation.py [--shots 2000000] [--out results/processed/classical_validation]

For each saved bit-flip configuration (E1 = the gate set; E2 and E3 reported separately) the saved Aer test batches are
compared with an independent classical sample (own seeds) on
  (a) the rate of every detection event,
  (b) the distribution of the raw final data readout (2^d patterns; cells with expected count < 5 pooled),
  (c) the logical error rate under the existing PTA-trained table, exact-trained table and PyMatching reference.
Criterion (docs/decisions.md, 2026-12-08, Stage 1): two-proportion z-tests for (a) and (c), chi-square homogeneity for
(b); PASS iff (i) nothing is significant after Bonferroni over the gate set, (ii) the count of p < 0.05 is not above
expectation (one-sided binomial vs 5%, p >= 0.01), (iii) exact-channel 0_L: no event and no failure classically either.
An exact conditional binomial p-value is reported next to every z-test as a sensitivity column (not used by the gate).
Nothing is written to results/raw; the classical samples are not saved (they are reproducible from their seeds).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import stats as sps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import campaign, classical, runner, simulator  # noqa: E402
from src.decoders import features, failures  # noqa: E402

GATE_EXPERIMENT = "E1"


def z_test(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided two-proportion z-test (pooled). Equal zero counts -> p = 1."""
    p = (k1 + k2) / (n1 + n2)
    if p == 0.0 or p == 1.0:
        return 1.0
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (k1 / n1 - k2 / n2) / se
    return float(2 * sps.norm.sf(abs(z)))


def exact_conditional(k1: int, n1: int, k2: int, n2: int) -> float:
    """Exact test of equal rates given k1 + k2 (k1 ~ Binomial(k1 + k2, n1 / (n1 + n2)))."""
    if k1 + k2 == 0:
        return 1.0
    return float(sps.binomtest(k1, k1 + k2, n1 / (n1 + n2)).pvalue)


def pattern_chi2(a_bits: np.ndarray, c_bits: np.ndarray) -> tuple[float, int]:
    """Chi-square homogeneity of the raw data-readout patterns; cells with expected count < 5 pooled into one."""
    w = 1 << np.arange(a_bits.shape[1], dtype=np.int64)
    m = 2 ** a_bits.shape[1]
    a = np.bincount((a_bits.astype(np.int64) * w).sum(1), minlength=m)
    c = np.bincount((c_bits.astype(np.int64) * w).sum(1), minlength=m)
    na, nc = a.sum(), c.sum()
    tot = a + c
    exp_min = np.minimum(tot * na / (na + nc), tot * nc / (na + nc))
    keep = exp_min >= 5
    table = np.array([np.append(a[keep], a[~keep].sum()), np.append(c[keep], c[~keep].sum())])
    table = table[:, table.sum(0) > 0]
    if table.shape[1] < 2:
        return 1.0, int(table.shape[1])
    return float(sps.chi2_contingency(table, correction=False)[1]), int(table.shape[1])


def saved_bitflip_configs(settings) -> list[tuple[str, campaign.CampaignConfig, dict]]:
    out = []
    for f in sorted(settings.out_dir.glob("*.done.json")):
        m = json.loads(f.read_text())
        if not m["code"].startswith("bitflip_rep"):
            continue
        c = campaign.CampaignConfig(m["code"], m["state"], float(m["lam"]), m["channel"], float(m["t2_over_t1"]), m["noise_mode"])
        out.append((m["experiment"], c, m))
    return sorted(out, key=lambda t: (runner.group_key(t[1]), t[1].channel))     # a group's configurations adjacent


def training_present(c, settings) -> bool:
    for ch in ("pta", "exact"):
        rc = runner.make_run_config(replace(c, channel=ch), settings, role="train")
        n = math.ceil(settings.training_shots / settings.batch_size)
        if not all(simulator.batch_path(settings.out_dir, rc, b).exists() for b in range(n)):
            return False
    return True


def compare(c, marker, settings, group, n_classical: int) -> tuple[list[dict], dict]:
    rc = runner.make_run_config(c, settings)
    cc, _ = simulator.prepare(rc)
    aer = np.concatenate([simulator.load_batch(simulator.batch_path(settings.out_dir, rc, b)).bits
                          for b in range(int(marker["n_batches"]))])
    t0 = time.perf_counter()
    cl = np.concatenate([bits for _, _, bits in classical.sample(rc, n_classical)])
    t_sim = time.perf_counter() - t0
    fa, fc = features(cc, aer, "relevant", "test"), features(cc, cl, "relevant", "test")
    na, nc = aer.shape[0], cl.shape[0]
    rows = []
    base = {"code": c.code, "state": c.state, "lam": c.lam, "channel": c.channel, "t2_over_t1": c.t2_over_t1,
            "noise_mode": c.noise_mode, "n_aer": na, "n_classical": nc}
    for j in range(fa.n_det):
        ka, kc = int(fa.events[:, j].sum()), int(fc.events[:, j].sum())
        rows.append({**base, "quantity": f"event_{j}", "test": "z", "k_aer": ka, "k_classical": kc,
                     "p": z_test(ka, na, kc, nc), "p_exact": exact_conditional(ka, na, kc, nc)})
    p, cells = pattern_chi2(aer[:, cc.data_bits], cl[:, cc.data_bits])
    rows.append({**base, "quantity": "data_readout_patterns", "test": f"chi2({cells} cells)", "k_aer": "", "k_classical": "",
                 "p": p, "p_exact": ""})
    zero = {"events_aer": int(fa.events.sum()), "events_classical": int(fc.events.sum())}
    for name, dec in group.decoders.items():
        ka = int(failures(fa, dec.predict(fa)[0]).sum())
        kc = int(failures(fc, dec.predict(fc)[0]).sum())
        zero[f"fail_aer_{name}"], zero[f"fail_classical_{name}"] = ka, kc
        rows.append({**base, "quantity": f"LER_{name}", "test": "z", "k_aer": ka, "k_classical": kc,
                     "p": z_test(ka, na, kc, nc), "p_exact": exact_conditional(ka, na, kc, nc)})
    return rows, {**zero, "sim_s": t_sim}


def verdict(rows: list[dict], zero_checks: list[dict]) -> dict:
    ps = np.array([r["p"] for r in rows], dtype=float)
    m = len(ps)
    n_sig = int((ps < 0.05).sum())
    binom_p = float(sps.binomtest(n_sig, m, 0.05, alternative="greater").pvalue) if m else 1.0
    worst = min(rows, key=lambda r: r["p"]) if rows else None
    i_ok = bool((ps * m >= 0.05).all())
    ii_ok = binom_p >= 0.01
    iii_ok = all(z["ok"] for z in zero_checks)
    return {"n_comparisons": m, "n_p_below_0.05": n_sig, "expected_below_0.05": 0.05 * m, "binomial_p": binom_p,
            "min_p": float(ps.min()) if m else 1.0, "bonferroni_min_p": float(min(1.0, ps.min() * m)) if m else 1.0,
            "worst": {k: worst[k] for k in ("code", "state", "lam", "channel", "t2_over_t1", "noise_mode", "quantity", "p")} if worst else None,
            "i_no_bonferroni_significant": i_ok, "ii_count_consistent": ii_ok, "iii_structural_zeros": iii_ok,
            "PASS": i_ok and ii_ok and iii_ok}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shots", type=int, default=2_000_000)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "processed" / "classical_validation")
    args = ap.parse_args(argv)
    settings = runner.Settings.from_common()
    items = saved_bitflip_configs(settings)
    groups, rows_by_exp, zeros_by_exp, timing = {}, {}, {}, []
    for i, (exp, c, marker) in enumerate(items, 1):
        if not training_present(c, settings):
            raise RuntimeError(f"training batches of {c} are missing; refusing to simulate them here")
        key = runner.group_key(c)
        if key not in groups:
            groups.clear()                       # configurations of a group are adjacent: keep one group in memory
            groups[key] = runner.build_group(c, settings, log=lambda *_: None)
        rows, z = compare(c, marker, settings, groups[key], args.shots)
        bucket = GATE_EXPERIMENT if exp == GATE_EXPERIMENT else "other"
        rows_by_exp.setdefault(bucket, []).extend(rows)
        structural = c.channel == "exact" and c.state == "0"
        ok = (not structural) or (z["events_aer"] == z["events_classical"] == 0
                                  and all(z[k] == 0 for k in z if k.startswith("fail_")))
        zeros_by_exp.setdefault(bucket, []).append({"config": f"{c}", "structural_zero": structural, "ok": ok, **z})
        timing.append(z["sim_s"])
        print(f"[{i}/{len(items)}] {exp} {c.code} |{c.state}> lam={c.lam:g} {c.channel} T2/T1={c.t2_over_t1:g} "
              f"{c.noise_mode}: min p = {min(r['p'] for r in rows):.3g}", flush=True)
    out = {b: verdict(rows_by_exp[b], zeros_by_exp[b]) for b in rows_by_exp}
    out["n_configs"] = {b: len(zeros_by_exp[b]) for b in zeros_by_exp}
    out["classical_shots_per_config"] = args.shots
    out["classical_sim_seconds_total"] = float(sum(timing))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        allrows = [dict(r, set=b) for b in rows_by_exp for r in rows_by_exp[b]]
        w = csv.DictWriter(fh, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    out["zero_checks"] = zeros_by_exp
    args.out.with_suffix(".json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    for b in ("E1", "other"):
        if b in out:
            v = out[b]
            print(f"{b}: {out['n_configs'][b]} configs, {v['n_comparisons']} comparisons, {v['n_p_below_0.05']} with p<0.05 "
                  f"(expected {v['expected_below_0.05']:.1f}, binomial p={v['binomial_p']:.3f}), Bonferroni min p={v['bonferroni_min_p']:.3g}, "
                  f"structural zeros ok={v['iii_structural_zeros']} -> PASS={v['PASS']}")
    print(f"wrote {args.out.with_suffix('.csv')} and {args.out.with_suffix('.json')}")
    return 0 if out.get(GATE_EXPERIMENT, {}).get("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
