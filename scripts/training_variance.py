"""Training-variance check: how much does the decoder effect move when both tables are retrained on a second,
independent training seed?

    python scripts/training_variance.py [--train 500000 --test 100000] [--extra-roles train2] [--out ...]

For bit-flip d5 |1> and Steane |0> at lambda = 8e-3, tables are trained on the baseline training sets (role 'train') and
on independent ones (role 'train2', ... : same configuration, different seeds), always evaluated on the SAME exact test
shots. Reported per code: the decoder effect log10(p[PTA-trained] / p[exact-trained]) for every training seed with its
paired-bootstrap interval, the change of the effect between seeds with a joint bootstrap interval (test-sampling noise
only), and |change| / (half-width of the baseline interval). A ratio well below 1 means retraining moves the decoder
effect by less than its own statistical uncertainty; a ratio of order 1 or more means training variance matters.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import simulator, stats  # noqa: E402
from src.decoders import assert_disjoint, failure_bits, make_decoders, reference_decoder, sample_features  # noqa: E402

CONFIGS = [("bitflip_rep_d5", "1"), ("steane", "0")]
LAM = 8e-3
N_BOOT = 4000


def rc(code, state, lam, channel, role):
    return simulator.RunConfig(code, state, lam, channel, role=role)


def variance_for(code, state, lam, n_train, n_test, roles=("train", "train2"), out_dir=simulator.RAW_DIR, log=print):
    cc, _ = simulator.prepare(rc(code, state, lam, "exact", "test"))
    ref = reference_decoder(cc, lam)                                   # one shared fallback / reference
    test = sample_features(rc(code, state, lam, "exact", "test"), n_test, out_dir=out_dir)
    bits, train_sets, per_role = {}, [], {}
    for role in roles:
        t = time.time()
        tr = {ch: sample_features(rc(code, state, lam, ch, role), n_train, out_dir=out_dir) for ch in ("pta", "exact")}
        log(f"  [{time.time() - t:6.0f}s] training sets {role}")
        train_sets += list(tr.values())
        dec = make_decoders(cc, lam, tr["pta"], tr["exact"], reference=ref)
        a, b = failure_bits(test, dec["pta_table"]), failure_bits(test, dec["exact_table"])
        bits[role] = (a, b)
        de = stats.decoder_effect(a, b, paired=True, n_boot=N_BOOT, seed=1)
        ra, rb = stats.rate(a), stats.rate(b)
        per_role[role] = {"decoder_effect": de.as_dict(), "pta_table_ler": ra.p, "pta_table_wilson95": list(ra.ci),
                          "exact_table_ler": rb.p, "exact_table_wilson95": list(rb.ci),
                          "pta_histories": dec["pta_table"].table.n_histories,
                          "exact_histories": dec["exact_table"].table.n_histories,
                          "fallback_pta_table": dec["pta_table"].predict(test)[1]["fallback_fraction"],
                          "fallback_exact_table": dec["exact_table"].predict(test)[1]["fallback_fraction"]}
    assert_disjoint(train_sets, [test])                                 # train, train2, ... and test: pairwise disjoint seeds
    base = roles[0]
    out = {"code": code, "state": state, "lam": lam, "n_train": n_train, "n_test": n_test, "baseline": base,
           "per_training_seed": per_role, "changes": {}}
    hw = per_role[base]["decoder_effect"]["half_width"]
    for role in roles[1:]:
        ch = stats.decoder_effect_change(*bits[base], *bits[role], n_boot=N_BOOT, seed=2)
        d_base, d_new = per_role[base]["decoder_effect"]["estimate"], per_role[role]["decoder_effect"]["estimate"]
        lo, hi = per_role[base]["decoder_effect"]["ci95"]
        out["changes"][role] = {
            "change": ch.change, "change_ci95_test_noise_only": list(ch.ci) if ch.ci else None,
            "baseline_half_width": hw, "abs_change_over_baseline_half_width": abs(ch.change) / hw if hw else None,
            "new_effect_inside_baseline_ci": bool(lo <= d_new <= hi) if not isinstance(lo, str) else None,
            "n_undefined_replicates": ch.n_undefined, "effect_baseline": d_base, "effect_new": d_new}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=int, default=500_000)
    ap.add_argument("--test", type=int, default=100_000)
    ap.add_argument("--extra-roles", nargs="+", default=["train2"])
    ap.add_argument("--only", choices=["bitflip_rep_d5", "steane"])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "processed" / "training_variance.json")
    args = ap.parse_args(argv)
    roles = ("train", *args.extra_roles)
    report = {}
    for code, state in CONFIGS:
        if args.only and code != args.only:
            continue
        print(f"{code} |{state}> lambda={LAM}", flush=True)
        r = variance_for(code, state, LAM, args.train, args.test, roles)
        report[f"{code}|{state}|{LAM:g}"] = r
        for role, d in r["per_training_seed"].items():
            e = d["decoder_effect"]
            print(f"    {role:7s} decoder effect {e['estimate']:+.4f} +- {e['half_width']:.4f}   PTA-table LER {d['pta_table_ler']:.5f}"
                  f"  exact-table LER {d['exact_table_ler']:.5f}  fallback {d['fallback_pta_table']:.4f}/{d['fallback_exact_table']:.4f}", flush=True)
        for role, c in r["changes"].items():
            print(f"    change {role} vs train: {c['change']:+.4f} (test-noise CI {c['change_ci95_test_noise_only']}); "
                  f"|change| / baseline half-width = {c['abs_change_over_baseline_half_width']:.2f}; "
                  f"new effect inside baseline CI: {c['new_effect_inside_baseline_ci']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=float))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
