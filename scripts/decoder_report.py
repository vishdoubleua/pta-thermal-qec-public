"""Step 8/10 report: train both table decoders on 5e5 'train' shots, evaluate on separate 'test' shots, with effects
and bootstrap intervals.

    python scripts/decoder_report.py [--train 500000 --test 100000] [--out results/processed/decoder_report.json]

Decoders (docs/decisions.md): Pauli-prior = table trained on PTA shots; learned = table trained on exact shots; both use
identical basis-matched history features and the same fallback (repetition: PyMatching on the PTA DEM; Steane: textbook
Hamming), which is also the reference column. Effects (src/stats.py):
  channel effect B = log10(p_PTA / p_exact), PTA-trained table on the PTA and on the exact test set (independent sets ->
                     unpaired bootstrap);
  decoder effect   = log10(p[PTA-trained table] / p[exact-trained table]) on the same exact test shots (paired bootstrap).
Every rate has a Wilson 95 % interval. Optional supplementary at lambda <= 2e-3: tables over all-stabiliser histories
(21 bits for Steane) for BOTH decoders. Shots are saved as bit-packed batches in results/raw and reused on reruns.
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
from src.decoders import (TextbookSteane, assert_no_overlap, failure_bits, make_decoders,  # noqa: E402
                          sample_features, table_decoder)

REP_CONFIGS = [("bitflip_rep_d3", "1"), ("bitflip_rep_d5", "1"), ("phaseflip_rep_d3", "+")]
REP_LAM = 8e-3
STEANE_LAMS = (1e-3, 8e-3)
SUPPLEMENTARY_MAX_LAM = 2e-3
N_BOOT = 4000


def rc(code, state, lam, channel, role):
    return simulator.RunConfig(code, state, lam, channel, role=role)


def timed(label, fn):
    t = time.time()
    out = fn()
    print(f"  [{time.time() - t:6.0f}s] {label}", flush=True)
    return out


def evaluate(decoders, te):
    """bits[test_channel][decoder] = per-shot failure bits; summary = rates with Wilson intervals + fallback."""
    bits, summary = {}, {}
    for ch, feats in te.items():
        bits[ch], summary[ch] = {}, {}
        for name, dec in decoders.items():
            bits[ch][name] = failure_bits(feats, dec)
            r = stats.rate(bits[ch][name])
            summary[ch][name] = {"failures": r.k, "shots": r.n, "ler": r.p, "wilson95": list(r.ci),
                                 "fallback_fraction": dec.predict(feats)[1].get("fallback_fraction", 0.0)}
    return bits, summary


def effects(bits, seed=0):
    ce = stats.channel_effect(bits["pta"]["pta_table"], bits["exact"]["pta_table"], N_BOOT, seed)
    de = stats.decoder_effect(bits["exact"]["pta_table"], bits["exact"]["exact_table"], True, N_BOOT, seed)
    de_unpaired = stats.decoder_effect(bits["exact"]["pta_table"], bits["exact"]["exact_table"], False, N_BOOT, seed)
    return {"channel_effect_B": ce.as_dict(), "decoder_effect": de.as_dict(),
            "decoder_effect_unpaired_halfwidth_for_comparison": de_unpaired.half_width}


def section(code, state, lam, n_train, n_test, supplementary):
    tr = {ch: timed(f"train {ch}", lambda ch=ch: sample_features(rc(code, state, lam, ch, "train"), n_train))
          for ch in ("pta", "exact")}
    te = {ch: timed(f"test {ch}", lambda ch=ch: sample_features(rc(code, state, lam, ch, "test"), n_test))
          for ch in ("exact", "pta")}
    assert_no_overlap(list(tr.values()), list(te.values()))
    cc, _ = simulator.prepare(rc(code, state, lam, "exact", "test"))
    dec = make_decoders(cc, lam, tr["pta"], tr["exact"])
    bits, summary = evaluate(dec, te)
    res = {"n_train": n_train, "n_test": n_test, "reference": dec["reference"].name,
           "pta_table_histories": dec["pta_table"].table.n_histories,
           "exact_table_histories": dec["exact_table"].table.n_histories,
           **{f"test_{ch}": summary[ch] for ch in ("exact", "pta")}, "effects": effects(bits)}
    if supplementary and code == "steane":                 # same shots, histories over all six stabilisers
        tr_all = {ch: sample_features(rc(code, state, lam, ch, "train"), n_train, stabs="all") for ch in ("pta", "exact")}
        te_all = {ch: sample_features(rc(code, state, lam, ch, "test"), n_test, stabs="all") for ch in ("exact", "pta")}
        assert_no_overlap(list(tr_all.values()), list(te_all.values()))
        ref = TextbookSteane()
        sup = {"pta_table": table_decoder(tr_all["pta"], ref, "PTA-trained, all stabilisers"),
               "exact_table": table_decoder(tr_all["exact"], ref, "exact-trained, all stabilisers")}
        sbits, ssum = evaluate(sup, te_all)
        res["supplementary_all_stabilisers"] = {
            "histories": {k: d.table.n_histories for k, d in sup.items()},
            **{f"test_{ch}": ssum[ch] for ch in ("exact", "pta")}, "effects": effects(sbits)}
    return res


def fmt(e):
    if e["estimate"] is None:
        return f"not computed ({e['flag']})"
    lo, hi = e["ci95"]
    return f"{e['estimate']:+.3f} [{lo}, {hi}]" if isinstance(lo, str) or isinstance(hi, str) else f"{e['estimate']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def show(res, tag):
    for ch in ("exact", "pta"):
        r = res[f"test_{ch}"]
        print(f"    {tag} {ch:5s} test: reference {r['reference']['ler']:.5f} | PTA-table {r['pta_table']['ler']:.5f} "
              f"(fb {r['pta_table']['fallback_fraction']:.4f}) | exact-table {r['exact_table']['ler']:.5f} "
              f"(fb {r['exact_table']['fallback_fraction']:.4f})", flush=True)
    e = res["effects"]
    print(f"    channel effect B   = {fmt(e['channel_effect_B'])}", flush=True)
    print(f"    decoder effect     = {fmt(e['decoder_effect'])}   (unpaired half-width would be "
          f"{e['decoder_effect_unpaired_halfwidth_for_comparison']:.3f}, paired {e['decoder_effect']['half_width']:.3f})", flush=True)
    if "supplementary_all_stabilisers" in res:
        s = res["supplementary_all_stabilisers"]
        for ch in ("exact", "pta"):
            r = s[f"test_{ch}"]
            print(f"    all-stab {ch:5s} test: PTA-table {r['pta_table']['ler']:.5f} (fb {r['pta_table']['fallback_fraction']:.4f})"
                  f" | exact-table {r['exact_table']['ler']:.5f} (fb {r['exact_table']['fallback_fraction']:.4f})", flush=True)
        print(f"    all-stab decoder effect = {fmt(s['effects']['decoder_effect'])}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=500_000)
    ap.add_argument("--test", type=int, default=100_000)
    ap.add_argument("--out", default=str(ROOT / "results" / "processed" / "decoder_report.json"))
    args = ap.parse_args()
    report = {"n_train": args.train, "n_test": args.test, "n_boot": N_BOOT, "repetition": {}, "steane": {}}
    for code, state in REP_CONFIGS:
        print(f"{code} |{state}> lambda={REP_LAM}", flush=True)
        report["repetition"][f"{code}|{state}|{REP_LAM:g}"] = r = section(code, state, REP_LAM, args.train, args.test, False)
        show(r, code)
    for lam in STEANE_LAMS:
        print(f"steane |0> lambda={lam}", flush=True)
        report["steane"][f"0|{lam:g}"] = r = section("steane", "0", lam, args.train, args.test, lam <= SUPPLEMENTARY_MAX_LAM)
        show(r, "steane")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
