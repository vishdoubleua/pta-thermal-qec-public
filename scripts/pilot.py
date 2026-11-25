"""Step 7 pilot: measure shots/s per code, estimate the worst-case E1-E3 campaign, decide.

    python scripts/pilot.py [--shots 2000] [--out results/raw/pilot.json]

For every (code, state) in the E1 table and each channel in {exact, pta} it simulates ~2000 shots
at lambda = 1e-3 (T2/T1 = 1, all_ops) with all CPU cores, plus the exact channel at T2/T1 = 1.5 (the
slower Kraus form) for the codes that E2 runs there. Per-code rates (the minimum over states) feed
src.campaign.decide, which applies the campaign-hours rule (60 h limit). The decision is WRITTEN TO
results/raw/pilot.json ONLY -- common.yaml is not modified; apply it after it has been reviewed.
Must be run on an otherwise idle machine.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import qiskit  # noqa: E402
import qiskit_aer  # noqa: E402

from src import campaign, config, simulator  # noqa: E402

LAM = 1e-3
WARMUP = 200


def measure(code: str, state: str, channel: str, ratio: float, shots: int, backend) -> dict:
    rc = simulator.RunConfig(code, state, LAM, channel, t2_over_t1=ratio, role="pilot")
    simulator.prepare(rc)
    simulator.run_batch(rc, 10_000, WARMUP, backend)                     # warm-up, not counted
    b = simulator.run_batch(rc, 0, shots, backend)
    _, nc = simulator.prepare(rc)
    return {"code": code, "state": state, "channel": channel, "t2_over_t1": ratio, "shots": shots,
            "wall_time_s": b.wall_time, "shots_per_s": b.shots_per_s,
            "n_layers": len(nc.layers), "n_channels": len(nc.placements)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "results" / "raw" / "pilot.json"))
    args = ap.parse_args()

    common = config.load_common()
    camp = campaign.enumerate_campaign()
    backend = simulator.make_backend()
    e1 = config.load_experiment("E1")
    kraus_cs = sorted({(c.code, c.state) for c in camp if c.rate_key == "exact_kraus"})

    runs = []
    for code, spec in e1["codes"].items():
        for state in spec["states"]:
            for ch in ("exact", "pta"):
                runs.append(measure(code, str(state), ch, 1.0, args.shots, backend))
                print(f"{code:18s} {state:>2s} {ch:5s} T2/T1=1.0 {runs[-1]['shots_per_s']:8.0f} shots/s", flush=True)
    for code, state in kraus_cs:
        runs.append(measure(code, state, "exact", 1.5, args.shots, backend))
        print(f"{code:18s} {state:>2s} exact T2/T1=1.5 {runs[-1]['shots_per_s']:8.0f} shots/s (Kraus form)", flush=True)

    def key_of(r):
        return "pta" if r["channel"] == "pta" else ("exact_kraus" if r["t2_over_t1"] > 1 else "exact_mixture")

    rates: dict[tuple[str, str], float] = {}
    for r in runs:
        k = (r["code"], key_of(r))
        rates[k] = min(rates.get(k, float("inf")), r["shots_per_s"])
    missing = {(c.code, c.rate_key) for c in camp} - set(rates)
    assert not missing, f"no measured rate for {sorted(missing)}"

    decision = campaign.decide(camp, rates, common)
    out = {
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
        "status": "PROPOSED -- not applied to common.yaml; awaiting user confirmation",
        "lambda": LAM, "shots_per_measurement": args.shots, "warmup_shots": WARMUP,
        "machine": {"cpu_count": os.cpu_count(), "platform": platform.platform(),
                    "processor": platform.processor()},
        "versions": {"qiskit": qiskit.__version__, "qiskit_aer": qiskit_aer.__version__},
        "rates_per_code_shots_per_s": {f"{c}|{k}": v for (c, k), v in sorted(rates.items())},
        "measurements": runs,
        "campaign": {"n_configs": len(camp),
                     "n_exact": sum(c.channel == "exact" for c in camp),
                     "n_pta": sum(c.channel == "pta" for c in camp),
                     "n_reset": sum(c.channel == "reset" for c in camp),
                     "assumptions": [
                         "worst case: every distinct config runs to the shot cap (400-failure target never stops it)",
                         "every exact-channel config also generates `training_shots` training shots",
                         "per-code rate = minimum over states at lambda = 1e-3, T2/T1 = 1, all_ops",
                         "meas_only configs (E3) use the all_ops rate, i.e. over-estimate their cost",
                         "reset channel uses the exact-mixture rate; exact with T2/T1 > 1 uses the Kraus-form rate",
                         "configs shared between E1/E2/E3 are simulated once"]},
        "decision": decision,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(decision, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
