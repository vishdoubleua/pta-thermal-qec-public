"""The training-variance script on a tiny case (bit-flip d3, 1e4 training / test shots)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("training_variance", ROOT / "scripts" / "training_variance.py")
tv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tv)


def test_variance_for_small_case(tmp_path):
    out = tv.variance_for("bitflip_rep_d3", "1", 8e-3, 10_000, 10_000, roles=("train", "train2", "train3"),
                          out_dir=tmp_path, log=lambda *a: None)
    assert out["baseline"] == "train" and set(out["per_training_seed"]) == {"train", "train2", "train3"}
    assert set(out["changes"]) == {"train2", "train3"}
    for d in out["per_training_seed"].values():
        e = d["decoder_effect"]
        assert e["paired"] and e["flag"] is None and e["ci95"][0] < e["estimate"] < e["ci95"][1]
        assert e["estimate"] > 0.05 and e["half_width"] > 0                  # exact-trained table clearly better at 8e-3
    c = out["changes"]["train2"]
    assert c["change"] == pytest.approx(out["per_training_seed"]["train2"]["decoder_effect"]["estimate"]
                                        - out["per_training_seed"]["train"]["decoder_effect"]["estimate"])
    lo, hi = c["change_ci95_test_noise_only"]
    assert lo < c["change"] < hi and c["n_undefined_replicates"] == 0
    assert c["abs_change_over_baseline_half_width"] == pytest.approx(abs(c["change"]) / c["baseline_half_width"])
    # three independent training seeds really differ, and 3 x 2 training sets + 1 test set landed on disk
    assert len(list(tmp_path.glob("*.npz"))) == 3 * 2 + 1
    json.dumps(out, default=float)


def test_cli_small_run(tmp_path, monkeypatch):
    monkeypatch.setattr(tv, "CONFIGS", [("bitflip_rep_d3", "1")])
    monkeypatch.setattr(tv, "LAM", 8e-3)
    real = tv.variance_for
    monkeypatch.setattr(tv, "variance_for", lambda *a, **k: real(*a, **{**k, "out_dir": tmp_path, "log": lambda *x: None}))
    out = tmp_path / "tv.json"
    assert tv.main(["--train", "10000", "--test", "10000", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert list(report) == ["bitflip_rep_d3|1|0.008"] and "train2" in report["bitflip_rep_d3|1|0.008"]["changes"]
