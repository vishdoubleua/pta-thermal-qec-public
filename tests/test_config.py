import copy

import pytest
import yaml

from src import config as C


@pytest.mark.parametrize("name", ["E0", "E1", "E2", "E3"])
def test_all_configs_load(name):
    cfg = C.load_experiment(name)
    assert cfg["rounds"] == 3 and cfg["failure_target"] == 400


def test_common_values():
    c = C.load_common()
    assert c["lambda_grid"] == [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3]
    # shot_cap / training_shots = Step 7 tier B (results/raw/pilot.json), batch size unchanged
    assert (c["shot_cap"], c["training_shots"], c["batch_size"]) == (500_000, 500_000, 10_000)


def test_e1_code_table():
    codes = C.load_experiment("E1")["codes"]
    assert set(codes) == set(C.CODES)
    assert [str(s) for s in codes["steane"]["states"]] == ["0", "1", "+"]


def test_e2_e3_shapes():
    e2, e3 = C.load_experiment("E2"), C.load_experiment("E3")
    assert e2["t2_over_t1"] == [0.5, 1.0, 1.5, 2.0] and e2["lambda_grid"] == [1e-3, 4e-3]
    assert e2["extra_channels"]["reset"]["t2_over_t1"] == [1.5, 2.0]
    assert e3["noise_mode"] == ["all_ops", "meas_only"]
    assert e3["lambda_grid"] == C.load_common()["lambda_grid"]


@pytest.mark.parametrize("bad", [2.5, 0, -1.0])
def test_t2_violation_rejected(bad, tmp_path):
    for f in C.CONFIG_DIR.glob("*.yaml"):
        (tmp_path / f.name).write_text(f.read_text())
    e2 = yaml.safe_load((tmp_path / "E2_t2t1.yaml").read_text())
    e2["t2_over_t1"] = [bad]
    (tmp_path / "E2_t2t1.yaml").write_text(yaml.safe_dump(e2))
    with pytest.raises(C.ConfigError):
        C.load_experiment("E2", tmp_path)


def test_bad_state_rejected():
    with pytest.raises(C.ConfigError):
        C._check_codes({"steane": {"states": ["-"]}})


def test_hash_stable_and_sensitive():
    cfg = C.load_experiment("E1")
    other = copy.deepcopy(cfg)
    other["rounds"] = 4
    assert C.config_hash(cfg) == C.config_hash(copy.deepcopy(cfg))
    assert C.config_hash(cfg) != C.config_hash(other)
