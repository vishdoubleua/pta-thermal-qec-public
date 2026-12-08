"""Config loader + validation for experiments/configs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "experiments" / "configs"

# code -> (n_qubits, allowed states)
CODES = {
    "bitflip_rep_d3": (5, {"0", "1"}),
    "bitflip_rep_d5": (9, {"0", "1"}),
    "bitflip_rep_d7": (13, {"0", "1"}),
    "phaseflip_rep_d3": (5, {"+", "-"}),
    "phaseflip_rep_d5": (9, {"+", "-"}),
    "steane": (13, {"0", "1", "+"}),
}
CHANNELS = {"exact", "pta", "reset"}
NOISE_MODES = {"all_ops", "meas_only", "no_final_readout", "data_only", "ancilla_only"}


class ConfigError(ValueError):
    pass


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _check_t2(ratios):
    for r in _as_list(ratios):
        if not (isinstance(r, (int, float)) and 0 < r <= 2.0):
            raise ConfigError(f"T2/T1 = {r!r} violates 0 < T2 <= 2*T1")


def _check_codes(codes):
    if not codes:
        raise ConfigError("no codes given")
    for name, spec in codes.items():
        if name not in CODES:
            raise ConfigError(f"unknown code {name!r}")
        states = [str(s) for s in spec["states"]]
        bad = set(states) - CODES[name][1]
        if bad or not states:
            raise ConfigError(f"{name}: invalid states {sorted(bad)}")


def _check_lambdas(grid):
    if not grid or any(not (isinstance(l, (int, float)) and l > 0) for l in grid):
        raise ConfigError(f"bad lambda grid {grid!r}")


def load_common(path: Path | None = None) -> dict:
    cfg = yaml.safe_load(Path(path or CONFIG_DIR / "common.yaml").read_text())
    _check_lambdas(cfg["lambda_grid"])
    for k in ("rounds", "failure_target", "shot_cap", "training_shots", "batch_size"):
        if not (isinstance(cfg[k], int) and cfg[k] > 0):
            raise ConfigError(f"common.{k} must be a positive int")
    if cfg["batch_size"] > cfg["shot_cap"]:
        raise ConfigError("batch_size > shot_cap")
    t = cfg["timing_ratio"]
    if (t["tau_1q"], t["tau_2q"], t["tau_meas"]) != (0.5, 1.0, 10.0):
        raise ConfigError("timing_ratio must be 0.5 / 1 / 10 (Garner ratio)")
    return cfg


def load_experiment(name: str, config_dir: Path | None = None) -> dict:
    """Load an experiment YAML merged over common.yaml, and validate it."""
    d = Path(config_dir or CONFIG_DIR)
    common = load_common(d / "common.yaml")
    files = {"E0": "E0_validation", "E1": "E1_main", "E2": "E2_t2t1", "E3": "E3_location",
             "E7": "E7_phaseflip_t2t1", "E8": "E8_data_ancilla"}
    exp = yaml.safe_load((d / f"{files[name]}.yaml").read_text())
    cfg = {**common, **exp}
    if name == "E0":
        _validate_e0(cfg)
    else:
        _check_codes(cfg["codes"])
        _check_lambdas(cfg["lambda_grid"])
        _check_t2(cfg["t2_over_t1"])
        if not set(_as_list(cfg["channels"])) <= CHANNELS:
            raise ConfigError("unknown channel")
        for m in _as_list(cfg["noise_mode"]):
            if m not in NOISE_MODES:
                raise ConfigError(f"unknown noise_mode {m!r}")
        for ch, spec in cfg.get("extra_channels", {}).items():
            if ch not in CHANNELS:
                raise ConfigError(f"unknown channel {ch!r}")
            _check_t2(spec["t2_over_t1"])
            if not set(_as_list(spec["t2_over_t1"])) <= set(_as_list(cfg["t2_over_t1"])):
                raise ConfigError(f"{ch}: T2/T1 values not in sweep")
    return cfg


def _validate_e0(cfg):
    for sec in ("single_qubit", "steane_reproduction", "stim_crosscheck"):
        s = cfg[sec]
        _check_lambdas(s["lambda_grid"])
        _check_t2(s["t2_over_t1"])
        if not set(s["channels"]) <= CHANNELS:
            raise ConfigError(f"{sec}: unknown channel")
        if "code" in s:
            _check_codes({s["code"]: {"states": s["states"]}})
    if any(r > 1.0 for r in cfg["stim_crosscheck"]["t2_over_t1"]):
        raise ConfigError("Stim cross-check requires T2 <= T1")


def config_hash(cfg: dict) -> str:
    """Stable hash of a resolved run configuration (basis for seeds)."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]
