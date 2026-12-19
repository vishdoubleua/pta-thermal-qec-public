"""Enumerate the E1-E3 campaign and estimate its worst-case wall time.

Worst case = every distinct configuration runs to the shot cap (the 400-failure target never
stops it early), and every exact-channel configuration also generates its training set.
Configurations shared between experiments (e.g. E1 and E3 all_ops, E1 and the T2/T1 = 1 slice of
E2) are simulated once: the runner skips configs that are already complete.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import config

DROPPED_LAMBDA = 2.5e-4          # first thing to go when the campaign does not fit (campaign-hours rule)
LIMIT_HOURS = 60.0
REDUCED_CAPS = (500_000, 500_000)


@dataclass(frozen=True, order=True)
class CampaignConfig:
    code: str
    state: str
    lam: float
    channel: str
    t2_over_t1: float = 1.0
    noise_mode: str = "all_ops"

    @property
    def rate_key(self) -> str:
        """Which measured simulation rate applies. exact with T2 <= T1 (and the reset
        approximation, which has the same two-branch structure) is an Aer mixture; exact with
        T2 > T1 is the slower Kraus form; PTA is a Pauli mixture."""
        if self.channel == "pta":
            return "pta"
        if self.channel == "exact" and self.t2_over_t1 > 1.0:
            return "exact_kraus"
        return "exact_mixture"


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _experiment_configs(name: str, config_dir=None) -> set[CampaignConfig]:
    cfg = config.load_experiment(name, config_dir)
    out: set[CampaignConfig] = set()
    for code, spec in cfg["codes"].items():
        for state in spec["states"]:
            for lam in cfg["lambda_grid"]:
                for ratio in _as_list(cfg["t2_over_t1"]):
                    for mode in _as_list(cfg["noise_mode"]):
                        for ch in cfg["channels"]:
                            out.add(CampaignConfig(code, str(state), lam, ch, float(ratio), mode))
                for ch, spec2 in cfg.get("extra_channels", {}).items():
                    for ratio in _as_list(spec2["t2_over_t1"]):
                        for mode in _as_list(cfg["noise_mode"]):
                            out.add(CampaignConfig(code, str(state), lam, ch, float(ratio), mode))
    return out


def enumerate_campaign(config_dir=None) -> list[CampaignConfig]:
    out: set[CampaignConfig] = set()
    for name in ("E1", "E2", "E3"):
        out |= _experiment_configs(name, config_dir)
    return sorted(out)


def enumerate_by_experiment(config_dir=None) -> list[tuple[str, CampaignConfig]]:
    """Distinct configurations tagged with the FIRST experiment that contains them (E1 before E2 before E3, so E1
    runs first and shared configs run once), ordered so that configurations of one decoder group (code, state,
    lambda, T2/T1, noise mode: exact / PTA / reset) are adjacent and share their training sets."""
    first: dict[CampaignConfig, str] = {}
    for name in ("E1", "E2", "E3"):
        for c in _experiment_configs(name, config_dir):
            first.setdefault(c, name)
    key = lambda item: (item[0], item[1].code, item[1].state, item[1].lam, item[1].t2_over_t1,
                        item[1].noise_mode, item[1].channel)
    return sorted(((e, c) for c, e in first.items()), key=key)


def hours(configs, rates: dict[tuple[str, str], float], shot_cap: int, training_shots: int) -> float:
    """Worst-case hours. rates[(code, rate_key)] = shots/s."""
    secs = 0.0
    for c in configs:
        r = rates[(c.code, c.rate_key)]
        secs += shot_cap / r
        if c.channel == "exact":
            secs += training_shots / r
    return secs / 3600.0


def groups(configs) -> list[tuple]:
    """Decoder groups: configurations sharing (code, state, lambda, T2/T1, noise mode) share their training sets."""
    return sorted({(c.code, c.state, c.lam, c.t2_over_t1, c.noise_mode) for c in configs})


def hours_with_group_training(configs, rates: dict[tuple[str, str], float], shot_cap: int, training_shots: int) -> float:
    """Worst-case hours when BOTH tables of the decoder pair are trained per group (docs/decisions.md): every config
    runs to the cap, and every group generates one PTA training set and one exact training set. The Step 7 estimate
    (`hours`) charged only one (exact) training set per exact config."""
    secs = sum(shot_cap / rates[(c.code, c.rate_key)] for c in configs)
    for code, state, lam, ratio, mode in groups(configs):
        exact_key = "exact_kraus" if ratio > 1.0 else "exact_mixture"
        secs += training_shots / rates[(code, "pta")] + training_shots / rates[(code, exact_key)]
    return secs / 3600.0


def decide(configs, rates, common: dict, limit_hours: float = LIMIT_HOURS) -> dict:
    """Apply the Step 7 rule. Tiers, first that fits `limit_hours` wins:
    A keep caps (common.yaml); B caps 5e5/5e5; C caps 5e5/5e5 and drop lambda = 2.5e-4; else stop."""
    full = list(configs)
    reduced = [c for c in full if c.lam != DROPPED_LAMBDA]
    tiers = [
        ("A_keep_caps", full, common["shot_cap"], common["training_shots"]),
        ("B_caps_5e5", full, *REDUCED_CAPS),
        ("C_caps_5e5_drop_lambda_2.5e-4", reduced, *REDUCED_CAPS),
    ]
    report, chosen = [], None
    for name, cfgs, cap, train in tiers:
        h = hours(cfgs, rates, cap, train)
        report.append({"tier": name, "shot_cap": cap, "training_shots": train, "n_configs": len(cfgs),
                       "worst_case_hours": h, "fits": h <= limit_hours})
        if chosen is None and h <= limit_hours:
            chosen = name
    lam_grid = [l for l in common["lambda_grid"] if l != DROPPED_LAMBDA] if chosen and chosen.startswith("C") \
        else list(common["lambda_grid"])
    hit = next((t for t in report if t["tier"] == chosen), None)
    return {"limit_hours": limit_hours, "tiers": report, "decision": chosen or "D_STOP_AND_REPORT",
            "shot_cap": hit["shot_cap"] if hit else None,
            "training_shots": hit["training_shots"] if hit else None,
            "lambda_grid": lam_grid if hit else None}
