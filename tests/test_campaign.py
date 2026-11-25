import pytest

from src import campaign as C, config

# The decision logic is tested against the ORIGINAL caps (tier A = 2e6 / 1e6), independent of whatever
# common.yaml currently holds after the pilot decision was applied.
COMMON = {**config.load_common(), "shot_cap": 2_000_000, "training_shots": 1_000_000}


def test_campaign_enumeration_counts():
    cs = C.enumerate_campaign()
    assert len(cs) == len(set(cs))
    # E1: 13 code-states x 6 lambda x {exact, pta} = 156; E2 adds 5 x 2 x (3 new ratios x 2 + reset 2 x 2)
    # + the ratio-1 slice that is already in E1; E3 adds the 5 x 6 x 2 meas_only configs.
    e1 = [c for c in cs if c.t2_over_t1 == 1.0 and c.noise_mode == "all_ops" and c.channel != "reset"]
    assert len(e1) == 156 + 0                                    # E2/E3 slices coincide with E1 (deduped)
    e2_new = [c for c in cs if c.t2_over_t1 != 1.0 or c.channel == "reset"]
    assert len(e2_new) == 5 * 2 * (3 * 2 + 2 * 1) == 80
    e3_new = [c for c in cs if c.noise_mode == "meas_only"]
    assert len(e3_new) == 5 * 6 * 2 == 60
    assert len(cs) == 156 + 80 + 60 == 296
    assert sum(c.channel == "exact" for c in cs) == 78 + 30 + 30
    assert sum(c.channel == "reset" for c in cs) == 20


def test_rate_keys():
    mk = lambda ch, r: C.CampaignConfig("steane", "0", 1e-3, ch, r)
    assert mk("pta", 1.5).rate_key == "pta"
    assert mk("exact", 1.0).rate_key == mk("exact", 0.5).rate_key == "exact_mixture"
    assert mk("exact", 1.5).rate_key == mk("exact", 2.0).rate_key == "exact_kraus"
    assert mk("reset", 2.0).rate_key == "exact_mixture"


def test_every_config_has_a_rate_key_for_its_code():
    cs = C.enumerate_campaign()
    kraus_codes = {c.code for c in cs if c.rate_key == "exact_kraus"}
    assert kraus_codes == {"bitflip_rep_d5", "steane"}          # only E2 codes need the Kraus-form rate


def test_hours_arithmetic():
    cs = [C.CampaignConfig("steane", "0", 1e-3, "exact"), C.CampaignConfig("steane", "0", 1e-3, "pta")]
    rates = {("steane", "exact_mixture"): 1000.0, ("steane", "pta"): 2000.0}
    # exact: (2e6 + 1e6)/1000 s ; pta: 2e6/2000 s (no training set)
    assert C.hours(cs, rates, 2_000_000, 1_000_000) == pytest.approx((3000 + 1000) / 3600)


def _rates(scale):
    return {(c.code, c.rate_key): scale for c in C.enumerate_campaign()}


def test_decision_tiers():
    cs = C.enumerate_campaign()
    hA = C.hours(cs, _rates(1.0), COMMON["shot_cap"], COMMON["training_shots"])
    hB = C.hours(cs, _rates(1.0), *C.REDUCED_CAPS)
    hC = C.hours([c for c in cs if c.lam != C.DROPPED_LAMBDA], _rates(1.0), *C.REDUCED_CAPS)
    assert hA > hB > hC > 0
    # rate high enough for the full caps -> keep
    d = C.decide(cs, _rates(hA / C.LIMIT_HOURS * 1.01), COMMON)
    assert d["decision"] == "A_keep_caps" and d["shot_cap"] == 2_000_000 and d["lambda_grid"] == COMMON["lambda_grid"]
    # only fits with reduced caps
    d = C.decide(cs, _rates(hB / C.LIMIT_HOURS * 1.01), COMMON)
    assert d["decision"] == "B_caps_5e5" and (d["shot_cap"], d["training_shots"]) == (500_000, 500_000)
    assert d["lambda_grid"] == COMMON["lambda_grid"]
    # needs reduced caps and without lambda = 2.5e-4
    d = C.decide(cs, _rates(hC / C.LIMIT_HOURS * 1.01), COMMON)
    assert d["decision"] == "C_caps_5e5_drop_lambda_2.5e-4" and 2.5e-4 not in d["lambda_grid"]
    assert len(d["lambda_grid"]) == 5
    # nothing fits -> stop and report, no numbers applied
    d = C.decide(cs, _rates(hC / C.LIMIT_HOURS * 0.5), COMMON)
    assert d["decision"] == "D_STOP_AND_REPORT" and d["shot_cap"] is None and d["lambda_grid"] is None
    assert [t["fits"] for t in d["tiers"]] == [False, False, False]


def test_applied_pilot_decision_matches_common_yaml():
    import json
    from pathlib import Path
    pilot = json.loads((Path(config.CONFIG_DIR).parent.parent / "results" / "raw" / "pilot.json").read_text())
    assert pilot["status"].startswith("APPLIED")
    live = config.load_common()
    assert live["shot_cap"] == pilot["applied"]["common_yaml"]["shot_cap"] == pilot["decision"]["shot_cap"]
    assert live["training_shots"] == pilot["applied"]["common_yaml"]["training_shots"]
    assert live["lambda_grid"] == pilot["applied"]["common_yaml"]["lambda_grid"]
