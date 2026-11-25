import math

import pytest

from src import timing as T


@pytest.mark.parametrize("lam", [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3])
def test_duration_mapping(lam):
    d = T.durations(lam)
    assert d.tau_1q == pytest.approx(0.5 * lam, rel=1e-15)
    assert d.tau_2q == pytest.approx(lam, rel=1e-15)
    assert d.tau_meas == pytest.approx(10 * lam, rel=1e-15)
    assert d.of("1q") == d.tau_1q and d.of("2q") == d.tau_2q and d.of("meas") == d.tau_meas


def test_ratios_between_durations():
    d = T.durations(3.7e-3)
    assert d.tau_2q / d.tau_1q == pytest.approx(2.0)
    assert d.tau_meas / d.tau_2q == pytest.approx(10.0)


def test_p_gamma_values_at_lambda_1e3():
    # p_gamma = 1 - exp(-tau/T1), T1 = 1
    assert T.p_gamma(1e-3, "1q") == pytest.approx(1 - math.exp(-5e-4), rel=1e-12)
    assert T.p_gamma(1e-3, "2q") == pytest.approx(1 - math.exp(-1e-3), rel=1e-12)
    assert T.p_gamma(1e-3, "meas") == pytest.approx(1 - math.exp(-1e-2), rel=1e-12)
    # explicit numbers (hand-computed): 4.99875e-4, 9.995e-4, 9.95017e-3
    assert T.p_gamma(1e-3, "1q") == pytest.approx(4.99875e-4, rel=1e-5)
    assert T.p_gamma(1e-3, "2q") == pytest.approx(9.99500e-4, rel=1e-5)
    assert T.p_gamma(1e-3, "meas") == pytest.approx(9.95017e-3, rel=1e-5)


def test_matches_noise_module_directly():
    from src import noise
    lam = 4e-3
    for kind, tau in (("1q", 0.5 * lam), ("2q", lam), ("meas", 10 * lam)):
        assert T.p_gamma(lam, kind) == noise.p_gamma_phi(tau, 1.0, 1.0)[0]


@pytest.mark.parametrize("bad", [0, -1e-3, float("nan")])
def test_rejects_bad_lambda(bad):
    with pytest.raises(ValueError):
        T.durations(bad)


def test_rejects_unknown_kind():
    with pytest.raises(ValueError):
        T.durations(1e-3).of("3q")
