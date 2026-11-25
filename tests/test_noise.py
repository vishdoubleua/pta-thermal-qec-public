import math

import numpy as np
import pytest

from src import noise as N

T1 = 1.0
TAUS = [0.0, 1e-9, 1e-5, 2.5e-4, 1e-3, 1e-2, 8e-2, 0.5, 2.0, 10.0]
RATIOS = [0.25, 0.5, 1.0, 1.5, 2.0]
GRID = [(t, r) for t in TAUS for r in RATIOS]


def random_rho(rng):
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    return rho / np.trace(rho)


@pytest.mark.parametrize("tau,r", GRID)
def test_trace_preservation(tau, r):
    T2 = r * T1
    for kraus in (N.exact_kraus(tau, T1, T2), N.pta_kraus(tau, T1, T2), N.reset_approx_kraus(tau, T1, T2)):
        assert N.kraus_trace_defect(kraus) < 1e-12
    p = N.pta_probs(tau, T1, T2)
    assert sum(p.values()) == pytest.approx(1.0, abs=1e-14)
    assert min(p.values()) >= -1e-15
    if N.decomposition_is_valid_mixture(tau, T1, T2):
        assert sum(N.decomposition_weights(tau, T1, T2).values()) == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize("tau,r", GRID)
def test_twirling_exact_gives_pta(tau, r):
    twirled = N.pauli_twirl_probs(N.exact_kraus(tau, T1, r * T1))
    pta = N.pta_probs(tau, T1, r * T1)
    for k in "IXYZ":
        assert twirled[k] == pytest.approx(pta[k], abs=1e-13)


@pytest.mark.parametrize("tau", TAUS)
def test_reset_equals_exact_at_T2_eq_T1(tau):
    rng = np.random.default_rng(1)
    for _ in range(5):
        rho = random_rho(rng)
        a = N.apply_kraus(N.exact_kraus(tau, T1, T1), rho)
        b = N.apply_kraus(N.reset_approx_kraus(tau, T1, T1), rho)
        assert np.abs(a - b).max() < 1e-13


def test_reset_differs_from_exact_when_T2_neq_T1():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    a = N.apply_kraus(N.exact_kraus(0.5, T1, 1.5), rho)
    b = N.apply_kraus(N.reset_approx_kraus(0.5, T1, 1.5), rho)
    assert np.abs(a - b).max() > 1e-3


@pytest.mark.parametrize("tau,r", GRID)
def test_exact_matches_analytic_density_matrix(tau, r):
    """Analytic output density matrix; matches Garner Eq. 3 (verified against the paper):
    rho00' = rho00 + (1-e^{-t/T1}) rho11, rho11' = e^{-t/T1} rho11,
    rho01' = e^{-t/T2} rho01, rho10' = e^{-t/T2} rho10.
    Built from exp(-t/T1), exp(-t/T2) directly, independent of the
    p_gamma/p_phi parametrisation used by the Kraus code."""
    T2 = r * T1
    rng = np.random.default_rng(7)
    for _ in range(5):
        rho = random_rho(rng)
        e1, e2 = math.exp(-tau / T1), math.exp(-tau / T2)
        expect = np.array([[rho[0, 0] + (1 - e1) * rho[1, 1], e2 * rho[0, 1]],
                           [e2 * rho[1, 0], e1 * rho[1, 1]]])
        got = N.apply_kraus(N.exact_kraus(tau, T1, T2), rho)
        assert np.abs(got - expect).max() < 1e-13
        # off-diagonals asserted explicitly, rho10 included (Hermiticity is preserved)
        assert got[0, 1] == pytest.approx(e2 * rho[0, 1], abs=1e-13)
        assert got[1, 0] == pytest.approx(e2 * rho[1, 0], abs=1e-13)
        assert got[1, 0] == pytest.approx(np.conj(got[0, 1]), abs=1e-13)


@pytest.mark.parametrize("tau,r", GRID)
def test_decomposition_weights_nonneg_iff_T2_le_T1(tau, r):
    w = N.decomposition_weights(tau, T1, r * T1)
    assert w["I"] >= 0 and w["Reset"] >= 0
    if tau == 0:
        assert w["Z"] == 0
    elif r <= 1.0:
        assert w["Z"] >= 0
    else:
        assert w["Z"] < 0
    # tau = 0 is deliberately excluded from the "iff": there the channel is the identity,
    # q_minus = (e^0 - e^0)/2 = 0 for every T2, so the weights are non-negative even for
    # T2 > T1 and the statement is vacuous. For tau > 0 (down to 1e-9*T1) it must hold exactly.
    if tau > 0:
        assert N.decomposition_is_valid_mixture(tau, T1, r * T1) == (r <= 1.0)
    else:
        assert N.decomposition_is_valid_mixture(tau, T1, r * T1)


@pytest.mark.parametrize("tau,r", [(t, r) for t in TAUS for r in (0.25, 0.5, 1.0)])
def test_decomposition_reproduces_exact_channel(tau, r):
    T2 = r * T1
    w = N.decomposition_weights(tau, T1, T2)
    rng = np.random.default_rng(3)
    for _ in range(3):
        rho = random_rho(rng)
        mix = (w["I"] * rho + w["Z"] * N.Z @ rho @ N.Z
               + w["Reset"] * np.trace(rho) * np.array([[1, 0], [0, 0]]))
        assert np.abs(mix - N.apply_kraus(N.exact_kraus(tau, T1, T2), rho)).max() < 1e-13


def test_rejects_unphysical_and_bad_inputs():
    with pytest.raises(ValueError):
        N.exact_kraus(1e-3, 1.0, 2.0001)
    with pytest.raises(ValueError):
        N.pta_probs(-1.0, 1.0, 1.0)
    N.exact_kraus(1e-3, 1.0, 2.0)  # boundary allowed


def test_pta_values_at_lambda_1e3_garner_timing():
    """Spot check of Eq. 20 by hand at tau = 1e-3*T1, T2 = T1 (p_phi = 0.5*(1-e^{-tau/2}))."""
    tau = 1e-3
    pg = 1 - math.exp(-tau)
    p = N.pta_probs(tau, 1.0, 1.0)
    assert p["X"] == pytest.approx(pg / 4) and p["Y"] == pytest.approx(pg / 4)
    # at T2 = T1: (1-2p_phi) sqrt(1-p_gamma) = e^{-tau/T2} = e^{-tau}
    assert p["Z"] == pytest.approx(0.5 - pg / 4 - math.exp(-tau) / 2, rel=1e-9)


@pytest.mark.parametrize("tau,r", GRID)
def test_compact_kraus_is_the_same_channel(tau, r):
    from qiskit.quantum_info import Kraus, SuperOp
    a = SuperOp(Kraus(N.exact_kraus(tau, T1, r * T1))).data
    b = SuperOp(Kraus(N.exact_kraus_compact(tau, T1, r * T1))).data
    assert np.abs(a - b).max() < 1e-13
    assert len(N.exact_kraus_compact(tau, T1, r * T1)) == 3
    assert N.kraus_trace_defect(N.exact_kraus_compact(tau, T1, r * T1)) < 1e-12


# ------------------------------------------------- Pauli transfer matrix: exact minus PTA is the z-translation only
PAULIS = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex),
          np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
PTM_TAUS = [1e-9, 1e-6, 2.5e-4, 1e-3, 8e-3, 5e-2, 0.5, 2.0, 10.0]
PTM_RATIOS = [0.05, 0.25, 0.5, 1.0, 1.5, 2.0]                       # T2/T1 in (0, 2]


def ptm(kraus):
    """R_ij = Tr(P_i E(P_j)) / 2 in the basis (I, X, Y, Z)."""
    return np.array([[np.trace(PAULIS[i] @ N.apply_kraus(kraus, PAULIS[j])).real / 2 for j in range(4)] for i in range(4)])


@pytest.mark.parametrize("tau", PTM_TAUS)
def test_exact_minus_pta_ptm_is_only_the_z_translation(tau):
    translation = -math.expm1(-tau / T1)                             # 1 - exp(-tau/T1) = p_gamma
    seen = []
    for r in PTM_RATIOS:
        T2 = r * T1
        diff = ptm(N.exact_kraus(tau, T1, T2)) - ptm(N.pta_kraus(tau, T1, T2))
        nonzero = [(i, j) for i in range(4) for j in range(4) if abs(diff[i, j]) > 1e-13]
        # exactly one entry can be non-zero, and it is row Z (3), column I (0): the translation of the Bloch z component
        assert nonzero in ([(3, 0)], []), (tau, r, nonzero)
        assert diff[3, 0] == pytest.approx(translation, rel=1e-6, abs=1e-14)
        if tau >= 1e-6:                                              # for tiny tau the entry is below the 1e-13 detection floor
            assert nonzero == [(3, 0)]
        seen.append(diff[3, 0])
    assert max(seen) - min(seen) < 1e-13                             # independent of T2
    assert N.p_gamma_phi(tau, T1, T1)[0] == pytest.approx(translation, rel=1e-12)       # = p_gamma


@pytest.mark.parametrize("tau", PTM_TAUS)
def test_pta_ptm_is_diagonal_and_matches_the_exact_diagonal(tau):
    for r in PTM_RATIOS:
        T2 = r * T1
        R_pta, R_exact = ptm(N.pta_kraus(tau, T1, T2)), ptm(N.exact_kraus(tau, T1, T2))
        off = R_pta - np.diag(np.diag(R_pta))
        assert np.abs(off).max() < 1e-13                             # the twirl removes every off-diagonal term
        assert np.allclose(np.diag(R_pta), np.diag(R_exact), atol=1e-13)
        want = [1.0, math.exp(-tau / T2), math.exp(-tau / T2), math.exp(-tau / T1)]
        assert np.allclose(np.diag(R_exact), want, atol=1e-13)       # Bloch contraction e^{-tau/T2}, e^{-tau/T2}, e^{-tau/T1}
