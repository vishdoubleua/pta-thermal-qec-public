"""Both Aer channel forms vs the EXACT 13-qubit density-matrix reference (slow).

Steane |0_L>, lambda = 1e-3, all_ops, T2/T1 in {1.0, 0.5, 1.5}. The reference is the exact non-selective
density-matrix evolution of the scheduled circuit (tests/exact_dm.py): its Z-diagonal over all 13 qubits
(last-round ancillas are dephased and retired) gives
  * the 128-outcome distribution of the final data readout, and
  * a 1024-cell coarse-graining: (last-round syndrome, 6 bits) x (data Z-check parities, 3 bits) x logical bit.
Each Aer form ('auto' = mixture for T2 <= T1 / 3-Kraus for T2 > T1, and the plain 4-Kraus reference form) is
sampled 2e5 times (fixed seeds, cached; tests/steane_reference.py) and compared with both by a G-test (cells
with expected count < 5 merged) and a Monte Carlo exact multinomial test on the same statistic.

Build the references and samples first (parallel, ~45 min in total):
    python scripts/build_exact_dm_cache.py            # exact diagonals
    python scripts/build_exact_dm_cache.py --samples  # Aer samples
then `pytest -m slow tests/test_exact_dm_steane_slow.py`.
"""
import numpy as np
import pytest

from tests import steane_reference as R
from tests.stats_tests import g_test, mc_multinomial_p

pytestmark = pytest.mark.slow
ALPHA = 1e-3          # 3 ratios x 2 forms x 2 tests x 2 resolutions = 24 tests -> ~2 % family-wise false alarm


def test_reference_is_a_sane_distribution():
    cc, _ = R.steane_nc(1.0)
    d = R.reference_readout(1.0)
    assert d.shape == (128,) and d.sum() == pytest.approx(1.0, abs=1e-10) and (d >= -1e-15).all()
    even_codewords = [i for i in range(128) if all(sum((i >> q) & 1 for q in range(7) if (q + 1) >> j & 1) % 2 == 0
                                                   for j in range(3)) and bin(i).count("1") % 2 == 0]
    assert len(even_codewords) == 8
    # Sanity only. Total circuit time is ~0.074 T1, so a data qubit decays with p_gamma ~ 1 - exp(-0.074) ~ 0.071;
    # about half the qubits are in |1> in a given |0_L> codeword (relevant), so P(no data error) ~
    # (1 - 0.035)^7 ~ 0.78, consistent with the 0.759 computed exactly.
    assert d[even_codewords].sum() > 0.5
    cells = R.reference_cells(1.0)
    assert cells.shape == (R.N_CELLS,) and cells.sum() == pytest.approx(1.0, abs=1e-10)
    # coarse-graining is consistent with the 128-outcome marginal: P(logical, Z-checks) from both
    cc2 = cc
    from_cells = np.zeros(16)
    for c, p in enumerate(cells):
        from_cells[(c >> cc2.n_anc)] += p
    direct = np.zeros(16)
    for i, p in enumerate(d):
        bits = np.array([(i >> q) & 1 for q in range(7)])
        z = sum((int(bits[list(cc2.stabilizers[j].support)].sum() % 2)) << k for k, j in enumerate(cc2.final_check_stabs))
        direct[z | (int(bits.sum() % 2) << 3)] += p
    assert from_cells == pytest.approx(direct, abs=1e-12)


@pytest.mark.parametrize("ratio", R.RATIOS)
@pytest.mark.parametrize("form", R.FORMS)
def test_aer_form_matches_exact_data_readout_distribution(ratio, form):
    cc, _ = R.steane_nc(ratio)
    truth = R.reference_readout(ratio)
    data = cc.split(R.samples(ratio, form))[1].astype(np.int64)
    counts = np.bincount((data << np.arange(7)).sum(1), minlength=128)
    G, df, p_asym, groups = g_test(counts, truth)
    p_mc, _ = mc_multinomial_p(counts, truth, groups, n_sim=20_000, seed=1)
    print(f"[readout 128 cells | T2/T1={ratio} form={form}] G={G:.1f} df={df} cells={len(groups)} "
          f"p_G={p_asym:.4f} p_MC={p_mc:.4f}")
    assert df >= 8
    assert p_asym > ALPHA, f"G-test p = {p_asym:.2e}"
    assert p_mc > ALPHA, f"Monte Carlo multinomial p = {p_mc:.2e}"


@pytest.mark.parametrize("ratio", R.RATIOS)
@pytest.mark.parametrize("form", R.FORMS)
def test_aer_form_matches_exact_syndrome_and_data_cells(ratio, form):
    """1024 cells: (last-round syndrome, data Z-check parities, logical bit); cells with E < 5 merged."""
    cc, _ = R.steane_nc(ratio)
    truth = R.reference_cells(ratio)
    counts = R.cells_from_bits(cc, R.samples(ratio, form))
    assert counts.sum() == R.SHOTS
    G, df, p_asym, groups = g_test(counts, truth)
    p_mc, _ = mc_multinomial_p(counts, truth, groups, n_sim=20_000, seed=2)
    print(f"[cells 1024 | T2/T1={ratio} form={form}] G={G:.1f} df={df} cells={len(groups)} "
          f"p_G={p_asym:.4f} p_MC={p_mc:.4f}")
    assert df >= 30
    assert p_asym > ALPHA, f"G-test p = {p_asym:.2e}"
    assert p_mc > ALPHA, f"Monte Carlo multinomial p = {p_mc:.2e}"
