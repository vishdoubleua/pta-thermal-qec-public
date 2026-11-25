# Exploratory mechanism check: phase-flip d=3 with a noiseless final readout layer

Generated 2026-11-25T05:00:27, git b77e84ed12 (dirty).

**EXPLORATORY.** Pre-registered in docs/decisions.md before implementation. Hypothesis: most of the state dependence of B in the phase-flip codes arises in the final readout window. B = log10(p_PTA / p_exact), PTA-trained table on both test sets; `all_ops` rows are the E1 runs (same T2/T1 = 1.0).

## B per state

| λ | state | B, all_ops (E1) | B, no_final_readout | failures (exact set, PTA-trained table) |
|---|---|---|---|---|
| 0.004 | \|+_L⟩ | +0.227 [+0.173, +0.282] | +0.068 [+0.013, +0.126] | 428 / 40000 |
| 0.004 | \|-_L⟩ | -0.116 [-0.168, -0.063] | +0.008 [-0.046, +0.063] | 486 / 40000 |
| 0.008 | \|+_L⟩ | +0.228 [+0.180, +0.274] | +0.044 [-0.005, +0.093] | 799 / 20000 |
| 0.008 | \|-_L⟩ | -0.128 [-0.171, -0.082] | -0.007 [-0.055, +0.045] | 418 / 10000 |

## PRIMARY: |B(+) − B(−)| ≤ 0.1, or its 95% CI includes 0, at both λ

| λ | B(+) − B(−), all_ops (E1) | B(+) − B(−), no_final_readout [95% CI] | holds |
|---|---|---|---|
| 0.004 | +0.342 | +0.060 [-0.018, +0.140] | **yes** |
| 0.008 | +0.355 | +0.051 [-0.020, +0.119] | **yes** |

**Primary prediction (both λ): yes**

## SECONDARY: any remaining B has the same sign for both states

| λ | B(+) | B(−) | same sign | CI of B(+) − B(−) excludes 0 |
|---|---|---|---|---|
| 0.004 | +0.068 [+0.013, +0.126] | +0.008 [-0.046, +0.063] | **yes** | no |
| 0.008 | +0.044 [-0.005, +0.093] | -0.007 [-0.055, +0.045] | **no** | no |
