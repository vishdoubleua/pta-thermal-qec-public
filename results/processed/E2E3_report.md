# E2/E3 report: T2/T1 sweep and noise placement

Generated 2026-11-25T20:42:04, git 326b91a25b (dirty).

B = log10(p_PTA / p_exact), PTA-trained table on both test sets (as in E1); 95% bootstrap CI. Headline rule: only configs with >= 30 failures in every rate are judged; hollow = low_count. T2/T1 = 1.0 and all_ops are the E1 runs.

## E2: B versus T2/T1 (all_ops)

| code | state | λ | T2/T1 = 0.5 | T2/T1 = 1 | T2/T1 = 1.5 | T2/T1 = 2 |
|---|---|---|---|---|---|---|
| bitflip_rep_d5 | \|0⟩ | 0.001 | not computed n/a (low/zero) | not computed n/a (low/zero) | not computed n/a (low/zero) | not computed n/a (low/zero) |
| bitflip_rep_d5 | \|0⟩ | 0.004 | not computed n/a (low/zero) | not computed n/a (low/zero) | not computed n/a (low/zero) | not computed n/a (low/zero) |
| bitflip_rep_d5 | \|1⟩ | 0.001 | -0.766 [-0.979, -0.595] (low/zero) | -0.878 [-1.114, -0.693] (low/zero) | -0.827 [-1.055, -0.646] (low/zero) | -1.091 [-1.421, -0.874] (low/zero) |
| bitflip_rep_d5 | \|1⟩ | 0.004 | -0.729 [-0.789, -0.671] | -0.762 [-0.821, -0.706] | -0.766 [-0.824, -0.706] | -0.702 [-0.759, -0.644] |
| steane | \|0⟩ | 0.001 | +0.031 [-0.025, +0.084] | +0.006 [-0.048, +0.062] | -0.028 [-0.085, +0.027] | +0.038 [-0.017, +0.095] |
| steane | \|0⟩ | 0.004 | +0.016 [-0.011, +0.043] | +0.016 [-0.011, +0.042] | +0.053 [+0.026, +0.080] | +0.016 [-0.010, +0.042] |
| steane | \|1⟩ | 0.001 | +0.049 [-0.007, +0.105] | +0.010 [-0.047, +0.066] | +0.039 [-0.017, +0.097] | +0.044 [-0.012, +0.102] |
| steane | \|1⟩ | 0.004 | +0.025 [-0.001, +0.052] | +0.025 [-0.002, +0.052] | +0.043 [+0.017, +0.070] | +0.011 [-0.014, +0.039] |
| steane | \|+⟩ | 0.001 | -0.010 [-0.061, +0.041] | +0.077 [+0.018, +0.132] | +0.021 [-0.040, +0.081] | +0.011 [-0.048, +0.071] |
| steane | \|+⟩ | 0.004 | +0.012 [-0.006, +0.030] | +0.037 [+0.009, +0.064] | -0.003 [-0.039, +0.033] | +0.015 [-0.027, +0.056] |

## Pre-registered predictions: PRIMARY

### (a) B approximately independent of T2/T1 (bit-flip d5, Steane |0⟩ and |1⟩)

Rule: every T2/T1 has a CI overlapping that of T2/T1 = 1.0, or the same sign and |B| within a factor 2.

| code | state | λ | holds | per T2/T1: (overlap, factor-2) |
|---|---|---|---|---|
| bitflip_rep_d5 | \|0⟩ | 0.001 | not testable |  |
| bitflip_rep_d5 | \|0⟩ | 0.004 | not testable |  |
| bitflip_rep_d5 | \|1⟩ | 0.001 | not testable |  |
| bitflip_rep_d5 | \|1⟩ | 0.004 | **yes** | 0.5: (1, 1); 1.5: (1, 1); 2: (1, 1) |
| steane | \|0⟩ | 0.001 | **yes** | 0.5: (1, 0); 1.5: (1, 0); 2: (1, 0) |
| steane | \|0⟩ | 0.004 | **yes** | 0.5: (1, 1); 1.5: (1, 0); 2: (1, 1) |
| steane | \|1⟩ | 0.001 | **yes** | 0.5: (1, 0); 1.5: (1, 0); 2: (1, 0) |
| steane | \|1⟩ | 0.004 | **yes** | 0.5: (1, 1); 1.5: (1, 1); 2: (1, 0) |

### (b) B for Steane |+⟩ varies with T2/T1

Rule: at least one pair of T2/T1 values with non-overlapping 95% CIs.

| λ | holds | non-overlapping pairs |
|---|---|---|
| 0.001 | **no** |  |
| 0.004 | **no** |  |

### (c) E3: bit-flip d5 |1⟩ keeps the sign and roughly the magnitude of B in meas_only mode

Rule: same sign and |B| within a factor 2 of the all_ops value (E1, T2/T1 = 1.0).

| λ | all_ops B | meas_only B | holds |
|---|---|---|---|
| 0.00025 | not computed n/a (low/zero) | not computed n/a (low/zero) | not testable |
| 0.0005 | -0.903 [-inf, -0.501] (low/zero) | -0.602 [-1.342, -0.196] (low/zero) | not testable |
| 0.001 | -0.878 [-1.114, -0.693] (low/zero) | -0.666 [-0.908, -0.467] (low/zero) | not testable |
| 0.002 | -0.791 [-0.872, -0.715] | -0.750 [-0.845, -0.665] | **yes** |
| 0.004 | -0.762 [-0.821, -0.706] | -0.691 [-0.750, -0.633] | **yes** |
| 0.008 | -0.702 [-0.747, -0.655] | -0.733 [-0.785, -0.678] | **yes** |

## Pre-registered predictions: SECONDARY (added after E2 began; exploratory)

### (a') |B - B(1.0)| <= 0.1 or overlapping CIs, for every T2/T1

| code | state | λ | holds | per T2/T1: ΔB (overlap) |
|---|---|---|---|---|
| bitflip_rep_d5 | \|0⟩ | 0.001 | not testable |  |
| bitflip_rep_d5 | \|0⟩ | 0.004 | not testable |  |
| bitflip_rep_d5 | \|1⟩ | 0.001 | not testable |  |
| bitflip_rep_d5 | \|1⟩ | 0.004 | **yes** | 0.5: +0.033 (1); 1.5: -0.004 (1); 2: +0.060 (1) |
| steane | \|0⟩ | 0.001 | **yes** | 0.5: +0.025 (1); 1.5: -0.035 (1); 2: +0.032 (1) |
| steane | \|0⟩ | 0.004 | **yes** | 0.5: -0.000 (1); 1.5: +0.036 (1); 2: -0.001 (1) |
| steane | \|1⟩ | 0.001 | **yes** | 0.5: +0.039 (1); 1.5: +0.029 (1); 2: +0.034 (1) |
| steane | \|1⟩ | 0.004 | **yes** | 0.5: +0.000 (1); 1.5: +0.018 (1); 2: -0.013 (1) |

### (b') Steane |+⟩: some T2/T1 difference from 1.0 has a CI excluding 0

| λ | holds | ΔB [95% CI] per T2/T1 |
|---|---|---|
| 0.001 | **yes** | 0.5: -0.087 [-0.165, -0.010]; 1.5: -0.056 [-0.139, +0.029]; 2: -0.066 [-0.149, +0.016] |
| 0.004 | **no** | 0.5: -0.025 [-0.058, +0.008]; 1.5: -0.040 [-0.085, +0.006]; 2: -0.022 [-0.071, +0.027] |

## Reset approximation (T2/T1 = 1.5, 2.0)

log10(p_reset / p_exact), PTA-trained table on both test sets.

| code | state | λ | T2/T1 | rate (reset) | log10(p_reset / p_exact) [95% CI] |
|---|---|---|---|---|---|
| bitflip_rep_d5 | \|0⟩ | 0.001 | 1.5 | 0.00000 (0) | not computed n/a |
| bitflip_rep_d5 | \|0⟩ | 0.001 | 2 | 0.00000 (0) | not computed n/a |
| bitflip_rep_d5 | \|0⟩ | 0.004 | 1.5 | 0.00000 (0) | not computed n/a |
| bitflip_rep_d5 | \|0⟩ | 0.004 | 2 | 0.00000 (0) | not computed n/a |
| bitflip_rep_d5 | \|1⟩ | 0.001 | 1.5 | 0.00016 (82) | -0.235 [-0.354, -0.123] |
| bitflip_rep_d5 | \|1⟩ | 0.001 | 2 | 0.00012 (60) | -0.392 [-0.531, -0.273] |
| bitflip_rep_d5 | \|1⟩ | 0.004 | 1.5 | 0.00832 (416) | -0.243 [-0.300, -0.186] |
| bitflip_rep_d5 | \|1⟩ | 0.004 | 2 | 0.00631 (442) | -0.332 [-0.388, -0.279] |
| steane | \|0⟩ | 0.001 | 1.5 | 0.01770 (531) | -0.142 [-0.192, -0.089] |
| steane | \|0⟩ | 0.001 | 2 | 0.01473 (442) | -0.157 [-0.213, -0.101] |
| steane | \|0⟩ | 0.004 | 1.5 | 0.13290 (1329) | -0.065 [-0.095, -0.035] |
| steane | \|0⟩ | 0.004 | 2 | 0.11430 (1143) | -0.160 [-0.191, -0.129] |
| steane | \|1⟩ | 0.001 | 1.5 | 0.01673 (502) | -0.081 [-0.135, -0.024] |
| steane | \|1⟩ | 0.001 | 2 | 0.01347 (404) | -0.201 [-0.259, -0.142] |
| steane | \|1⟩ | 0.004 | 1.5 | 0.13000 (1300) | -0.085 [-0.115, -0.056] |
| steane | \|1⟩ | 0.004 | 2 | 0.11550 (1155) | -0.159 [-0.190, -0.130] |
| steane | \|+⟩ | 0.001 | 1.5 | 0.01567 (470) | +0.064 [+0.008, +0.122] |
| steane | \|+⟩ | 0.001 | 2 | 0.01487 (446) | +0.147 [+0.088, +0.204] |
| steane | \|+⟩ | 0.004 | 1.5 | 0.12570 (1257) | +0.083 [+0.049, +0.116] |
| steane | \|+⟩ | 0.004 | 2 | 0.10950 (1095) | +0.147 [+0.109, +0.185] |

## E3: meas_only versus all_ops, every λ (T2/T1 = 1.0)

| code | state | λ | all_ops B | meas_only B |
|---|---|---|---|---|
| bitflip_rep_d5 | \|0⟩ | 0.00025 | not computed n/a | not computed n/a |
| bitflip_rep_d5 | \|0⟩ | 0.0005 | not computed n/a | not computed n/a |
| bitflip_rep_d5 | \|0⟩ | 0.001 | not computed n/a | not computed n/a |
| bitflip_rep_d5 | \|0⟩ | 0.002 | not computed n/a | not computed n/a |
| bitflip_rep_d5 | \|0⟩ | 0.004 | not computed n/a | not computed n/a |
| bitflip_rep_d5 | \|0⟩ | 0.008 | not computed n/a | not computed n/a |
| bitflip_rep_d5 | \|1⟩ | 0.00025 | not computed n/a | not computed n/a |
| bitflip_rep_d5 | \|1⟩ | 0.0005 | -0.903 [-inf, -0.501] | -0.602 [-1.342, -0.196] |
| bitflip_rep_d5 | \|1⟩ | 0.001 | -0.878 [-1.114, -0.693] | -0.666 [-0.908, -0.467] |
| bitflip_rep_d5 | \|1⟩ | 0.002 | -0.791 [-0.872, -0.715] | -0.750 [-0.845, -0.665] |
| bitflip_rep_d5 | \|1⟩ | 0.004 | -0.762 [-0.821, -0.706] | -0.691 [-0.750, -0.633] |
| bitflip_rep_d5 | \|1⟩ | 0.008 | -0.702 [-0.747, -0.655] | -0.733 [-0.785, -0.678] |
| steane | \|+⟩ | 0.00025 | -0.005 [-0.065, +0.053] | +0.043 [-0.050, +0.136] |
| steane | \|+⟩ | 0.0005 | +0.063 [+0.007, +0.120] | +0.054 [-0.007, +0.117] |
| steane | \|+⟩ | 0.001 | +0.077 [+0.018, +0.132] | +0.055 [-0.005, +0.110] |
| steane | \|+⟩ | 0.002 | +0.032 [-0.012, +0.077] | +0.065 [+0.013, +0.118] |
| steane | \|+⟩ | 0.004 | +0.037 [+0.009, +0.064] | +0.044 [-0.005, +0.095] |
| steane | \|+⟩ | 0.008 | +0.008 [-0.009, +0.025] | -0.013 [-0.039, +0.016] |
| steane | \|0⟩ | 0.00025 | +0.050 [-0.007, +0.109] | +0.017 [-0.072, +0.110] |
| steane | \|0⟩ | 0.0005 | +0.050 [-0.008, +0.107] | +0.058 [-0.003, +0.117] |
| steane | \|0⟩ | 0.001 | +0.006 [-0.048, +0.062] | +0.053 [-0.005, +0.111] |
| steane | \|0⟩ | 0.002 | +0.070 [+0.022, +0.118] | +0.031 [-0.023, +0.085] |
| steane | \|0⟩ | 0.004 | +0.016 [-0.011, +0.042] | +0.030 [-0.020, +0.078] |
| steane | \|0⟩ | 0.008 | +0.024 [+0.007, +0.041] | +0.032 [+0.004, +0.059] |
| steane | \|1⟩ | 0.00025 | +0.025 [-0.036, +0.086] | +0.055 [-0.033, +0.148] |
| steane | \|1⟩ | 0.0005 | -0.007 [-0.068, +0.051] | +0.049 [-0.011, +0.110] |
| steane | \|1⟩ | 0.001 | +0.010 [-0.047, +0.066] | +0.046 [-0.012, +0.105] |
| steane | \|1⟩ | 0.002 | +0.016 [-0.032, +0.062] | +0.073 [+0.019, +0.128] |
| steane | \|1⟩ | 0.004 | +0.025 [-0.002, +0.052] | +0.078 [+0.028, +0.125] |
| steane | \|1⟩ | 0.008 | +0.013 [-0.004, +0.029] | +0.041 [+0.013, +0.069] |
