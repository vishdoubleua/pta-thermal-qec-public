# E1 report: exact vs PTA thermal relaxation, T2/T1 = 1.0, all_ops

Generated 2026-11-24T08:27:49, git e1729cb7d5 (dirty).

78 of 78 (code, state, λ) pairs complete: 54 in the tables, 24 zero-rate, 0 pending. Runner settings: shot cap 500000, training shots 500000 per channel, failure target 400.

## Definitions

- **B** = log10(p_PTA / p_exact): the PTA-trained (Pauli-prior) table decoding the PTA and the exact test set (channel effect; unpaired bootstrap, 4000 replicates).
- **D** = log10(p[PTA-trained table] / p[exact-trained table]) on the exact test set (decoder effect; paired bootstrap).
- Both are positive when the Pauli-noise assumption (in the channel or in the decoder) pessimises the logical error rate.
- `low_count` = fewer than 30 failures in any of the four table rates or in either ratio (informational).

## Notes on interpretation

**Caution (bitflip_rep_d7).** The PTA-trained table sends up to 12.8% of the exact-test shots to its fallback decoder (PyMatching on the PTA DEM; largest at |1⟩, λ = 0.008). The D values of this code therefore partly compare a lookup table with matching, not two tables only: interpret them with caution (source: results/processed/diagnostics.csv).

**Negative D.** 1 of 56 computable D intervals has D < 0 with the 95% CI wholly below 0. If the true D were 0 everywhere, about 1.4 would be expected to do so by chance (2.5% per interval), so this is within chance and is not evidence of a real negative decoder effect. (Flagged configs: results/processed/diagnostics.md.)

## Measured B vs B_naive, bit-flip |1⟩

Only λ at which d = 3, 5 and 7 all meet the headline rule (B computable, no `low_count`); each row is one config, nothing is averaged. B_naive = -log10(2)·(d+1)/2 is a scaling estimate, not a fit.

| λ | d | B | B 95% CI | B_naive | B − B_naive |
|---|---|---|---|---|---|
| 0.004 | 3 | -0.489 | [-0.543, -0.435] | -0.602 | +0.113 |
| 0.004 | 5 | -0.762 | [-0.819, -0.706] | -0.903 | +0.141 |
| 0.004 | 7 | -1.056 | [-1.127, -0.986] | -1.204 | +0.148 |
| 0.008 | 3 | -0.450 | [-0.491, -0.410] | -0.602 | +0.152 |
| 0.008 | 5 | -0.702 | [-0.750, -0.655] | -0.903 | +0.201 |
| 0.008 | 7 | -0.878 | [-0.933, -0.821] | -1.204 | +0.326 |

## Tables

### bitflip_rep_d3, |1⟩

Rates are LER (failures). `p_exact` = exact test set, `p_PTA` = PTA test set.

| λ | shots (exact / PTA) | p_exact PTA-tbl | p_exact exact-tbl | p_PTA PTA-tbl | p_PTA exact-tbl | B | B 95% CI | D | D 95% CI | low_count | B_naive (scaling estimate) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00025 | 500000 / 500000 | 0.00021 (104) | 0.00019 (94) | 0.00007 (34) | 0.00008 (38) | -0.486 | [-0.678, -0.328] | +0.044 | [+0.019, +0.074] | no | -0.602 |
| 0.0005 | 430000 / 500000 | 0.00095 (407) | 0.00073 (313) | 0.00028 (142) | 0.00039 (194) | -0.523 | [-0.610, -0.442] | +0.114 | [+0.083, +0.149] | no | -0.602 |
| 0.001 | 110000 / 350000 | 0.00381 (419) | 0.00282 (310) | 0.00118 (412) | 0.00175 (613) | -0.510 | [-0.569, -0.450] | +0.131 | [+0.103, +0.162] | no | -0.602 |
| 0.002 | 40000 / 100000 | 0.01317 (527) | 0.01103 (441) | 0.00420 (420) | 0.00647 (647) | -0.497 | [-0.554, -0.441] | +0.077 | [+0.056, +0.100] | no | -0.602 |
| 0.004 | 10000 / 30000 | 0.04950 (495) | 0.03650 (365) | 0.01607 (482) | 0.02437 (731) | -0.489 | [-0.543, -0.435] | +0.132 | [+0.105, +0.162] | no | -0.602 |
| 0.008 | 10000 / 10000 | 0.15210 (1521) | 0.10810 (1081) | 0.05400 (540) | 0.14310 (1431) | -0.450 | [-0.491, -0.410] | +0.148 | [+0.129, +0.168] | no | -0.602 |

B_naive = -log10(2)·(d+1)/2 is a scaling estimate, not a fit to these data.

### phaseflip_rep_d3, |+⟩

Rates are LER (failures). `p_exact` = exact test set, `p_PTA` = PTA test set.

| λ | shots (exact / PTA) | p_exact PTA-tbl | p_exact exact-tbl | p_PTA PTA-tbl | p_PTA exact-tbl | B | B 95% CI | D | D 95% CI | low_count |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.00025 | 500000 / 500000 | 0.00005 (25) | 0.00005 (23) | 0.00006 (31) | 0.00008 (40) | +0.093 | [-0.138, +0.333] | +0.036 | [-0.082, +0.155] | yes |
| 0.0005 | 500000 / 500000 | 0.00018 (88) | 0.00015 (77) | 0.00035 (175) | 0.00034 (172) | +0.299 | [+0.192, +0.409] | +0.058 | [-0.018, +0.136] | no |
| 0.001 | 500000 / 330000 | 0.00072 (359) | 0.00059 (297) | 0.00125 (413) | 0.00123 (406) | +0.241 | [+0.180, +0.304] | +0.082 | [+0.059, +0.108] | no |
| 0.002 | 160000 / 90000 | 0.00257 (411) | 0.00243 (389) | 0.00502 (452) | 0.00500 (450) | +0.291 | [+0.232, +0.349] | +0.024 | [+0.010, +0.038] | no |
| 0.004 | 40000 / 30000 | 0.01040 (416) | 0.00935 (374) | 0.01753 (526) | 0.01797 (539) | +0.227 | [+0.171, +0.281] | +0.046 | [+0.027, +0.066] | no |
| 0.008 | 20000 / 10000 | 0.03435 (687) | 0.03120 (624) | 0.05800 (580) | 0.05770 (577) | +0.228 | [+0.181, +0.275] | +0.042 | [+0.024, +0.062] | no |

### phaseflip_rep_d3, |-⟩

Rates are LER (failures). `p_exact` = exact test set, `p_PTA` = PTA test set.

| λ | shots (exact / PTA) | p_exact PTA-tbl | p_exact exact-tbl | p_PTA PTA-tbl | p_PTA exact-tbl | B | B 95% CI | D | D 95% CI | low_count |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.00025 | 500000 / 500000 | 0.00011 (54) | 0.00009 (47) | 0.00007 (37) | 0.00007 (36) | -0.164 | [-0.360, +0.017] | +0.060 | [+0.000, +0.131] | no |
| 0.0005 | 500000 / 500000 | 0.00041 (203) | 0.00039 (196) | 0.00031 (157) | 0.00032 (159) | -0.112 | [-0.205, -0.021] | +0.015 | [-0.006, +0.036] | no |
| 0.001 | 250000 / 320000 | 0.00162 (406) | 0.00150 (375) | 0.00128 (411) | 0.00127 (406) | -0.102 | [-0.162, -0.043] | +0.034 | [+0.019, +0.051] | no |
| 0.002 | 70000 / 90000 | 0.00637 (446) | 0.00581 (407) | 0.00473 (426) | 0.00521 (469) | -0.129 | [-0.185, -0.072] | +0.040 | [+0.019, +0.061] | no |
| 0.004 | 20000 / 30000 | 0.02310 (462) | 0.02090 (418) | 0.01770 (531) | 0.01967 (590) | -0.116 | [-0.170, -0.063] | +0.043 | [+0.023, +0.066] | no |
| 0.008 | 10000 / 10000 | 0.07720 (772) | 0.06850 (685) | 0.05750 (575) | 0.06760 (676) | -0.128 | [-0.174, -0.083] | +0.052 | [+0.033, +0.072] | no |

### bitflip_rep_d5, |1⟩

Rates are LER (failures). `p_exact` = exact test set, `p_PTA` = PTA test set.

| λ | shots (exact / PTA) | p_exact PTA-tbl | p_exact exact-tbl | p_PTA PTA-tbl | p_PTA exact-tbl | B | B 95% CI | D | D 95% CI | low_count | B_naive (scaling estimate) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0005 | 500000 / 500000 | 0.00005 (24) | 0.00004 (21) | 0.00001 (3) | 0.00001 (3) | -0.903 | [-inf, -0.501] | +0.058 | [-0.025, +0.155] | yes | -0.903 |
| 0.001 | 500000 / 500000 | 0.00030 (151) | 0.00028 (140) | 0.00004 (20) | 0.00005 (24) | -0.878 | [-1.120, -0.692] | +0.033 | [-0.009, +0.077] | yes | -0.903 |
| 0.002 | 190000 / 500000 | 0.00217 (413) | 0.00177 (336) | 0.00035 (176) | 0.00048 (239) | -0.791 | [-0.868, -0.715] | +0.090 | [+0.059, +0.122] | no | -0.903 |
| 0.004 | 30000 / 150000 | 0.01547 (464) | 0.01083 (325) | 0.00267 (401) | 0.00719 (1078) | -0.762 | [-0.819, -0.706] | +0.155 | [+0.123, +0.190] | no | -0.903 |
| 0.008 | 10000 / 30000 | 0.08560 (856) | 0.04820 (482) | 0.01700 (510) | 0.06920 (2076) | -0.702 | [-0.750, -0.655] | +0.249 | [+0.218, +0.281] | no | -0.903 |

B_naive = -log10(2)·(d+1)/2 is a scaling estimate, not a fit to these data.

### phaseflip_rep_d5, |+⟩

Rates are LER (failures). `p_exact` = exact test set, `p_PTA` = PTA test set.

| λ | shots (exact / PTA) | p_exact PTA-tbl | p_exact exact-tbl | p_PTA PTA-tbl | p_PTA exact-tbl | B | B 95% CI | D | D 95% CI | low_count |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 500000 / 500000 | 0.00002 (9) | 0.00002 (12) | 0.00007 (35) | 0.00007 (35) | +0.590 | [+0.301, +1.011] | -0.125 | [-0.336, +0.000] | yes |
| 0.002 | 500000 / 500000 | 0.00018 (91) | 0.00019 (94) | 0.00045 (227) | 0.00046 (232) | +0.397 | [+0.294, +0.507] | -0.014 | [-0.073, +0.045] | no |
| 0.004 | 280000 / 130000 | 0.00145 (405) | 0.00134 (376) | 0.00311 (404) | 0.00340 (442) | +0.332 | [+0.273, +0.391] | +0.032 | [+0.006, +0.060] | no |
| 0.008 | 50000 / 30000 | 0.00942 (471) | 0.00878 (439) | 0.01787 (536) | 0.02020 (606) | +0.278 | [+0.224, +0.330] | +0.031 | [+0.004, +0.059] | no |

### phaseflip_rep_d5, |-⟩

Rates are LER (failures). `p_exact` = exact test set, `p_PTA` = PTA test set.

| λ | shots (exact / PTA) | p_exact PTA-tbl | p_exact exact-tbl | p_PTA PTA-tbl | p_PTA exact-tbl | B | B 95% CI | D | D 95% CI | low_count |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0005 | 500000 / 500000 | 0.00001 (4) | 0.00001 (4) | 0.00001 (3) | 0.00001 (3) | -0.125 | [-inf, +0.699] | +0.000 | [+0.000, +0.000] | yes |
| 0.001 | 500000 / 500000 | 0.00008 (38) | 0.00007 (34) | 0.00007 (37) | 0.00005 (27) | -0.012 | [-0.222, +0.192] | +0.048 | [-0.015, +0.125] | yes |
| 0.002 | 500000 / 500000 | 0.00069 (346) | 0.00067 (334) | 0.00040 (201) | 0.00046 (230) | -0.236 | [-0.310, -0.162] | +0.015 | [-0.013, +0.043] | no |
| 0.004 | 90000 / 130000 | 0.00459 (413) | 0.00433 (390) | 0.00325 (423) | 0.00395 (513) | -0.149 | [-0.208, -0.089] | +0.025 | [+0.003, +0.048] | no |
| 0.008 | 20000 / 30000 | 0.03310 (662) | 0.02805 (561) | 0.01973 (592) | 0.02450 (735) | -0.225 | [-0.273, -0.176] | +0.072 | [+0.050, +0.096] | no |

### bitflip_rep_d7, |1⟩

Rates are LER (failures). `p_exact` = exact test set, `p_PTA` = PTA test set.

| λ | shots (exact / PTA) | p_exact PTA-tbl | p_exact exact-tbl | p_PTA PTA-tbl | p_PTA exact-tbl | B | B 95% CI | D | D 95% CI | low_count | B_naive (scaling estimate) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 500000 / 500000 | 0.00002 (11) | 0.00002 (10) | 0.00000 (2) | 0.00001 (4) | -0.740 | [-inf, -0.222] | +0.041 | [+0.000, +0.160] | yes | -1.204 |
| 0.002 | 500000 / 500000 | 0.00033 (163) | 0.00036 (178) | 0.00003 (15) | 0.00004 (19) | -1.036 | [-1.331, -0.837] | -0.038 | [-0.070, -0.009] | yes | -1.204 |
| 0.004 | 90000 / 500000 | 0.00482 (434) | 0.00420 (378) | 0.00042 (212) | 0.00070 (349) | -1.056 | [-1.127, -0.986] | +0.060 | [+0.035, +0.087] | no | -1.204 |
| 0.008 | 10000 / 70000 | 0.04660 (466) | 0.03450 (345) | 0.00617 (432) | 0.01719 (1203) | -0.878 | [-0.933, -0.821] | +0.131 | [+0.100, +0.164] | no | -1.204 |

B_naive = -log10(2)·(d+1)/2 is a scaling estimate, not a fit to these data.

### steane, |+⟩

Rates are LER (failures). `p_exact` = exact test set, `p_PTA` = PTA test set.

| λ | shots (exact / PTA) | p_exact PTA-tbl | p_exact exact-tbl | p_PTA PTA-tbl | p_PTA exact-tbl | B | B 95% CI | D | D 95% CI | low_count |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.00025 | 130000 / 140000 | 0.00311 (404) | 0.00309 (402) | 0.00307 (430) | 0.00306 (428) | -0.005 | [-0.064, +0.055] | +0.002 | [-0.014, +0.018] | no |
| 0.0005 | 60000 / 50000 | 0.00750 (450) | 0.00745 (447) | 0.00868 (434) | 0.00858 (429) | +0.063 | [+0.009, +0.121] | +0.003 | [-0.014, +0.020] | no |
| 0.001 | 20000 / 20000 | 0.02015 (403) | 0.01940 (388) | 0.02405 (481) | 0.02405 (481) | +0.077 | [+0.021, +0.135] | +0.016 | [-0.003, +0.036] | no |
| 0.002 | 10000 / 10000 | 0.06400 (640) | 0.06260 (626) | 0.06890 (689) | 0.07000 (700) | +0.032 | [-0.012, +0.078] | +0.010 | [-0.006, +0.026] | no |
| 0.004 | 10000 / 10000 | 0.15390 (1539) | 0.14980 (1498) | 0.16760 (1676) | 0.16890 (1689) | +0.037 | [+0.009, +0.064] | +0.012 | [+0.000, +0.024] | no |
| 0.008 | 10000 / 10000 | 0.33200 (3320) | 0.32850 (3285) | 0.33840 (3384) | 0.35040 (3504) | +0.008 | [-0.009, +0.025] | +0.005 | [-0.005, +0.014] | no |

### steane, |0⟩

Rates are LER (failures). `p_exact` = exact test set, `p_PTA` = PTA test set.

| λ | shots (exact / PTA) | p_exact PTA-tbl | p_exact exact-tbl | p_PTA PTA-tbl | p_PTA exact-tbl | B | B 95% CI | D | D 95% CI | low_count |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.00025 | 130000 / 120000 | 0.00310 (403) | 0.00305 (396) | 0.00347 (417) | 0.00345 (414) | +0.050 | [-0.008, +0.108] | +0.008 | [-0.007, +0.023] | no |
| 0.0005 | 60000 / 50000 | 0.00767 (460) | 0.00732 (439) | 0.00860 (430) | 0.00878 (439) | +0.050 | [-0.007, +0.107] | +0.020 | [+0.002, +0.039] | no |
| 0.001 | 20000 / 20000 | 0.02365 (473) | 0.02190 (438) | 0.02400 (480) | 0.02380 (476) | +0.006 | [-0.050, +0.059] | +0.033 | [+0.017, +0.051] | no |
| 0.002 | 10000 / 10000 | 0.05710 (571) | 0.05410 (541) | 0.06710 (671) | 0.06840 (684) | +0.070 | [+0.024, +0.116] | +0.023 | [+0.007, +0.041] | no |
| 0.004 | 10000 / 10000 | 0.16920 (1692) | 0.16120 (1612) | 0.17570 (1757) | 0.17830 (1783) | +0.016 | [-0.010, +0.042] | +0.021 | [+0.011, +0.031] | no |
| 0.008 | 10000 / 10000 | 0.33440 (3344) | 0.32580 (3258) | 0.35380 (3538) | 0.35890 (3589) | +0.024 | [+0.008, +0.041] | +0.011 | [+0.002, +0.020] | no |

### steane, |1⟩

Rates are LER (failures). `p_exact` = exact test set, `p_PTA` = PTA test set.

| λ | shots (exact / PTA) | p_exact PTA-tbl | p_exact exact-tbl | p_PTA PTA-tbl | p_PTA exact-tbl | B | B 95% CI | D | D 95% CI | low_count |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.00025 | 130000 / 120000 | 0.00315 (409) | 0.00313 (407) | 0.00333 (400) | 0.00347 (416) | +0.025 | [-0.033, +0.085] | +0.002 | [-0.014, +0.019] | no |
| 0.0005 | 50000 / 50000 | 0.00842 (421) | 0.00816 (408) | 0.00828 (414) | 0.00872 (436) | -0.007 | [-0.066, +0.051] | +0.014 | [-0.002, +0.029] | no |
| 0.001 | 20000 / 20000 | 0.02180 (436) | 0.02070 (414) | 0.02230 (446) | 0.02210 (442) | +0.010 | [-0.047, +0.067] | +0.022 | [+0.005, +0.040] | no |
| 0.002 | 10000 / 10000 | 0.06320 (632) | 0.06070 (607) | 0.06550 (655) | 0.06710 (671) | +0.016 | [-0.030, +0.061] | +0.018 | [+0.003, +0.032] | no |
| 0.004 | 10000 / 10000 | 0.16210 (1621) | 0.15790 (1579) | 0.17160 (1716) | 0.17470 (1747) | +0.025 | [-0.002, +0.051] | +0.011 | [+0.001, +0.023] | no |
| 0.008 | 10000 / 10000 | 0.33620 (3362) | 0.32890 (3289) | 0.34610 (3461) | 0.36050 (3605) | +0.013 | [-0.003, +0.029] | +0.010 | [+0.000, +0.019] | no |

## Zero-rate configs (B or D not computed)

A zero failure count makes a ratio undefined. B and D are not computed; the Wilson 95% upper bound of each rate is reported instead (docs/conventions.md, Statistics).

| code | state | λ | test set | decoder | failures | shots | LER | Wilson 95% upper bound | B | D |
|---|---|---|---|---|---|---|---|---|---|---|
| bitflip_rep_d3 | \|0⟩ | 0.00025 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.00025 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.00025 | pta | PTA-trained table | 30 | 500000 | 0.00006 | 0.00009 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.00025 | pta | exact-trained table | 30 | 500000 | 0.00006 | 0.00009 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.0005 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.0005 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.0005 | pta | PTA-trained table | 145 | 500000 | 0.00029 | 0.00034 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.0005 | pta | exact-trained table | 147 | 500000 | 0.00029 | 0.00035 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.001 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.001 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.001 | pta | PTA-trained table | 405 | 390000 | 0.00104 | 0.00114 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.001 | pta | exact-trained table | 419 | 390000 | 0.00107 | 0.00118 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.002 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.002 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.002 | pta | PTA-trained table | 403 | 90000 | 0.00448 | 0.00494 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.002 | pta | exact-trained table | 394 | 90000 | 0.00438 | 0.00483 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.004 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.004 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.004 | pta | PTA-trained table | 437 | 30000 | 0.01457 | 0.01599 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.004 | pta | exact-trained table | 453 | 30000 | 0.01510 | 0.01654 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.008 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.008 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.008 | pta | PTA-trained table | 520 | 10000 | 0.05200 | 0.05653 | not computed | not computed |
| bitflip_rep_d3 | \|0⟩ | 0.008 | pta | exact-trained table | 564 | 10000 | 0.05640 | 0.06109 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.00025 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.00025 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.00025 | pta | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.00025 | pta | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.0005 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.0005 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.0005 | pta | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.0005 | pta | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.001 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.001 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.001 | pta | PTA-trained table | 19 | 500000 | 0.00004 | 0.00006 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.001 | pta | exact-trained table | 16 | 500000 | 0.00003 | 0.00005 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.002 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.002 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.002 | pta | PTA-trained table | 174 | 500000 | 0.00035 | 0.00040 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.002 | pta | exact-trained table | 177 | 500000 | 0.00035 | 0.00041 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.004 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.004 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.004 | pta | PTA-trained table | 408 | 170000 | 0.00240 | 0.00264 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.004 | pta | exact-trained table | 403 | 170000 | 0.00237 | 0.00261 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.008 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.008 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.008 | pta | PTA-trained table | 488 | 30000 | 0.01627 | 0.01776 | not computed | not computed |
| bitflip_rep_d5 | \|0⟩ | 0.008 | pta | exact-trained table | 480 | 30000 | 0.01600 | 0.01748 | not computed | not computed |
| bitflip_rep_d5 | \|1⟩ | 0.00025 | exact | PTA-trained table | 3 | 500000 | 0.00001 | 0.00002 | not computed | +0.000 |
| bitflip_rep_d5 | \|1⟩ | 0.00025 | exact | exact-trained table | 3 | 500000 | 0.00001 | 0.00002 | not computed | +0.000 |
| bitflip_rep_d5 | \|1⟩ | 0.00025 | pta | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | +0.000 |
| bitflip_rep_d5 | \|1⟩ | 0.00025 | pta | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | +0.000 |
| phaseflip_rep_d5 | \|+⟩ | 0.00025 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| phaseflip_rep_d5 | \|+⟩ | 0.00025 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| phaseflip_rep_d5 | \|+⟩ | 0.00025 | pta | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| phaseflip_rep_d5 | \|+⟩ | 0.00025 | pta | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| phaseflip_rep_d5 | \|+⟩ | 0.0005 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| phaseflip_rep_d5 | \|+⟩ | 0.0005 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| phaseflip_rep_d5 | \|+⟩ | 0.0005 | pta | PTA-trained table | 5 | 500000 | 0.00001 | 0.00002 | not computed | not computed |
| phaseflip_rep_d5 | \|+⟩ | 0.0005 | pta | exact-trained table | 4 | 500000 | 0.00001 | 0.00002 | not computed | not computed |
| phaseflip_rep_d5 | \|-⟩ | 0.00025 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| phaseflip_rep_d5 | \|-⟩ | 0.00025 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| phaseflip_rep_d5 | \|-⟩ | 0.00025 | pta | PTA-trained table | 1 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| phaseflip_rep_d5 | \|-⟩ | 0.00025 | pta | exact-trained table | 1 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.00025 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.00025 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.00025 | pta | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.00025 | pta | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.0005 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.0005 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.0005 | pta | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.0005 | pta | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.001 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.001 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.001 | pta | PTA-trained table | 1 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.001 | pta | exact-trained table | 1 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.002 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.002 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.002 | pta | PTA-trained table | 17 | 500000 | 0.00003 | 0.00005 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.002 | pta | exact-trained table | 16 | 500000 | 0.00003 | 0.00005 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.004 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.004 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.004 | pta | PTA-trained table | 193 | 500000 | 0.00039 | 0.00044 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.004 | pta | exact-trained table | 181 | 500000 | 0.00036 | 0.00042 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.008 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.008 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.008 | pta | PTA-trained table | 426 | 70000 | 0.00609 | 0.00669 | not computed | not computed |
| bitflip_rep_d7 | \|0⟩ | 0.008 | pta | exact-trained table | 387 | 70000 | 0.00553 | 0.00611 | not computed | not computed |
| bitflip_rep_d7 | \|1⟩ | 0.00025 | exact | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|1⟩ | 0.00025 | exact | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|1⟩ | 0.00025 | pta | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|1⟩ | 0.00025 | pta | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | not computed |
| bitflip_rep_d7 | \|1⟩ | 0.0005 | exact | PTA-trained table | 1 | 500000 | 0.00000 | 0.00001 | not computed | +0.000 |
| bitflip_rep_d7 | \|1⟩ | 0.0005 | exact | exact-trained table | 1 | 500000 | 0.00000 | 0.00001 | not computed | +0.000 |
| bitflip_rep_d7 | \|1⟩ | 0.0005 | pta | PTA-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | +0.000 |
| bitflip_rep_d7 | \|1⟩ | 0.0005 | pta | exact-trained table | 0 | 500000 | 0.00000 | 0.00001 | not computed | +0.000 |
