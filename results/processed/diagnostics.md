# Decoder-pair diagnostics

Generated 2026-11-24T08:26:04.

78 of 78 pairs diagnosed. Per config and test set: the fraction of shots on which the two tables disagree (exactly one fails), each table's fallback fraction, and the exact / PTA ratio of the mean detection-event count per shot (full table: diagnostics.csv).

## Notes on interpretation

**Caution (bitflip_rep_d7).** The PTA-trained table sends up to 12.8% of the exact-test shots to its fallback decoder (PyMatching on the PTA DEM; largest at |1⟩, λ = 0.008). The D values of this code therefore partly compare a lookup table with matching, not two tables only: interpret them with caution (source: results/processed/diagnostics.csv).

**Negative D.** 1 of 56 computable D intervals has D < 0 with the 95% CI wholly below 0. If the true D were 0 everywhere, about 1.4 would be expected to do so by chance (2.5% per interval), so this is within chance and is not evidence of a real negative decoder effect.

## Flagged: D < 0 with a 95% CI that excludes 0

The exact-trained table does WORSE than the PTA-trained one here. Training-set failures = training shots with a flipped logical outcome, per channel.

| code | state | λ | D | D 95% CI | train flips PTA / exact | train shots | histories PTA / exact tbl | fallback PTA-tbl / exact-tbl (exact test set) | disagree (exact test set) |
|---|---|---|---|---|---|---|---|---|---|
| bitflip_rep_d7 | \|1⟩ | 0.002 | -0.038 | [-0.070, -0.009] | 119806 / 186689 | 500000 | 6599 / 6418 | 0.0132 / 0.0068 | 0.0001 |

## All diagnosed configs (exact test set)

| code | state | λ | T2/T1 | mode | disagree | fallback PTA-tbl | fallback exact-tbl | events exact / PTA | D | flag |
|---|---|---|---|---|---|---|---|---|---|---|
| bitflip_rep_d3 | \|0⟩ | 0.00025 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d3 | \|0⟩ | 0.0005 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d3 | \|0⟩ | 0.001 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d3 | \|0⟩ | 0.002 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d3 | \|0⟩ | 0.004 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d3 | \|0⟩ | 0.008 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d3 | \|1⟩ | 0.00025 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 1.199 | +0.044 |  |
| bitflip_rep_d3 | \|1⟩ | 0.0005 | 1 | all_ops | 0.0004 | 0.0001 | 0.0001 | 1.169 | +0.114 |  |
| bitflip_rep_d3 | \|1⟩ | 0.001 | 1 | all_ops | 0.0015 | 0.0001 | 0.0000 | 1.169 | +0.131 |  |
| bitflip_rep_d3 | \|1⟩ | 0.002 | 1 | all_ops | 0.0037 | 0.0001 | 0.0001 | 1.155 | +0.077 |  |
| bitflip_rep_d3 | \|1⟩ | 0.004 | 1 | all_ops | 0.0200 | 0.0036 | 0.0000 | 1.173 | +0.132 |  |
| bitflip_rep_d3 | \|1⟩ | 0.008 | 1 | all_ops | 0.0870 | 0.0000 | 0.0001 | 1.076 | +0.148 |  |
| bitflip_rep_d5 | \|0⟩ | 0.00025 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d5 | \|0⟩ | 0.0005 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d5 | \|0⟩ | 0.001 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d5 | \|0⟩ | 0.002 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d5 | \|0⟩ | 0.004 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d5 | \|0⟩ | 0.008 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d5 | \|1⟩ | 0.00025 | 1 | all_ops | 0.0000 | 0.0004 | 0.0002 | 1.185 | +0.000 |  |
| bitflip_rep_d5 | \|1⟩ | 0.0005 | 1 | all_ops | 0.0000 | 0.0005 | 0.0004 | 1.177 | +0.058 |  |
| bitflip_rep_d5 | \|1⟩ | 0.001 | 1 | all_ops | 0.0001 | 0.0014 | 0.0007 | 1.184 | +0.033 |  |
| bitflip_rep_d5 | \|1⟩ | 0.002 | 1 | all_ops | 0.0009 | 0.0030 | 0.0016 | 1.170 | +0.090 |  |
| bitflip_rep_d5 | \|1⟩ | 0.004 | 1 | all_ops | 0.0078 | 0.0067 | 0.0040 | 1.148 | +0.155 |  |
| bitflip_rep_d5 | \|1⟩ | 0.008 | 1 | all_ops | 0.0552 | 0.0141 | 0.0082 | 1.108 | +0.249 |  |
| bitflip_rep_d7 | \|0⟩ | 0.00025 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d7 | \|0⟩ | 0.0005 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d7 | \|0⟩ | 0.001 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d7 | \|0⟩ | 0.002 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d7 | \|0⟩ | 0.004 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d7 | \|0⟩ | 0.008 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |  |
| bitflip_rep_d7 | \|1⟩ | 0.00025 | 1 | all_ops | 0.0000 | 0.0009 | 0.0005 | 1.183 | n/a |  |
| bitflip_rep_d7 | \|1⟩ | 0.0005 | 1 | all_ops | 0.0000 | 0.0016 | 0.0011 | 1.197 | +0.000 |  |
| bitflip_rep_d7 | \|1⟩ | 0.001 | 1 | all_ops | 0.0000 | 0.0046 | 0.0025 | 1.179 | +0.041 |  |
| bitflip_rep_d7 | \|1⟩ | 0.002 | 1 | all_ops | 0.0001 | 0.0132 | 0.0068 | 1.164 | -0.038 | D<0 |
| bitflip_rep_d7 | \|1⟩ | 0.004 | 1 | all_ops | 0.0017 | 0.0394 | 0.0207 | 1.139 | +0.060 |  |
| bitflip_rep_d7 | \|1⟩ | 0.008 | 1 | all_ops | 0.0209 | 0.1281 | 0.0698 | 1.089 | +0.131 |  |
| phaseflip_rep_d3 | \|+⟩ | 0.00025 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.519 | +0.036 |  |
| phaseflip_rep_d3 | \|+⟩ | 0.0005 | 1 | all_ops | 0.0001 | 0.0000 | 0.0000 | 0.524 | +0.058 |  |
| phaseflip_rep_d3 | \|+⟩ | 0.001 | 1 | all_ops | 0.0002 | 0.0001 | 0.0000 | 0.538 | +0.082 |  |
| phaseflip_rep_d3 | \|+⟩ | 0.002 | 1 | all_ops | 0.0003 | 0.0000 | 0.0001 | 0.541 | +0.024 |  |
| phaseflip_rep_d3 | \|+⟩ | 0.004 | 1 | all_ops | 0.0021 | 0.0001 | 0.0002 | 0.573 | +0.046 |  |
| phaseflip_rep_d3 | \|+⟩ | 0.008 | 1 | all_ops | 0.0107 | 0.0000 | 0.0001 | 0.588 | +0.042 |  |
| phaseflip_rep_d3 | \|-⟩ | 0.00025 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.781 | +0.060 |  |
| phaseflip_rep_d3 | \|-⟩ | 0.0005 | 1 | all_ops | 0.0000 | 0.0000 | 0.0000 | 0.773 | +0.015 |  |
| phaseflip_rep_d3 | \|-⟩ | 0.001 | 1 | all_ops | 0.0002 | 0.0000 | 0.0000 | 0.773 | +0.034 |  |
| phaseflip_rep_d3 | \|-⟩ | 0.002 | 1 | all_ops | 0.0016 | 0.0002 | 0.0001 | 0.766 | +0.040 |  |
| phaseflip_rep_d3 | \|-⟩ | 0.004 | 1 | all_ops | 0.0059 | 0.0000 | 0.0001 | 0.790 | +0.043 |  |
| phaseflip_rep_d3 | \|-⟩ | 0.008 | 1 | all_ops | 0.0271 | 0.0000 | 0.0000 | 0.785 | +0.052 |  |
| phaseflip_rep_d5 | \|+⟩ | 0.00025 | 1 | all_ops | 0.0000 | 0.0001 | 0.0002 | 0.519 | n/a |  |
| phaseflip_rep_d5 | \|+⟩ | 0.0005 | 1 | all_ops | 0.0000 | 0.0001 | 0.0003 | 0.526 | n/a |  |
| phaseflip_rep_d5 | \|+⟩ | 0.001 | 1 | all_ops | 0.0000 | 0.0003 | 0.0005 | 0.532 | -0.125 |  |
| phaseflip_rep_d5 | \|+⟩ | 0.002 | 1 | all_ops | 0.0001 | 0.0007 | 0.0009 | 0.540 | -0.014 |  |
| phaseflip_rep_d5 | \|+⟩ | 0.004 | 1 | all_ops | 0.0005 | 0.0015 | 0.0026 | 0.563 | +0.032 |  |
| phaseflip_rep_d5 | \|+⟩ | 0.008 | 1 | all_ops | 0.0042 | 0.0039 | 0.0061 | 0.601 | +0.031 |  |
| phaseflip_rep_d5 | \|-⟩ | 0.00025 | 1 | all_ops | 0.0000 | 0.0002 | 0.0002 | 0.773 | n/a |  |
| phaseflip_rep_d5 | \|-⟩ | 0.0005 | 1 | all_ops | 0.0000 | 0.0002 | 0.0003 | 0.773 | +0.000 |  |
| phaseflip_rep_d5 | \|-⟩ | 0.001 | 1 | all_ops | 0.0000 | 0.0005 | 0.0005 | 0.764 | +0.048 |  |
| phaseflip_rep_d5 | \|-⟩ | 0.002 | 1 | all_ops | 0.0002 | 0.0013 | 0.0016 | 0.771 | +0.015 |  |
| phaseflip_rep_d5 | \|-⟩ | 0.004 | 1 | all_ops | 0.0012 | 0.0029 | 0.0036 | 0.771 | +0.025 |  |
| phaseflip_rep_d5 | \|-⟩ | 0.008 | 1 | all_ops | 0.0132 | 0.0062 | 0.0092 | 0.772 | +0.072 |  |
| steane | \|+⟩ | 0.00025 | 1 | all_ops | 0.0004 | 0.0003 | 0.0003 | 0.857 | +0.002 |  |
| steane | \|+⟩ | 0.0005 | 1 | all_ops | 0.0013 | 0.0008 | 0.0004 | 0.834 | +0.003 |  |
| steane | \|+⟩ | 0.001 | 1 | all_ops | 0.0040 | 0.0015 | 0.0014 | 0.821 | +0.016 |  |
| steane | \|+⟩ | 0.002 | 1 | all_ops | 0.0142 | 0.0030 | 0.0022 | 0.825 | +0.010 |  |
| steane | \|+⟩ | 0.004 | 1 | all_ops | 0.0457 | 0.0058 | 0.0056 | 0.855 | +0.012 |  |
| steane | \|+⟩ | 0.008 | 1 | all_ops | 0.1359 | 0.0069 | 0.0118 | 0.884 | +0.005 |  |
| steane | \|0⟩ | 0.00025 | 1 | all_ops | 0.0004 | 0.0002 | 0.0003 | 0.760 | +0.008 |  |
| steane | \|0⟩ | 0.0005 | 1 | all_ops | 0.0016 | 0.0006 | 0.0005 | 0.784 | +0.020 |  |
| steane | \|0⟩ | 0.001 | 1 | all_ops | 0.0040 | 0.0011 | 0.0008 | 0.779 | +0.033 |  |
| steane | \|0⟩ | 0.002 | 1 | all_ops | 0.0122 | 0.0019 | 0.0021 | 0.794 | +0.023 |  |
| steane | \|0⟩ | 0.004 | 1 | all_ops | 0.0376 | 0.0032 | 0.0048 | 0.814 | +0.021 |  |
| steane | \|0⟩ | 0.008 | 1 | all_ops | 0.1220 | 0.0056 | 0.0108 | 0.815 | +0.011 |  |
| steane | \|1⟩ | 0.00025 | 1 | all_ops | 0.0005 | 0.0002 | 0.0003 | 0.779 | +0.002 |  |
| steane | \|1⟩ | 0.0005 | 1 | all_ops | 0.0011 | 0.0005 | 0.0004 | 0.761 | +0.014 |  |
| steane | \|1⟩ | 0.001 | 1 | all_ops | 0.0038 | 0.0009 | 0.0012 | 0.785 | +0.022 |  |
| steane | \|1⟩ | 0.002 | 1 | all_ops | 0.0113 | 0.0019 | 0.0025 | 0.786 | +0.018 |  |
| steane | \|1⟩ | 0.004 | 1 | all_ops | 0.0422 | 0.0036 | 0.0055 | 0.813 | +0.011 |  |
| steane | \|1⟩ | 0.008 | 1 | all_ops | 0.1365 | 0.0088 | 0.0102 | 0.816 | +0.010 |  |
