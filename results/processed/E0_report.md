# E0 validation gate: Steane at T2/T1 = 2.0 (pure amplitude damping)

Generated 2026-11-23T12:06:20, git b89850dec8 (dirty).

**Gate: PASS** (6 of 6 configs pass).

## Criterion (logged in docs/decisions.md before any E0 run)

Steane, T2/T1 = 2.0, λ ∈ {1e-3, 4e-3}, states |0⟩, |1⟩, |+⟩, all_ops, runner settings: shot cap 500000, training shots 500000 per channel, failure target 400. Channel effect B = log10(p_PTA / p_exact) with the PTA-trained table decoding both test sets (unpaired bootstrap, 4000 replicates); PASS iff |B| ≤ 0.1 on the point estimate; the 95% CI is reported. `low_count` = fewer than 30 failures in either rate (informational).

## Result (all_ops)

### all_ops

| state | λ | B = log10(p_PTA / p_exact) | 95% bootstrap CI | \|B\| ≤ 0.1 | low_count | CI open-ended |
|---|---|---|---|---|---|---|
| \|0⟩ | 0.001 | +0.038 | [-0.017, +0.096] | **PASS** | no | no |
| \|1⟩ | 0.001 | +0.044 | [-0.012, +0.099] | **PASS** | no | no |
| \|+⟩ | 0.001 | +0.011 | [-0.046, +0.070] | **PASS** | no | no |
| \|0⟩ | 0.004 | +0.016 | [-0.011, +0.043] | **PASS** | no | no |
| \|1⟩ | 0.004 | +0.011 | [-0.015, +0.038] | **PASS** | no | no |
| \|+⟩ | 0.004 | +0.015 | [-0.025, +0.056] | **PASS** | no | no |

Per-decoder rates on each test set (Wilson 95% intervals; the criterion uses only the PTA-trained table):

| state | λ | test set | decoder | failures | shots | LER | Wilson 95% | low_count | stop |
|---|---|---|---|---|---|---|---|---|---|
| \|0⟩ | 0.001 | exact | PTA-trained table | 423 | 20000 | 0.02115 | [0.01925, 0.02324] | no | failures |
| \|0⟩ | 0.001 | exact | exact-trained table | 399 | 20000 | 0.01995 | [0.01810, 0.02198] | no | failures |
| \|0⟩ | 0.001 | exact | textbook (reference) | 626 | 20000 | 0.03130 | [0.02898, 0.03380] | no | failures |
| \|0⟩ | 0.001 | pta | PTA-trained table | 462 | 20000 | 0.02310 | [0.02111, 0.02528] | no | failures |
| \|0⟩ | 0.001 | pta | exact-trained table | 468 | 20000 | 0.02340 | [0.02139, 0.02559] | no | failures |
| \|0⟩ | 0.001 | pta | textbook (reference) | 649 | 20000 | 0.03245 | [0.03008, 0.03500] | no | failures |
| \|1⟩ | 0.001 | exact | PTA-trained table | 428 | 20000 | 0.02140 | [0.01948, 0.02350] | no | failures |
| \|1⟩ | 0.001 | exact | exact-trained table | 398 | 20000 | 0.01990 | [0.01805, 0.02193] | no | failures |
| \|1⟩ | 0.001 | exact | textbook (reference) | 616 | 20000 | 0.03080 | [0.02849, 0.03329] | no | failures |
| \|1⟩ | 0.001 | pta | PTA-trained table | 474 | 20000 | 0.02370 | [0.02168, 0.02590] | no | failures |
| \|1⟩ | 0.001 | pta | exact-trained table | 484 | 20000 | 0.02420 | [0.02216, 0.02642] | no | failures |
| \|1⟩ | 0.001 | pta | textbook (reference) | 651 | 20000 | 0.03255 | [0.03018, 0.03510] | no | failures |
| \|+⟩ | 0.001 | exact | PTA-trained table | 424 | 40000 | 0.01060 | [0.00964, 0.01165] | no | failures |
| \|+⟩ | 0.001 | exact | exact-trained table | 424 | 40000 | 0.01060 | [0.00964, 0.01165] | no | failures |
| \|+⟩ | 0.001 | exact | textbook (reference) | 588 | 40000 | 0.01470 | [0.01357, 0.01593] | no | failures |
| \|+⟩ | 0.001 | pta | PTA-trained table | 435 | 40000 | 0.01087 | [0.00990, 0.01194] | no | failures |
| \|+⟩ | 0.001 | pta | exact-trained table | 467 | 40000 | 0.01167 | [0.01067, 0.01278] | no | failures |
| \|+⟩ | 0.001 | pta | textbook (reference) | 598 | 40000 | 0.01495 | [0.01381, 0.01619] | no | failures |
| \|0⟩ | 0.004 | exact | PTA-trained table | 1651 | 10000 | 0.16510 | [0.15795, 0.17251] | no | failures |
| \|0⟩ | 0.004 | exact | exact-trained table | 1564 | 10000 | 0.15640 | [0.14941, 0.16365] | no | failures |
| \|0⟩ | 0.004 | exact | textbook (reference) | 2206 | 10000 | 0.22060 | [0.21258, 0.22883] | no | failures |
| \|0⟩ | 0.004 | pta | PTA-trained table | 1712 | 10000 | 0.17120 | [0.16394, 0.17871] | no | failures |
| \|0⟩ | 0.004 | pta | exact-trained table | 1747 | 10000 | 0.17470 | [0.16738, 0.18227] | no | failures |
| \|0⟩ | 0.004 | pta | textbook (reference) | 2178 | 10000 | 0.21780 | [0.20982, 0.22600] | no | failures |
| \|1⟩ | 0.004 | exact | PTA-trained table | 1667 | 10000 | 0.16670 | [0.15952, 0.17413] | no | failures |
| \|1⟩ | 0.004 | exact | exact-trained table | 1561 | 10000 | 0.15610 | [0.14912, 0.16335] | no | failures |
| \|1⟩ | 0.004 | exact | textbook (reference) | 2134 | 10000 | 0.21340 | [0.20548, 0.22154] | no | failures |
| \|1⟩ | 0.004 | pta | PTA-trained table | 1711 | 10000 | 0.17110 | [0.16385, 0.17861] | no | failures |
| \|1⟩ | 0.004 | pta | exact-trained table | 1763 | 10000 | 0.17630 | [0.16896, 0.18389] | no | failures |
| \|1⟩ | 0.004 | pta | textbook (reference) | 2132 | 10000 | 0.21320 | [0.20528, 0.22134] | no | failures |
| \|+⟩ | 0.004 | exact | PTA-trained table | 781 | 10000 | 0.07810 | [0.07300, 0.08352] | no | failures |
| \|+⟩ | 0.004 | exact | exact-trained table | 721 | 10000 | 0.07210 | [0.06719, 0.07734] | no | failures |
| \|+⟩ | 0.004 | exact | textbook (reference) | 1065 | 10000 | 0.10650 | [0.10060, 0.11270] | no | failures |
| \|+⟩ | 0.004 | pta | PTA-trained table | 809 | 10000 | 0.08090 | [0.07572, 0.08641] | no | failures |
| \|+⟩ | 0.004 | pta | exact-trained table | 836 | 10000 | 0.08360 | [0.07833, 0.08919] | no | failures |
| \|+⟩ | 0.004 | pta | textbook (reference) | 1122 | 10000 | 0.11220 | [0.10616, 0.11854] | no | failures |
