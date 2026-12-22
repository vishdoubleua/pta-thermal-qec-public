# pta-thermal-qec

A circuit-level simulation framework that compares exact thermal-relaxation noise with its Pauli twirling approximation (PTA) in small quantum error-correcting codes: bit-flip and phase-flip repetition codes and the Steane code.

The exact zero-temperature thermal-relaxation channel and its Pauli twirl are inserted at identical locations of the same scheduled circuits, so any difference in the logical error rate comes from the channel or from the decoder alone. The framework contains:

- **Simulators:** seeded trajectory simulation with Qiskit Aer, and an exact classical model of the bit-flip code.
- **Decoders:**
  - syndrome-history lookup tables trained on PTA or on exact-noise samples;
  - minimum-weight perfect matching with PyMatching on Stim detector error models;
  - textbook Hamming decoding for the Steane code;
  - exact maximum-a-posteriori (MAP) decoders with parity-only or full-record inputs.
- **Exact enumeration** of every measurement record of the bit-flip code, which gives exact logical error rates without sampling.
- **Added-noise models:** readout error, finite-temperature excitation, two-qubit depolarizing noise, and noise restricted to data or ancilla qubits.
- **A population model** of the channel effect, evaluated on generalised classical state preparations.
- **Statistical analysis tools:**
  - Wilson intervals for logical error rates;
  - bootstrap intervals for the channel effect B (PTA versus exact channel, same decoder) and the decoder effect D (PTA-trained versus exact-trained decoder, exact noise);
  - goodness-of-fit tests and mutation checks of the test suite.

Conventions and definitions are in [`docs/conventions.md`](docs/conventions.md). [`docs/decisions.md`](docs/decisions.md) is the project's timestamped decision log, including the predictions recorded before the corresponding runs. Its entries are never edited after recording.

## Experiments

Each label names a set of configurations. The lines below say what is varied and which script runs it.

- **E0:** validation gate for the Steane code. Logical state and noise strength vary, at a fixed T2/T1. Simulated with `scripts/run_experiment.py`; `scripts/e0_report.py` reports it.
- **E1:** noise strength (six values) for every code, distance and logical state. Run by `scripts/e1_campaign.py`; reported by `scripts/e1_report.py`.
- **E2:** the ratio T2/T1, including the reset approximation for T2 > T1. Run by `scripts/e1_campaign.py --experiments E2 E3`; reported by `scripts/e2e3_report.py`.
- **E3:** noise placement, on all operations or only during measurement. Run by `scripts/e1_campaign.py --experiments E2 E3`; reported by `scripts/e2e3_report.py`.
- **E4:** recorded in the decision log as the label of the mechanism check below. E5 is not used.
- **Mechanism check:** the final readout layer, with or without noise, in the phase-flip code. Run by `scripts/mechanism_check.py`.
- **E6:** added readout error, thermal excitation or two-qubit depolarizing noise in the bit-flip code, by exact enumeration. Run by `scripts/e6_noise_mix.py`.
- **E7:** the ratio T2/T1 in the phase-flip codes. Run by `scripts/stage4_run.py`; reported by `scripts/stage4_report.py`.
- **E8:** noise on data qubits only or ancilla qubits only. Run by `scripts/stage4_run.py` (Aer) and `scripts/e8_bitflip_classical.py` (bit-flip code, classical model); reported by `scripts/stage4_report.py`.
- **Stage 1:** the classical bit-flip model against Aer, over distances, logical states, noise strengths and pattern preparations. Run by `scripts/classical_validation.py`.
- **Stage 2:** exact MAP decoders of the bit-flip code. Decoder input, noise prior and noise strength vary, by exact enumeration. Run by `scripts/stage2_exact_decoders.py`; reported by `scripts/stage2_report.py`.
- **Stage 3:** re-decoding of every saved exact/PTA pair of E1–E3 and the mechanism check, per state and state-averaged. Run by `scripts/stage3_postprocess.py`.
- **Stage 4:** the Aer runs of E7 and E8. Run by `scripts/stage4_run.py`; reported by `scripts/stage4_report.py`.
- **Stage 5:** the population model on classical pattern preparations. Number of ones, domain walls, distance and noise strength vary. Run by `scripts/stage5_aer_validation.py`, `scripts/stage5_patterns.py`, `scripts/stage5_report.py` and `scripts/stage5_secondary.py`.

## Installation

Python 3.11 (developed with 3.11.9), CPU only.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The requirements are pinned: Qiskit 2.6.2, Qiskit Aer 0.18.4, Stim 1.16.0, PyMatching 2.4.0, NumPy, SciPy, pandas, Matplotlib, PyYAML and pytest.

## Running the tests

```bash
python -m pytest              # default suite (several minutes)
python -m pytest -m slow      # long statistical-equivalence tests (>= 5e4 Aer shots each)
```

The raw syndrome data are not part of the repository (see [Data](#data)). The few tests that recompute results from them skip themselves when `results/raw/*.npz` is absent, and run once the archive is extracted.

## Data

The raw syndrome data are archived at Zenodo under the concept DOI **doi:10.5281/zenodo.24537181** (<https://doi.org/10.5281/zenodo.24537181>), which resolves to the latest version. The archive holds the simulated syndrome histories of the trajectory experiments (`results/raw/*.npz`, about 260 MB) with the run table, the completion markers and the pilot file, plus the processed outputs. Exact enumeration results and the classical samples of the bit-flip code are not archived: the code regenerates them deterministically.

Download `pta-thermal-qec-raw-data.tar.gz` and `SHA256SUMS` from the latest version and verify the archive. Then extract it **at the repository root**, before running `scripts/make_all.py`, the report scripts or the raw-data tests:

```bash
sha256sum -c --ignore-missing SHA256SUMS      # run in the folder with the downloaded files; checks the archive
tar -xzf pta-thermal-qec-raw-data.tar.gz     # run in the repository root: fills results/raw/ and adds DATA_README.md
```

The archive unpacks into `results/raw/` and `results/processed/`. It replaces the tracked `runs.csv`, adds the remaining `*.done.json` markers, and overwrites the other tracked files with identical copies. It also adds `DATA_README.md`, which describes the file layout, the naming by configuration hash and the contents of each `.npz` batch. After extraction, `python scripts/make_all.py` and the report scripts below decode the saved batches offline; nothing is re-simulated.

## Reproducing the results, tables and figures

With the archive from the [Data](#data) section extracted, skip step 1. Without it, step 1 regenerates the raw syndrome histories from the configurations and fixed seeds. The configuration rows (`results/raw/runs.csv`, `*.done.json`) and the processed summaries (`results/processed/`) are included. Values in the git_commit column of runs.csv refer to the development history and are recorded for provenance.

1. **Simulate** (only if you do not use the archive). Runs are resumable: completed configurations are skipped. The times are for an Intel Core 5 210H laptop CPU.
   ```bash
   python scripts/run_experiment.py --dry-run                      # list configurations and the worst-case time
   python scripts/run_experiment.py --experiments E2 --code steane --channel exact pta --t2-over-t1 2.0 --noise-mode all_ops   # E0 (shared with E2), about 3 h
   python scripts/e1_campaign.py                                   # E1, about 17 h
   python scripts/e1_campaign.py --experiments E2 E3 --limit-hours 30   # E2 and E3, about 15 h
   python scripts/mechanism_check.py                               # mechanism check, about 15 min
   python scripts/stage4_run.py --dry-run && python scripts/stage4_run.py   # E7 and E8 (Aer), about 5 h
   ```
2. **Reports** decode the saved batches and write `results/processed/`:
   ```bash
   python scripts/e0_report.py
   python scripts/diagnostics.py
   python scripts/e1_report.py          # run after diagnostics.py: it quotes the fallback fractions
   python scripts/e2e3_report.py
   python scripts/mutation_check.py && python scripts/mutation_check_decoders.py
   ```
   Classical model, exact enumeration and later experiments. The enumeration scripts reuse their cached outputs in `results/processed/`; delete these to recompute.
   ```bash
   python scripts/classical_validation.py      # Stage 1
   python scripts/stage2_exact_decoders.py     # Stage 2, exact enumeration
   python scripts/stage2_report.py
   python scripts/e6_noise_mix.py              # E6, exact enumeration
   python scripts/stage3_postprocess.py        # Stage 3
   python scripts/e8_bitflip_classical.py      # E8, bit-flip part (classical batches regenerated from seeds)
   python scripts/stage4_report.py             # E7 and E8
   python scripts/stage5_aer_validation.py && python scripts/stage5_patterns.py && python scripts/stage5_report.py && python scripts/stage5_secondary.py
   ```
3. **Figures, macros and tables**:
   ```bash
   python scripts/make_all.py
   ```
   This writes the vector figures to `figures/`. It also writes the LaTeX macro file `results/generated/results_macros.tex`, with one macro per reported number, and the generated LaTeX tables to `results/generated/`.

## Repository layout

```
src/               library code: noise.py, timing.py, config.py, codes/, scheduler.py, simulator.py,
                   runner.py, campaign.py, decoders/, stats.py, notes.py; classical.py (classical bit-flip
                   simulator), bitflip_exact.py (exact enumeration and MAP decoders), e6.py, predictor.py and
                   predictor_ext.py (population model)
experiments/configs/   one YAML per experiment (E0-E3, E7, E8) plus common.yaml
scripts/           run_experiment.py, e1_campaign.py, pilot.py, the report scripts, make_all.py, mutation checks
analysis/          figure code (e1_figures.py, phase1_figures.py)
tests/             unit, regression and statistical tests; tests/exact_dm.py is an independent density-matrix reference
results/raw/       runs.csv, per-configuration .done.json markers, pilot.json (the .npz data are not included)
results/processed/ reports and summary tables of every experiment and stage
results/generated/ LaTeX macros and tables written by scripts/make_all.py (not tracked)
results/logs/      progress logs of the campaigns
figures/           vector PDF figures written by scripts/make_all.py (not tracked, except the E1 figures)
docs/              conventions.md (definitions) and decisions.md (timestamped decision log)
```

## Citation

A paper describing this work is in preparation; citation details will be added after publication.

Code DOI (version 1.0.0): [10.5281/zenodo.25405586](https://doi.org/10.5281/zenodo.25405586)

The software metadata are in [`CITATION.cff`](CITATION.cff).

## License

MIT, see [`LICENSE`](LICENSE).
