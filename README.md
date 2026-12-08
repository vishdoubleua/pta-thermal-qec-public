# pta-thermal-qec

Code, configurations and processed results for the study

**"Circuit-Level Evaluation of the Pauli Twirling Approximation for Thermal Relaxation Noise in Low-Distance Quantum Error-Correcting Codes"**

Quantum error correction is routinely simulated with Pauli noise because stabilizer simulators handle it efficiently, but thermal relaxation is not a Pauli channel. This project simulates bit-flip and phase-flip repetition codes (distance 3 to 7) and the Steane [[7,1,3]] code at circuit level under the exact zero-temperature thermal-relaxation channel and under its Pauli twirling approximation (PTA), using identical noise placement. Each configuration is decoded by two lookup-table decoders that differ only in whether they were trained on PTA or on exact-noise samples. This separates the error that comes from the approximate *channel* (channel effect, B) from the error that comes from a *decoder* that assumes Pauli noise (decoder effect, D). Experiments E0 to E3 cover validation against an exact density-matrix reference, a sweep of the noise strength, a sweep of T2/T1, and the placement of noise (all operations or measurement only); an exploratory check tests where the state dependence of the effect arises. The Phase 1 revision adds an exact classical simulator of the bit-flip code and exact enumeration of every measurement record (exact maximum-a-posteriori decoders with parity-only and full-record inputs, Stages 1 and 2), the re-decoding of all saved pairs (Stage 3), added readout, excitation and two-qubit gate noise (E6), a phase-flip T2/T1 sweep (E7), noise on data qubits only or ancilla qubits only (E8), and an out-of-sample test of a population model on generalised state preparations (Stage 5). Conventions and definitions are in [`docs/conventions.md`](docs/conventions.md); the decisions, the predictions recorded in advance and their outcomes are logged in [`docs/decisions.md`](docs/decisions.md).

## Installation

Python 3.11 (developed with 3.11.9), CPU only.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The requirements are pinned (Qiskit 2.6.2, Qiskit Aer 0.18.4, Stim 1.16.0, PyMatching 2.4.0, NumPy, SciPy, pandas, Matplotlib, PyYAML, pytest).

## Running the tests

```bash
python -m pytest              # default suite (several minutes)
python -m pytest -m slow      # long statistical-equivalence tests (>= 5e4 Aer shots each)
```

The raw syndrome data are not part of the repository (see [Data](#data)), so the few tests that recompute results from them skip themselves when `results/raw/*.npz` is absent; they run once the archive is extracted.

## Data

The raw syndrome data (`results/raw/*.npz`, about 260 MB; 26,671 batch files plus the run table, the completion markers and `pilot.json`) are archived at Zenodo under the concept DOI **doi:10.5281/zenodo.24537181** (<https://doi.org/10.5281/zenodo.24537181>), which resolves to the latest version. Version 2 adds the E7 and E8 trajectory data and the Phase 1 processed outputs to version 1 (doi:10.5281/zenodo.24537182, E0 to E3 and the mechanism check). Exact enumeration results and the classical samples of the bit-flip code are not archived: the code regenerates them deterministically. Download `pta-thermal-qec-raw-data.tar.gz` and `SHA256SUMS` from the latest version, verify the archive, and extract it **at the repository root**, before running `scripts/make_all.py`, the report scripts or the raw-data tests:

```bash
sha256sum -c --ignore-missing SHA256SUMS      # run in the folder with the downloaded files; checks the archive
tar -xzf pta-thermal-qec-raw-data.tar.gz     # run in the repository root: fills results/raw/ and adds DATA_README.md
```

The archive unpacks into `results/raw/` and `results/processed/` (it replaces the tracked `runs.csv` and adds the `*.done.json` markers of E7 and E8; the other tracked files are overwritten with identical copies) and adds `DATA_README.md`, which describes the file layout, the naming by configuration hash and the contents of each `.npz` batch. After extraction, `python scripts/make_all.py` and the report scripts below decode the saved batches offline; nothing is re-simulated.

## Reproducing the tables and figures

With the archive from the [Data](#data) section extracted, skip step 1. Alternatively the raw syndrome histories are regenerated from the configurations and fixed seeds (step 1). The configuration rows (`results/raw/runs.csv`, `*.done.json`) and the processed summaries (`results/processed/`) are included. Values in the git_commit column of runs.csv refer to the development repository and are recorded for provenance.

1. **Simulate** (only if you do not use the archive; resumable: completed configurations are skipped; the times are for an Intel Core 5 210H laptop CPU):
   ```bash
   python scripts/run_experiment.py --dry-run                      # list configurations and the worst-case time
   python scripts/run_experiment.py --experiments E2 --code steane --channel exact pta --t2-over-t1 2.0 --noise-mode all_ops   # E0 (shared with E2), about 3 h
   python scripts/e1_campaign.py                                   # E1, about 17 h
   python scripts/e1_campaign.py --experiments E2 E3 --limit-hours 30   # E2 and E3, about 15 h
   python scripts/mechanism_check.py                               # exploratory mechanism check, about 15 min
   python scripts/stage4_run.py --dry-run && python scripts/stage4_run.py   # E7 and E8 (Aer), about 5 h
   ```
2. **Reports** (decode the saved batches and write `results/processed/`):
   ```bash
   python scripts/e0_report.py
   python scripts/diagnostics.py
   python scripts/e1_report.py          # run after diagnostics.py: it quotes the fallback fractions
   python scripts/e2e3_report.py
   python scripts/mutation_check.py && python scripts/mutation_check_decoders.py
   ```
   Phase 1 (the enumeration scripts reuse their cached outputs in `results/processed/`; delete them to recompute):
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
3. **Figures and macros**:
   ```bash
   python scripts/make_all.py
   ```
   writes the vector figures in `figures/` and the LaTeX macro file `paper/generated/results_macros.tex` with every headline number. If a manuscript source is present in `paper/main.tex`, it also compiles it (with Tectonic if installed) and builds an Overleaf archive; this step is skipped otherwise.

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
results/processed/ reports and summary tables (E0, E1, E2/E3, diagnostics, mechanism check, mutation summary,
                   Phase 1: Stages 1-5, E6, E7, E8)
results/logs/      progress logs of the campaigns
figures/           vector PDF figures
docs/              conventions.md (definitions) and decisions.md (decision log, with the predictions recorded in advance)
```

## Citation

If you use this code, please cite the repository (see [`CITATION.cff`](CITATION.cff)) and the paper:

> *Citation to be added after publication.*

## License

MIT, see [`LICENSE`](LICENSE).
