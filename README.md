# EEG Decoder Benchmark

Research-grade, offline comparison of **CSP + LDA**, **Riemannian tangent-space + logistic regression**, and **EEGNet** on BCI Competition IV Dataset 2a through MOABB (`BNCI2014_001`). The project separates within-session performance from leave-one-subject-out (LOSO) generalization and evaluates Euclidean Alignment (EA) only under a declared unlabeled-target-calibration protocol.

## Summary

| | |
| --- | --- |
| **Question** | How much do CSP+LDA, tangent-space+LR and EEGNet lose when moving from within-session to cross-subject (LOSO) motor-imagery decoding, and does Euclidean Alignment recover it? |
| **Data** | BCI Competition IV 2a (MOABB `BNCI2014_001`): 9 participants, 2 sessions, 22 channels, 4 classes |
| **Splits** | Within-session stratified 5-fold; LOSO source-only; LOSO with 20% unlabeled target calibration (± EA). Leakage guards are unit-tested. |
| **Checks** | Positive and negative controls on synthetic data; a like-for-like MOABB reference computed with MOABB's own evaluation |
| **Results** | Not yet run on the real dataset. Fill this row from `results/tables/` after `make all`. |
| **Limitations** | 9 participants, one dataset, offline only; see `docs/limitations.md` |

> **Research status:** implementation scaffold and experiment runners are provided. No real dataset validation, decoder training, or empirical results are claimed by this repository until the corresponding commands have been run successfully. Do not cite placeholder report sections as findings.

## Research questions

1. How do the three decoders compare in four-class within-session classification?
2. How much does performance change under cross-subject LOSO evaluation?
3. Does EA improve cross-subject performance when a predefined unlabeled calibration set is available?
4. How consistent are results across the nine participants?
5. Are paired participant-level differences supported by statistical analysis?

## Dataset

BCI Competition IV Dataset 2a: nine participants, two sessions, 22 EEG channels, 250 Hz, four classes (left hand, right hand, both feet, tongue), and 288 trials per session. MOABB documents the dataset as `BNCI2014_001` and records CC BY-ND 4.0; check the source dataset's terms and attribution requirements before redistribution. Raw EEG and processed cache files are not committed.

Dataset reference: Tangermann et al. (2012), *Review of the BCI Competition IV*, Frontiers in Neuroscience, 6:55, https://doi.org/10.3389/fnins.2012.00055.

## Protocols and leakage controls

- **Within-session:** stratified five-fold trial-level CV, separately for each participant and session. Participant overlap across train/test is expected and is not considered leakage for this protocol; trial overlap is prohibited.
- **Source-only LOSO:** eight participants for training and one participant held out. No target participant data is used during fitting.
- **Unlabeled-calibration LOSO:** reserve the first 20% of trials in each target session as unlabeled calibration; those trials are not scored. Source participants are aligned from source training trials; target alignment is estimated separately per target session from that session's calibration trials. Target labels are never passed to EA.
- Do not pool source-only and calibration-aware scores as equivalent conditions.
- Learned transforms are fitted within training partitions. EEGNet early stopping uses a validation partition drawn only from training data; the final test fold is not used for model selection.

## Repository structure

```text
configs/                  # data, model and protocol configuration
src/eeg_decoder_benchmark/
  data/                   # MOABB loader, preprocessing, validation, cache
  splits/                 # within-session and LOSO splitters + leakage guards
  models/                 # CSP-LDA, tangent logistic, EEGNet, EA
  training/               # training loop, metrics, seeds, CPU/MPS diagnostics
  evaluation/              # within-session, LOSO and EEGNet runners
  statistics/              # exact sign-flip tests, effect sizes, Holm correction
  visualization/           # participant and protocol plots, confusion matrices
  reporting/               # Markdown results report generation
scripts/                   # executable experiment entry points
 tests/                    # synthetic-data unit tests
 docs/                      # methods, protocol, data dictionary, limitations
 paper/                     # report template; empirical results intentionally blank
 results/                   # generated outputs (not committed)
```

## Environment and installation

Python 3.11 or 3.12 is supported. Dependencies are declared in `pyproject.toml` and locked in `uv.lock` (also exported to `requirements-lock.txt`).

```bash
make setup     # uv sync --all-groups --extra deep --extra plots
make check     # ruff + the offline test suite (no dataset download)
```

CI runs the same lint and tests on every push (`.github/workflows/ci.yml`).

On Apple Silicon, PyTorch MPS is selected when available; CPU is the fallback. The project does not use CUDA-specific code. See [Braindecode's current EEGNet API](https://braindecode.org/stable/generated/braindecode.models.EEGNet.html) for the supported constructor and input shape `(batch, channels, time)`.

## Run the project

**One command:** `make all` runs every step below in order: data validation, classical baselines, the MOABB reference and comparison, EEGNet, statistics, figures and reports. `make classical` skips EEGNet for a fast CPU-only first pass. Existing results are never overwritten unless you pass `OVERWRITE=1`.

The individual steps:

1. Validate/cache all subjects and create a metadata report:

```bash
uv run python scripts/validate_dataset.py
```

2. Run classical within-session baselines:

```bash
uv run python scripts/run_within_session.py
```

3. Run classical cross-subject baselines:

```bash
uv run python scripts/run_cross_subject.py --protocol source_only
uv run python scripts/run_cross_subject.py --protocol calibration
uv run python scripts/run_cross_subject.py --protocol calibration --ea
```

4. Compute the like-for-like MOABB reference and compare (see `docs/moabb_reference_comparison.md`):

```bash
uv run python scripts/run_moabb_reference.py
uv run python scripts/compare_benchmark.py \
  --observed results/tables/within_session_classical_subject_summary.csv \
  --reference results/tables/moabb_reference_within_session.csv
```

5. Run EEGNet with the five configured seeds (the `--ea` run writes `eegnet_calibration_ea.csv`):

```bash
uv run python scripts/run_eegnet.py --protocol within_session
uv run python scripts/run_eegnet.py --protocol source_only
uv run python scripts/run_eegnet.py --protocol calibration
uv run python scripts/run_eegnet.py --protocol calibration --ea
```

6. Analyze participant-level paired comparisons and create figures. Passing several tables also tests the within-session vs LOSO gap per model (research question 2):

```bash
uv run python scripts/run_statistics.py --input results/tables/within_session_classical.csv \
  results/tables/loso_source_only_unaligned.csv results/tables/loso_calibration_unaligned.csv \
  results/tables/loso_calibration_ea.csv
uv run python scripts/generate_figures.py --input results/tables/within_session_classical.csv
uv run python scripts/generate_report.py --input results/tables/loso_calibration_unaligned.csv
```

Commands refuse to overwrite result files by default. Use `--overwrite` only when replacement is intentional. Check output filenames and protocol labels before comparing runs.

## Models

- **CSP + LDA:** 6 CSP components (log-variance), shrinkage LDA.
- **Tangent space + LR:** OAS covariances, Riemannian tangent space, logistic regression (C = 1), matching MOABB's reference `TS+LR` pipeline. Feature standardisation is available (`standardize=True`) but off by default: in the planted-signal positive control it cut accuracy from 1.00 to 0.50.
- **EEGNet:** Braindecode implementation, validation-only early stopping, five seeds.

## Metrics and statistics

Accuracy is primary; balanced accuracy, macro-F1, per-class precision/recall, and confusion matrices are also computed. Statistical inference must use participants as independent units, not individual trials. The exact sign-flip implementation enumerates all sign assignments for up to 20 paired participants. It reports paired differences, Cohen's dz, and a t-based 95% interval; Holm correction is available for a declared family of comparisons. With nine participants, power is limited.

## Reproducibility

Record Python, OS, hardware, PyTorch, MOABB, MNE, NumPy, SciPy, pandas, scikit-learn, pyRiemann, Braindecode, device, seed, model configuration, preprocessing configuration, protocol and run ID. Cache paths are keyed by the data/preprocessing configuration. Do not overwrite existing results without explicit intent.

## Limitations

This is an offline motor-imagery benchmark, not a clinically validated or real-time BCI system. Results are specific to one dataset and nine participants. EA depends on the calibration assumption and covariance regularization. MPS and CPU can differ numerically; bitwise equality is not expected. Combining established algorithms does not by itself establish novelty.

## Citation and licence

See `CITATION.cff` and `LICENSE`. Confirm dataset and software licence compatibility before redistributing any data or derivative artefacts.
