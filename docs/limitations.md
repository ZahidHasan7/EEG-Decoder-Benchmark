# Limitations and interpretation

- BCI Competition IV 2a has nine participants; statistical power and population generalizability are limited.
- Results are dataset- and preprocessing-specific and do not establish clinical validity or real-time BCI performance.
- Calibration-aware results assume a predefined 20% unlabeled target-session calibration budget.
- Euclidean Alignment can be sensitive to covariance regularization and calibration composition.
- Apple Silicon MPS may produce small floating-point differences from CPU execution; bitwise identity is not expected.
- Benchmark reproduction is not, by itself, a novel scientific contribution.
- No experimental result should be reported until the corresponding command has completed and outputs have been inspected.
- The first full run's EEGNet within-session results (mean 34.1%) are invalid: with ~184
  fitting trials per fold, patience 15 stopped training after ~33 epochs (~50 optimiser
  steps). Within-session EEGNet now uses 300 epochs and patience 50
  (`eegnet_within_epochs`, `eegnet_within_patience`). Only results from the re-run may be
  reported.
- In LOSO, 13 of 45 EEGNet fits per protocol reached the 100-epoch cap while validation loss
  was still improving, so cross-subject EEGNet may be slightly under-trained. This affects
  all EEGNet LOSO conditions equally, so the EA comparison remains paired, but absolute
  EEGNet LOSO accuracy may be underestimated.
