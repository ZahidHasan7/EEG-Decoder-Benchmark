# Methodology

## Dataset and labels
BCI Competition IV Dataset 2a is loaded via MOABB `BNCI2014_001`. The configured class order is left hand, right hand, feet, tongue. Raw recordings are not committed. The loader records subject/session/run/trial identifiers and caches preprocessed epochs with a configuration hash.

## Shared preprocessing
All models receive the same configured channel selection, 8–32 Hz band-pass, task-relative epoch interval, and sampling rate. These are fixed signal operations; all learned transforms are fitted within training partitions. Any change requires a new configuration hash and explicit protocol note.

## Decoders
CSP+LDA uses MNE CSP within an sklearn pipeline. The Riemannian baseline estimates OAS covariance per trial, learns a tangent-space reference on training data, scales features, and fits multinomial logistic regression. EEGNet uses the installed Braindecode API and a separate training/validation split; the final test fold is never used for early stopping.

## Evaluation
Within-session uses stratified five-fold trial-level CV per participant/session. Cross-subject evaluation uses nine LOSO folds. Source-only LOSO has no target data access. Calibration-aware LOSO reserves the first 20% of each target session as unlabeled calibration and excludes those trials from scoring.

## Euclidean Alignment
EA estimates a regularized mean covariance per source participant from source training trials. The target transform is estimated from target calibration trials only. The target labels are not passed to the alignment API. Calibration trials are never scored. EA is therefore reported only in the calibration-aware contract; it is not presented as source-only adaptation.

## Statistics
Participant-level paired differences are the inferential unit. Exact sign-flip permutation tests are available for up to 20 pairs, with paired standardized effect sizes, t-based 95% intervals, and Holm correction within one family per research question:

- **RQ1** within-session decoder comparisons (3 tests);
- **RQ2** within-session vs LOSO source-only gap per decoder (3 tests);
- **RQ3** Euclidean Alignment vs none under LOSO calibration, per decoder (3 tests);
- everything else (LOSO decoder comparisons, gap to the calibration protocol) is
  **exploratory**: reported with Holm-adjusted p-values but no significance claim.

With nine participants the smallest exact two-sided p-value is 2/512 = 0.0039, so a single
correction across all comparisons (21 in the first run) could never fall below 0.05. The
families were fixed from the README research questions after the first full run, before
the EEGNet within-session re-run; this is stated in the report. With nine participants,
power is limited.
