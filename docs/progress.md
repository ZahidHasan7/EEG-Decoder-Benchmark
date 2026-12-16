# Implementation progress

This checklist describes code presence, not successful execution or scientific results.

## Week 13 — infrastructure and dataset
- [x] Existing project structure, typed configuration, dependency declaration, cache/provenance loader.
- [x] MOABB loader, preprocessing and dataset validation code.
- [x] Within-session and LOSO splitters with separate leakage guards.
- [x] Synthetic dataset tests for data structure and split invariants.
- [ ] Regenerate the stale `uv.lock` after installing Python 3.12 and restoring network access.
- [ ] Run the full test suite in the declared environment.
- [ ] Download and validate all nine real subjects and both sessions.
- [ ] Record actual MPS availability and CPU/MPS smoke-test outputs.

## Week 14 — classical baselines
- [x] CSP + LDA pipeline.
- [x] OAS covariance + tangent-space + logistic regression pipeline.
- [x] Within-session and LOSO classical evaluation runners.
- [x] Reference-table comparison helper.
- [ ] Execute experiments and compare with like-for-like MOABB results.
- [ ] Investigate every discrepancy above three percentage points.

## Week 15 — EEGNet and MPS
- [x] Braindecode EEGNet factory based on current documented API.
- [x] PyTorch training loop, validation-only early stopping, seed-wise runner.
- [x] Device selection and CPU/MPS comparison helper.
- [ ] Install deep extra and run constructor/input-shape smoke tests.
- [ ] Train five seeds for each requested evaluation fold.
- [ ] Save actual training curves, model parameter counts and CPU/MPS report.

## Week 16 — cross-subject and EA
- [x] Source-only and calibration-aware LOSO contracts.
- [x] Subject-wise EA for source training subjects and session-wise target calibration.
- [x] EA-compatible classical and EEGNet evaluation paths.
- [ ] Execute all nine folds for each decoder and alignment condition.
- [ ] Audit calibration/test disjointness and save predictions.

## Week 17 — statistics and visualization
- [x] Exact participant-level sign-flip permutation test.
- [x] Paired effect size, confidence interval and Holm correction helpers.
- [x] Participant/protocol plots and confusion matrix utility.
- [ ] Execute predeclared paired comparisons and inspect every figure.

## Week 18 — report and release
- [x] Methodology, protocol, data dictionary and limitations documentation.
- [x] Report generator and research report template.
- [x] CITATION.cff and MIT software licence template.
- [ ] Replace provisional author metadata and confirm licensing.
- [ ] Populate report only from actual run outputs.
- [ ] Tag and publish a tested GitHub release.
- [ ] Create Zenodo archive/DOI only after successful publication.

## Known unresolved risks
- The referenced project "Section 6 standard" was not included in the supplied files; it has not been invented.
- Dependency lock regeneration is required after these dependency additions.
- The calibration split is chronological as requested; check whether the chosen calibration protocol is comparable to the exact MOABB evaluation implementation before claiming direct benchmark equivalence.
- EEGNet's current Braindecode API is version-sensitive; the deep extra must be installed and its smoke test must pass in the target Mac environment.
- The full five-seed EEGNet workload can be computationally expensive; measure one fold before launching the complete grid.
