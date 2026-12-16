# Experimental protocol

See [methodology](methodology.md) for the complete methods and [data dictionary](data_dictionary.md) for output fields.

1. Validate all nine subjects and both sessions using `python scripts/validate_dataset.py`.
2. Run within-session classical baselines with `python scripts/run_within_session.py`.
3. Run LOSO baselines with `python scripts/run_cross_subject.py --protocol source_only` and `--protocol calibration`.
4. Run participant-level statistics with `python scripts/run_statistics.py --input results/tables/subject_results.csv` after results exist.
5. Generate plots with `python scripts/generate_figures.py`.

The final test partition must not be used for model selection. Calibration-aware and source-only results must remain separate.
