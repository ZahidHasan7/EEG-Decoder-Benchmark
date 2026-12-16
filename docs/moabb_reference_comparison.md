# Comparing results with MOABB reference benchmarks

The repository includes `scripts/compare_benchmark.py`, but intentionally does not ship hand-entered reference scores. MOABB results depend on the exact dataset snapshot, paradigm, preprocessing, pipeline, and evaluation splitter. A comparison is valid only when those details match.

## Like-for-like reference computed locally (recommended first check)

`scripts/run_moabb_reference.py` runs MOABB's own `WithinSessionEvaluation` on
`BNCI2014_001` with the same paradigm settings and the same pipeline objects used by
`run_within_session.py`. Because pipelines and preprocessing are identical, any gap
between the two tables comes from the evaluation code itself (splits, epoching, label
mapping). This is the week-14 check: investigate any model-level mean gap above three
percentage points before trusting other results.

```bash
uv run python scripts/run_moabb_reference.py
uv run python scripts/compare_benchmark.py \
  --observed results/tables/within_session_classical_subject_summary.csv \
  --reference results/tables/moabb_reference_within_session.csv
```

MOABB draws its own cross-validation folds, so per-subject differences of a few points
are expected; model-level means should agree closely. A provenance JSON (MOABB version,
seed, config hash) is written next to the reference table.

## Published MOABB benchmark tables (second check)

Create a reference CSV with at least these columns:

```csv
model,subject,accuracy
CSP+LDA,1,0.72
```

The numbers above are a schema example only, not benchmark results. Replace them with values transcribed or exported from the selected MOABB benchmark table and preserve the source URL, retrieval date, MOABB version, pipeline configuration, and splitter in a separate note. Map model names to the repository's names (`csp_lda`, `tangent_logistic`) consistently.

Then compare:

```bash
uv run python scripts/compare_benchmark.py \
  --observed results/tables/within_session_classical_subject_summary.csv \
  --reference docs/reference/moabb_reference.csv
```

Do not compare trial-fold averages to subject-level reference scores without first aggregating both tables to the same unit. Investigate differences above three percentage points only after confirming that the comparison is like-for-like. Never tune parameters merely to force agreement.
