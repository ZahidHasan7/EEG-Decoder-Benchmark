# Comparing results with MOABB reference benchmarks

The repository includes `scripts/compare_benchmark.py`, but intentionally does not ship hand-entered reference scores. MOABB results depend on the exact dataset snapshot, paradigm, preprocessing, pipeline, and evaluation splitter. A comparison is valid only when those details match.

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
