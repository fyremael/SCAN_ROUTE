# Performance Baselines

This directory stores pinned aggregate artifacts used by `scripts/perf_guardrail_check.py`.

Expected file:

- `stress_matrix_baseline.csv`

Recommended workflow:

1. Run `scripts/stress_matrix.py --profile nightly --samples 20` on the stable branch.
2. Copy the resulting `stress_matrix_agg.csv` to `docs/baselines/stress_matrix_baseline.csv`.
3. Commit that baseline so nightly guardrail checks compare against a pinned reference.
