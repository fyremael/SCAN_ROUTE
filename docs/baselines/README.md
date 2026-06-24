# Performance Baselines

This directory stores pinned aggregate artifacts used by:

- `scripts/perf_guardrail_check.py`
- `scripts/recipe_guardrail_check.py`

Expected file:

- `stress_matrix_baseline.csv`
- `recipe_matrix_baseline.csv`

Pinned stress baseline provenance:

- Captured: 2026-05-10
- Runner class: Linux CUDA (WSL2 Ubuntu)
- GPU: NVIDIA GeForce RTX 2080
- Python/Torch/Triton: 3.10.6 / 1.13.0+cu117 / 3.6.0
- Source artifact: `docs/nightly/linux_release_stress_matrix_agg.csv`
- Extraction scope: canonical CUDA rows for `torch_sort` + `triton_scan`
- Command used:
  `PYTHONPATH=src python3 scripts/stress_matrix.py --profile nightly --samples 20 --seed 1337 --soak-schedule-loops 10000 --soak-chain-loops 2000 --output docs/nightly/linux_release_stress_matrix_agg.csv --samples-output docs/nightly/linux_release_stress_matrix_samples.csv --checks-output docs/nightly/linux_release_stress_matrix_checks.csv --summary-output docs/nightly/LINUX_RELEASE_STRESS_MATRIX_SUMMARY.md`

Recipe baseline provenance:

- Current file: `recipe_matrix_baseline.csv`
- Captured: 2026-06-23
- Runner class: Linux CUDA (WSL2 Ubuntu)
- GPU: NVIDIA GeForce RTX 2080
- Python/Torch/Triton: 3.10.6 / 1.13.0+cu117 / 3.6.0
- Source artifact: `docs/nightly/linux_release_recipe_matrix_agg.csv`
- Scope: full nightly recipe profile, 73 rows (`canonical` CUDA rows plus CPU quickstart fallback)
- Command used:
  `PYTHONPATH=src python3 scripts/recipe_matrix.py --profile nightly --samples 20 --seed 1337 --output docs/nightly/linux_release_recipe_matrix_agg.csv --samples-output docs/nightly/linux_release_recipe_matrix_samples.csv --checks-output docs/nightly/linux_release_recipe_matrix_checks.csv --summary-output docs/nightly/LINUX_RELEASE_RECIPE_MATRIX_SUMMARY.md`
- Strict coverage mode: enabled for nightly recipe guardrails via `--require-full-coverage`.
- No-unpack ratio policy: recipe guardrails enforce the configured ratio floor for canonical CUDA `triton_scan` recipe rows; Torch rows remain correctness/comparison evidence.

Recommended workflow:

1. Run `scripts/stress_matrix.py --profile nightly --samples 20` on the stable branch.
2. Copy the resulting `stress_matrix_agg.csv` to `docs/baselines/stress_matrix_baseline.csv`.
3. Run `scripts/recipe_matrix.py --profile nightly --samples 20` on the stable branch.
4. Copy the resulting `recipe_matrix_agg.csv` to `docs/baselines/recipe_matrix_baseline.csv`.
5. Re-run `scripts/recipe_guardrail_check.py --require-full-coverage` against the new recipe baseline and current artifact.
6. Commit both baselines so nightly guardrail checks compare against pinned references.
