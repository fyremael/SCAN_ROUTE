# Progress Showcase (v0.4.0)

Updated: 2026-05-13

## What We Achieved

- Re-architected from a single-backend reference into a backend-neutral `scanroute.core` with stable top-level API.
- Brought up JAX adapter prototypes (dynamic + fixed-capacity path) and Triton backend modules.
- Enabled real Triton kernel execution on WSL CUDA with reproducible matrix evidence.
- Removed legacy v0.2 module-path shims (`scanroute.schedule`, `scanroute.ops`) in v0.3.0.
- Added repeat-sampled benchmarking (`docs/benchmark_matrix_avg.csv`) to reduce decision noise.
- Added `scanroute.recipes` production utility layer with recipe matrix + recipe guardrail automation.

## Performance Highlights (Averaged, 12 runs/case)

- CUDA `uniform + with_unpack` routed mean:
  - `torch_sort`: **1.6437 ms** (95% CI ± 0.3389 ms)
  - `triton_scan`: **0.8258 ms** (95% CI ± 0.0308 ms)
  - Triton improvement: **49.8% faster**
- CUDA no-unpack comparison from matrix:
  - `torch_sort block_local`: **1.3556 ms**
  - `triton_scan zipf`: **0.7642 ms**
  - Triton improvement: **43.6% faster**

Note: no-unpack numbers above come from different route distributions in the matrix
(`block_local` vs `zipf`) and are presented as matrix highlights, not strict
apples-to-apples backend isolation.

## Reproducible Evidence

- Single-run matrix: [benchmark_snapshot.csv](/F:/_codex/SCAN_ROUTE/docs/benchmark_snapshot.csv)
- Averaged matrix: [benchmark_matrix_avg.csv](/F:/_codex/SCAN_ROUTE/docs/benchmark_matrix_avg.csv)
- WSL Triton profile data: [triton_profile_pass3.csv](/F:/_codex/SCAN_ROUTE/docs/triton_profile_pass3.csv)
- Stress aggregate matrix: [stress_matrix_agg.csv](/F:/_codex/SCAN_ROUTE/docs/stress_matrix_agg.csv)
- Stress raw samples: [stress_matrix_samples.csv](/F:/_codex/SCAN_ROUTE/docs/stress_matrix_samples.csv)
- Stress checks: [stress_matrix_checks.csv](/F:/_codex/SCAN_ROUTE/docs/stress_matrix_checks.csv)
- Guardrail summary: [PERF_GUARDRAIL_SUMMARY.md](/F:/_codex/SCAN_ROUTE/docs/PERF_GUARDRAIL_SUMMARY.md)
- Recipe baseline: [recipe_matrix_baseline.csv](/F:/_codex/SCAN_ROUTE/docs/baselines/recipe_matrix_baseline.csv)
- Recipe quickstart: [GETTING_VALUE_15_MINUTES.md](/F:/_codex/SCAN_ROUTE/docs/GETTING_VALUE_15_MINUTES.md)
- Visual dashboard: [PROGRESS_VISUALS.md](/F:/_codex/SCAN_ROUTE/docs/PROGRESS_VISUALS.md)
- Triton profile visuals: [TRITON_PROFILE_VISUALS.md](/F:/_codex/SCAN_ROUTE/docs/TRITON_PROFILE_VISUALS.md)
- Tuning notes: [TRITON_PROFILE_PASS_4.md](/F:/_codex/SCAN_ROUTE/docs/TRITON_PROFILE_PASS_4.md)
- Decision log: [CUDA_CUB_DECISION.md](/F:/_codex/SCAN_ROUTE/docs/CUDA_CUB_DECISION.md)

## Next Public Demo Commands

```bash
python examples/spec_demo.py
python examples/no_unpack_chain_demo.py
python scripts/benchmark_matrix_avg.py --samples 12
python scripts/profile_triton_scan.py
python scripts/stress_matrix.py --profile pr_smoke --samples 8
python scripts/perf_guardrail_check.py --baseline docs/baselines/stress_matrix_baseline.csv --current docs/stress_matrix_agg.csv
python scripts/recipe_matrix.py --profile pr_smoke --samples 8
python scripts/recipe_guardrail_check.py --baseline docs/baselines/recipe_matrix_baseline.csv --current docs/recipe_matrix_agg.csv
python scripts/build_showcase.py
python scripts/build_visuals.py
python scripts/build_triton_profile_visuals.py
```
