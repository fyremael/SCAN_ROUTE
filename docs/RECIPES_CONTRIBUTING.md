# Recipe Contributions

This project accepts new recipe variants and backend-specific recipe optimizations, but contributions must include reproducible evidence.

## Required Contribution Shape

1. Add or update recipe implementation in `scanroute.recipes`.
2. Add tests covering:
- correctness vs dense/reference semantics;
- unpack/no-unpack behavior where applicable;
- schedule reuse behavior when enabled.
3. Add or update recipe matrix coverage in `scripts/recipe_matrix.py` when new behavior changes performance assumptions.
4. Include guardrail-compatible evidence artifacts.

## Required Evidence Fields

All recipe matrix aggregate rows must include:

- `recipe_id`
- `suite`
- `backend`
- `device`
- `route_dist`
- `selected_mode`
- `schedule_reuse_mode`
- `routed_mean_ms`
- `routed_ci95_delta_ms`
- `correctness_ok`
- `max_abs_err`
- `triton_runtime_ok_mode`

## Guardrail Expectations

- Canonical CUDA Triton recipe rows should not regress beyond configured threshold.
- Designated no-unpack recipe rows should keep advantage above the configured minimum.
- Triton runtime health rows must remain healthy for Triton-backed canonical runs.

## Practical Workflow

```bash
python scripts/recipe_matrix.py --profile pr_smoke --samples 8
python scripts/recipe_guardrail_check.py \
  --baseline docs/baselines/recipe_matrix_baseline.csv \
  --current docs/recipe_matrix_agg.csv \
  --summary-output docs/RECIPE_GUARDRAIL_SUMMARY.md
python -m pytest -q
```

When changing canonical behavior, refresh baseline artifacts on the designated CUDA runner and include provenance updates in `docs/baselines/README.md`.

Before tagging a release, run `scripts/recipe_guardrail_check.py` with `--require-full-coverage` against the refreshed recipe baseline so every canonical recipe row is represented.
