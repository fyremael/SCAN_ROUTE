# Getting Value in 15 Minutes

This quickstart is intentionally practical: run one routed block, verify correctness, then measure whether no-unpack transport chaining helps on your host.

## 1. Install

```bash
pip install -e .
pip install -e ".[triton]"
```

If Triton is unavailable on your host, use `backend=torch_sort` first and keep the same recipe flow.

## 2. Run a Recipe Snapshot

```bash
scanroute-recipes \
  --recipe token_to_expert_dispatch_restore \
  --backend torch_sort \
  --device cpu \
  --n 4096 --d 64 --k 16 \
  --route-dist uniform \
  --unpack-policy with_unpack \
  --samples 8 \
  --json-path docs/ci/quickstart_recipe.json \
  --csv-path docs/ci/quickstart_recipe_agg.csv \
  --samples-csv-path docs/ci/quickstart_recipe_samples.csv
```

What to check:

- `max_abs_err` is within tolerance (`<= 1e-4` fp32, relaxed for fp16).
- `routed_mean_ms` is stable (`routed_ci95_delta_ms / routed_mean_ms` reasonably bounded).

## 3. Compare With-Unpack vs No-Unpack

```bash
scanroute-recipes \
  --recipe no_unpack_chain \
  --backend triton_scan \
  --device cuda \
  --n 32768 --d 128 --k 32 \
  --route-dist uniform \
  --unpack-policy with_unpack \
  --case-id quick_with_unpack \
  --csv-path docs/ci/quick_with_unpack.csv

scanroute-recipes \
  --recipe no_unpack_chain \
  --backend triton_scan \
  --device cuda \
  --n 32768 --d 128 --k 32 \
  --route-dist uniform \
  --unpack-policy no_unpack \
  --case-id quick_no_unpack \
  --csv-path docs/ci/quick_no_unpack.csv
```

Rule of thumb:

- If `with_unpack / no_unpack > 1.0`, payload chaining is likely worth preserving in packed layout.
- If near `1.0`, tune route distribution and payload intensity before investing in transport fusion.

## 4. Run PR-Scale Guardrails Locally

```bash
python scripts/recipe_matrix.py \
  --profile pr_smoke \
  --samples 8 \
  --output docs/ci/recipe_matrix_agg.csv \
  --samples-output docs/ci/recipe_matrix_samples.csv \
  --checks-output docs/ci/recipe_matrix_checks.csv \
  --summary-output docs/ci/RECIPE_MATRIX_SUMMARY.md

python scripts/recipe_guardrail_check.py \
  --baseline docs/baselines/recipe_matrix_baseline.csv \
  --current docs/ci/recipe_matrix_agg.csv \
  --summary-output docs/ci/RECIPE_GUARDRAIL_SUMMARY.md
```

The checked-in recipe baseline is empirical nightly CUDA output. Release validation should rerun the recipe guardrail with `--require-full-coverage`. No-unpack ratio enforcement applies to canonical CUDA `triton_scan` recipe rows.

## 5. Choose an Adoption Mode

- `with_unpack`: easiest integration when downstream layers need original token order.
- `no_unpack`: best when multiple routed operators can consume packed layout directly.
- `reuse_if_provided`: best when you can reuse schedule across repeated routed payload stages.
