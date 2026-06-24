# Scan-Compiled Routing v0.4.0

Scanroute turns irregular routing into scheduled transport:

```text
routes -> schedule(counts/offsets/perm) -> pack -> routed compute -> optional unpack
```

v0.4.0 keeps the backend-neutral core and adds a production-oriented recipe surface for PyTorch MoE-style workflows.

## Install

```bash
pip install -e .
```

Optional backends:

```bash
pip install -e ".[jax]"
pip install -e ".[triton]"
```

Note: Triton kernel launch requires a usable Triton runtime toolchain on the host (including a C compiler).

## API Surfaces

- Core ABI: `scanroute.core` (`build_schedule`, `pack`, `unpack`, `grouped_linear`, distributions).
- Stable convenience: top-level `scanroute` exports remain available.
- New recipes: `scanroute.recipes` (`token_to_expert_dispatch_restore`, `no_unpack_chain`, `schedule_reuse_step`, module wrappers).
- Removed in v0.3.0 and still removed: `scanroute.schedule`, `scanroute.ops`.

## Migration (v0.2 -> v0.4.0)

- `from scanroute.schedule import build_schedule, route_stats` -> `from scanroute.core.schedule import build_schedule, route_stats` (or top-level import).
- `from scanroute.ops import pack, unpack, grouped_linear` -> `from scanroute.core.ops import pack, unpack, grouped_linear` (or top-level import).
- New recipe layer is additive and does not change existing top-level operator semantics.

## Minimal Example

```python
import torch
from scanroute import build_schedule, pack, unpack

x = torch.randn(16, 8, device="cuda")
routes = torch.randint(0, 4, (16,), device="cuda")

sched = build_schedule(routes, num_bins=4, backend="torch_sort")
x_packed = pack(x, sched)
y = unpack(x_packed * 2.0, sched)
assert torch.allclose(y, x * 2.0)
```

## Recipe CLI

```bash
scanroute-recipes \
  --recipe no_unpack_chain \
  --backend triton_scan \
  --device cuda \
  --n 32768 --d 128 --k 32 \
  --route-dist uniform \
  --unpack-policy no_unpack \
  --samples 8 \
  --json-path docs/ci/recipe_cli.json \
  --csv-path docs/ci/recipe_cli_agg.csv \
  --samples-csv-path docs/ci/recipe_cli_samples.csv
```

Equivalent module launch:

```bash
python -m scanroute.recipes --recipe token_to_expert_dispatch_restore --backend torch_sort --device cpu
```

## Benchmark and Stress Pipelines

Benchmark CLI:

```bash
python -m scanroute.bench \
  --n 32768 --d 128 --k 32 \
  --backend torch_sort \
  --route-dist zipf \
  --payload-repeats 3 \
  --no-unpack \
  --csv-path docs/benchmark_snapshot.csv
```

Stress matrix guardrail:

```bash
python scripts/stress_matrix.py --profile pr_smoke --samples 8
python scripts/perf_guardrail_check.py \
  --baseline docs/baselines/stress_matrix_baseline.csv \
  --current docs/stress_matrix_agg.csv \
  --summary-output docs/PERF_GUARDRAIL_SUMMARY.md
```

Recipe matrix guardrail:

```bash
python scripts/recipe_matrix.py --profile pr_smoke --samples 8
python scripts/recipe_guardrail_check.py \
  --baseline docs/baselines/recipe_matrix_baseline.csv \
  --current docs/recipe_matrix_agg.csv \
  --summary-output docs/RECIPE_GUARDRAIL_SUMMARY.md
```

The checked-in recipe baseline is empirical nightly CUDA output. Nightly recipe guardrails run with `--require-full-coverage`.

## Backend Map

| Backend | Status in `scanroute` package | Shape policy |
|---|---|---|
| `torch_sort` | implemented | dynamic |
| `triton_scan` | implemented (experimental prototype, safe torch fallback) | dynamic |
| `jax_scan` | adapter in `scanroute_jax` | dynamic + fixed_capacity prototype |
| `cuda_cub` | planned | unknown |

## CI Lanes

- CPU lane (`ubuntu-latest`): tests + benchmark smoke.
- GPU lane (`self-hosted`, `gpu`): CUDA validation + stress smoke + recipe smoke + recipe guardrails.
- Nightly perf lane: balanced stress matrix + recipe heavy matrix + dual guardrail summaries.

## Docs

- Getting started path: `docs/GETTING_VALUE_15_MINUTES.md`
- Recipe contribution guide: `docs/RECIPES_CONTRIBUTING.md`
- Progress showcase: `docs/PROGRESS_SHOWCASE.md`
- Visual dashboard: `docs/PROGRESS_VISUALS.md`
- CUDA/CUB decision note: `docs/CUDA_CUB_DECISION.md`
