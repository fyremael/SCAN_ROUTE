# Codex Prompt Pack — Scan-Compiled Routing v0.1

## Prompt 1 — Validate the v0.1 API and backend registry

You are working in a Python package named `scanroute`. Read `SPEC.md`, `METRICS.md`, `docs/BACKEND_ABI.md`, and the existing source files.

Confirm that the implementation satisfies the public API contract:

- `build_schedule`
- `pack`
- `unpack`
- `route_stats`
- `segmented_apply`
- backend registry helpers

Run tests with `pytest`. Fix only correctness issues. Do not introduce JAX, Triton, or CUDA yet.

Acceptance criteria:

- `backend="torch_sort"` works.
- `backend="sort"` is accepted as an alias.
- planned backends fail with clear `NotImplementedError`.
- all existing tests pass.

## Prompt 2 — Add benchmark CSV output

Extend `src/scanroute/bench.py` so it optionally writes benchmark results to CSV.

Requirements:

- Add `--csv-path`.
- Append one row per run.
- Include all input parameters and all measured metrics.
- Include `backend` and `no_unpack`.
- Preserve current stdout behavior.
- Add a small test for CSV serialization if practical.

## Prompt 3 — Add route distributions

Add route-distribution generators:

- uniform;
- Zipf/skewed;
- collapsed;
- round-robin;
- block-local;
- near-unique.

Create a module:

```text
src/scanroute/distributions.py
```

Add CLI support in `bench.py`:

```bash
--route-dist uniform|zipf|collapsed|round_robin|block_local|near_unique
```

Update tests.

## Prompt 4 — Add no-unpack mode examples

Many downstream layers can consume packed layout directly. Add examples and benchmark paths where unpacking is skipped.

Requirements:

- Preserve `--no-unpack` in benchmark.
- Add `examples/no_unpack_chain_demo.py`.
- Report transport overhead both with and without unpack.
- Document when no-unpack is valid and when it is not.

## Prompt 5 — Implement grouped linear reference

Create a reference `grouped_linear` operator:

```python
grouped_linear(x_packed, schedule, weights)
```

where `weights` has shape `[K, d_in, d_out]`.

The implementation may loop over groups in Python for now. It should be correct and tested. Document that it is not production-fast.

## Prompt 6 — Add backend capability metadata

Extend the backend registry with capability records:

```python
@dataclass(frozen=True)
class BackendCapabilities:
    name: str
    implemented: bool
    stable_segments: bool | None
    supports_unpack: bool | None
    supports_no_unpack: bool | None
    shape_policy: Literal["dynamic", "fixed_capacity", "both", "unknown"]
```

Expose:

```python
get_backend_capabilities(name: str) -> BackendCapabilities
list_backends() -> dict[str, BackendCapabilities]
```

Update docs and tests.

## Prompt 7 — Add JAX backend skeleton

Create:

```text
src/scanroute_jax/
  __init__.py
  schedule.py
  ops.py
```

Implement a JAX schedule builder using:

```text
jnp.argsort
jnp.bincount
jnp.cumsum
```

Do not attempt fixed-capacity mode yet.

Requirements:

- Match PyTorch oracle on CPU for small route vectors.
- Document that this is the dynamic JAX backend.
- Keep JAX as an optional dependency.
- Skip tests cleanly if JAX is unavailable.

## Prompt 8 — Add fixed-capacity JAX design prototype

Implement an experimental fixed-capacity JAX schedule:

```text
routes[N] -> packed[K, capacity, d], mask[K, capacity]
```

Requirements:

- static `num_bins`;
- static `capacity`;
- overflow policy: `error` first;
- return mask and overflow count;
- include tests for capacity success and capacity overflow.

This is not required to match the PyTorch dynamic layout exactly. It must document the shape-policy difference.

## Prompt 9 — Plan Triton backend skeleton

Create:

```text
src/scanroute_triton/
  __init__.py
  histogram.py
  scan.py
  rank.py
  pack.py
```

All functions may initially raise `NotImplementedError`, but they must expose the intended function signatures. Keep the PyTorch sort backend as oracle.

## Prompt 10 — Implement small-K Triton histogram prototype

Implement only the histogram stage for small K.

Requirements:

- Input: `routes[N]`, `num_bins`.
- Output: `counts[K]`.
- Compare against `torch.bincount`.
- Benchmark against `torch.bincount`.
- Fall back safely when Triton is unavailable.

Do not implement scan/rank/pack yet.

## Prompt 11 — Implement Triton scan/rank/pack prototype

Implement the full experimental Triton backend:

```text
routes -> counts -> offsets -> local ranks -> packed tensor
```

Keep the PyTorch sort backend as oracle. Add correctness tests comparing segment validity and pack/unpack semantics.

Report performance by:

- N;
- K;
- d;
- route distribution;
- payload intensity;
- schedule reuse count;
- no-unpack mode.

## Prompt 12 — Evaluate CUDA/CUB need

Only after Triton benchmarks exist, decide whether a CUDA/CUB backend is justified.

Create `docs/CUDA_CUB_DECISION.md` with:

- where Triton wins;
- where Triton loses;
- whether radix sort or CUB scan is likely necessary;
- engineering cost;
- expected product value.

Do not implement CUDA/CUB before this decision document exists.
