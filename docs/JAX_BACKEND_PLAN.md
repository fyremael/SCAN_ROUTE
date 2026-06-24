# JAX_BACKEND_PLAN.md — Algebraic Scan and XLA Backend

## Implementation status (v0.4.0)

Implemented prototype modules now live in `src/scanroute_jax/`:

- dynamic schedule path (`build_schedule`) using sort + bincount + cumsum;
- pack/unpack parity operators;
- fixed-capacity prototype with `overflow_policy="error"`.

The notes below remain the target direction for subsequent optimization and JIT specialization.

## 1. Objective

Implement a JAX backend that expresses scan-compiled routing using compiler-visible primitives. This backend is not primarily for immediate PyTorch ecosystem adoption. It is the algebraic and compiler laboratory for the project.

The target name is:

```text
backend="jax_scan"
```

## 2. Why JAX matters here

JAX provides a clean vocabulary for this project:

```text
lax.scan
lax.associative_scan
segment_sum / scatter_add
jit
vmap
static_argnames
```

This makes it a natural place to prototype SSM-like associative formulations, fixed-capacity routing, and compiler-visible segmented transport.

## 3. Implementation regimes

### Regime A: dynamic schedule, PyTorch-compatible semantics

This mirrors the PyTorch ABI:

```text
routes[N] -> counts[K] -> offsets[K+1] -> perm[N] -> inv_perm[N]
```

Implementation likely uses:

```text
jax.numpy.argsort
jax.numpy.bincount
jax.numpy.cumsum
```

This is the simplest cross-backend equivalence target.

### Regime B: fixed-capacity masked schedule

This is more XLA-native:

```text
routes[N] -> packed[K, capacity, d], mask[K, capacity]
```

This avoids dynamic ragged allocation and makes shapes static. It is likely the better route for TPU and heavily compiled workloads.

Required policy choices:

```text
capacity = ceil(capacity_factor * N / K)
overflow_policy = drop | overflow_bucket | secondary_route | error
```

### Regime C: associative transport composition

For recurrences or staged routing, represent schedule composition explicitly:

```text
T = (counts, offsets, slot_map, inverse_map)
T_total = T_b ∘ T_a
```

This connects directly to the SSM/parallel-scan analogy.

## 4. JAX API sketch

```python
def build_schedule_jax(routes, num_bins, *, stable=True):
    counts = jnp.bincount(routes, length=num_bins)
    offsets = jnp.concatenate([jnp.array([0]), jnp.cumsum(counts)])
    perm = jnp.argsort(routes, stable=stable)
    inv_perm = jnp.empty_like(perm).at[perm].set(jnp.arange(routes.shape[0]))
    sorted_routes = routes[perm]
    return JaxRoutingSchedule(...)
```

For fixed-capacity mode:

```python
def build_capacity_schedule_jax(routes, num_bins, capacity, overflow_policy="error"):
    # produces slot ids and mask with static [K, capacity] shape
```

## 5. Constraints

JAX/XLA prefers static shapes. Therefore:

- `num_bins` should usually be static.
- `capacity` should be static for fixed-capacity mode.
- Route distributions should be represented by masks, not dynamically resized arrays.
- Python branching over data-dependent values should be avoided inside `jit`.

## 6. Metrics to add

Record:

```text
jit_compile_time
compiled_execution_time
executable_cache_hits
static_shape_policy
capacity_utilization
overflow_count
mask_density
```

## 7. Success criteria

The JAX backend is successful if:

1. it matches the PyTorch oracle on counts, offsets, and pack/unpack semantics;
2. it demonstrates a clean fixed-capacity schedule variant;
3. it can run under `jit` without excessive recompilation;
4. it clarifies which scan/segment formulations should inform the Triton backend;
5. it gives us a clean path to TPU/XLA experiments.
