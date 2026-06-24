# TRITON_BACKEND_PLAN.md — Production Schedule Backend

## Implementation status (v0.4.0)

Staged prototype modules now live in `src/scanroute_triton/`:

- histogram/rank/slot/perm/packed-scatter Triton kernels plus correctness-first fallback;
- scan/rank/slot/pack support modules (`scan.py`, `rank.py`, `pack.py`);
- route-map module in `route_maps.py` with stable split-map default and optional fused slot+perm kernel path;
- experimental schedule adapter path (`schedule.py`) wired into `backend="triton_scan"`.

Current state is correctness-complete but not production-kernel optimized, and it requires a usable Triton runtime toolchain (including a C compiler) for kernel launch.

## 1. Objective

Replace or supplement the v0.1 `torch_sort` schedule builder with a histogram + prefix-scan + local-rank backend.

The target name is:

```text
backend="triton_scan"
```

The target path is:

```text
routes -> counts -> offsets -> local ranks -> slot ids -> packed tensor
```

Triton is the first production-kernel target because it permits custom GPU memory choreography without immediately committing to a CUDA extension.

## 2. Kernel stages

### Stage A: histogram counts

Input:

```text
routes[N], K
```

Output:

```text
counts[K]
```

Implementation options:

1. Atomic add into global `counts`.
2. Per-block local histograms followed by reduction.
3. Warp-specialized histogram for small K.

Use case split:

- Small K, large N: local histograms reduce atomic pressure.
- Large K: sort-backed or radix partitioning may remain competitive.
- Route collapse: atomics may become pathological; use capacity policies or two-phase reductions.

### Stage B: exclusive scan

Input:

```text
counts[K]
```

Output:

```text
offsets[K + 1]
```

For small to moderate K, this can be handled by a single block scan. For large K, use hierarchical scan.

### Stage C: local ranks

Input:

```text
routes[N]
```

Output:

```text
local_rank[N]
```

Naive method:

```text
rank[i] = atomic_add(cursor[routes[i]], 1)
```

Then:

```text
slot[i] = offsets[routes[i]] + rank[i]
```

Potential improvement:

- block-level local rank;
- warp-level rank for repeated routes;
- route sorting or radix partition for high-cardinality routes;
- fixed-capacity writes for bounded MoE-style dispatch.

### Stage D: fused pack

Input:

```text
x[N, d], routes[N], offsets[K+1], local_rank[N]
```

Output:

```text
x_packed[N, d], perm_or_inv[N]
```

Instead of materializing `slot` separately, compute and write:

```text
x_packed[offsets[r] + rank] = x[i]
```

Also write inverse map if unpack is needed.

## 3. Fusion opportunities

### Router + histogram

If the router produces route ids, fuse route selection with histogram counting.

### Pack + payload

For small expert operations, directly write into expert tiles and compute locally.

### Payload + unpack

If the next layer can consume packed layout, avoid unpacking. Carry the schedule forward.

### Schedule reuse

If one schedule feeds several payload operations, avoid rebuilding:

```text
schedule -> pack -> payload_1 -> payload_2 -> ... -> optional unpack
```

## 4. API preservation

The Triton backend must return the same public schedule fields:

```text
counts
offsets
perm or inverse-equivalent mapping
```

If a backend does not naturally produce `perm`, it may expose `slot` internally and adapt `pack/unpack` to satisfy tests. The public schedule contract must remain stable.

## 5. Performance risks

1. Atomic contention under route collapse.
2. Sorting may beat histogram for large K or skewed distributions.
3. Pack/unpack overhead may dominate small payloads.
4. Dynamic shapes may interfere with compiler specialization.
5. Carrying schedule metadata may increase memory pressure.
6. Unpack may destroy the locality gained by packing unless later layers can consume packed layout.

## 6. Development ladder

1. Keep PyTorch sort backend as oracle.
2. Add backend registry and capability metadata.
3. Implement CPU reference histogram-scan-rank backend.
4. Implement Triton histogram for small K.
5. Implement Triton scan for small-to-medium K.
6. Implement Triton local-rank + fused pack.
7. Compare against `torch_sort`.
8. Add no-unpack benchmark path.
9. Add grouped GEMM payload.
10. Add CUDA/CUB backend only if Triton is insufficient.

## 7. Success criteria

The Triton backend is successful if:

1. it matches `torch_sort` semantics under equivalence tests;
2. it beats `torch_sort` for large enough `N`, `K`, and payload reuse;
3. it improves end-to-end routed layer time, not merely schedule time;
4. it exposes failure regimes clearly: skew, tiny batches, near-unique routes, and low payload intensity.
