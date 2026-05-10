# SPEC.md — Scan-Compiled Routing v0.1

## 1. Purpose

This project provides a minimal, testable abstraction for converting irregular indexing into GPU-friendlier scheduled transport. The core idea is to separate **routing schedule construction** from **payload computation**, then allow multiple backend implementations to satisfy one stable schedule ABI.

The intended use cases are dynamic neural architectures: MoE dispatch, sparse attention, ragged sequence processing, token pruning, retrieval-like local memory, graph neighborhoods, and tuple-space routing.

## 2. Core thesis

Irregular indexing should be treated as transport, not as raw random access.

A routing layer should expose:

```text
item i -> destination r_i
```

but internally execute:

```text
routes -> counts -> offsets -> packed order -> block compute -> inverse map
```

This gives the runtime an opportunity to replace random gather/scatter with contiguous blocks, grouped GEMMs, segmented reductions, or block-sparse kernels.

The v0.1 architectural refinement is:

```text
PyTorch is the reference surface, not the performance endpoint.
```

The framework contract must be stable enough that PyTorch, JAX/XLA, Triton, and CUDA/CUB can all implement the same schedule semantics.

## 3. Non-goals

v0.1 does not claim to eliminate memory-bound behavior.

v0.1 does not implement a production Triton, JAX, or CUDA backend.

v0.1 does not solve arbitrary pointer chasing. If the indexing process is recursively data-dependent and non-associative, scan does not remove the sequential dependency.

v0.1 does not require all downstream computation to return to original order. A no-unpack path is explicitly part of the design space.

## 4. v0.1 scope

v0.1 provides:

1. A `RoutingSchedule` dataclass.
2. A stable schedule ABI expressed in tensor fields: `routes`, `counts`, `offsets`, `perm`, `inv_perm`, and `sorted_routes`.
3. A sort-backed PyTorch schedule builder named `torch_sort`.
4. Compatibility alias `sort -> torch_sort`.
5. `pack` and `unpack` operators.
6. Route statistics and imbalance metrics.
7. A reference segmented-apply helper.
8. Backend registry skeleton and explicit planned backend names.
9. Examples and tests.
10. Production backend plans for JAX and Triton.

## 5. Mathematical abstraction

Let

```text
X ∈ R^{N × d}
r ∈ {0, ..., K-1}^N
```

where `r_i` is the destination of item `i`.

Define:

```text
c_k = |{i : r_i = k}|
o_k = ∑_{j < k} c_j
```

The packed position of item `i` is:

```text
slot(i) = o_{r_i} + rank(i within destination r_i)
```

A schedule consists of:

```text
counts  c ∈ N^K
offsets o ∈ N^{K+1}
perm    ∈ {0,...,N-1}^N
inv     ∈ {0,...,N-1}^N
```

where:

```text
X_packed[t] = X[perm[t]]
X_original[i] = X_packed[inv[i]]
```

The schedule is backend-neutral. Backends may construct it by sort, histogram+scan, segmented rank, radix partition, or compiler-native segment primitives, but the public semantics are identical.

## 6. API contract

### `build_schedule(routes, num_bins=None, backend="torch_sort")`

Input:

- `routes`: one-dimensional integer tensor of shape `[N]`.
- `num_bins`: optional positive integer. If omitted, inferred as `max(routes)+1`.
- `backend`: schedule backend. v0.1 implements `"torch_sort"` and accepts alias `"sort"`.

Planned backend names:

- `"jax_scan"` for JAX/XLA scan and segment experiments.
- `"triton_scan"` for production Triton kernels.
- `"cuda_cub"` for optional CUB-backed primitives.

Output:

- `RoutingSchedule`.

Contract:

- `routes` must be non-negative integer values.
- `num_bins` must be larger than `max(routes)`.
- `perm` orders items by destination.
- `offsets[k] : offsets[k+1]` gives the packed slice for destination `k`.
- `inv_perm` restores original item order after packed computation.
- `backend` records the normalized backend name.

### `pack(x, schedule, dim=0)`

Input:

- tensor `x` whose `dim` dimension has length `N`.

Output:

- tensor with the same shape as `x`, packed according to `schedule.perm`.

### `unpack(x_packed, schedule, dim=0)`

Input:

- packed tensor whose `dim` dimension has length `N`.

Output:

- tensor restored to original item order.

### No-unpack mode

If the next operator can consume destination-major layout, `unpack` should be skipped. The schedule then becomes part of the layer state carried forward through subsequent packed operators.

## 7. Backend ladder

### Backend A: `torch_sort`

Reliable, simple, portable.

```text
perm = argsort(routes)
packed = x[perm]
```

Best for correctness, prototyping, moderate sizes, repeated schedules, and integration with existing PyTorch model code.

### Backend B: `jax_scan`

Algebraic and compiler-visible.

```text
counts = segment_sum(ones, routes)
offsets = associative_scan_or_cumsum(counts)
slot = offsets[routes] + local_rank(routes)
```

Best for testing scan-theoretic formulations, XLA compilation, TPU/GPU experiments, and fixed-shape masked-capacity routing.

Constraint: JAX prefers static or compiler-visible structure. Variable ragged allocation should be represented with fixed capacity, masking, segment ids, or bounded overflow policies.

### Backend C: `triton_scan`

Near-term production target.

```text
routes -> histogram -> exclusive scan -> local ranks -> fused pack
```

Best for high-throughput GPU routing when PyTorch sort overhead dominates and the routing pattern is large enough to amortize custom kernels.

### Backend D: `cuda_cub`

Last-mile primitive backend.

Use CUB-style scan, radix sort, reduction, and histogram primitives if measurements show Triton is insufficient or if production constraints demand maximum control.

### Backend E: grouped GEMM / block-sparse payload

Payload backend, not schedule backend.

Once packed, execute destination-specific operations using grouped GEMM, block-sparse kernels, or segmented reductions.

## 8. Expected performance regimes

The method helps when:

- destination groups have sufficient size;
- payload compute per item is large enough to amortize packing cost;
- routes are reused across several operations;
- repeated indices can be grouped;
- downstream compute can exploit contiguous slices;
- no-unpack layout can be carried across multiple layer operations;
- route capacity policies avoid pathological collapse.

The method may hurt when:

- `N` is tiny;
- payload compute is trivial;
- routes are nearly unique;
- schedule is rebuilt every micro-op;
- sorting or histogramming dominates runtime;
- unpacking destroys any locality gained by packing;
- route distributions are highly skewed and atomics contend heavily.

## 9. Design principle

The routing schedule is a first-class object.

It should be built once, measured, logged, reused when possible, and passed explicitly through the model. This avoids hiding expensive random access behind innocent-looking tensor indexing.

## 10. Framework-neutral ABI principle

The schedule ABI is the product. Frameworks are implementation details.

The public contract must be expressible in ordinary tensor fields, serializable in tests, and comparable across implementations. A JAX schedule and a PyTorch schedule built from the same route vector must agree on:

```text
counts
offsets
sorted_routes
segment validity
pack/unpack semantics
```

Exact `perm` order inside a segment may differ if backend stability differs, but the backend must document whether intra-segment order is stable.

## 11. Relationship to transport/reaction language

Routing is transport. Payload computation is reaction.

A neural layer of this form can be written as:

```text
Y = Unpack( Reaction_k( Pack_k(X) ) )
```

where each destination `k` owns a contiguous transported slice. This makes dynamic neural computation legible as scheduled transport followed by local reaction.

In no-unpack mode, this becomes:

```text
Y_packed = Reaction_k( Pack_k(X) )
```

and later layers operate directly in transported coordinates.
