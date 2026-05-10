# METRICS.md — Scan-Compiled Routing v0.1

## 1. Correctness metrics

### Pack/unpack identity

```text
err = ||unpack(pack(X)) - X||∞
```

Should be zero for exact dtypes and numerically negligible for floating-point tensors.

### Segment consistency

For each bin `k`:

```text
routes[perm[offsets[k]:offsets[k+1]]] == k
```

Must be true.

### Cross-backend schedule equivalence

Given the same route vector, backends must agree on:

```text
counts
offsets
sorted_routes multiset per segment
pack/unpack semantics
```

If intra-segment order is not stable, exact `perm` equality is not required. Segment membership and restoration correctness are required.

## 2. Routing metrics

### Load counts

```text
counts[k] = number of items routed to bin k
```

### Max load

```text
max_load = max_k counts[k]
```

### Mean load

```text
mean_load = N / K
```

### Imbalance ratio

```text
imbalance = max_load / mean_load
```

A value near 1 means balanced routing. Large values indicate collapse or skew.

### Empty-bin fraction

```text
empty_fraction = |{k : counts[k] = 0}| / K
```

### Route entropy

Let:

```text
p_k = counts[k] / N
```

Then:

```text
H = -∑_k p_k log(p_k)
H_norm = H / log(K)
```

Low normalized entropy indicates collapsed routing.

## 3. Locality metrics

### Contiguity after packing

Destination-major packing should produce perfectly contiguous destination slices by construction.

### Reuse factor

```text
reuse_factor = number of payload ops using the same schedule
```

Higher reuse amortizes schedule construction.

### Packed payload ratio

```text
payload_time / (schedule_time + pack_time + unpack_time)
```

If this is small, routing overhead dominates.

### No-unpack benefit

```text
no_unpack_speedup = routed_with_unpack_time / routed_no_unpack_time
```

No-unpack mode is valuable when downstream operators can remain in transported coordinates.

## 4. Performance metrics

### Schedule time

Time to construct counts, offsets, permutation or slot map, and inverse mapping.

### Pack time

Time to gather source tensor into packed layout.

### Payload time

Time spent in destination-wise computation.

### Unpack time

Time to restore original order.

### End-to-end routed time

```text
schedule + pack + payload + unpack
```

### Routed packed-chain time

```text
schedule + pack + payload_1 + payload_2 + ... + optional_unpack
```

### Speedup over baseline

```text
baseline_time / routed_time
```

## 5. Backend-specific metrics

### PyTorch compile behavior

For `torch.compile` experiments, record:

```text
compile_count
graph_break_count
shape_guard_failures
recompile_count
```

### JAX/XLA compile behavior

For JAX experiments, record:

```text
jit_compile_time
executable_cache_hits
static_shape_policy
masked_capacity_utilization
```

### Triton kernel metrics

For Triton experiments, record:

```text
histogram_time
scan_time
rank_time
fused_pack_time
atomic_contention_proxy
achieved_bandwidth
```

### CUDA/CUB primitive metrics

For CUDA/CUB experiments, record:

```text
cub_scan_time
cub_sort_time
cub_select_time
temporary_storage_bytes
```

## 6. Neural diagnostics

### Router collapse

Monitor:

```text
route_entropy_norm
empty_bin_fraction
imbalance_ratio
```

### Expert starvation

A bin/expert is starved when:

```text
counts[k] < minimum_viable_batch
```

### Transport overhead

Monitor:

```text
(schedule_time + pack_time + unpack_time) / total_layer_time
```

### Reaction dominance

Monitor:

```text
payload_time / total_layer_time
```

Routing is worthwhile when reaction dominates transport.

### Schedule amortization

Monitor:

```text
schedule_time / (number_of_payload_ops_reusing_schedule)
```

The routing plan becomes more valuable when one schedule feeds several payload operations.
