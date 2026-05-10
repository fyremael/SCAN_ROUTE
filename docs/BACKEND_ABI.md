# BACKEND_ABI.md — Framework-Neutral Routing Schedule Contract

## 1. Purpose

The schedule ABI defines what every backend must produce, regardless of whether it is implemented in PyTorch, JAX/XLA, Triton, CUDA/CUB, or a later compiler target.

The ABI exists to keep model code stable while backend implementations evolve.

## 2. Required fields

A schedule over `N` items and `K` destinations must expose:

```text
routes:        int[N]
num_bins:      int
counts:        int[K]
offsets:       int[K + 1]
perm:          int[N]
inv_perm:      int[N]
sorted_routes: int[N]
backend:       str
```

The public semantics are:

```text
x_packed = x[perm]
x_original = x_packed[inv_perm]
```

and for each bin `k`:

```text
x_packed[offsets[k]:offsets[k+1]]
```

contains precisely the items whose route is `k`.

## 3. Backend-stability rule

Backends may differ in intra-segment order.

A stable backend preserves the original item order within each destination group. An unstable backend may reorder items within a destination group, but it must still provide a correct `inv_perm` if `unpack` is supported.

Every backend must declare:

```text
stable_segments: true | false
supports_unpack: true | false
supports_no_unpack: true | false
```

v0.1 stores only `backend` in the dataclass, but these capability flags are part of the forward ABI.

## 4. Equivalence tests

Two schedules are equivalent if:

```text
counts_a == counts_b
offsets_a == offsets_b
```

and for every bin `k`, the set of original source indices in the slice is identical:

```text
set(perm_a[offsets[k]:offsets[k+1]]) == set(perm_b[offsets[k]:offsets[k+1]])
```

If both backends declare stable segments, exact `perm` equality is expected.

## 5. Shape policy

The ABI supports two shape regimes.

### Dynamic-length schedule

The number of routed items is exactly `N`. This is natural for PyTorch and Triton.

```text
packed shape: [N, ...]
```

### Fixed-capacity schedule

Each bin receives a fixed or bounded capacity. This is natural for JAX/XLA and static-shape compilation.

```text
packed shape: [K, capacity, ...]
mask shape:   [K, capacity]
```

A fixed-capacity backend must define an overflow policy:

```text
drop
overflow_bucket
secondary_route
error
```

v0.1 implements only the dynamic-length schedule.

## 6. Slot-map extension

Some production backends may prefer to expose a slot map rather than a stable `perm`.

Optional future fields:

```text
slot:      int[N]      # slot[i] is packed position for original item i
src_for_slot: int[N]   # inverse of slot when needed
mask:      bool[...]   # fixed-capacity validity mask
capacity:  int | None
```

The current PyTorch implementation materializes `perm` and `inv_perm`. Triton may compute slot and fused pack without first materializing full `perm`, but it must adapt back to the public semantics for tests.

## 7. Autograd expectation

The schedule is treated as discrete control metadata. Gradients flow through payload tensors, not through route ids.

Expected differentiable path:

```text
x -> pack(x, schedule) -> payload -> unpack(..., schedule)
```

Non-differentiable path:

```text
router logits -> argmax/topk route ids -> schedule
```

Differentiable routers should use auxiliary losses or relaxed routing upstream; the schedule ABI does not attempt to differentiate through discrete routing decisions.
