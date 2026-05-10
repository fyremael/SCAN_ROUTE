# Scheduled Transport for GPU-Friendly Irregular Indexing

## Abstract

Irregular indexing is often presented as a memory-access nuisance. This note reframes it as a transport problem. Given data-dependent routes from items to destinations, the runtime should first compile a transport schedule and then execute payload computation over contiguous destination-major blocks. Parallel scan enters as the primitive that converts destination counts into offsets, allowing irregular routing to become structured packing.

## Definition 1 — Route map

Let `N` items be assigned to `K` destinations by a route map

```text
r : {0,...,N-1} -> {0,...,K-1}.
```

The route map is data-dependent when `r_i` is computed from the item or model state.

## Definition 2 — Transport schedule

A transport schedule for `r` is the tuple

```text
S(r) = (counts, offsets, perm, inv_perm)
```

where `counts[k]` is the number of items assigned to destination `k`, `offsets` are the exclusive prefix sums of `counts`, and `perm` orders items by destination.

## Proposition 1 — Destination-major packing

Given a valid schedule, the packed tensor

```text
X_packed[t] = X[perm[t]]
```

contains all items for destination `k` in the contiguous interval

```text
[offsets[k], offsets[k+1]).
```

This follows immediately from the construction of `perm` as a destination-major ordering and `offsets` as cumulative destination counts.

## Proposition 2 — Scan sufficiency for offsets

If destination counts are known, destination base addresses are given by an exclusive prefix scan:

```text
offsets[k] = sum_{j < k} counts[j].
```

Thus the problem of assigning destination-major base addresses is parallel-prefix computable.

## Practical corollary

The expensive part of dynamic indexing should be made explicit. One should measure schedule construction, packing, payload compute, and unpacking separately. Routing is worthwhile when contiguous payload compute or schedule reuse amortizes the transport cost.

## Design slogan

Indexing is random access. Scheduled routing is transport.
