from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class JaxRoutingSchedule:
    routes: jnp.ndarray
    num_bins: int
    counts: jnp.ndarray
    offsets: jnp.ndarray
    perm: jnp.ndarray
    inv_perm: jnp.ndarray
    sorted_routes: jnp.ndarray
    backend: str = "jax_scan"

    @property
    def n_items(self) -> int:
        return int(self.routes.size)


@dataclass(frozen=True)
class JaxFixedCapacitySchedule:
    routes: jnp.ndarray
    num_bins: int
    capacity: int
    counts: jnp.ndarray
    src_for_slot: jnp.ndarray
    mask: jnp.ndarray
    overflow_count: int
    overflow_policy: str = "error"
    backend: str = "jax_scan"

    @property
    def n_items(self) -> int:
        return int(self.routes.size)


def _validate_routes(routes: jnp.ndarray, num_bins: Optional[int]) -> int:
    if routes.ndim != 1:
        raise ValueError(f"routes must be 1D, got shape {tuple(routes.shape)}")
    if not jnp.issubdtype(routes.dtype, jnp.integer):
        raise TypeError(f"routes must be an integer tensor, got dtype={routes.dtype}")

    n = int(routes.size)
    if n == 0:
        if num_bins is None:
            raise ValueError("num_bins must be supplied when routes is empty")
        if num_bins < 0:
            raise ValueError("num_bins must be non-negative")
        return int(num_bins)

    min_route = int(jnp.min(routes).item())
    if min_route < 0:
        raise ValueError("routes must be non-negative")
    max_route = int(jnp.max(routes).item())
    inferred = max_route + 1 if num_bins is None else int(num_bins)
    if inferred <= max_route:
        raise ValueError(
            f"num_bins={inferred} must be greater than max route id {max_route}"
        )
    return inferred


def build_schedule(
    routes: jnp.ndarray,
    num_bins: Optional[int] = None,
    *,
    stable: bool = True,
) -> JaxRoutingSchedule:
    routes_i32 = routes.astype(jnp.int32)
    k = _validate_routes(routes_i32, num_bins)

    n = int(routes_i32.size)
    if n == 0:
        empty = jnp.empty((0,), dtype=jnp.int32)
        counts = jnp.zeros((k,), dtype=jnp.int32)
        offsets = jnp.zeros((k + 1,), dtype=jnp.int32)
        return JaxRoutingSchedule(
            routes=routes_i32,
            num_bins=k,
            counts=counts,
            offsets=offsets,
            perm=empty,
            inv_perm=empty,
            sorted_routes=empty,
        )

    counts = jnp.bincount(routes_i32, length=k).astype(jnp.int32)
    offsets = jnp.concatenate(
        [jnp.array([0], dtype=jnp.int32), jnp.cumsum(counts, dtype=jnp.int32)]
    )
    perm = jnp.argsort(routes_i32, stable=stable)
    inv_perm = jnp.empty_like(perm).at[perm].set(jnp.arange(n, dtype=jnp.int32))
    sorted_routes = routes_i32[perm]

    return JaxRoutingSchedule(
        routes=routes_i32,
        num_bins=k,
        counts=counts,
        offsets=offsets,
        perm=perm,
        inv_perm=inv_perm,
        sorted_routes=sorted_routes,
    )


def build_capacity_schedule(
    routes: jnp.ndarray,
    *,
    num_bins: int,
    capacity: int,
    overflow_policy: str = "error",
) -> JaxFixedCapacitySchedule:
    if capacity <= 0:
        raise ValueError(f"capacity must be positive, got {capacity}")
    if overflow_policy != "error":
        raise NotImplementedError(
            "Only overflow_policy='error' is implemented in the prototype"
        )

    routes_np = np.asarray(routes, dtype=np.int32)
    if routes_np.ndim != 1:
        raise ValueError(f"routes must be 1D, got shape {tuple(routes_np.shape)}")
    if routes_np.size and routes_np.min() < 0:
        raise ValueError("routes must be non-negative")
    if routes_np.size and routes_np.max() >= num_bins:
        raise ValueError("num_bins must be greater than max route id")

    counts_np = np.bincount(routes_np, minlength=num_bins).astype(np.int32)
    overflow = int(np.maximum(counts_np - capacity, 0).sum())
    if overflow > 0:
        raise ValueError(
            f"Fixed-capacity overflow with policy='error': overflow_count={overflow}"
        )

    src_for_slot = np.full((num_bins, capacity), -1, dtype=np.int32)
    next_rank = np.zeros((num_bins,), dtype=np.int32)
    for src, route in enumerate(routes_np):
        rank = int(next_rank[route])
        next_rank[route] += 1
        src_for_slot[route, rank] = src

    mask = src_for_slot >= 0
    return JaxFixedCapacitySchedule(
        routes=jnp.asarray(routes_np),
        num_bins=num_bins,
        capacity=capacity,
        counts=jnp.asarray(counts_np),
        src_for_slot=jnp.asarray(src_for_slot),
        mask=jnp.asarray(mask),
        overflow_count=overflow,
        overflow_policy=overflow_policy,
    )


def pack_fixed_capacity(
    x: jnp.ndarray,
    schedule: JaxFixedCapacitySchedule,
    *,
    dim: int = 0,
    fill_value: float = 0.0,
) -> jnp.ndarray:
    dim = dim % x.ndim
    if x.shape[dim] != schedule.n_items:
        raise ValueError(
            f"x.shape[{dim}]={x.shape[dim]} does not match schedule.n_items={schedule.n_items}"
        )

    x_np = np.asarray(jnp.moveaxis(x, dim, 0))
    src_for_slot = np.asarray(schedule.src_for_slot)
    out_shape = (schedule.num_bins, schedule.capacity) + x_np.shape[1:]
    out_np = np.full(out_shape, fill_value, dtype=x_np.dtype)

    for bin_id in range(schedule.num_bins):
        for slot_id in range(schedule.capacity):
            src = int(src_for_slot[bin_id, slot_id])
            if src >= 0:
                out_np[bin_id, slot_id] = x_np[src]

    return jnp.asarray(out_np)


def unpack_fixed_capacity(
    packed: jnp.ndarray,
    schedule: JaxFixedCapacitySchedule,
    *,
    dim: int = 0,
) -> jnp.ndarray:
    expected_prefix = (schedule.num_bins, schedule.capacity)
    if packed.shape[:2] != expected_prefix:
        raise ValueError(
            f"packed shape prefix {packed.shape[:2]} does not match {expected_prefix}"
        )

    packed_np = np.asarray(packed)
    src_for_slot = np.asarray(schedule.src_for_slot)
    out_shape = (schedule.n_items,) + packed_np.shape[2:]
    out_np = np.empty(out_shape, dtype=packed_np.dtype)

    for bin_id in range(schedule.num_bins):
        for slot_id in range(schedule.capacity):
            src = int(src_for_slot[bin_id, slot_id])
            if src >= 0:
                out_np[src] = packed_np[bin_id, slot_id]

    out = jnp.asarray(out_np)
    return jnp.moveaxis(out, 0, dim)
