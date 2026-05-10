from __future__ import annotations

import jax.numpy as jnp

from .schedule import JaxRoutingSchedule


def pack(x: jnp.ndarray, schedule: JaxRoutingSchedule, *, dim: int = 0) -> jnp.ndarray:
    dim = dim % x.ndim
    if x.shape[dim] != schedule.n_items:
        raise ValueError(
            f"x.shape[{dim}]={x.shape[dim]} does not match schedule.n_items={schedule.n_items}"
        )
    return jnp.take(x, schedule.perm, axis=dim)


def unpack(
    x_packed: jnp.ndarray, schedule: JaxRoutingSchedule, *, dim: int = 0
) -> jnp.ndarray:
    dim = dim % x_packed.ndim
    if x_packed.shape[dim] != schedule.n_items:
        raise ValueError(
            f"x_packed.shape[{dim}]={x_packed.shape[dim]} does not match "
            f"schedule.n_items={schedule.n_items}"
        )
    return jnp.take(x_packed, schedule.inv_perm, axis=dim)
