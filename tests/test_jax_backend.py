import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from scanroute import build_schedule as build_schedule_torch
from scanroute_jax import (
    build_capacity_schedule,
    build_schedule as build_schedule_jax,
    pack as pack_jax,
    pack_fixed_capacity,
    unpack as unpack_jax,
    unpack_fixed_capacity,
)


def test_jax_dynamic_schedule_matches_torch_oracle():
    routes_t = torch.tensor([2, 1, 2, 0, 1, 1, 0], dtype=torch.long)
    routes_j = jnp.asarray(np.array(routes_t.tolist(), dtype=np.int64))

    s_t = build_schedule_torch(routes_t, num_bins=3, backend="torch_sort")
    s_j = build_schedule_jax(routes_j, num_bins=3, stable=True)

    assert np.array_equal(np.asarray(s_j.counts), s_t.counts.cpu().numpy())
    assert np.array_equal(np.asarray(s_j.offsets), s_t.offsets.cpu().numpy())
    assert np.array_equal(np.asarray(s_j.sorted_routes), s_t.sorted_routes.cpu().numpy())


def test_jax_pack_unpack_identity():
    routes = jnp.asarray(np.array([0, 2, 1, 2, 0], dtype=np.int64))
    x = jnp.asarray(np.random.randn(5, 4).astype(np.float32))
    sched = build_schedule_jax(routes, num_bins=3)
    x2 = unpack_jax(pack_jax(x, sched), sched)
    assert np.allclose(np.asarray(x), np.asarray(x2))


def test_jax_fixed_capacity_success():
    routes = jnp.asarray(np.array([0, 1, 1, 0], dtype=np.int64))
    x = jnp.asarray(np.random.randn(4, 3).astype(np.float32))
    sched = build_capacity_schedule(routes, num_bins=2, capacity=2, overflow_policy="error")
    packed = pack_fixed_capacity(x, sched)
    restored = unpack_fixed_capacity(packed, sched)
    assert packed.shape == (2, 2, 3)
    assert np.all(np.asarray(sched.mask))
    assert np.allclose(np.asarray(x), np.asarray(restored))


def test_jax_fixed_capacity_overflow_error():
    routes = jnp.asarray(np.array([0, 0, 0], dtype=np.int64))
    with pytest.raises(ValueError, match="overflow_count=1"):
        build_capacity_schedule(routes, num_bins=1, capacity=2, overflow_policy="error")
