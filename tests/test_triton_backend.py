import pytest
import torch

from scanroute import build_schedule, pack, unpack
from scanroute_triton import TRITON_AVAILABLE
from scanroute_triton.histogram import compare_histogram_timings, histogram_counts
from scanroute_triton.pack import pack_with_slots, slot_ids, unpack_with_slots
from scanroute_triton.rank import local_ranks
from scanroute_triton.route_maps import build_route_maps
from scanroute_triton.scan import exclusive_scan


def test_histogram_matches_oracle():
    routes = torch.tensor([0, 2, 1, 2, 0, 2], dtype=torch.long)
    counts, impl = histogram_counts(routes, 3, prefer_triton=True)
    oracle = torch.bincount(routes, minlength=3).to(torch.long)
    assert torch.equal(counts, oracle)
    assert impl in {"torch_fallback", "torch_fallback_runtime", "triton_kernel"}


def test_histogram_timing_snapshot_fields():
    routes = torch.randint(0, 8, (128,), dtype=torch.long)
    report = compare_histogram_timings(
        routes, 8, device=torch.device("cpu"), iters=2, warmup=1
    )
    assert report["histogram_backend"] in {
        "torch_fallback",
        "torch_fallback_runtime",
        "triton_kernel",
    }
    assert report["histogram_backend_ms"] >= 0.0
    assert report["histogram_oracle_ms"] >= 0.0
    assert report["histogram_correct"] in {0.0, 1.0}


def test_triton_schedule_equivalence_to_torch_oracle():
    routes = torch.tensor([2, 1, 2, 0, 1, 1, 0, 2, 0], dtype=torch.long)
    s_torch = build_schedule(routes, num_bins=3, backend="torch_sort")
    s_triton = build_schedule(routes, num_bins=3, backend="triton_scan")

    assert torch.equal(s_triton.counts, s_torch.counts)
    assert torch.equal(s_triton.offsets, s_torch.offsets)
    for k in range(3):
        sl = s_triton.slice_for(k)
        lhs = torch.sort(s_triton.perm[sl]).values
        rhs = torch.sort(s_torch.perm[sl]).values
        assert torch.equal(lhs, rhs)


def test_slot_pack_roundtrip_matches_schedule_ops():
    x = torch.randn(16, 5)
    routes = torch.randint(0, 4, (16,), dtype=torch.long)
    sched = build_schedule(routes, num_bins=4, backend="triton_scan")
    rank = local_ranks(routes, 4)
    slot = slot_ids(routes, sched.offsets, rank)
    x_packed = pack_with_slots(x, slot)
    x_unpacked = unpack_with_slots(x_packed, slot)
    assert torch.allclose(x, x_unpacked)
    assert torch.allclose(x_packed, pack(x, sched))
    assert torch.allclose(unpack(x_packed, sched), x)


def test_fused_route_maps_equivalence():
    routes = torch.randint(0, 8, (1024,), dtype=torch.long)
    counts = torch.bincount(routes, minlength=8).to(torch.long)
    offsets = exclusive_scan(counts)

    perm, inv, impl = build_route_maps(
        routes, offsets, 8, prefer_triton=True, validate=True
    )
    assert impl in {
        "triton_split_map",
        "triton_fused_slot_perm",
        "torch_fallback",
        "torch_fallback_runtime",
    }
    assert perm.shape == routes.shape
    assert inv.shape == routes.shape
    assert torch.equal(torch.sort(perm).values, torch.arange(routes.numel(), dtype=torch.long))
    assert torch.equal(torch.sort(inv).values, torch.arange(routes.numel(), dtype=torch.long))


@pytest.mark.skipif(not TRITON_AVAILABLE, reason="Triton not installed")
def test_triton_available_flag_when_installed():
    assert TRITON_AVAILABLE is True
