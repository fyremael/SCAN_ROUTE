import warnings
from pathlib import Path

import pytest
import torch

from scanroute import (
    BACKEND_ALIASES,
    IMPLEMENTED_BACKENDS,
    PLANNED_BACKENDS,
    ROUTE_DISTRIBUTIONS,
    available_route_distributions,
    build_schedule,
    generate_routes,
    get_backend_capabilities,
    grouped_linear,
    list_backends,
    normalize_backend,
    pack,
    route_stats,
    segment_slices,
    unpack,
)
from scanroute.bench import append_benchmark_csv, benchmark, format_benchmark_report


def devices():
    out = ["cpu"]
    if torch.cuda.is_available():
        out.append("cuda")
    return out


@pytest.mark.parametrize("device", devices())
def test_pack_unpack_identity(device):
    x = torch.randn(1024, 16, device=device)
    routes = torch.randint(0, 8, (1024,), device=device)
    sched = build_schedule(routes, num_bins=8, backend="torch_sort")

    x2 = unpack(pack(x, sched), sched)
    assert torch.allclose(x, x2)
    assert sched.backend == "torch_sort"


@pytest.mark.parametrize("device", devices())
def test_triton_scan_pack_unpack_identity(device):
    x = torch.randn(512, 8, device=device)
    routes = torch.randint(0, 6, (512,), device=device)
    sched = build_schedule(routes, num_bins=6, backend="triton_scan")
    x2 = unpack(pack(x, sched), sched)
    assert torch.allclose(x, x2)


@pytest.mark.parametrize("device", devices())
def test_empty_bins(device):
    x = torch.randn(10, 4, device=device)
    routes = torch.zeros(10, dtype=torch.long, device=device)
    sched = build_schedule(routes, num_bins=8)

    assert sched.counts[0].item() == 10
    assert sched.counts[1:].sum().item() == 0
    assert sched.offsets[-1].item() == 10

    x2 = unpack(pack(x, sched), sched)
    assert torch.allclose(x, x2)


@pytest.mark.parametrize("backend", ["torch_sort", "triton_scan"])
def test_segments_are_destination_major(backend):
    routes = torch.tensor([2, 1, 2, 0, 1, 1, 0])
    sched = build_schedule(routes, num_bins=3, backend=backend)
    for k in range(3):
        sl = sched.slice_for(k)
        chunk_routes = sched.sorted_routes[sl]
        assert bool((chunk_routes == k).all())


def test_backend_aliases_normalize():
    assert normalize_backend("sort") == "torch_sort"
    assert normalize_backend("torch") == "torch_sort"
    assert normalize_backend("torch_sort") == "torch_sort"
    assert BACKEND_ALIASES["triton"] == "triton_scan"


@pytest.mark.parametrize("backend", sorted(PLANNED_BACKENDS))
def test_planned_backends_fail_clearly(backend):
    routes = torch.tensor([0, 1, 2])
    with pytest.raises(NotImplementedError, match=backend):
        build_schedule(routes, num_bins=3, backend=backend)


def test_implemented_backend_registry():
    assert "torch_sort" in IMPLEMENTED_BACKENDS
    assert "triton_scan" in IMPLEMENTED_BACKENDS


def test_backend_capabilities_api():
    caps = get_backend_capabilities("torch_sort")
    assert caps.implemented is True
    assert caps.shape_policy == "dynamic"
    listed = list_backends()
    assert "cuda_cub" in listed
    assert listed["cuda_cub"].implemented is False


def test_negative_routes_error():
    routes = torch.tensor([0, 1, -1])
    with pytest.raises(ValueError):
        build_schedule(routes)


def test_num_bins_too_small_error():
    routes = torch.tensor([0, 1, 2])
    with pytest.raises(ValueError):
        build_schedule(routes, num_bins=2)


def test_multidim_pack_dim_1():
    x = torch.randn(3, 10, 5)
    routes = torch.randint(0, 4, (10,))
    sched = build_schedule(routes, num_bins=4)
    x2 = unpack(pack(x, sched, dim=1), sched, dim=1)
    assert torch.allclose(x, x2)


def test_stats():
    routes = torch.tensor([0, 0, 1, 3])
    sched = build_schedule(routes, num_bins=4)
    stats = route_stats(sched)
    assert stats["n_items"] == 4.0
    assert stats["num_bins"] == 4.0
    assert stats["max_load"] == 2.0
    assert stats["empty_bin_fraction"] == 0.25


def test_grouped_linear_reference():
    x = torch.randn(32, 12)
    routes = torch.randint(0, 4, (32,))
    sched = build_schedule(routes, num_bins=4)
    x_packed = pack(x, sched)
    weights = torch.randn(4, 12, 7)
    y = grouped_linear(x_packed, sched, weights)

    y_ref = torch.empty(32, 7)
    for bin_id, sl in segment_slices(sched):
        if sl.stop - sl.start == 0:
            continue
        y_ref[sl] = x_packed[sl] @ weights[bin_id]
    assert torch.allclose(y, y_ref)


def test_route_distributions_generate_valid_ids():
    assert tuple(ROUTE_DISTRIBUTIONS) == available_route_distributions()
    for dist in ROUTE_DISTRIBUTIONS:
        routes = generate_routes(256, 16, dist=dist, device="cpu")
        assert routes.shape == (256,)
        assert routes.dtype == torch.long
        assert int(routes.min().item()) >= 0
        assert int(routes.max().item()) < 16


def test_benchmark_reports_spec_metrics():
    results = benchmark(
        n=256,
        d=16,
        k=8,
        payload_repeats=3,
        device="cpu",
        dtype="float32",
        iters=2,
        warmup=1,
        route_dist="zipf",
    )
    assert results["backend"] == "torch_sort"
    assert results["device"] == "cpu"
    assert results["selected_mode"] == "with_unpack"
    assert results["payload_repeats"] == 3.0
    assert results["route_dist"] == "zipf"
    assert results["schedule_amortized_ms"] >= 0.0
    assert results["transport_overhead_ms"] >= 0.0
    assert results["routed_with_unpack_ms"] >= results["unpack_ms"]
    assert results["routed_no_unpack_ms"] >= 0.0
    assert results["packed_chain_with_unpack_ms"] >= 0.0
    assert results["packed_chain_no_unpack_ms"] >= 0.0
    assert results["speedup_vs_dense"] >= 0.0
    assert results["no_unpack_speedup"] >= 0.0
    assert results["packed_chain_no_unpack_speedup"] >= 0.0
    assert results["packed_payload_ratio"] >= 0.0
    assert results["transport_overhead_fraction"] >= 0.0
    assert results["histogram_backend"] in {
        "torch_fallback",
        "torch_fallback_runtime",
        "triton_kernel",
        "unavailable",
    }
    assert isinstance(results["schedule_counts_impl"], str)
    assert isinstance(results["schedule_map_impl"], str)
    assert results["triton_runtime_ok"] in {0.0, 1.0}
    assert isinstance(results["triton_last_failure"], str)


def test_benchmark_collapsed_distribution_records_noise_fraction():
    results = benchmark(
        n=128,
        d=16,
        k=8,
        payload_repeats=1,
        device="cpu",
        dtype="float32",
        iters=2,
        warmup=1,
        route_dist="collapsed",
        collapse_noise_fraction=0.25,
    )
    assert results["route_dist"] == "collapsed"
    assert results["collapse_noise_fraction"] == 0.25


def test_benchmark_no_unpack_selects_packed_chain():
    results = benchmark(
        n=128,
        d=8,
        k=4,
        payload_repeats=2,
        device="cpu",
        dtype="float32",
        iters=2,
        warmup=1,
        no_unpack=True,
    )
    assert results["selected_mode"] == "no_unpack"
    assert results["selected_routed_ms"] == results["routed_no_unpack_ms"]
    assert results["packed_chain_no_unpack_ms"] <= results["packed_chain_with_unpack_ms"]


def test_format_benchmark_report_contains_spec_sections():
    results = benchmark(
        n=64,
        d=8,
        k=4,
        payload_repeats=1,
        device="cpu",
        dtype="float32",
        iters=1,
        warmup=0,
    )
    report = format_benchmark_report(results)
    assert "Transport benchmark" in report
    assert "routed_with_unpack=" in report
    assert "no_unpack_speedup=" in report
    assert "packed_chain_no_unpack_speedup=" in report
    assert "transport_overhead_fraction=" in report
    assert "histogram_backend=" in report
    assert "schedule_counts_impl=" in report


def test_benchmark_csv_append(tmp_path: Path):
    csv_path = tmp_path / "bench.csv"
    results = benchmark(n=32, d=8, k=4, device="cpu", dtype="float32", iters=1, warmup=0)
    append_benchmark_csv(csv_path, results)
    append_benchmark_csv(csv_path, results)
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3


def test_compat_shims_emit_deprecation_warning():
    from scanroute import ops as ops_shim
    from scanroute import schedule as schedule_shim

    routes = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    x = torch.randn(4, 3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sched = schedule_shim.build_schedule(routes, num_bins=2)
        _ = ops_shim.pack(x, sched)
    assert any(item.category is DeprecationWarning for item in caught)
