from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Callable

import torch

from .core.distributions import ROUTE_DISTRIBUTIONS, generate_routes
from .core.ops import pack, unpack
from .core.schedule import build_schedule, route_stats

BenchmarkValue = float | str
BenchmarkResults = dict[str, BenchmarkValue]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_ms(
    fn: Callable[[], None], device: torch.device, iters: int = 50, warmup: int = 10
) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)

    start = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    end = time.perf_counter()
    return 1000.0 * (end - start) / iters


def _resolve_device(device: str) -> torch.device:
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def _payload_chain(x: torch.Tensor, weight: torch.Tensor, repeats: int) -> torch.Tensor:
    y = x
    for _ in range(repeats):
        y = y @ weight
    return y


def append_benchmark_csv(path: str | Path, results: Mapping[str, BenchmarkValue]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    keys = list(results.keys())
    if output.exists() and output.stat().st_size > 0:
        with output.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, [])
        if header and header != keys:
            raise ValueError(
                "CSV header mismatch. Use a new path or keep a stable schema.\n"
                f"Existing header: {header}\n"
                f"Current header: {keys}"
            )

    with output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        if output.stat().st_size == 0:
            writer.writeheader()
        writer.writerow(results)


def _triton_histogram_snapshot(
    routes: torch.Tensor,
    num_bins: int,
    *,
    device: torch.device,
    iters: int,
    warmup: int,
) -> dict[str, BenchmarkValue]:
    try:
        from scanroute_triton.histogram import compare_histogram_timings

        return compare_histogram_timings(
            routes, num_bins, device=device, iters=iters, warmup=warmup
        )
    except Exception:
        return {
            "histogram_backend": "unavailable",
            "histogram_backend_ms": 0.0,
            "histogram_oracle_ms": 0.0,
            "histogram_correct": 0.0,
        }


def _triton_runtime_snapshot() -> dict[str, BenchmarkValue]:
    try:
        from scanroute_triton.runtime import triton_runtime_status

        return triton_runtime_status()
    except Exception:
        return {
            "triton_available": 0.0,
            "triton_runtime_ok": 0.0,
            "triton_last_failure": "runtime_unavailable",
        }


def format_benchmark_report(results: Mapping[str, BenchmarkValue]) -> str:
    """Render a compact spec-oriented benchmark report."""
    lines = [
        "Transport benchmark",
        (
            f"backend={results['backend']} "
            f"device={results['device']} "
            f"dtype={results['dtype']} "
            f"route_dist={results['route_dist']} "
            f"n={int(results['n_items'])} "
            f"k={int(results['num_bins'])} "
            f"payload_ops={int(results['payload_repeats'])}"
        ),
        (
            f"schedule={results['schedule_ms']:.4f} ms "
            f"pack={results['pack_ms']:.4f} ms "
            f"payload={results['payload_ms']:.4f} ms "
            f"unpack={results['unpack_ms']:.4f} ms"
        ),
        (
            f"routed_with_unpack={results['routed_with_unpack_ms']:.4f} ms "
            f"routed_no_unpack={results['routed_no_unpack_ms']:.4f} ms "
            f"dense_baseline={results['dense_baseline_ms']:.4f} ms"
        ),
        (
            f"packed_chain_with_unpack={results['packed_chain_with_unpack_ms']:.4f} ms "
            f"packed_chain_no_unpack={results['packed_chain_no_unpack_ms']:.4f} ms "
            f"packed_chain_no_unpack_speedup={results['packed_chain_no_unpack_speedup']:.4f}x"
        ),
        (
            f"selected_mode={results['selected_mode']} "
            f"selected_routed={results['selected_routed_ms']:.4f} ms "
            f"speedup_vs_dense={results['speedup_vs_dense']:.4f}x "
            f"no_unpack_speedup={results['no_unpack_speedup']:.4f}x"
        ),
        (
            f"transport_overhead_fraction={results['transport_overhead_fraction']:.4f} "
            f"packed_payload_ratio={results['packed_payload_ratio']:.4f} "
            f"schedule_amortized_ms={results['schedule_amortized_ms']:.4f}"
        ),
        (
            f"histogram_backend={results['histogram_backend']} "
            f"histogram_backend_ms={results['histogram_backend_ms']:.4f} "
            f"histogram_oracle_ms={results['histogram_oracle_ms']:.4f} "
            f"histogram_correct={int(results['histogram_correct'])}"
        ),
        (
            f"schedule_counts_impl={results['schedule_counts_impl']} "
            f"schedule_map_impl={results['schedule_map_impl']} "
            f"triton_runtime_ok={int(results['triton_runtime_ok'])}"
        ),
        (
            f"max_load={results['max_load']:.0f} "
            f"imbalance_ratio={results['imbalance_ratio']:.4f} "
            f"empty_bin_fraction={results['empty_bin_fraction']:.4f} "
            f"route_entropy_norm={results['route_entropy_norm']:.4f}"
        ),
    ]
    return "\n".join(lines)


def benchmark(
    n: int = 131072,
    d: int = 256,
    k: int = 64,
    payload_repeats: int = 1,
    device: str = "cuda",
    dtype: str = "float16",
    iters: int = 50,
    warmup: int = 10,
    backend: str = "torch_sort",
    no_unpack: bool = False,
    route_dist: str = "uniform",
    zipf_alpha: float = 1.2,
    block_size: int = 128,
    collapse_noise_fraction: float = 0.0,
    collapse_bin: int = 0,
) -> BenchmarkResults:
    dev = _resolve_device(device)
    dt = getattr(torch, dtype)

    x = torch.randn(n, d, device=dev, dtype=dt)
    routes = generate_routes(
        n,
        k,
        dist=route_dist,
        device=dev,
        zipf_alpha=zipf_alpha,
        collapse_noise_fraction=collapse_noise_fraction,
        collapse_bin=collapse_bin,
        block_size=block_size,
    )
    weight = torch.randn(d, d, device=dev, dtype=dt) / (d**0.5)

    def schedule_only():
        build_schedule(routes, num_bins=k, backend=backend)

    sched = build_schedule(routes, num_bins=k, backend=backend)

    def pack_only():
        pack(x, sched)

    x_packed = pack(x, sched)

    def payload_only():
        return _payload_chain(x_packed, weight, payload_repeats)

    y_packed = payload_only()

    def unpack_only():
        unpack(y_packed, sched)

    def routed_with_unpack():
        s = build_schedule(routes, num_bins=k, backend=backend)
        y = _payload_chain(pack(x, s), weight, payload_repeats)
        return unpack(y, s)

    def routed_no_unpack():
        s = build_schedule(routes, num_bins=k, backend=backend)
        return _payload_chain(pack(x, s), weight, payload_repeats)

    def packed_chain_with_unpack():
        return unpack(_payload_chain(x_packed, weight, payload_repeats), sched)

    def packed_chain_no_unpack():
        return _payload_chain(x_packed, weight, payload_repeats)

    def dense_baseline():
        return _payload_chain(x, weight, payload_repeats)

    schedule_ms = time_ms(schedule_only, dev, iters=iters, warmup=warmup)
    pack_ms = time_ms(pack_only, dev, iters=iters, warmup=warmup)
    payload_ms = time_ms(payload_only, dev, iters=iters, warmup=warmup)
    unpack_ms = time_ms(unpack_only, dev, iters=iters, warmup=warmup)
    routed_with_unpack_ms = time_ms(routed_with_unpack, dev, iters=iters, warmup=warmup)
    routed_no_unpack_ms = time_ms(routed_no_unpack, dev, iters=iters, warmup=warmup)
    packed_chain_with_unpack_ms = time_ms(
        packed_chain_with_unpack, dev, iters=iters, warmup=warmup
    )
    packed_chain_no_unpack_ms = time_ms(
        packed_chain_no_unpack, dev, iters=iters, warmup=warmup
    )
    dense_baseline_ms = time_ms(dense_baseline, dev, iters=iters, warmup=warmup)

    transport_overhead_ms = schedule_ms + pack_ms + unpack_ms
    selected_mode = "no_unpack" if no_unpack else "with_unpack"
    selected_routed_ms = routed_no_unpack_ms if no_unpack else routed_with_unpack_ms
    payload_reuse = max(payload_repeats, 1)

    results: BenchmarkResults = {
        "workload_kind": "benchmark",
        "recipe_id": "",
        "backend": sched.backend,
        "device": str(dev),
        "dtype": dtype,
        "n": float(n),
        "d": float(d),
        "k": float(k),
        "iters": float(iters),
        "warmup": float(warmup),
        "route_dist": route_dist,
        "zipf_alpha": float(zipf_alpha),
        "collapse_noise_fraction": float(collapse_noise_fraction),
        "collapse_bin": float(collapse_bin),
        "block_size": float(block_size),
        "payload_repeats": float(payload_repeats),
        "no_unpack": float(no_unpack),
        "selected_mode": selected_mode,
        "schedule_ms": schedule_ms,
        "pack_ms": pack_ms,
        "payload_ms": payload_ms,
        "unpack_ms": unpack_ms,
        "transport_overhead_ms": transport_overhead_ms,
        "routed_with_unpack_ms": routed_with_unpack_ms,
        "routed_no_unpack_ms": routed_no_unpack_ms,
        "packed_chain_with_unpack_ms": packed_chain_with_unpack_ms,
        "packed_chain_no_unpack_ms": packed_chain_no_unpack_ms,
        "selected_routed_ms": selected_routed_ms,
        "dense_baseline_ms": dense_baseline_ms,
        "speedup_vs_dense": dense_baseline_ms / selected_routed_ms if selected_routed_ms > 0 else 0.0,
        "no_unpack_speedup": (
            routed_with_unpack_ms / routed_no_unpack_ms if routed_no_unpack_ms > 0 else 0.0
        ),
        "packed_chain_no_unpack_speedup": (
            packed_chain_with_unpack_ms / packed_chain_no_unpack_ms
            if packed_chain_no_unpack_ms > 0
            else 0.0
        ),
        "packed_payload_ratio": (
            payload_ms / transport_overhead_ms if transport_overhead_ms > 0 else 0.0
        ),
        "transport_overhead_fraction": (
            transport_overhead_ms / routed_with_unpack_ms if routed_with_unpack_ms > 0 else 0.0
        ),
        "schedule_amortized_ms": schedule_ms / payload_reuse,
        "schedule_counts_impl": str(sched.counts_impl),
        "schedule_map_impl": str(sched.map_impl),
    }
    results.update(_triton_histogram_snapshot(routes, k, device=dev, iters=iters, warmup=warmup))
    results.update(_triton_runtime_snapshot())
    results.update(route_stats(sched))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=131072)
    parser.add_argument("--d", type=int, default=256)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--payload-repeats", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--backend", type=str, default="torch_sort")
    parser.add_argument("--no-unpack", action="store_true")
    parser.add_argument("--route-dist", type=str, default="uniform", choices=ROUTE_DISTRIBUTIONS)
    parser.add_argument("--zipf-alpha", type=float, default=1.2)
    parser.add_argument("--collapse-noise-fraction", type=float, default=0.0)
    parser.add_argument("--collapse-bin", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--csv-path", type=str, default=None)
    args = parser.parse_args()

    results = benchmark(
        n=args.n,
        d=args.d,
        k=args.k,
        payload_repeats=args.payload_repeats,
        device=args.device,
        dtype=args.dtype,
        iters=args.iters,
        warmup=args.warmup,
        backend=args.backend,
        no_unpack=args.no_unpack,
        route_dist=args.route_dist,
        zipf_alpha=args.zipf_alpha,
        collapse_noise_fraction=args.collapse_noise_fraction,
        collapse_bin=args.collapse_bin,
        block_size=args.block_size,
    )
    print(format_benchmark_report(results))
    if args.csv_path:
        append_benchmark_csv(args.csv_path, results)


if __name__ == "__main__":
    main()
