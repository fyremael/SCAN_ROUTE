from __future__ import annotations

import argparse
import csv
import math
import platform
import statistics
from pathlib import Path

import torch

from scanroute.backends import list_backends
from scanroute.bench import benchmark


def _ci95(samples: list[float]) -> tuple[float, float, float]:
    if not samples:
        return 0.0, 0.0, 0.0
    mean = statistics.mean(samples)
    if len(samples) < 2:
        return mean, mean, 0.0
    sem = statistics.stdev(samples) / math.sqrt(len(samples))
    delta = 1.96 * sem
    return mean - delta, mean + delta, delta


def _percentile(samples: list[float], q: float) -> float:
    if not samples:
        return 0.0
    values = sorted(samples)
    if len(values) == 1:
        return values[0]
    q = max(0.0, min(1.0, q))
    idx = q * (len(values) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return values[lo]
    w = idx - lo
    return float(values[lo] * (1.0 - w) + values[hi] * w)


def _mode_or_empty(values: list[str]) -> str:
    non_empty = [v for v in values if v]
    if not non_empty:
        return ""
    return max(set(non_empty), key=non_empty.count)


def _env_fingerprint() -> dict[str, str]:
    try:
        import triton

        triton_version = str(triton.__version__)
    except Exception:
        triton_version = "unavailable"
    backend_caps = list_backends()
    backend_tags = ",".join(
        f"{name}:{int(cap.implemented)}" for name, cap in sorted(backend_caps.items())
    )
    gpu_name = "none"
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    return {
        "env_platform": platform.platform(),
        "env_python": platform.python_version(),
        "env_torch": str(torch.__version__),
        "env_triton": triton_version,
        "env_cuda_available": str(int(torch.cuda.is_available())),
        "env_gpu_name": gpu_name,
        "env_backend_tags": backend_tags,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--output", type=str, default="docs/benchmark_matrix_avg.csv")
    parser.add_argument(
        "--samples-output", type=str, default="docs/benchmark_matrix_avg_samples.csv"
    )
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if args.samples <= 0:
        raise ValueError("--samples must be > 0")
    if args.seed < 0:
        raise ValueError("--seed must be >= 0")

    env = _env_fingerprint()

    cases = [
        dict(
            name="torch_uniform_with_unpack",
            backend="torch_sort",
            device="cuda",
            route_dist="uniform",
            no_unpack=False,
            n=32768,
            d=128,
            k=32,
            payload_repeats=2,
            dtype="float16",
            iters=10,
            warmup=3,
        ),
        dict(
            name="torch_block_local_no_unpack",
            backend="torch_sort",
            device="cuda",
            route_dist="block_local",
            no_unpack=True,
            n=32768,
            d=128,
            k=32,
            payload_repeats=2,
            dtype="float16",
            iters=10,
            warmup=3,
        ),
        dict(
            name="triton_uniform_with_unpack",
            backend="triton_scan",
            device="cuda",
            route_dist="uniform",
            no_unpack=False,
            n=32768,
            d=128,
            k=32,
            payload_repeats=2,
            dtype="float16",
            iters=10,
            warmup=3,
        ),
        dict(
            name="triton_zipf_no_unpack",
            backend="triton_scan",
            device="cuda",
            route_dist="zipf",
            no_unpack=True,
            n=32768,
            d=128,
            k=32,
            payload_repeats=2,
            dtype="float16",
            iters=10,
            warmup=3,
        ),
        dict(
            name="torch_cpu_near_unique_with_unpack",
            backend="torch_sort",
            device="cpu",
            route_dist="near_unique",
            no_unpack=False,
            n=16384,
            d=64,
            k=16,
            payload_repeats=2,
            dtype="float32",
            iters=10,
            warmup=3,
        ),
        dict(
            name="triton_cpu_near_unique_with_unpack",
            backend="triton_scan",
            device="cpu",
            route_dist="near_unique",
            no_unpack=False,
            n=16384,
            d=64,
            k=16,
            payload_repeats=2,
            dtype="float32",
            iters=10,
            warmup=3,
        ),
    ]

    rows = []
    raw_rows = []
    for case in cases:
        routed = []
        schedule = []
        dense = []
        hist_backends = []
        map_impls = []
        fallback_reasons = []
        # Warm up one full call per case to amortize one-time kernel/JIT overhead.
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        benchmark(**{k: v for k, v in case.items() if k != "name"})
        for _ in range(args.samples):
            seed = args.seed + len(raw_rows) + 1
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            result = benchmark(**{k: v for k, v in case.items() if k != "name"})
            routed.append(float(result["selected_routed_ms"]))
            schedule.append(float(result["schedule_ms"]))
            dense.append(float(result["dense_baseline_ms"]))
            hist_backends.append(str(result["histogram_backend"]))
            map_impls.append(str(result.get("schedule_map_impl", "")))
            fallback_reasons.append(str(result.get("triton_last_failure", "")))
            raw_rows.append(
                {
                    "case": case["name"],
                    "sample_seed": float(seed),
                    **result,
                    **env,
                }
            )

        routed_ci_low, routed_ci_high, routed_ci_delta = _ci95(routed)
        hist_mode = max(set(hist_backends), key=hist_backends.count)
        rows.append(
            {
                "case": case["name"],
                "backend": case["backend"],
                "device": case["device"],
                "route_dist": case["route_dist"],
                "selected_mode": "no_unpack" if case["no_unpack"] else "with_unpack",
                "sample_count": len(routed),
                "routed_mean_ms": statistics.mean(routed),
                "routed_median_ms": statistics.median(routed),
                "routed_stdev_ms": statistics.stdev(routed) if len(routed) > 1 else 0.0,
                "routed_ci95_low_ms": routed_ci_low,
                "routed_ci95_high_ms": routed_ci_high,
                "routed_ci95_delta_ms": routed_ci_delta,
                "routed_p90_ms": _percentile(routed, 0.90),
                "routed_p99_ms": _percentile(routed, 0.99),
                "schedule_mean_ms": statistics.mean(schedule),
                "schedule_stdev_ms": statistics.stdev(schedule) if len(schedule) > 1 else 0.0,
                "dense_mean_ms": statistics.mean(dense),
                "dense_stdev_ms": statistics.stdev(dense) if len(dense) > 1 else 0.0,
                "speedup_vs_dense_mean": statistics.mean(dense) / statistics.mean(routed),
                "histogram_backend_mode": hist_mode,
                "schedule_map_impl_mode": _mode_or_empty(map_impls),
                "fallback_reason_mode": _mode_or_empty(
                    [v for v in fallback_reasons if v and v != "unknown"]
                ),
                "routed_samples_ms": ";".join(f"{v:.6f}" for v in routed),
                **env,
            }
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    sample_path = Path(args.samples_output)
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    with sample_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    print(f"wrote {out_path}")
    print(f"wrote {sample_path}")
    for row in rows:
        print(
            row["case"],
            f"mean={row['routed_mean_ms']:.4f}",
            f"median={row['routed_median_ms']:.4f}",
            f"ci95=+/-{row['routed_ci95_delta_ms']:.4f}",
            f"speedup={row['speedup_vs_dense_mean']:.4f}x",
            f"hist={row['histogram_backend_mode']}",
        )


if __name__ == "__main__":
    main()
