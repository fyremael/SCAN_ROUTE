from __future__ import annotations

import argparse
import csv
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import torch

from scanroute.backends import list_backends
from scanroute.bench import benchmark
from scanroute.core.distributions import generate_routes
from scanroute.core.ops import pack, unpack
from scanroute.core.schedule import build_schedule


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    if len(samples) == 1:
        return float(samples[0])
    values = sorted(samples)
    q = max(0.0, min(1.0, q))
    idx = q * (len(values) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(values[lo])
    w = idx - lo
    return float(values[lo] * (1.0 - w) + values[hi] * w)


def _mode_or_empty(values: list[str]) -> str:
    cleaned = [v for v in values if v]
    if not cleaned:
        return ""
    return max(set(cleaned), key=cleaned.count)


def _env_fingerprint() -> dict[str, str]:
    try:
        import triton

        triton_version = str(triton.__version__)
    except Exception:
        triton_version = "unavailable"
    gpu_name = "none"
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    backend_caps = list_backends()
    backend_tags = ",".join(
        f"{name}:{int(cap.implemented)}" for name, cap in sorted(backend_caps.items())
    )
    return {
        "env_platform": platform.platform(),
        "env_python": platform.python_version(),
        "env_torch": str(torch.__version__),
        "env_triton": triton_version,
        "env_cuda_available": str(int(torch.cuda.is_available())),
        "env_gpu_name": gpu_name,
        "env_backend_tags": backend_tags,
    }


def _build_case(
    *,
    name: str,
    suite: str,
    backend: str,
    device: str,
    route_dist: str,
    no_unpack: bool,
    n: int,
    d: int,
    k: int,
    payload_repeats: int,
    dtype: str = "float16",
    iters: int = 8,
    warmup: int = 3,
    zipf_alpha: float = 1.2,
    collapse_noise_fraction: float = 0.0,
    collapse_bin: int = 0,
    block_size: int = 128,
) -> dict[str, object]:
    return {
        "name": name,
        "suite": suite,
        "backend": backend,
        "device": device,
        "route_dist": route_dist,
        "no_unpack": no_unpack,
        "n": n,
        "d": d,
        "k": k,
        "payload_repeats": payload_repeats,
        "dtype": dtype,
        "iters": iters,
        "warmup": warmup,
        "zipf_alpha": zipf_alpha,
        "collapse_noise_fraction": collapse_noise_fraction,
        "collapse_bin": collapse_bin,
        "block_size": block_size,
    }


def _pr_smoke_cases() -> list[dict[str, object]]:
    return [
        _build_case(
            name="pr_torch_uniform_with_unpack",
            suite="pr_smoke",
            backend="torch_sort",
            device="cuda",
            route_dist="uniform",
            no_unpack=False,
            n=32768,
            d=128,
            k=32,
            payload_repeats=2,
        ),
        _build_case(
            name="pr_triton_uniform_with_unpack",
            suite="pr_smoke",
            backend="triton_scan",
            device="cuda",
            route_dist="uniform",
            no_unpack=False,
            n=32768,
            d=128,
            k=32,
            payload_repeats=2,
        ),
        _build_case(
            name="pr_triton_zipf_no_unpack",
            suite="pr_smoke",
            backend="triton_scan",
            device="cuda",
            route_dist="zipf",
            no_unpack=True,
            n=32768,
            d=128,
            k=32,
            payload_repeats=2,
            zipf_alpha=1.3,
        ),
    ]


def _balanced_nightly_cases() -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []

    route_dists = (
        "uniform",
        "zipf",
        "collapsed",
        "round_robin",
        "block_local",
        "near_unique",
    )
    for backend in ("torch_sort", "triton_scan"):
        for route_dist in route_dists:
            for no_unpack in (False, True):
                kwargs: dict[str, object] = {}
                if route_dist == "zipf":
                    kwargs["zipf_alpha"] = 1.3
                if route_dist == "collapsed":
                    kwargs["collapse_noise_fraction"] = 0.05
                cases.append(
                    _build_case(
                        name=f"canonical_{backend}_{route_dist}_{'no_unpack' if no_unpack else 'with_unpack'}",
                        suite="canonical",
                        backend=backend,
                        device="cuda",
                        route_dist=route_dist,
                        no_unpack=no_unpack,
                        n=32768,
                        d=128,
                        k=32,
                        payload_repeats=2,
                        **kwargs,
                    )
                )

    scale_points = (
        (4096, 8, 64),
        (32768, 32, 128),
        (131072, 32, 256),
        (131072, 128, 128),
        (524288, 128, 256),
    )
    for n, k, d in scale_points:
        for payload_repeats in (1, 4):
            for no_unpack in (False, True):
                cases.append(
                    _build_case(
                        name=f"scale_triton_n{n}_k{k}_d{d}_r{payload_repeats}_{'no_unpack' if no_unpack else 'with_unpack'}",
                        suite="scale_sweep",
                        backend="triton_scan",
                        device="cuda",
                        route_dist="uniform",
                        no_unpack=no_unpack,
                        n=n,
                        d=d,
                        k=k,
                        payload_repeats=payload_repeats,
                    )
                )

    for alpha in (1.1, 1.3, 1.6, 2.0):
        for backend in ("torch_sort", "triton_scan"):
            cases.append(
                _build_case(
                    name=f"imbalance_zipf_{backend}_a{alpha:.1f}",
                    suite="imbalance_sweep",
                    backend=backend,
                    device="cuda",
                    route_dist="zipf",
                    no_unpack=True,
                    n=131072,
                    d=128,
                    k=64,
                    payload_repeats=2,
                    zipf_alpha=alpha,
                )
            )

    for noise in (0.01, 0.05, 0.15):
        for no_unpack in (False, True):
            cases.append(
                _build_case(
                    name=f"imbalance_collapsed_triton_noise{noise:.2f}_{'no_unpack' if no_unpack else 'with_unpack'}",
                    suite="imbalance_sweep",
                    backend="triton_scan",
                    device="cuda",
                    route_dist="collapsed",
                    no_unpack=no_unpack,
                    n=131072,
                    d=128,
                    k=64,
                    payload_repeats=2,
                    collapse_noise_fraction=noise,
                )
            )

    for backend in ("torch_sort", "triton_scan"):
        for route_dist in ("uniform", "near_unique"):
            cases.append(
                _build_case(
                    name=f"fallback_cpu_{backend}_{route_dist}",
                    suite="fallback_cpu",
                    backend=backend,
                    device="cpu",
                    route_dist=route_dist,
                    no_unpack=False,
                    n=16384,
                    d=64,
                    k=16,
                    payload_repeats=2,
                    dtype="float32",
                    iters=6,
                    warmup=2,
                )
            )

    return cases


def _run_edge_stress(seed: int) -> list[dict[str, str | float]]:
    checks: list[dict[str, str | float]] = []

    def _record(name: str, ok: bool, msg: str) -> None:
        checks.append(
            {
                "check": name,
                "status": "pass" if ok else "fail",
                "detail": msg,
            }
        )

    _set_seed(seed)
    x = torch.empty(0, 16)
    for backend in ("torch_sort", "triton_scan"):
        try:
            routes = torch.empty(0, dtype=torch.long)
            sched = build_schedule(routes, num_bins=8, backend=backend)
            y = unpack(pack(x, sched), sched)
            _record(f"edge_empty_{backend}", bool(torch.equal(x, y)), "empty routes roundtrip")
        except Exception as exc:
            _record(f"edge_empty_{backend}", False, str(exc))

    for backend in ("torch_sort", "triton_scan"):
        try:
            routes = torch.zeros(4096, dtype=torch.long)
            sched = build_schedule(routes, num_bins=1, backend=backend)
            x_full = torch.randn(4096, 16)
            y = unpack(pack(x_full, sched), sched)
            _record(
                f"edge_single_bin_{backend}",
                bool(torch.allclose(x_full, y)),
                "single-bin roundtrip",
            )
        except Exception as exc:
            _record(f"edge_single_bin_{backend}", False, str(exc))

    try:
        n = 1024
        k = 8192
        routes = generate_routes(n, k, dist="near_unique", device="cpu")
        sched = build_schedule(routes, num_bins=k, backend="triton_scan")
        _record("edge_k_gt_n", bool(sched.counts.sum().item() == n), "k>>n schedule valid")
    except Exception as exc:
        _record("edge_k_gt_n", False, str(exc))

    try:
        n = 2048
        routes = generate_routes(n, n, dist="near_unique", device="cpu")
        sched = build_schedule(routes, num_bins=n, backend="triton_scan")
        _record("edge_near_unique_k_eq_n", bool(sched.counts.max().item() == 1), "near-unique")
    except Exception as exc:
        _record("edge_near_unique_k_eq_n", False, str(exc))

    try:
        k = 64
        routes = torch.full((4096,), k - 1, dtype=torch.long)
        sched = build_schedule(routes, num_bins=k, backend="triton_scan")
        _record(
            "edge_max_route_boundary",
            bool(sched.counts[k - 1].item() == 4096),
            "max-route boundary valid",
        )
    except Exception as exc:
        _record("edge_max_route_boundary", False, str(exc))

    try:
        routes = torch.tensor([0, 1, 5], dtype=torch.long)
        _ = build_schedule(routes, num_bins=5, backend="torch_sort")
        _record("edge_invalid_too_large", False, "expected ValueError not raised")
    except ValueError:
        _record("edge_invalid_too_large", True, "ValueError raised as expected")
    except Exception as exc:
        _record("edge_invalid_too_large", False, str(exc))

    try:
        routes = torch.tensor([0, -1, 1], dtype=torch.long)
        _ = build_schedule(routes, num_bins=4, backend="triton_scan")
        _record("edge_invalid_negative", False, "expected ValueError not raised")
    except ValueError:
        _record("edge_invalid_negative", True, "ValueError raised as expected")
    except Exception as exc:
        _record("edge_invalid_negative", False, str(exc))

    try:
        jax = __import__("jax")
        jnp = __import__("jax.numpy", fromlist=["numpy"])
        from scanroute_jax import build_schedule as build_schedule_jax

        routes_t = torch.tensor([2, 1, 2, 0, 1, 1, 0], dtype=torch.long)
        routes_j = jnp.asarray(routes_t.numpy())
        sched_t = build_schedule(routes_t, num_bins=3, backend="torch_sort")
        sched_j = build_schedule_jax(routes_j, num_bins=3)
        ok = bool((sched_t.counts.cpu().numpy() == sched_j.counts).all())
        _record("fallback_jax_subset", ok, f"jax={jax.__version__}")
    except ModuleNotFoundError:
        checks.append(
            {
                "check": "fallback_jax_subset",
                "status": "skipped",
                "detail": "jax not installed",
            }
        )
    except Exception as exc:
        _record("fallback_jax_subset", False, str(exc))

    return checks


def _run_soak_stress(
    *,
    seed: int,
    schedule_loops: int,
    chain_loops: int,
) -> list[dict[str, str | float]]:
    checks: list[dict[str, str | float]] = []
    if not torch.cuda.is_available():
        checks.append(
            {
                "check": "soak_cuda_required",
                "status": "skipped",
                "detail": "CUDA unavailable",
            }
        )
        return checks

    rng = random.Random(seed)
    start = time.perf_counter()
    try:
        for _ in range(schedule_loops):
            n = rng.choice((2048, 8192, 32768))
            k = rng.choice((8, 32, 64))
            dist = rng.choice(("uniform", "zipf", "block_local"))
            routes = generate_routes(
                n,
                k,
                dist=dist,
                device="cuda",
                zipf_alpha=1.2,
                block_size=128,
            )
            sched = build_schedule(routes, num_bins=k, backend="triton_scan")
            if int(sched.offsets[-1].item()) != n:
                raise RuntimeError("offsets[-1] does not match n in schedule soak")
        elapsed = 1000.0 * (time.perf_counter() - start)
        checks.append(
            {
                "check": "soak_schedule_builds",
                "status": "pass",
                "detail": f"completed {schedule_loops} loops",
                "duration_ms": elapsed,
            }
        )
    except Exception as exc:
        checks.append(
            {
                "check": "soak_schedule_builds",
                "status": "fail",
                "detail": str(exc),
            }
        )

    start = time.perf_counter()
    try:
        for _ in range(chain_loops):
            n = rng.choice((2048, 8192))
            d = rng.choice((64, 128))
            k = rng.choice((8, 32))
            routes = generate_routes(n, k, dist="uniform", device="cuda")
            x = torch.randn(n, d, device="cuda", dtype=torch.float16)
            sched = build_schedule(routes, num_bins=k, backend="triton_scan")
            y = unpack(pack(x, sched), sched)
            if not torch.allclose(x, y):
                raise RuntimeError("pack/unpack mismatch in chain soak")
        elapsed = 1000.0 * (time.perf_counter() - start)
        checks.append(
            {
                "check": "soak_pack_unpack_chain",
                "status": "pass",
                "detail": f"completed {chain_loops} loops",
                "duration_ms": elapsed,
            }
        )
    except Exception as exc:
        checks.append(
            {
                "check": "soak_pack_unpack_chain",
                "status": "fail",
                "detail": str(exc),
            }
        )

    try:
        from scanroute_triton.runtime import triton_runtime_status

        status = triton_runtime_status()
        triton_available = bool(status.get("triton_available", 0.0))
        triton_runtime_ok = bool(status.get("triton_runtime_ok", 0.0))
        triton_last_failure = str(status.get("triton_last_failure", ""))

        if not triton_available:
            checks.append(
                {
                    "check": "soak_triton_runtime_health",
                    "status": "fail",
                    "detail": "triton unavailable in CUDA soak context",
                }
            )
        elif not triton_runtime_ok:
            checks.append(
                {
                    "check": "soak_triton_runtime_health",
                    "status": "fail",
                    "detail": (
                        "triton runtime unhealthy: "
                        f"{triton_last_failure or 'unknown failure'}"
                    ),
                }
            )
        else:
            checks.append(
                {
                    "check": "soak_triton_runtime_health",
                    "status": "pass",
                    "detail": "triton runtime healthy",
                }
            )
    except Exception as exc:
        checks.append(
            {
                "check": "soak_triton_runtime_health",
                "status": "fail",
                "detail": f"runtime status unavailable: {exc}",
            }
        )
    return checks


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key in seen:
                continue
            seen.add(key)
            fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _render_summary(
    *,
    agg_rows: list[dict[str, object]],
    check_rows: list[dict[str, object]],
    samples: int,
    profile: str,
    env: dict[str, str],
) -> str:
    lines = [
        f"# Stress Matrix Summary ({profile})",
        "",
        f"- Sample count per case: **{samples}**",
        f"- CUDA available: **{env['env_cuda_available']}**",
        f"- GPU: **{env['env_gpu_name']}**",
        f"- Torch: **{env['env_torch']}**",
        f"- Triton: **{env['env_triton']}**",
        "",
        "## Aggregate Cases",
        "",
        "| Case | Suite | Backend | Device | Mean ms | CI95 delta | P90 | P99 |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in agg_rows[:80]:
        lines.append(
            f"| {row['case']} | {row['suite']} | {row['backend']} | {row['device']} | "
            f"{float(row['routed_mean_ms']):.4f} | {float(row['routed_ci95_delta_ms']):.4f} | "
            f"{float(row['routed_p90_ms']):.4f} | {float(row['routed_p99_ms']):.4f} |"
        )
    if check_rows:
        lines.extend(
            [
                "",
                "## Edge / Soak Checks",
                "",
                "| Check | Status | Detail |",
                "|---|---|---|",
            ]
        )
        for row in check_rows:
            lines.append(f"| {row['check']} | {row['status']} | {row.get('detail', '')} |")
    return "\n".join(lines) + "\n"


def _run_case_samples(
    *,
    case: dict[str, object],
    case_idx: int,
    samples: int,
    global_seed: int,
    env: dict[str, str],
) -> tuple[dict[str, object] | None, list[dict[str, object]]]:
    assert isinstance(case["name"], str)
    if case["device"] == "cuda" and not torch.cuda.is_available():
        return None, []

    kwargs = {k: v for k, v in case.items() if k not in {"name", "suite"}}
    raw_rows: list[dict[str, object]] = []
    routed_vals: list[float] = []
    schedule_vals: list[float] = []
    dense_vals: list[float] = []
    ci_vals: list[float] = []
    counts_impls: list[str] = []
    map_impls: list[str] = []
    hist_impls: list[str] = []
    fallback_reasons: list[str] = []

    case_seed = global_seed + case_idx * 100_000
    _set_seed(case_seed)
    benchmark(**kwargs)  # explicit warmup invocation

    for sample_idx in range(samples):
        sample_seed = case_seed + sample_idx + 1
        _set_seed(sample_seed)
        result = benchmark(**kwargs)
        row = {
            "case": case["name"],
            "suite": case["suite"],
            "recipe_id": "",
            "workload_kind": "benchmark",
            "sample_index": float(sample_idx),
            "sample_seed": float(sample_seed),
            **result,
            **env,
        }
        raw_rows.append(row)
        routed_vals.append(float(result["selected_routed_ms"]))
        schedule_vals.append(float(result["schedule_ms"]))
        dense_vals.append(float(result["dense_baseline_ms"]))
        ci_vals.append(float(result["packed_chain_no_unpack_speedup"]))
        counts_impls.append(str(result.get("schedule_counts_impl", "")))
        map_impls.append(str(result.get("schedule_map_impl", "")))
        hist_impls.append(str(result.get("histogram_backend", "")))
        fallback_reasons.append(str(result.get("triton_last_failure", "")))

    ci_low, ci_high, ci_delta = _ci95(routed_vals)
    agg_row: dict[str, object] = {
        "case": case["name"],
        "suite": case["suite"],
        "recipe_id": "",
        "workload_kind": "benchmark",
        "backend": case["backend"],
        "device": case["device"],
        "route_dist": case["route_dist"],
        "selected_mode": "no_unpack" if bool(case["no_unpack"]) else "with_unpack",
        "sample_count": float(len(routed_vals)),
        "routed_mean_ms": statistics.mean(routed_vals),
        "routed_median_ms": statistics.median(routed_vals),
        "routed_stdev_ms": statistics.stdev(routed_vals) if len(routed_vals) > 1 else 0.0,
        "routed_ci95_low_ms": ci_low,
        "routed_ci95_high_ms": ci_high,
        "routed_ci95_delta_ms": ci_delta,
        "routed_p90_ms": _percentile(routed_vals, 0.90),
        "routed_p99_ms": _percentile(routed_vals, 0.99),
        "routed_min_ms": min(routed_vals),
        "routed_max_ms": max(routed_vals),
        "schedule_mean_ms": statistics.mean(schedule_vals),
        "dense_mean_ms": statistics.mean(dense_vals),
        "packed_chain_no_unpack_speedup_mean": statistics.mean(ci_vals),
        "speedup_vs_dense_mean": statistics.mean(dense_vals) / statistics.mean(routed_vals),
        "schedule_counts_impl_mode": _mode_or_empty(counts_impls),
        "schedule_map_impl_mode": _mode_or_empty(map_impls),
        "histogram_backend_mode": _mode_or_empty(hist_impls),
        "fallback_reason_mode": _mode_or_empty([x for x in fallback_reasons if x and x != "unknown"]),
        "routed_samples_ms": ";".join(f"{v:.6f}" for v in routed_vals),
        **env,
    }
    return agg_row, raw_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("pr_smoke", "nightly"), default="nightly")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--output", type=str, default="docs/stress_matrix_agg.csv")
    parser.add_argument("--samples-output", type=str, default="docs/stress_matrix_samples.csv")
    parser.add_argument("--checks-output", type=str, default="docs/stress_matrix_checks.csv")
    parser.add_argument("--summary-output", type=str, default="docs/STRESS_MATRIX_SUMMARY.md")
    parser.add_argument("--include-edge", action="store_true")
    parser.add_argument("--include-soak", action="store_true")
    parser.add_argument("--soak-schedule-loops", type=int, default=10000)
    parser.add_argument("--soak-chain-loops", type=int, default=2000)
    args = parser.parse_args()

    if args.seed < 0:
        raise ValueError("--seed must be non-negative")

    default_samples = 20 if args.profile == "nightly" else 8
    samples = default_samples if args.samples is None else args.samples
    if samples <= 0:
        raise ValueError("--samples must be > 0")

    if args.profile == "pr_smoke":
        cases = _pr_smoke_cases()
    else:
        cases = _balanced_nightly_cases()

    env = _env_fingerprint()
    agg_rows: list[dict[str, object]] = []
    raw_rows: list[dict[str, object]] = []
    for idx, case in enumerate(cases):
        agg_row, case_rows = _run_case_samples(
            case=case,
            case_idx=idx,
            samples=samples,
            global_seed=args.seed,
            env=env,
        )
        if agg_row is not None:
            agg_rows.append(agg_row)
            raw_rows.extend(case_rows)

    check_rows: list[dict[str, object]] = []
    if args.include_edge or args.profile == "nightly":
        check_rows.extend(_run_edge_stress(args.seed))
    if args.include_soak or args.profile == "nightly":
        check_rows.extend(
            _run_soak_stress(
                seed=args.seed + 101,
                schedule_loops=args.soak_schedule_loops,
                chain_loops=args.soak_chain_loops,
            )
        )

    out_agg = Path(args.output)
    out_samples = Path(args.samples_output)
    out_checks = Path(args.checks_output)
    out_summary = Path(args.summary_output)
    _write_csv(out_agg, agg_rows)
    _write_csv(out_samples, raw_rows)
    _write_csv(out_checks, check_rows)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(
        _render_summary(
            agg_rows=agg_rows,
            check_rows=check_rows,
            samples=samples,
            profile=args.profile,
            env=env,
        ),
        encoding="utf-8",
    )

    print(f"wrote {out_agg}")
    print(f"wrote {out_samples}")
    print(f"wrote {out_checks}")
    print(f"wrote {out_summary}")
    print(f"cases={len(agg_rows)} samples_per_case={samples}")
    if check_rows:
        failed = [r for r in check_rows if r.get("status") == "fail"]
        print(f"checks={len(check_rows)} failed={len(failed)}")
        if failed:
            sys.exit(2)


if __name__ == "__main__":
    main()
