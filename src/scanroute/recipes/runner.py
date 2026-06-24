from __future__ import annotations

import math
import platform
import statistics
from dataclasses import dataclass
from typing import Any

import torch

from scanroute.backends import list_backends
from scanroute.bench import time_ms
from scanroute.core.distributions import generate_routes
from scanroute.core.ops import unpack
from scanroute.core.schedule import RoutingSchedule, build_schedule

from .core import no_unpack_chain, schedule_reuse_step, token_to_expert_dispatch_restore
from .types import RecipeId, ScheduleReuseMode, UnpackPolicy


@dataclass(frozen=True)
class RecipeCase:
    case: str
    suite: str
    recipe_id: RecipeId
    backend: str
    device: str
    dtype: str
    n: int
    d: int
    k: int
    route_dist: str
    unpack_policy: UnpackPolicy
    schedule_reuse_mode: ScheduleReuseMode
    payload_repeats: int
    iters: int = 8
    warmup: int = 1
    zipf_alpha: float = 1.2
    collapse_noise_fraction: float = 0.0
    collapse_bin: int = 0
    block_size: int = 128


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device: str) -> torch.device:
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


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


def env_fingerprint() -> dict[str, str]:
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


def triton_runtime_snapshot() -> dict[str, float | str]:
    try:
        from scanroute_triton.runtime import triton_runtime_status

        return triton_runtime_status()
    except Exception:
        return {
            "triton_available": 0.0,
            "triton_runtime_ok": 0.0,
            "triton_last_failure": "runtime_unavailable",
        }


def build_recipe_case(
    *,
    case: str,
    suite: str,
    recipe_id: RecipeId,
    backend: str,
    device: str,
    n: int,
    d: int,
    k: int,
    route_dist: str,
    unpack_policy: UnpackPolicy,
    schedule_reuse_mode: ScheduleReuseMode,
    payload_repeats: int,
    dtype: str = "float16",
    iters: int = 8,
    warmup: int = 1,
    zipf_alpha: float = 1.2,
    collapse_noise_fraction: float = 0.0,
    collapse_bin: int = 0,
    block_size: int = 128,
) -> RecipeCase:
    return RecipeCase(
        case=case,
        suite=suite,
        recipe_id=recipe_id,
        backend=backend,
        device=device,
        dtype=dtype,
        n=n,
        d=d,
        k=k,
        route_dist=route_dist,
        unpack_policy=unpack_policy,
        schedule_reuse_mode=schedule_reuse_mode,
        payload_repeats=payload_repeats,
        iters=iters,
        warmup=warmup,
        zipf_alpha=zipf_alpha,
        collapse_noise_fraction=collapse_noise_fraction,
        collapse_bin=collapse_bin,
        block_size=block_size,
    )


def _dense_grouped_linear(
    x: torch.Tensor,
    routes: torch.Tensor,
    weights: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    if x.ndim != 2:
        raise ValueError(f"x must be rank-2, got shape={tuple(x.shape)}")
    n = int(x.shape[0])
    d_out = int(weights.shape[2])
    out = x.new_empty((n, d_out))
    for bin_id in range(int(weights.shape[0])):
        mask = routes == bin_id
        if not bool(mask.any()):
            continue
        chunk = x[mask]
        y = chunk @ weights[bin_id].to(device=x.device, dtype=x.dtype)
        if bias is not None:
            y = y + bias[bin_id].to(device=x.device, dtype=x.dtype)
        out[mask] = y
    return out


def _dense_chain(
    x: torch.Tensor,
    routes: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor | None],
) -> torch.Tensor:
    y = x
    for idx, w in enumerate(weights):
        y = _dense_grouped_linear(y, routes, w, biases[idx])
        if idx < len(weights) - 1:
            y = torch.relu(y)
    return y


def _build_inputs(case: RecipeCase, *, seed: int, device: torch.device) -> dict[str, Any]:
    _set_seed(seed)
    dt = getattr(torch, case.dtype)
    x = torch.randn(case.n, case.d, device=device, dtype=dt)
    routes = generate_routes(
        case.n,
        case.k,
        dist=case.route_dist,
        device=device,
        zipf_alpha=case.zipf_alpha,
        collapse_noise_fraction=case.collapse_noise_fraction,
        collapse_bin=case.collapse_bin,
        block_size=case.block_size,
    )
    weights1 = torch.randn(case.k, case.d, case.d, device=device, dtype=dt) / (case.d**0.5)
    bias1 = torch.randn(case.k, case.d, device=device, dtype=dt) * 0.01
    weights2 = torch.randn(case.k, case.d, case.d, device=device, dtype=dt) / (case.d**0.5)
    bias2 = torch.randn(case.k, case.d, device=device, dtype=dt) * 0.01
    schedule: RoutingSchedule | None = None
    if case.schedule_reuse_mode == "reuse_if_provided":
        schedule = build_schedule(routes, num_bins=case.k, backend=case.backend)
    return {
        "x": x,
        "routes": routes,
        "w1": weights1,
        "b1": bias1,
        "w2": weights2,
        "b2": bias2,
        "schedule": schedule,
    }


def _execute_case(case: RecipeCase, inputs: dict[str, Any]):
    if case.recipe_id == "token_to_expert_dispatch_restore":
        return token_to_expert_dispatch_restore(
            x=inputs["x"],
            routes=inputs["routes"],
            weights=inputs["w1"],
            bias=inputs["b1"],
            num_bins=case.k,
            backend=case.backend,
            route_dist=case.route_dist,
            schedule_reuse_mode=case.schedule_reuse_mode,
            schedule=inputs["schedule"],
            unpack_policy=case.unpack_policy,
        )

    if case.recipe_id == "no_unpack_chain":
        return no_unpack_chain(
            x=inputs["x"],
            routes=inputs["routes"],
            weights=[inputs["w1"], inputs["w2"]],
            biases=[inputs["b1"], inputs["b2"]],
            num_bins=case.k,
            backend=case.backend,
            route_dist=case.route_dist,
            schedule_reuse_mode=case.schedule_reuse_mode,
            schedule=inputs["schedule"],
            unpack_policy=case.unpack_policy,
            activation=torch.relu,
        )

    if case.recipe_id == "schedule_reuse_step":
        return schedule_reuse_step(
            x=inputs["x"],
            routes=inputs["routes"],
            weight=inputs["w1"],
            bias=inputs["b1"],
            num_bins=case.k,
            payload_repeats=case.payload_repeats,
            backend=case.backend,
            route_dist=case.route_dist,
            schedule_reuse_mode=case.schedule_reuse_mode,
            schedule=inputs["schedule"],
            unpack_policy=case.unpack_policy,
            activation=torch.relu,
        )

    raise ValueError(f"unknown recipe_id={case.recipe_id!r}")


def _validate_correctness(case: RecipeCase, inputs: dict[str, Any], out) -> float:
    if case.recipe_id == "token_to_expert_dispatch_restore":
        ref = _dense_grouped_linear(inputs["x"], inputs["routes"], inputs["w1"], inputs["b1"])
    elif case.recipe_id == "no_unpack_chain":
        ref = _dense_chain(
            inputs["x"],
            inputs["routes"],
            [inputs["w1"], inputs["w2"]],
            [inputs["b1"], inputs["b2"]],
        )
    elif case.recipe_id == "schedule_reuse_step":
        weights = [inputs["w1"]] * max(1, case.payload_repeats)
        biases = [inputs["b1"]] * max(1, case.payload_repeats)
        ref = _dense_chain(inputs["x"], inputs["routes"], weights, biases)
    else:
        raise ValueError(f"unknown recipe_id={case.recipe_id!r}")

    y_out = out.y if out.y is not None else unpack(out.y_packed, out.schedule)
    max_abs_err = float((y_out - ref).abs().max().item()) if ref.numel() else 0.0
    return max_abs_err


def run_recipe_case(
    *,
    case: RecipeCase,
    samples: int,
    case_idx: int,
    global_seed: int,
    env: dict[str, str] | None = None,
) -> tuple[dict[str, object] | None, list[dict[str, object]]]:
    env_payload = {} if env is None else dict(env)
    device = _resolve_device(case.device)
    if case.device == "cuda" and device.type != "cuda":
        return None, []

    case_seed = int(global_seed) + int(case_idx) * 100_000
    inputs = _build_inputs(case, seed=case_seed, device=device)

    snapshot = _execute_case(case, inputs)
    max_abs_err = _validate_correctness(case, inputs, snapshot)
    correctness_ok = bool(max_abs_err <= 2e-2 if case.dtype == "float16" else max_abs_err <= 1e-4)
    runtime_snapshot = triton_runtime_snapshot()
    schedule_counts_impl = str(snapshot.schedule.counts_impl)
    schedule_map_impl = str(snapshot.schedule.map_impl)

    def run_once():
        _execute_case(case, inputs)

    warmup_calls = max(1, int(case.warmup))
    for _ in range(warmup_calls):
        run_once()
    _sync(device)

    raw_rows: list[dict[str, object]] = []
    routed_vals: list[float] = []
    for sample_idx in range(samples):
        sample_seed = case_seed + sample_idx + 1
        _set_seed(sample_seed)
        sample_ms = time_ms(run_once, device, iters=case.iters, warmup=0)
        routed_vals.append(sample_ms)
        raw_rows.append(
            {
                "case": case.case,
                "suite": case.suite,
                "recipe_id": case.recipe_id,
                "sample_index": float(sample_idx),
                "sample_seed": float(sample_seed),
                "backend": case.backend,
                "device": str(device),
                "dtype": case.dtype,
                "route_dist": case.route_dist,
                "selected_mode": case.unpack_policy,
                "schedule_reuse_mode": case.schedule_reuse_mode,
                "payload_repeats": float(case.payload_repeats),
                "iters": float(case.iters),
                "warmup": float(case.warmup),
                "routed_ms": sample_ms,
                "max_abs_err": max_abs_err,
                "correctness_ok": float(correctness_ok),
                "schedule_counts_impl": schedule_counts_impl,
                "schedule_map_impl": schedule_map_impl,
                **runtime_snapshot,
                **env_payload,
            }
        )

    ci_low, ci_high, ci_delta = _ci95(routed_vals)
    agg_row: dict[str, object] = {
        "case": case.case,
        "suite": case.suite,
        "recipe_id": case.recipe_id,
        "backend": case.backend,
        "device": str(device),
        "dtype": case.dtype,
        "route_dist": case.route_dist,
        "selected_mode": case.unpack_policy,
        "schedule_reuse_mode": case.schedule_reuse_mode,
        "payload_repeats": float(case.payload_repeats),
        "iters": float(case.iters),
        "warmup": float(case.warmup),
        "sample_count": float(len(routed_vals)),
        "routed_mean_ms": statistics.mean(routed_vals),
        "routed_median_ms": statistics.median(routed_vals),
        "routed_stdev_ms": statistics.stdev(routed_vals) if len(routed_vals) > 1 else 0.0,
        "routed_ci95_low_ms": ci_low,
        "routed_ci95_high_ms": ci_high,
        "routed_ci95_delta_ms": ci_delta,
        "routed_p90_ms": _percentile(routed_vals, 0.9),
        "routed_p99_ms": _percentile(routed_vals, 0.99),
        "routed_min_ms": min(routed_vals),
        "routed_max_ms": max(routed_vals),
        "max_abs_err": max_abs_err,
        "correctness_ok": float(correctness_ok),
        "schedule_counts_impl_mode": schedule_counts_impl,
        "schedule_map_impl_mode": schedule_map_impl,
        "triton_available_mode": float(runtime_snapshot.get("triton_available", 0.0)),
        "triton_runtime_ok_mode": float(runtime_snapshot.get("triton_runtime_ok", 0.0)),
        "fallback_reason_mode": str(runtime_snapshot.get("triton_last_failure", "")),
        "routed_samples_ms": ";".join(f"{v:.6f}" for v in routed_vals),
        **env_payload,
    }
    return agg_row, raw_rows


def run_recipe_cases(
    *,
    cases: list[RecipeCase],
    samples: int,
    seed: int,
    env: dict[str, str] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    agg_rows: list[dict[str, object]] = []
    raw_rows: list[dict[str, object]] = []
    for idx, case in enumerate(cases):
        agg_row, case_rows = run_recipe_case(
            case=case,
            samples=samples,
            case_idx=idx,
            global_seed=seed,
            env=env,
        )
        if agg_row is None:
            continue
        agg_rows.append(agg_row)
        raw_rows.extend(case_rows)
    return agg_rows, raw_rows
