from __future__ import annotations

import time
from typing import Dict

import torch

from .runtime import (
    TRITON_AVAILABLE,
    is_triton_ready,
    mark_triton_runtime_failure,
    sync,
    tl,
    triton,
)

if TRITON_AVAILABLE:

    @triton.jit
    def _histogram_kernel(
        routes_ptr,
        counts_ptr,
        n_items,
        num_bins,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_items
        routes = tl.load(routes_ptr + offs, mask=mask, other=0)
        valid = mask & (routes >= 0) & (routes < num_bins)
        tl.atomic_add(counts_ptr + routes, tl.full((BLOCK,), 1, dtype=tl.int32), mask=valid)


def _time_ms(fn, device: torch.device, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    sync(device)

    start = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(device)
    end = time.perf_counter()
    return 1000.0 * (end - start) / iters


def _histogram_triton(routes: torch.Tensor, num_bins: int) -> torch.Tensor:
    n = routes.numel()
    counts = torch.zeros(num_bins, device=routes.device, dtype=torch.int32)
    if n == 0:
        return counts

    routes_i32 = routes.to(torch.int32)
    block = 1024
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    _histogram_kernel[grid](routes_i32, counts, n, num_bins, BLOCK=block)
    return counts


def histogram_counts(
    routes: torch.Tensor,
    num_bins: int,
    *,
    prefer_triton: bool = True,
) -> tuple[torch.Tensor, str]:
    """Return counts[K] and implementation label."""
    if routes.ndim != 1:
        raise ValueError(f"routes must be 1D, got shape {tuple(routes.shape)}")
    if routes.dtype not in (torch.int32, torch.int64, torch.long):
        raise TypeError(f"routes must be integer, got dtype={routes.dtype}")
    if num_bins < 0:
        raise ValueError(f"num_bins must be non-negative, got {num_bins}")

    routes_i64 = routes.to(torch.long)
    if routes_i64.numel() == 0:
        return torch.zeros(num_bins, device=routes.device, dtype=torch.long), "torch_fallback"

    if is_triton_ready(routes.device, prefer_triton=prefer_triton):
        try:
            counts = _histogram_triton(routes_i64, num_bins).to(torch.long)
            return counts, "triton_kernel"
        except Exception as exc:
            mark_triton_runtime_failure(exc)
            counts = torch.bincount(routes_i64, minlength=num_bins).to(torch.long)
            return counts, "torch_fallback_runtime"

    counts = torch.bincount(routes_i64, minlength=num_bins).to(torch.long)
    return counts, "torch_fallback"


def compare_histogram_timings(
    routes: torch.Tensor,
    num_bins: int,
    *,
    device: torch.device,
    iters: int = 50,
    warmup: int = 10,
) -> Dict[str, float | str]:
    """Compare backend histogram path against torch.bincount oracle."""
    routes_i64 = routes.to(device=device, dtype=torch.long)

    def backend_fn():
        histogram_counts(routes_i64, num_bins, prefer_triton=True)

    def oracle_fn():
        torch.bincount(routes_i64, minlength=num_bins)

    backend_ms = _time_ms(backend_fn, device=device, iters=iters, warmup=warmup)
    oracle_ms = _time_ms(oracle_fn, device=device, iters=iters, warmup=warmup)

    backend_counts, impl = histogram_counts(routes_i64, num_bins, prefer_triton=True)
    oracle_counts = torch.bincount(routes_i64, minlength=num_bins).to(torch.long)
    correct = float(torch.equal(backend_counts, oracle_counts))

    return {
        "histogram_backend": impl,
        "histogram_backend_ms": backend_ms,
        "histogram_oracle_ms": oracle_ms,
        "histogram_correct": correct,
    }
