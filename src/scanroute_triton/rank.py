from __future__ import annotations

import torch

from .runtime import (
    TRITON_AVAILABLE,
    is_triton_ready,
    mark_triton_runtime_failure,
    tl,
    triton,
)

if TRITON_AVAILABLE:

    @triton.jit
    def _local_rank_kernel(
        routes_ptr,
        cursor_ptr,
        out_rank_ptr,
        n_items,
        num_bins,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_items
        routes = tl.load(routes_ptr + offs, mask=mask, other=0)
        valid = mask & (routes >= 0) & (routes < num_bins)
        prev = tl.atomic_add(cursor_ptr + routes, tl.full((BLOCK,), 1, dtype=tl.int32), mask=valid)
        tl.store(out_rank_ptr + offs, prev, mask=valid)


def _local_ranks_triton(routes: torch.Tensor, num_bins: int) -> torch.Tensor:
    n = routes.numel()
    out = torch.empty(n, device=routes.device, dtype=torch.int32)
    if n == 0:
        return out

    routes_i32 = routes.to(torch.int32)
    cursor = torch.zeros(num_bins, device=routes.device, dtype=torch.int32)
    block = 1024
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    _local_rank_kernel[grid](routes_i32, cursor, out, n, num_bins, BLOCK=block)
    return out


def _local_ranks_torch(routes: torch.Tensor, num_bins: int) -> torch.Tensor:
    routes_i64 = routes.to(torch.long)
    n = routes_i64.numel()
    if n == 0:
        return torch.empty(0, device=routes.device, dtype=torch.long)
    if num_bins == 0:
        raise ValueError("num_bins=0 is invalid when routes is non-empty")

    bins = torch.arange(num_bins, device=routes.device, dtype=torch.long)
    matches = routes_i64.unsqueeze(1) == bins.unsqueeze(0)
    prefix = matches.to(torch.long).cumsum(dim=0) - 1
    return prefix.gather(1, routes_i64.unsqueeze(1)).squeeze(1)


def local_ranks(
    routes: torch.Tensor,
    num_bins: int,
    *,
    prefer_triton: bool = True,
    out_dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    """Compute local ranks for each source item."""
    if routes.ndim != 1:
        raise ValueError(f"routes must be 1D, got shape {tuple(routes.shape)}")
    if num_bins < 0:
        raise ValueError(f"num_bins must be non-negative, got {num_bins}")
    if out_dtype not in (torch.int32, torch.int64, torch.long):
        raise TypeError(f"out_dtype must be an integer dtype, got {out_dtype}")

    if is_triton_ready(routes.device, prefer_triton=prefer_triton):
        try:
            out = _local_ranks_triton(routes, num_bins)
            return out if out_dtype == torch.int32 else out.to(out_dtype)
        except Exception as exc:
            mark_triton_runtime_failure(exc)
            out = _local_ranks_torch(routes, num_bins)
            return out.to(out_dtype)
    out = _local_ranks_torch(routes, num_bins)
    return out.to(out_dtype)
