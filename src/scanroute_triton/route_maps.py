from __future__ import annotations

import torch

from .pack import perm_from_slots, slot_ids
from .rank import local_ranks
from .runtime import (
    TRITON_AVAILABLE,
    is_triton_ready,
    mark_triton_runtime_failure,
    tl,
    triton,
)

if TRITON_AVAILABLE:

    @triton.jit
    def _perm_inv_rank_fused_kernel(
        routes_ptr,
        offsets_ptr,
        cursor_ptr,
        perm_ptr,
        inv_ptr,
        n_items,
        num_bins,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_items
        routes = tl.load(routes_ptr + offs, mask=mask, other=0)
        valid = mask & (routes >= 0) & (routes < num_bins)
        routes_safe = tl.where(valid, routes, 0)
        rank = tl.atomic_add(
            cursor_ptr + routes_safe,
            tl.full((BLOCK,), 1, dtype=tl.int32),
            mask=valid,
        )
        base = tl.load(offsets_ptr + routes_safe, mask=valid, other=0)
        slot = base + rank
        tl.store(perm_ptr + slot, offs, mask=valid)
        tl.store(inv_ptr + offs, slot, mask=valid)


def _to_int32(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.int32 else x.to(torch.int32)


def _build_route_maps_torch(
    routes: torch.Tensor,
    offsets: torch.Tensor,
    num_bins: int,
    rank: torch.Tensor,
    *,
    validate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    slot = slot_ids(routes, offsets, rank, prefer_triton=False)
    n = routes.numel()
    if validate and n and (slot.min().item() < 0 or slot.max().item() >= n):
        raise RuntimeError("slot ids are out of bounds")
    perm = perm_from_slots(slot, n_items=n, prefer_triton=False)
    inv_perm = slot.to(torch.long)
    return perm, inv_perm


def _build_route_maps_split_triton(
    routes: torch.Tensor,
    offsets: torch.Tensor,
    rank: torch.Tensor,
    *,
    validate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    slot = slot_ids(routes, offsets, rank, prefer_triton=True)
    n = routes.numel()
    if validate and n and (slot.min().item() < 0 or slot.max().item() >= n):
        raise RuntimeError("slot ids are out of bounds")
    perm = perm_from_slots(slot, n_items=n, prefer_triton=True)
    inv_perm = slot.to(torch.long)
    return perm, inv_perm


def _build_route_maps_rank_fused_triton(
    routes: torch.Tensor,
    offsets: torch.Tensor,
    num_bins: int,
    *,
    validate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = routes.numel()
    if n == 0:
        empty = torch.empty(0, device=routes.device, dtype=torch.long)
        return empty, empty

    routes_i32 = _to_int32(routes)
    offsets_i32 = _to_int32(offsets)
    cursor_i32 = torch.zeros(num_bins, device=routes.device, dtype=torch.int32)
    perm_i32 = torch.empty(n, device=routes.device, dtype=torch.int32)
    inv_i32 = torch.empty(n, device=routes.device, dtype=torch.int32)

    block = 1024
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    _perm_inv_rank_fused_kernel[grid](
        routes_i32,
        offsets_i32,
        cursor_i32,
        perm_i32,
        inv_i32,
        n,
        num_bins,
        BLOCK=block,
    )

    perm = perm_i32.to(torch.long)
    inv_perm = inv_i32.to(torch.long)
    if validate and (inv_perm.min().item() < 0 or inv_perm.max().item() >= n):
        raise RuntimeError("fused triton rank->slot->perm produced out-of-bounds slots")
    return perm, inv_perm


def build_route_maps(
    routes: torch.Tensor,
    offsets: torch.Tensor,
    num_bins: int,
    *,
    prefer_triton: bool = True,
    validate: bool = False,
    use_fused: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    triton_ready = is_triton_ready(routes.device, prefer_triton=prefer_triton)
    if triton_ready:
        if use_fused:
            try:
                perm, inv_perm = _build_route_maps_rank_fused_triton(
                    routes, offsets, num_bins, validate=validate
                )
                return perm, inv_perm, "triton_fused_rank_slot_perm"
            except Exception:
                # Keep the Triton runtime alive and fall back to split map path.
                pass

        rank = local_ranks(
            routes, num_bins, prefer_triton=True, out_dtype=torch.int32
        )
        try:
            perm, inv_perm = _build_route_maps_split_triton(
                routes, offsets, rank, validate=validate
            )
            return perm, inv_perm, "triton_split_map"
        except Exception as exc:
            mark_triton_runtime_failure(exc)
            rank = local_ranks(
                routes, num_bins, prefer_triton=False, out_dtype=torch.long
            )
            perm, inv_perm = _build_route_maps_torch(
                routes, offsets, num_bins, rank, validate=validate
            )
            return perm, inv_perm, "torch_fallback_runtime"

    rank = local_ranks(routes, num_bins, prefer_triton=False, out_dtype=torch.long)
    perm, inv_perm = _build_route_maps_torch(
        routes, offsets, num_bins, rank, validate=validate
    )
    return perm, inv_perm, "torch_fallback"
