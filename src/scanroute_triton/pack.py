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
    def _slot_kernel(
        routes_ptr,
        offsets_ptr,
        ranks_ptr,
        slots_ptr,
        n_items,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_items
        routes = tl.load(routes_ptr + offs, mask=mask, other=0)
        ranks = tl.load(ranks_ptr + offs, mask=mask, other=0)
        base = tl.load(offsets_ptr + routes, mask=mask, other=0)
        tl.store(slots_ptr + offs, base + ranks, mask=mask)

    @triton.jit
    def _perm_from_slots_kernel(
        slots_ptr,
        perm_ptr,
        n_items,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_items
        slot = tl.load(slots_ptr + offs, mask=mask, other=0)
        tl.store(perm_ptr + slot, offs, mask=mask)

    @triton.jit
    def _pack_rows_kernel(
        x_ptr,
        slots_ptr,
        out_ptr,
        n_rows,
        n_cols,
        stride_x0,
        stride_x1,
        stride_o0,
        stride_o1,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
    ):
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)
        rows = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        cols = pid_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)

        row_mask = rows < n_rows
        col_mask = cols < n_cols
        mask = row_mask[:, None] & col_mask[None, :]

        dest_rows = tl.load(slots_ptr + rows, mask=row_mask, other=0)
        src_ptrs = x_ptr + rows[:, None] * stride_x0 + cols[None, :] * stride_x1
        dst_ptrs = out_ptr + dest_rows[:, None] * stride_o0 + cols[None, :] * stride_o1
        vals = tl.load(src_ptrs, mask=mask, other=0.0)
        tl.store(dst_ptrs, vals, mask=mask)

    @triton.jit
    def _unpack_rows_kernel(
        x_packed_ptr,
        slots_ptr,
        out_ptr,
        n_rows,
        n_cols,
        stride_x0,
        stride_x1,
        stride_o0,
        stride_o1,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
    ):
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)
        rows = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        cols = pid_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)

        row_mask = rows < n_rows
        col_mask = cols < n_cols
        mask = row_mask[:, None] & col_mask[None, :]

        src_rows = tl.load(slots_ptr + rows, mask=row_mask, other=0)
        src_ptrs = x_packed_ptr + src_rows[:, None] * stride_x0 + cols[None, :] * stride_x1
        dst_ptrs = out_ptr + rows[:, None] * stride_o0 + cols[None, :] * stride_o1
        vals = tl.load(src_ptrs, mask=mask, other=0.0)
        tl.store(dst_ptrs, vals, mask=mask)


def _to_int32(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.int32 else x.to(torch.int32)


def slot_ids(
    routes: torch.Tensor,
    offsets: torch.Tensor,
    local_rank: torch.Tensor,
    *,
    prefer_triton: bool = True,
) -> torch.Tensor:
    if routes.ndim != 1 or local_rank.ndim != 1:
        raise ValueError("routes and local_rank must both be 1D")
    if routes.numel() != local_rank.numel():
        raise ValueError("routes and local_rank must have the same length")

    if is_triton_ready(routes.device, prefer_triton=prefer_triton):
        try:
            n = routes.numel()
            out = torch.empty(n, device=routes.device, dtype=torch.int32)
            block = 1024
            grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
            _slot_kernel[grid](
                _to_int32(routes),
                _to_int32(offsets),
                _to_int32(local_rank),
                out,
                n,
                BLOCK=block,
            )
            return out.to(torch.long)
        except Exception as exc:
            mark_triton_runtime_failure(exc)
            pass

    routes_i64 = routes.to(torch.long)
    local_rank_i64 = local_rank.to(torch.long)
    offset_per_item = offsets.to(torch.long).index_select(0, routes_i64)
    return offset_per_item + local_rank_i64


def perm_from_slots(slot: torch.Tensor, n_items: int, *, prefer_triton: bool = True) -> torch.Tensor:
    if slot.ndim != 1:
        raise ValueError(f"slot must be 1D, got shape {tuple(slot.shape)}")
    if slot.numel() != n_items:
        raise ValueError(f"slot length {slot.numel()} does not match n_items={n_items}")

    if is_triton_ready(slot.device, prefer_triton=prefer_triton):
        try:
            perm = torch.empty(n_items, device=slot.device, dtype=torch.int32)
            block = 1024
            grid = lambda meta: (triton.cdiv(n_items, meta["BLOCK"]),)
            _perm_from_slots_kernel[grid](_to_int32(slot), perm, n_items, BLOCK=block)
            return perm.to(torch.long)
        except Exception as exc:
            mark_triton_runtime_failure(exc)
            pass

    perm = torch.empty(n_items, device=slot.device, dtype=torch.long)
    src = torch.arange(n_items, device=slot.device, dtype=torch.long)
    perm.scatter_(0, slot.to(torch.long), src)
    return perm


def pack_with_slots(
    x: torch.Tensor, slot: torch.Tensor, *, dim: int = 0, prefer_triton: bool = True
) -> torch.Tensor:
    dim = dim % x.ndim
    if x.shape[dim] != slot.numel():
        raise ValueError(
            f"x.shape[{dim}]={x.shape[dim]} does not match slot length={slot.numel()}"
        )

    if is_triton_ready(x.device, prefer_triton=prefer_triton):
        try:
            moved = x.movedim(dim, 0).contiguous()
            n_rows = moved.shape[0]
            n_cols = moved.numel() // n_rows
            x2 = moved.view(n_rows, n_cols)
            out2 = torch.empty_like(x2)

            grid = lambda meta: (
                triton.cdiv(n_rows, meta["BLOCK_ROWS"]),
                triton.cdiv(n_cols, meta["BLOCK_COLS"]),
            )
            _pack_rows_kernel[grid](
                x2,
                _to_int32(slot),
                out2,
                n_rows,
                n_cols,
                x2.stride(0),
                x2.stride(1),
                out2.stride(0),
                out2.stride(1),
                BLOCK_ROWS=64,
                BLOCK_COLS=64,
            )
            return out2.view(moved.shape).movedim(0, dim)
        except Exception as exc:
            mark_triton_runtime_failure(exc)
            pass

    slot_i64 = slot.to(torch.long)
    moved = x.movedim(dim, 0)
    out = torch.empty_like(moved)
    out.index_copy_(0, slot_i64, moved)
    return out.movedim(0, dim)


def unpack_with_slots(x_packed: torch.Tensor, slot: torch.Tensor, *, dim: int = 0) -> torch.Tensor:
    dim = dim % x_packed.ndim
    if x_packed.shape[dim] != slot.numel():
        raise ValueError(
            f"x_packed.shape[{dim}]={x_packed.shape[dim]} does not match slot length={slot.numel()}"
        )
    if is_triton_ready(x_packed.device, prefer_triton=True):
        try:
            moved = x_packed.movedim(dim, 0).contiguous()
            n_rows = moved.shape[0]
            n_cols = moved.numel() // n_rows
            x2 = moved.view(n_rows, n_cols)
            out2 = torch.empty_like(x2)

            grid = lambda meta: (
                triton.cdiv(n_rows, meta["BLOCK_ROWS"]),
                triton.cdiv(n_cols, meta["BLOCK_COLS"]),
            )
            _unpack_rows_kernel[grid](
                x2,
                _to_int32(slot),
                out2,
                n_rows,
                n_cols,
                x2.stride(0),
                x2.stride(1),
                out2.stride(0),
                out2.stride(1),
                BLOCK_ROWS=64,
                BLOCK_COLS=64,
            )
            return out2.view(moved.shape).movedim(0, dim)
        except Exception as exc:
            mark_triton_runtime_failure(exc)
            pass

    inv = slot.to(torch.long)
    return x_packed.index_select(dim, inv)
