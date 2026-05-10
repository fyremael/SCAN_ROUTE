from __future__ import annotations

from typing import Callable, Iterator, Tuple

import torch

from .schedule import RoutingSchedule


def _move_index_to_dim(index: torch.Tensor, device: torch.device) -> torch.Tensor:
    if index.device != device:
        return index.to(device)
    return index


def _pack_backend_fastpath(
    x: torch.Tensor, schedule: RoutingSchedule, *, dim: int
) -> torch.Tensor | None:
    if schedule.backend != "triton_scan":
        return None
    try:
        from scanroute_triton.pack import pack_with_slots

        slot = _move_index_to_dim(schedule.inv_perm, x.device)
        return pack_with_slots(x, slot, dim=dim, prefer_triton=True)
    except Exception:
        return None


def _unpack_backend_fastpath(
    x_packed: torch.Tensor, schedule: RoutingSchedule, *, dim: int
) -> torch.Tensor | None:
    if schedule.backend != "triton_scan":
        return None
    try:
        from scanroute_triton.pack import unpack_with_slots

        slot = _move_index_to_dim(schedule.inv_perm, x_packed.device)
        return unpack_with_slots(x_packed, slot, dim=dim)
    except Exception:
        return None


def pack(x: torch.Tensor, schedule: RoutingSchedule, *, dim: int = 0) -> torch.Tensor:
    """Pack x into destination-major order along dim."""
    dim = dim % x.ndim
    if x.shape[dim] != schedule.n_items:
        raise ValueError(
            f"x.shape[{dim}]={x.shape[dim]} does not match schedule.n_items={schedule.n_items}"
        )
    fast = _pack_backend_fastpath(x, schedule, dim=dim)
    if fast is not None:
        return fast
    perm = _move_index_to_dim(schedule.perm, x.device)
    return x.index_select(dim, perm)


def unpack(x_packed: torch.Tensor, schedule: RoutingSchedule, *, dim: int = 0) -> torch.Tensor:
    """Restore packed tensor to original order along dim."""
    dim = dim % x_packed.ndim
    if x_packed.shape[dim] != schedule.n_items:
        raise ValueError(
            f"x_packed.shape[{dim}]={x_packed.shape[dim]} does not match "
            f"schedule.n_items={schedule.n_items}"
        )
    fast = _unpack_backend_fastpath(x_packed, schedule, dim=dim)
    if fast is not None:
        return fast
    inv = _move_index_to_dim(schedule.inv_perm, x_packed.device)
    return x_packed.index_select(dim, inv)


def segment_slices(schedule: RoutingSchedule) -> Iterator[Tuple[int, slice]]:
    """Yield (bin_id, packed_slice) pairs for the schedule."""
    for k in range(schedule.num_bins):
        yield k, schedule.slice_for(k)


def segmented_apply(
    x_packed: torch.Tensor,
    schedule: RoutingSchedule,
    fn: Callable[[int, torch.Tensor], torch.Tensor],
    *,
    dim: int = 0,
) -> torch.Tensor:
    """Apply a Python callback independently to each packed destination segment."""
    dim = dim % x_packed.ndim
    if x_packed.shape[dim] != schedule.n_items:
        raise ValueError(
            f"x_packed.shape[{dim}]={x_packed.shape[dim]} does not match "
            f"schedule.n_items={schedule.n_items}"
        )

    outputs = []
    for bin_id, sl in segment_slices(schedule):
        length = sl.stop - sl.start
        if length == 0:
            continue
        chunk = x_packed.narrow(dim, sl.start, length)
        outputs.append(fn(bin_id, chunk))

    if not outputs:
        return x_packed.new_empty(x_packed.shape)

    return torch.cat(outputs, dim=dim)


def grouped_linear(
    x_packed: torch.Tensor,
    schedule: RoutingSchedule,
    weights: torch.Tensor,
    *,
    dim: int = 0,
) -> torch.Tensor:
    """Reference grouped linear over packed destination segments.

    Args:
        x_packed:
            Packed tensor with schedule.n_items entries along dim and input feature
            size on the trailing dimension.
        schedule:
            Routing schedule that defines per-destination slices.
        weights:
            Tensor with shape [K, d_in, d_out].
        dim:
            Packed item dimension.
    """
    if weights.ndim != 3:
        raise ValueError(f"weights must have shape [K, d_in, d_out], got {tuple(weights.shape)}")
    if weights.shape[0] != schedule.num_bins:
        raise ValueError(
            f"weights.shape[0]={weights.shape[0]} does not match schedule.num_bins={schedule.num_bins}"
        )

    dim = dim % x_packed.ndim
    if x_packed.shape[dim] != schedule.n_items:
        raise ValueError(
            f"x_packed.shape[{dim}]={x_packed.shape[dim]} does not match "
            f"schedule.n_items={schedule.n_items}"
        )

    x_work = x_packed.movedim(dim, 0)
    d_in = x_work.shape[-1]
    if weights.shape[1] != d_in:
        raise ValueError(f"weights d_in={weights.shape[1]} does not match x feature size={d_in}")

    d_out = int(weights.shape[2])
    out = x_work.new_empty((*x_work.shape[:-1], d_out))

    for bin_id, sl in segment_slices(schedule):
        length = sl.stop - sl.start
        if length == 0:
            continue
        w = weights[bin_id].to(device=x_work.device, dtype=x_work.dtype)
        chunk = x_work.narrow(0, sl.start, length)
        out.narrow(0, sl.start, length).copy_(chunk @ w)

    return out.movedim(0, dim)
