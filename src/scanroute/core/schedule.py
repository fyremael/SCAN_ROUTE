from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch

from scanroute.backends import (
    IMPLEMENTED_BACKENDS,
    PLANNED_BACKENDS,
    is_backend_implemented,
    normalize_backend,
)


@dataclass(frozen=True)
class RoutingSchedule:
    """A destination-major routing schedule."""

    routes: torch.Tensor
    num_bins: int
    counts: torch.Tensor
    offsets: torch.Tensor
    perm: torch.Tensor
    inv_perm: torch.Tensor
    sorted_routes: torch.Tensor
    backend: str = "torch_sort"
    counts_impl: str = "unknown"
    map_impl: str = "unknown"

    @property
    def n_items(self) -> int:
        return int(self.routes.numel())

    @property
    def device(self) -> torch.device:
        return self.routes.device

    def slice_for(self, bin_id: int) -> slice:
        if not (0 <= bin_id < self.num_bins):
            raise IndexError(f"bin_id={bin_id} is outside [0, {self.num_bins})")
        start = int(self.offsets[bin_id].item())
        end = int(self.offsets[bin_id + 1].item())
        return slice(start, end)


def _validate_routes(
    routes: torch.Tensor, num_bins: Optional[int], *, check_bounds: bool = True
) -> int:
    if routes.ndim != 1:
        raise ValueError(f"routes must be 1D, got shape {tuple(routes.shape)}")

    if routes.dtype not in (torch.int32, torch.int64, torch.long):
        raise TypeError(f"routes must be an integer tensor, got dtype={routes.dtype}")

    if routes.numel() == 0:
        if num_bins is None:
            raise ValueError("num_bins must be supplied when routes is empty")
        if num_bins < 0:
            raise ValueError("num_bins must be non-negative")
        return int(num_bins)

    if num_bins is not None and not check_bounds:
        inferred = int(num_bins)
        if inferred < 0:
            raise ValueError("num_bins must be non-negative")
        return inferred

    min_route = int(routes.min().item())
    if min_route < 0:
        raise ValueError("routes must be non-negative")

    max_route = int(routes.max().item())
    inferred = max_route + 1 if num_bins is None else int(num_bins)
    if inferred <= max_route:
        raise ValueError(
            f"num_bins={inferred} must be greater than max route id {max_route}"
        )

    return inferred


def _empty_schedule(routes_i64: torch.Tensor, num_bins: int, backend: str) -> RoutingSchedule:
    empty = torch.empty(0, device=routes_i64.device, dtype=torch.long)
    counts = torch.zeros(num_bins, device=routes_i64.device, dtype=torch.long)
    offsets = torch.zeros(num_bins + 1, device=routes_i64.device, dtype=torch.long)
    return RoutingSchedule(
        routes=routes_i64,
        num_bins=num_bins,
        counts=counts,
        offsets=offsets,
        perm=empty,
        inv_perm=empty,
        sorted_routes=empty,
        backend=backend,
        counts_impl="empty",
        map_impl="empty",
    )


def _build_torch_sort_schedule(
    routes_i64: torch.Tensor, num_bins: int, *, backend_name: str, stable: bool
) -> RoutingSchedule:
    n = routes_i64.numel()
    if n == 0:
        return _empty_schedule(routes_i64, num_bins, backend_name)

    try:
        perm = torch.argsort(routes_i64, stable=stable)
    except TypeError:
        perm = torch.argsort(routes_i64)

    sorted_routes = routes_i64.index_select(0, perm)
    counts = torch.bincount(routes_i64, minlength=num_bins).to(torch.long)
    offsets = torch.empty(num_bins + 1, device=routes_i64.device, dtype=torch.long)
    offsets[0] = 0
    offsets[1:] = torch.cumsum(counts, dim=0)

    inv_perm = torch.empty_like(perm)
    inv_perm.scatter_(0, perm, torch.arange(n, device=routes_i64.device, dtype=torch.long))

    return RoutingSchedule(
        routes=routes_i64,
        num_bins=num_bins,
        counts=counts,
        offsets=offsets,
        perm=perm,
        inv_perm=inv_perm,
        sorted_routes=sorted_routes,
        backend=backend_name,
        counts_impl="torch_bincount",
        map_impl="torch_argsort_perm",
    )


def build_schedule(
    routes: torch.Tensor,
    num_bins: Optional[int] = None,
    *,
    backend: str = "torch_sort",
    stable: bool = True,
) -> RoutingSchedule:
    """Build a routing schedule from a torch route vector."""
    backend_name = normalize_backend(backend)
    if not is_backend_implemented(backend_name):
        implemented = ", ".join(sorted(IMPLEMENTED_BACKENDS))
        planned = ", ".join(sorted(PLANNED_BACKENDS))
        raise NotImplementedError(
            f"backend={backend_name!r} is not implemented in scanroute v0.4.0. "
            f"Implemented backends: {implemented}. Planned backends: {planned}."
        )

    routes_i64 = routes.to(torch.long)
    triton_cuda_fast_validate = (
        backend_name == "triton_scan" and num_bins is not None and routes_i64.is_cuda
    )
    k = _validate_routes(routes_i64, num_bins, check_bounds=not triton_cuda_fast_validate)

    if backend_name == "torch_sort":
        return _build_torch_sort_schedule(
            routes_i64, k, backend_name=backend_name, stable=stable
        )

    if backend_name == "triton_scan":
        from scanroute_triton.schedule import build_schedule_triton

        return build_schedule_triton(
            routes_i64,
            k,
            stable=stable,
            check_bounds=triton_cuda_fast_validate,
        )

    # Defensive branch: registry and dispatcher should stay aligned.
    raise NotImplementedError(f"backend={backend_name!r} has no dispatcher")


def route_stats(schedule: RoutingSchedule) -> Dict[str, float]:
    """Compute scalar routing diagnostics."""
    counts = schedule.counts
    n = float(schedule.n_items)
    k = float(schedule.num_bins)

    if schedule.num_bins == 0:
        return {
            "n_items": n,
            "num_bins": k,
            "max_load": 0.0,
            "mean_load": 0.0,
            "imbalance_ratio": 0.0,
            "empty_bin_fraction": 0.0,
            "route_entropy": 0.0,
            "route_entropy_norm": 0.0,
        }

    max_load = float(counts.max().item()) if counts.numel() else 0.0
    mean_load = n / k if k > 0 else 0.0
    imbalance = max_load / mean_load if mean_load > 0 else 0.0
    empty_fraction = float((counts == 0).float().mean().item())

    if n > 0:
        p = counts.float() / n
        p = p[p > 0]
        entropy = float((-p * torch.log(p)).sum().item())
        entropy_norm = entropy / float(torch.log(torch.tensor(k)).item()) if k > 1 else 1.0
    else:
        entropy = 0.0
        entropy_norm = 0.0

    return {
        "n_items": n,
        "num_bins": k,
        "max_load": max_load,
        "mean_load": mean_load,
        "imbalance_ratio": imbalance,
        "empty_bin_fraction": empty_fraction,
        "route_entropy": entropy,
        "route_entropy_norm": entropy_norm,
    }
