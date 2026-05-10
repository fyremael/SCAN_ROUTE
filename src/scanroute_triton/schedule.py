from __future__ import annotations

import torch

from scanroute.core.schedule import RoutingSchedule
from scanroute_triton.histogram import histogram_counts
from scanroute_triton.route_maps import build_route_maps
from scanroute_triton.scan import exclusive_scan


def build_schedule_triton(
    routes: torch.Tensor,
    num_bins: int,
    *,
    stable: bool = True,
    check_bounds: bool = False,
) -> RoutingSchedule:
    """Experimental triton-style schedule path with safe torch fallback."""
    del stable  # The current rank construction is stable by design.

    routes_i64 = routes.to(torch.long)
    n = routes_i64.numel()

    counts, _impl = histogram_counts(routes_i64, num_bins, prefer_triton=True)
    if check_bounds and n and int(counts.sum().item()) != n:
        raise ValueError(
            f"routes must be within [0, {num_bins}) for backend='triton_scan'"
        )
    offsets = exclusive_scan(counts)

    if n == 0:
        empty = torch.empty(0, device=routes.device, dtype=torch.long)
        return RoutingSchedule(
            routes=routes_i64,
            num_bins=num_bins,
            counts=counts.to(torch.long),
            offsets=offsets.to(torch.long),
            perm=empty,
            inv_perm=empty,
            sorted_routes=empty,
            backend="triton_scan",
            counts_impl=str(_impl),
            map_impl="empty",
        )

    perm, inv_perm, _map_impl = build_route_maps(
        routes_i64,
        offsets,
        num_bins,
        prefer_triton=True,
        validate=False,
        use_fused=True,
    )
    sorted_routes = routes_i64.index_select(0, perm)

    return RoutingSchedule(
        routes=routes_i64,
        num_bins=num_bins,
        counts=counts.to(torch.long),
        offsets=offsets.to(torch.long),
        perm=perm,
        inv_perm=inv_perm,
        sorted_routes=sorted_routes,
        backend="triton_scan",
        counts_impl=str(_impl),
        map_impl=str(_map_impl),
    )
