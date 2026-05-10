from __future__ import annotations

import warnings
from typing import Optional

import torch

from .core.schedule import RoutingSchedule, build_schedule as _build_schedule
from .core.schedule import route_stats as _route_stats

_DEPRECATION = (
    "scanroute.schedule is a compatibility shim in v0.2. "
    "Please migrate imports to scanroute.core.schedule."
)


def build_schedule(
    routes: torch.Tensor,
    num_bins: Optional[int] = None,
    *,
    backend: str = "torch_sort",
    stable: bool = True,
) -> RoutingSchedule:
    warnings.warn(_DEPRECATION, DeprecationWarning, stacklevel=2)
    return _build_schedule(routes, num_bins=num_bins, backend=backend, stable=stable)


def route_stats(schedule: RoutingSchedule) -> dict[str, float]:
    warnings.warn(_DEPRECATION, DeprecationWarning, stacklevel=2)
    return _route_stats(schedule)
