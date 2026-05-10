from __future__ import annotations

import warnings
from typing import Callable, Iterator, Tuple

import torch

from .core.ops import (
    grouped_linear as _grouped_linear,
    pack as _pack,
    segment_slices as _segment_slices,
    segmented_apply as _segmented_apply,
    unpack as _unpack,
)
from .core.schedule import RoutingSchedule

_DEPRECATION = (
    "scanroute.ops is a compatibility shim in v0.2. "
    "Please migrate imports to scanroute.core.ops."
)


def pack(x: torch.Tensor, schedule: RoutingSchedule, *, dim: int = 0) -> torch.Tensor:
    warnings.warn(_DEPRECATION, DeprecationWarning, stacklevel=2)
    return _pack(x, schedule, dim=dim)


def unpack(x_packed: torch.Tensor, schedule: RoutingSchedule, *, dim: int = 0) -> torch.Tensor:
    warnings.warn(_DEPRECATION, DeprecationWarning, stacklevel=2)
    return _unpack(x_packed, schedule, dim=dim)


def segment_slices(schedule: RoutingSchedule) -> Iterator[Tuple[int, slice]]:
    warnings.warn(_DEPRECATION, DeprecationWarning, stacklevel=2)
    yield from _segment_slices(schedule)


def segmented_apply(
    x_packed: torch.Tensor,
    schedule: RoutingSchedule,
    fn: Callable[[int, torch.Tensor], torch.Tensor],
    *,
    dim: int = 0,
) -> torch.Tensor:
    warnings.warn(_DEPRECATION, DeprecationWarning, stacklevel=2)
    return _segmented_apply(x_packed, schedule, fn, dim=dim)


def grouped_linear(
    x_packed: torch.Tensor,
    schedule: RoutingSchedule,
    weights: torch.Tensor,
    *,
    dim: int = 0,
) -> torch.Tensor:
    warnings.warn(_DEPRECATION, DeprecationWarning, stacklevel=2)
    return _grouped_linear(x_packed, schedule, weights, dim=dim)
