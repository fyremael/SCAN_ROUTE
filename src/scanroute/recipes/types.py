from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from scanroute.core.schedule import RoutingSchedule

RecipeId = Literal[
    "token_to_expert_dispatch_restore",
    "no_unpack_chain",
    "schedule_reuse_step",
]
ScheduleReuseMode = Literal["never", "reuse_if_provided"]
UnpackPolicy = Literal["with_unpack", "no_unpack"]


@dataclass(frozen=True)
class RecipeConfig:
    recipe_id: RecipeId
    backend: str = "torch_sort"
    route_dist: str = "uniform"
    schedule_reuse_mode: ScheduleReuseMode = "never"
    unpack_policy: UnpackPolicy = "with_unpack"
    payload_repeats: int = 2


@dataclass(frozen=True)
class PreparedDispatch:
    x: torch.Tensor
    routes: torch.Tensor
    schedule: RoutingSchedule
    x_packed: torch.Tensor


@dataclass(frozen=True)
class RecipeOutput:
    config: RecipeConfig
    x: torch.Tensor
    routes: torch.Tensor
    schedule: RoutingSchedule
    x_packed: torch.Tensor
    y_packed: torch.Tensor
    y: torch.Tensor | None
