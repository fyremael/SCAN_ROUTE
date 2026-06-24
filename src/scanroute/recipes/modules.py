from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from scanroute.core.ops import grouped_linear, segment_slices, unpack
from scanroute.core.schedule import RoutingSchedule

from .core import (
    no_unpack_chain,
    schedule_reuse_step,
    token_to_expert_dispatch_restore,
)
from .types import ScheduleReuseMode, UnpackPolicy


@dataclass(frozen=True)
class RecipeModuleConfig:
    backend: str = "torch_sort"
    route_dist: str = "uniform"
    schedule_reuse_mode: ScheduleReuseMode = "never"
    unpack_policy: UnpackPolicy = "with_unpack"


class GroupedLinearExpertBlock(nn.Module):
    """Grouped linear expert block operating on packed tensors."""

    def __init__(
        self,
        num_experts: int,
        d_in: int,
        d_out: int,
        *,
        bias: bool = True,
        config: RecipeModuleConfig | None = None,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.config = RecipeModuleConfig() if config is None else config
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.d_in, self.d_out))
        self.bias = (
            nn.Parameter(torch.empty(self.num_experts, self.d_out)) if bias else None
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for expert in range(self.num_experts):
            nn.init.xavier_uniform_(self.weight[expert])
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x_packed: torch.Tensor, schedule: RoutingSchedule) -> torch.Tensor:
        y_packed = grouped_linear(x_packed, schedule, self.weight)
        if self.bias is None:
            return y_packed
        work = y_packed.clone()
        for bin_id, sl in segment_slices(schedule):
            length = sl.stop - sl.start
            if length <= 0:
                continue
            work.narrow(0, sl.start, length).add_(self.bias[bin_id].to(work))
        return work


class RoutedExpertBlock(nn.Module):
    """Dispatch -> grouped expert linear -> optional unpack."""

    def __init__(
        self,
        num_experts: int,
        d_model: int,
        *,
        backend: str = "torch_sort",
        route_dist: str = "uniform",
        schedule_reuse_mode: ScheduleReuseMode = "never",
        unpack_policy: UnpackPolicy = "with_unpack",
    ) -> None:
        super().__init__()
        self.config = RecipeModuleConfig(
            backend=backend,
            route_dist=route_dist,
            schedule_reuse_mode=schedule_reuse_mode,
            unpack_policy=unpack_policy,
        )
        self.experts = GroupedLinearExpertBlock(
            num_experts=num_experts,
            d_in=d_model,
            d_out=d_model,
            bias=True,
            config=self.config,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        routes: torch.Tensor | None = None,
        schedule: RoutingSchedule | None = None,
        unpack_policy: UnpackPolicy | None = None,
        return_schedule: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, RoutingSchedule]:
        policy = self.config.unpack_policy if unpack_policy is None else unpack_policy
        out = token_to_expert_dispatch_restore(
            x=x,
            routes=routes,
            weights=self.experts.weight,
            bias=self.experts.bias,
            num_bins=self.experts.num_experts,
            backend=self.config.backend,
            route_dist=self.config.route_dist,
            schedule_reuse_mode=self.config.schedule_reuse_mode,
            schedule=schedule,
            unpack_policy=policy,
        )
        y = out.y if policy == "with_unpack" else out.y_packed
        if y is None:
            raise RuntimeError("unexpected missing output for unpack policy")
        if return_schedule:
            return y, out.schedule
        return y


class PackedChainBlock(nn.Module):
    """Two-stage packed chain with optional unpack."""

    def __init__(
        self,
        num_experts: int,
        d_model: int,
        *,
        backend: str = "torch_sort",
        route_dist: str = "uniform",
        schedule_reuse_mode: ScheduleReuseMode = "never",
        unpack_policy: UnpackPolicy = "no_unpack",
        activation: Literal["relu", "gelu"] = "relu",
    ) -> None:
        super().__init__()
        self.config = RecipeModuleConfig(
            backend=backend,
            route_dist=route_dist,
            schedule_reuse_mode=schedule_reuse_mode,
            unpack_policy=unpack_policy,
        )
        self.stage1 = GroupedLinearExpertBlock(num_experts, d_model, d_model, config=self.config)
        self.stage2 = GroupedLinearExpertBlock(num_experts, d_model, d_model, config=self.config)
        self.activation_name = activation

    def _activation(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "relu":
            return torch.relu(x)
        if self.activation_name == "gelu":
            return torch.nn.functional.gelu(x)
        raise ValueError(f"unsupported activation={self.activation_name!r}")

    def forward(
        self,
        x: torch.Tensor,
        *,
        routes: torch.Tensor | None = None,
        schedule: RoutingSchedule | None = None,
        unpack_policy: UnpackPolicy | None = None,
        return_schedule: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, RoutingSchedule]:
        policy = self.config.unpack_policy if unpack_policy is None else unpack_policy
        out = no_unpack_chain(
            x=x,
            routes=routes,
            weights=[self.stage1.weight, self.stage2.weight],
            biases=[self.stage1.bias, self.stage2.bias],
            num_bins=self.stage1.num_experts,
            backend=self.config.backend,
            route_dist=self.config.route_dist,
            schedule_reuse_mode=self.config.schedule_reuse_mode,
            schedule=schedule,
            unpack_policy=policy,
            activation=self._activation,
        )
        y = out.y if policy == "with_unpack" else out.y_packed
        if y is None:
            raise RuntimeError("unexpected missing output for unpack policy")
        if return_schedule:
            return y, out.schedule
        return y


class ScheduleReuseExpertBlock(nn.Module):
    """Schedule-reuse focused repeated grouped-linear expert block."""

    def __init__(
        self,
        num_experts: int,
        d_model: int,
        *,
        payload_repeats: int = 3,
        backend: str = "torch_sort",
        route_dist: str = "uniform",
        schedule_reuse_mode: ScheduleReuseMode = "reuse_if_provided",
        unpack_policy: UnpackPolicy = "with_unpack",
    ) -> None:
        super().__init__()
        self.config = RecipeModuleConfig(
            backend=backend,
            route_dist=route_dist,
            schedule_reuse_mode=schedule_reuse_mode,
            unpack_policy=unpack_policy,
        )
        self.payload_repeats = max(1, int(payload_repeats))
        self.block = GroupedLinearExpertBlock(num_experts, d_model, d_model, config=self.config)

    def forward(
        self,
        x: torch.Tensor,
        *,
        routes: torch.Tensor | None = None,
        schedule: RoutingSchedule | None = None,
        unpack_policy: UnpackPolicy | None = None,
        return_schedule: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, RoutingSchedule]:
        policy = self.config.unpack_policy if unpack_policy is None else unpack_policy
        out = schedule_reuse_step(
            x=x,
            routes=routes,
            weight=self.block.weight,
            bias=self.block.bias,
            num_bins=self.block.num_experts,
            payload_repeats=self.payload_repeats,
            backend=self.config.backend,
            route_dist=self.config.route_dist,
            schedule_reuse_mode=self.config.schedule_reuse_mode,
            schedule=schedule,
            unpack_policy=policy,
            activation=torch.relu,
        )
        y = out.y if policy == "with_unpack" else out.y_packed
        if y is None:
            raise RuntimeError("unexpected missing output for unpack policy")
        if return_schedule:
            return y, out.schedule
        return y
