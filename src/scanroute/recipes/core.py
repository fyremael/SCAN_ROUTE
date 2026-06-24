from __future__ import annotations

from collections.abc import Sequence
from typing import Callable

import torch

from scanroute.core.distributions import generate_routes
from scanroute.core.ops import grouped_linear, pack, segment_slices, unpack
from scanroute.core.schedule import RoutingSchedule, build_schedule

from .types import PreparedDispatch, RecipeConfig, RecipeOutput, ScheduleReuseMode, UnpackPolicy

VALID_RECIPE_IDS = (
    "token_to_expert_dispatch_restore",
    "no_unpack_chain",
    "schedule_reuse_step",
)
VALID_SCHEDULE_REUSE_MODES = ("never", "reuse_if_provided")
VALID_UNPACK_POLICIES = ("with_unpack", "no_unpack")


def _validate_schedule_reuse_mode(schedule_reuse_mode: ScheduleReuseMode) -> None:
    if schedule_reuse_mode not in VALID_SCHEDULE_REUSE_MODES:
        raise ValueError(
            f"Unknown schedule_reuse_mode={schedule_reuse_mode!r}. "
            f"Valid values: {', '.join(VALID_SCHEDULE_REUSE_MODES)}"
        )


def _validate_unpack_policy(unpack_policy: UnpackPolicy) -> None:
    if unpack_policy not in VALID_UNPACK_POLICIES:
        raise ValueError(
            f"Unknown unpack_policy={unpack_policy!r}. "
            f"Valid values: {', '.join(VALID_UNPACK_POLICIES)}"
        )


def resolve_routes(
    *,
    x: torch.Tensor,
    routes: torch.Tensor | None,
    num_bins: int,
    route_dist: str,
    zipf_alpha: float = 1.2,
    block_size: int = 128,
    collapse_noise_fraction: float = 0.0,
    collapse_bin: int = 0,
) -> torch.Tensor:
    if x.ndim < 2:
        raise ValueError(f"x must be at least rank-2, got shape={tuple(x.shape)}")
    n_items = int(x.shape[0])
    if routes is not None:
        if routes.ndim != 1:
            raise ValueError(f"routes must be 1D, got shape={tuple(routes.shape)}")
        if routes.numel() != n_items:
            raise ValueError(
                f"routes length={routes.numel()} does not match x.shape[0]={n_items}"
            )
        return routes.to(device=x.device, dtype=torch.long)

    return generate_routes(
        n_items,
        num_bins,
        dist=route_dist,
        device=x.device,
        zipf_alpha=zipf_alpha,
        block_size=block_size,
        collapse_noise_fraction=collapse_noise_fraction,
        collapse_bin=collapse_bin,
    )


def prepare_dispatch(
    *,
    x: torch.Tensor,
    routes: torch.Tensor | None,
    num_bins: int,
    backend: str,
    route_dist: str,
    schedule_reuse_mode: ScheduleReuseMode = "never",
    schedule: RoutingSchedule | None = None,
    zipf_alpha: float = 1.2,
    block_size: int = 128,
    collapse_noise_fraction: float = 0.0,
    collapse_bin: int = 0,
) -> PreparedDispatch:
    _validate_schedule_reuse_mode(schedule_reuse_mode)
    routes_resolved = resolve_routes(
        x=x,
        routes=routes,
        num_bins=num_bins,
        route_dist=route_dist,
        zipf_alpha=zipf_alpha,
        block_size=block_size,
        collapse_noise_fraction=collapse_noise_fraction,
        collapse_bin=collapse_bin,
    )

    use_reused = schedule is not None and schedule_reuse_mode == "reuse_if_provided"
    if use_reused:
        sched = schedule
        if sched is None:
            raise ValueError("schedule_reuse_mode requested but schedule is None")
        if sched.n_items != int(x.shape[0]):
            raise ValueError(
                f"schedule.n_items={sched.n_items} does not match x.shape[0]={x.shape[0]}"
            )
        if sched.num_bins != int(num_bins):
            raise ValueError(
                f"schedule.num_bins={sched.num_bins} does not match num_bins={num_bins}"
            )
    else:
        sched = build_schedule(routes_resolved, num_bins=num_bins, backend=backend)

    x_packed = pack(x, sched)
    return PreparedDispatch(
        x=x,
        routes=routes_resolved,
        schedule=sched,
        x_packed=x_packed,
    )


def add_group_bias(
    y_packed: torch.Tensor, schedule: RoutingSchedule, bias: torch.Tensor, *, dim: int = 0
) -> torch.Tensor:
    if bias.ndim != 2:
        raise ValueError(
            f"bias must have shape [K, d_out], got shape={tuple(bias.shape)}"
        )
    if bias.shape[0] != schedule.num_bins:
        raise ValueError(
            f"bias.shape[0]={bias.shape[0]} does not match schedule.num_bins={schedule.num_bins}"
        )
    work = y_packed.movedim(dim, 0).clone()
    for bin_id, sl in segment_slices(schedule):
        length = sl.stop - sl.start
        if length <= 0:
            continue
        bias_row = bias[bin_id].to(device=work.device, dtype=work.dtype)
        work.narrow(0, sl.start, length).add_(bias_row)
    return work.movedim(0, dim)


def apply_grouped_linear(
    x_packed: torch.Tensor,
    schedule: RoutingSchedule,
    weights: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    dim: int = 0,
) -> torch.Tensor:
    y_packed = grouped_linear(x_packed, schedule, weights, dim=dim)
    if bias is not None:
        return add_group_bias(y_packed, schedule, bias, dim=dim)
    return y_packed


def token_to_expert_dispatch_restore(
    *,
    x: torch.Tensor,
    weights: torch.Tensor,
    num_bins: int,
    routes: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    backend: str = "torch_sort",
    route_dist: str = "uniform",
    schedule_reuse_mode: ScheduleReuseMode = "never",
    schedule: RoutingSchedule | None = None,
    unpack_policy: UnpackPolicy = "with_unpack",
) -> RecipeOutput:
    _validate_unpack_policy(unpack_policy)
    prepared = prepare_dispatch(
        x=x,
        routes=routes,
        num_bins=num_bins,
        backend=backend,
        route_dist=route_dist,
        schedule_reuse_mode=schedule_reuse_mode,
        schedule=schedule,
    )
    y_packed = apply_grouped_linear(prepared.x_packed, prepared.schedule, weights, bias=bias)
    y = unpack(y_packed, prepared.schedule) if unpack_policy == "with_unpack" else None
    return RecipeOutput(
        config=RecipeConfig(
            recipe_id="token_to_expert_dispatch_restore",
            backend=backend,
            route_dist=route_dist,
            schedule_reuse_mode=schedule_reuse_mode,
            unpack_policy=unpack_policy,
            payload_repeats=1,
        ),
        x=prepared.x,
        routes=prepared.routes,
        schedule=prepared.schedule,
        x_packed=prepared.x_packed,
        y_packed=y_packed,
        y=y,
    )


def no_unpack_chain(
    *,
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    num_bins: int,
    routes: torch.Tensor | None = None,
    biases: Sequence[torch.Tensor | None] | None = None,
    backend: str = "torch_sort",
    route_dist: str = "uniform",
    schedule_reuse_mode: ScheduleReuseMode = "never",
    schedule: RoutingSchedule | None = None,
    unpack_policy: UnpackPolicy = "no_unpack",
    activation: Callable[[torch.Tensor], torch.Tensor] | None = torch.relu,
) -> RecipeOutput:
    _validate_unpack_policy(unpack_policy)
    if len(weights) == 0:
        raise ValueError("weights sequence must be non-empty")
    if biases is not None and len(biases) != len(weights):
        raise ValueError(
            f"biases length={len(biases)} does not match weights length={len(weights)}"
        )

    prepared = prepare_dispatch(
        x=x,
        routes=routes,
        num_bins=num_bins,
        backend=backend,
        route_dist=route_dist,
        schedule_reuse_mode=schedule_reuse_mode,
        schedule=schedule,
    )

    y_packed = prepared.x_packed
    for idx, w in enumerate(weights):
        b = None if biases is None else biases[idx]
        y_packed = apply_grouped_linear(y_packed, prepared.schedule, w, bias=b)
        if activation is not None and idx < len(weights) - 1:
            y_packed = activation(y_packed)

    y = unpack(y_packed, prepared.schedule) if unpack_policy == "with_unpack" else None
    return RecipeOutput(
        config=RecipeConfig(
            recipe_id="no_unpack_chain",
            backend=backend,
            route_dist=route_dist,
            schedule_reuse_mode=schedule_reuse_mode,
            unpack_policy=unpack_policy,
            payload_repeats=len(weights),
        ),
        x=prepared.x,
        routes=prepared.routes,
        schedule=prepared.schedule,
        x_packed=prepared.x_packed,
        y_packed=y_packed,
        y=y,
    )


def schedule_reuse_step(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    num_bins: int,
    payload_repeats: int,
    routes: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    backend: str = "torch_sort",
    route_dist: str = "uniform",
    schedule_reuse_mode: ScheduleReuseMode = "reuse_if_provided",
    schedule: RoutingSchedule | None = None,
    unpack_policy: UnpackPolicy = "with_unpack",
    activation: Callable[[torch.Tensor], torch.Tensor] | None = torch.relu,
) -> RecipeOutput:
    _validate_unpack_policy(unpack_policy)
    repeats = max(1, int(payload_repeats))
    prepared = prepare_dispatch(
        x=x,
        routes=routes,
        num_bins=num_bins,
        backend=backend,
        route_dist=route_dist,
        schedule_reuse_mode=schedule_reuse_mode,
        schedule=schedule,
    )
    y_packed = prepared.x_packed
    for idx in range(repeats):
        y_packed = apply_grouped_linear(y_packed, prepared.schedule, weight, bias=bias)
        if activation is not None and idx < repeats - 1:
            y_packed = activation(y_packed)
    y = unpack(y_packed, prepared.schedule) if unpack_policy == "with_unpack" else None
    return RecipeOutput(
        config=RecipeConfig(
            recipe_id="schedule_reuse_step",
            backend=backend,
            route_dist=route_dist,
            schedule_reuse_mode=schedule_reuse_mode,
            unpack_policy=unpack_policy,
            payload_repeats=repeats,
        ),
        x=prepared.x,
        routes=prepared.routes,
        schedule=prepared.schedule,
        x_packed=prepared.x_packed,
        y_packed=y_packed,
        y=y,
    )
