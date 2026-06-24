"""scanroute v0.4.0 public API.

The primary implementation surface is ``scanroute.core``.
Top-level exports are retained as a stable convenience API.
"""

from .backends import (
    BACKEND_ALIASES,
    IMPLEMENTED_BACKENDS,
    PLANNED_BACKENDS,
    BackendCapabilities,
    get_backend_capabilities,
    is_backend_implemented,
    list_backends,
    normalize_backend,
)
from .core import (
    ROUTE_DISTRIBUTIONS,
    RoutingSchedule,
    available_route_distributions,
    build_schedule,
    generate_routes,
    grouped_linear,
    pack,
    route_stats,
    segment_slices,
    segmented_apply,
    unpack,
)
from .recipes import (
    GroupedLinearExpertBlock,
    PackedChainBlock,
    RecipeCase,
    RecipeConfig,
    RecipeModuleConfig,
    RoutedExpertBlock,
    ScheduleReuseExpertBlock,
    build_recipe_case,
    run_recipe_case,
    run_recipe_cases,
)

__all__ = [
    "RoutingSchedule",
    "build_schedule",
    "route_stats",
    "pack",
    "unpack",
    "segment_slices",
    "segmented_apply",
    "grouped_linear",
    "ROUTE_DISTRIBUTIONS",
    "available_route_distributions",
    "generate_routes",
    "BackendCapabilities",
    "IMPLEMENTED_BACKENDS",
    "PLANNED_BACKENDS",
    "BACKEND_ALIASES",
    "normalize_backend",
    "is_backend_implemented",
    "get_backend_capabilities",
    "list_backends",
    "RecipeConfig",
    "RecipeCase",
    "RecipeModuleConfig",
    "GroupedLinearExpertBlock",
    "RoutedExpertBlock",
    "PackedChainBlock",
    "ScheduleReuseExpertBlock",
    "build_recipe_case",
    "run_recipe_case",
    "run_recipe_cases",
]
