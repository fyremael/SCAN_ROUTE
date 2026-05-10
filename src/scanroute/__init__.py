"""scanroute v0.2 public API.

The v0.2 primary implementation surface is ``scanroute.core``.
Top-level exports are retained for compatibility.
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
]
