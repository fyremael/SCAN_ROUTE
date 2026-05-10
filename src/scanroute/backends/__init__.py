"""Backend registry and capability metadata."""

from .registry import (
    BACKEND_ALIASES,
    BackendCapabilities,
    IMPLEMENTED_BACKENDS,
    normalize_backend,
    is_backend_implemented,
    list_backends,
    get_backend_capabilities,
    PLANNED_BACKENDS,
)

__all__ = [
    "BackendCapabilities",
    "IMPLEMENTED_BACKENDS",
    "PLANNED_BACKENDS",
    "BACKEND_ALIASES",
    "normalize_backend",
    "is_backend_implemented",
    "get_backend_capabilities",
    "list_backends",
]
