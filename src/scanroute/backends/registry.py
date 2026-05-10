from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal

ShapePolicy = Literal["dynamic", "fixed_capacity", "both", "unknown"]


@dataclass(frozen=True)
class BackendCapabilities:
    name: str
    implemented: bool
    stable_segments: bool | None
    supports_unpack: bool | None
    supports_no_unpack: bool | None
    shape_policy: ShapePolicy


BACKEND_ALIASES = {
    "sort": "torch_sort",
    "torch": "torch_sort",
    "pytorch_sort": "torch_sort",
    "triton": "triton_scan",
    "jax": "jax_scan",
    "cub": "cuda_cub",
}

_CAPABILITIES: Dict[str, BackendCapabilities] = {
    "torch_sort": BackendCapabilities(
        name="torch_sort",
        implemented=True,
        stable_segments=True,
        supports_unpack=True,
        supports_no_unpack=True,
        shape_policy="dynamic",
    ),
    "jax_scan": BackendCapabilities(
        name="jax_scan",
        implemented=False,
        stable_segments=True,
        supports_unpack=True,
        supports_no_unpack=True,
        shape_policy="both",
    ),
    "triton_scan": BackendCapabilities(
        name="triton_scan",
        implemented=True,
        stable_segments=False,
        supports_unpack=True,
        supports_no_unpack=True,
        shape_policy="dynamic",
    ),
    "cuda_cub": BackendCapabilities(
        name="cuda_cub",
        implemented=False,
        stable_segments=None,
        supports_unpack=None,
        supports_no_unpack=None,
        shape_policy="unknown",
    ),
}


def normalize_backend(backend: str) -> str:
    if not isinstance(backend, str):
        raise TypeError(f"backend must be a string, got {type(backend)!r}")
    key = backend.lower().strip()
    return BACKEND_ALIASES.get(key, key)


def get_backend_capabilities(name: str) -> BackendCapabilities:
    key = normalize_backend(name)
    if key not in _CAPABILITIES:
        known = ", ".join(sorted(_CAPABILITIES))
        raise KeyError(f"Unknown backend {name!r}. Known backends: {known}")
    return _CAPABILITIES[key]


def list_backends() -> Dict[str, BackendCapabilities]:
    return dict(_CAPABILITIES)


def is_backend_implemented(backend: str) -> bool:
    key = normalize_backend(backend)
    caps = _CAPABILITIES.get(key)
    return bool(caps and caps.implemented)


IMPLEMENTED_BACKENDS = {
    name for name, caps in _CAPABILITIES.items() if caps.implemented
}
PLANNED_BACKENDS = {
    name for name, caps in _CAPABILITIES.items() if not caps.implemented
}
