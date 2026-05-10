from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - guarded runtime import
    triton = None
    tl = None
    TRITON_AVAILABLE = False
_TRITON_RUNTIME_OK = True
_TRITON_LAST_FAILURE = ""


def is_triton_ready(device: torch.device, prefer_triton: bool = True) -> bool:
    return bool(
        prefer_triton and TRITON_AVAILABLE and _TRITON_RUNTIME_OK and device.type == "cuda"
    )


def mark_triton_runtime_failure(reason: object | None = None) -> None:
    global _TRITON_RUNTIME_OK, _TRITON_LAST_FAILURE
    _TRITON_RUNTIME_OK = False
    if reason is None:
        _TRITON_LAST_FAILURE = "unknown"
        return
    if isinstance(reason, BaseException):
        _TRITON_LAST_FAILURE = f"{type(reason).__name__}: {reason}"
        return
    _TRITON_LAST_FAILURE = str(reason)


def triton_runtime_status() -> dict[str, str | float]:
    return {
        "triton_available": float(TRITON_AVAILABLE),
        "triton_runtime_ok": float(_TRITON_RUNTIME_OK),
        "triton_last_failure": _TRITON_LAST_FAILURE,
    }


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
