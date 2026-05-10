from __future__ import annotations

import torch

ROUTE_DISTRIBUTIONS = (
    "uniform",
    "zipf",
    "collapsed",
    "round_robin",
    "block_local",
    "near_unique",
)


def available_route_distributions() -> tuple[str, ...]:
    return ROUTE_DISTRIBUTIONS


def _validate_inputs(n: int, num_bins: int) -> None:
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if num_bins <= 0:
        raise ValueError(f"num_bins must be positive, got {num_bins}")


def _uniform(n: int, num_bins: int, *, device: torch.device) -> torch.Tensor:
    return torch.randint(0, num_bins, (n,), device=device, dtype=torch.long)


def _zipf(n: int, num_bins: int, *, device: torch.device, alpha: float) -> torch.Tensor:
    ranks = torch.arange(1, num_bins + 1, device=device, dtype=torch.float64)
    probs = ranks.pow(-alpha)
    probs /= probs.sum()
    return torch.multinomial(probs.float(), n, replacement=True).to(torch.long)


def _collapsed(
    n: int,
    num_bins: int,
    *,
    device: torch.device,
    collapse_bin: int,
    noise_fraction: float,
) -> torch.Tensor:
    if not (0 <= collapse_bin < num_bins):
        raise ValueError(
            f"collapse_bin={collapse_bin} is outside valid range [0, {num_bins})"
        )
    out = torch.full((n,), collapse_bin, device=device, dtype=torch.long)
    if n == 0:
        return out
    if noise_fraction > 0:
        noise_count = int(max(0, min(n, round(noise_fraction * n))))
        if noise_count > 0:
            idx = torch.randperm(n, device=device)[:noise_count]
            out[idx] = torch.randint(0, num_bins, (noise_count,), device=device, dtype=torch.long)
    return out


def _round_robin(n: int, num_bins: int, *, device: torch.device) -> torch.Tensor:
    return torch.arange(n, device=device, dtype=torch.long) % num_bins


def _block_local(n: int, num_bins: int, *, device: torch.device, block_size: int) -> torch.Tensor:
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    block_ids = torch.div(
        torch.arange(n, device=device, dtype=torch.long),
        block_size,
        rounding_mode="floor",
    )
    return block_ids % num_bins


def _near_unique(n: int, num_bins: int, *, device: torch.device) -> torch.Tensor:
    if n == 0:
        return torch.empty(0, device=device, dtype=torch.long)
    if num_bins >= n:
        return torch.arange(n, device=device, dtype=torch.long)
    # Near-unique under a bin cap: cover each bin before repeating.
    return torch.arange(n, device=device, dtype=torch.long) % num_bins


def generate_routes(
    n: int,
    num_bins: int,
    *,
    dist: str = "uniform",
    device: torch.device | str = "cpu",
    zipf_alpha: float = 1.2,
    collapse_bin: int = 0,
    collapse_noise_fraction: float = 0.0,
    block_size: int = 128,
) -> torch.Tensor:
    """Generate route ids under a named distribution family."""
    _validate_inputs(n, num_bins)
    device_obj = torch.device(device)
    key = dist.lower().strip()

    if key == "uniform":
        return _uniform(n, num_bins, device=device_obj)
    if key == "zipf":
        return _zipf(n, num_bins, device=device_obj, alpha=zipf_alpha)
    if key == "collapsed":
        return _collapsed(
            n,
            num_bins,
            device=device_obj,
            collapse_bin=collapse_bin,
            noise_fraction=collapse_noise_fraction,
        )
    if key == "round_robin":
        return _round_robin(n, num_bins, device=device_obj)
    if key == "block_local":
        return _block_local(n, num_bins, device=device_obj, block_size=block_size)
    if key == "near_unique":
        return _near_unique(n, num_bins, device=device_obj)

    valid = ", ".join(ROUTE_DISTRIBUTIONS)
    raise ValueError(f"Unknown route distribution {dist!r}. Valid values: {valid}")
