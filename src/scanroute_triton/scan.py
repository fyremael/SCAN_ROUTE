from __future__ import annotations

import torch

def exclusive_scan(counts: torch.Tensor, *, prefer_triton: bool = True) -> torch.Tensor:
    """Build offsets[K+1] from counts[K]."""
    del prefer_triton
    if counts.ndim != 1:
        raise ValueError(f"counts must be 1D, got shape {tuple(counts.shape)}")
    if counts.dtype not in (torch.int32, torch.int64, torch.long):
        counts = counts.to(torch.long)

    offsets = torch.empty(counts.numel() + 1, device=counts.device, dtype=torch.long)
    offsets[0] = 0
    if counts.numel() > 0:
        offsets[1:] = torch.cumsum(counts.to(torch.long), dim=0)
    return offsets
