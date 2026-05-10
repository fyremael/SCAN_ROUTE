"""Spec-aligned demonstration of scan-compiled routing.

This walkthrough mirrors the transport story in SPEC.md:

    routes -> counts/offsets/perm -> pack -> reaction chain -> optional unpack
"""

from __future__ import annotations

import torch

from scanroute import build_schedule, pack, route_stats, segment_slices, segmented_apply, unpack
from scanroute.bench import benchmark, format_benchmark_report


def _resolve_device(preferred: str = "cuda") -> torch.device:
    if preferred == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(preferred)


def _format_tensor(x: torch.Tensor) -> str:
    return str(x.detach().cpu().tolist())


def main() -> None:
    torch.manual_seed(7)
    device = _resolve_device()

    n_tokens = 12
    d_model = 6
    n_experts = 4

    routes = torch.tensor([2, 0, 1, 2, 3, 1, 0, 2, 3, 1, 0, 3], device=device)
    x = torch.randn(n_tokens, d_model, device=device)

    sched = build_schedule(routes, num_bins=n_experts, backend="torch_sort")
    x_packed = pack(x, sched)

    # Destination-local reaction in packed coordinates.
    expert_scales = torch.linspace(1.0, 1.6, steps=n_experts, device=device)
    expert_bias = torch.linspace(-0.3, 0.3, steps=n_experts, device=device)
    shared_weight = torch.randn(d_model, d_model, device=device) / d_model**0.5

    def expert_fn(expert_id: int, chunk: torch.Tensor) -> torch.Tensor:
        return chunk * expert_scales[expert_id] + expert_bias[expert_id]

    y_stage1 = segmented_apply(x_packed, sched, expert_fn)
    y_packed = y_stage1 @ shared_weight
    y = unpack(y_packed, sched)

    reference_stage1 = torch.empty_like(x)
    for expert_id in range(n_experts):
        mask = routes == expert_id
        reference_stage1[mask] = x[mask] * expert_scales[expert_id] + expert_bias[expert_id]
    reference = reference_stage1 @ shared_weight

    max_err = float((y - reference).abs().max().item())

    print("=== Scan-Compiled Routing Demo ===")
    print(f"device: {device}")
    print(f"routes: {_format_tensor(routes)}")
    print(f"counts: {_format_tensor(sched.counts)}")
    print(f"offsets: {_format_tensor(sched.offsets)}")
    print(f"perm: {_format_tensor(sched.perm)}")
    print(f"inv_perm: {_format_tensor(sched.inv_perm)}")
    print(f"sorted_routes: {_format_tensor(sched.sorted_routes)}")
    print()
    print("Destination-major segments")
    for expert_id, sl in segment_slices(sched):
        src = sched.perm[sl]
        print(f"  bin {expert_id}: slice[{sl.start}:{sl.stop}] <- src {_format_tensor(src)}")
    print()
    print("Transport and reaction")
    print(f"  x shape: {tuple(x.shape)}")
    print(f"  x_packed shape: {tuple(x_packed.shape)}")
    print(f"  y_packed shape: {tuple(y_packed.shape)}")
    print(f"  y shape: {tuple(y.shape)}")
    print(f"  max restore error vs direct reference: {max_err:.6f}")
    print(f"  stats: {route_stats(sched)}")
    print()
    print("Benchmark snapshot")
    report = benchmark(
        n=32768,
        d=128,
        k=32,
        payload_repeats=3,
        device=str(device),
        dtype="float16" if device.type == "cuda" else "float32",
        iters=20,
        warmup=5,
    )
    print(format_benchmark_report(report))


if __name__ == "__main__":
    main()
