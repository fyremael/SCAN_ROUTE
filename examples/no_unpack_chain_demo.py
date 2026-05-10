"""Demonstrate a packed-layout chain that skips immediate unpack."""

from __future__ import annotations

import torch

from scanroute import build_schedule, grouped_linear, pack, route_stats, unpack


def main(device: str = "cuda") -> None:
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    n_tokens = 256
    d_model = 64
    n_experts = 8

    x = torch.randn(n_tokens, d_model, device=device)
    routes = torch.randint(0, n_experts, (n_tokens,), device=device)

    sched = build_schedule(routes, num_bins=n_experts, backend="torch_sort")
    x_packed = pack(x, sched)

    w1 = torch.randn(n_experts, d_model, d_model, device=device) / d_model**0.5
    w2 = torch.randn(n_experts, d_model, d_model, device=device) / d_model**0.5

    # Two routed operators execute directly in packed coordinates.
    y_packed = grouped_linear(x_packed, sched, w1)
    z_packed = torch.relu(grouped_linear(y_packed, sched, w2))

    # Unpack only when later layers require original token order.
    z = unpack(z_packed, sched)

    print("device:", device)
    print("x:", tuple(x.shape))
    print("packed:", tuple(x_packed.shape))
    print("z_packed:", tuple(z_packed.shape))
    print("z:", tuple(z.shape))
    print("stats:", route_stats(sched))


if __name__ == "__main__":
    main()
