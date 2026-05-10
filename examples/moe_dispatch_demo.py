"""Toy MoE-style dispatch using scanroute.

This is not a high-performance MoE kernel. It demonstrates the schedule contract:

    tokens -> route ids -> packed expert-major layout -> per-expert operation -> unpack.
"""

import torch

from scanroute import build_schedule, pack, unpack, segmented_apply, route_stats


def main(device: str = "cuda"):
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    n_tokens = 128
    d_model = 32
    n_experts = 4

    x = torch.randn(n_tokens, d_model, device=device)
    router_logits = torch.randn(n_tokens, n_experts, device=device)
    routes = router_logits.argmax(dim=-1)

    expert_weights = torch.randn(n_experts, d_model, d_model, device=device) / d_model**0.5

    sched = build_schedule(routes, num_bins=n_experts)
    x_packed = pack(x, sched)

    def expert_fn(expert_id: int, chunk: torch.Tensor) -> torch.Tensor:
        return chunk @ expert_weights[expert_id]

    y_packed = segmented_apply(x_packed, sched, expert_fn)
    y = unpack(y_packed, sched)

    print("x:", tuple(x.shape))
    print("routes:", routes.tolist())
    print("y:", tuple(y.shape))
    print("stats:", route_stats(sched))


if __name__ == "__main__":
    main()
