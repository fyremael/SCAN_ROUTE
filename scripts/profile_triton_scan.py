from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch

from scanroute.core.distributions import generate_routes
from scanroute.core.ops import pack, unpack
from scanroute.core.schedule import build_schedule
from scanroute_triton.histogram import histogram_counts
from scanroute_triton.pack import perm_from_slots, slot_ids
from scanroute_triton.rank import local_ranks
from scanroute_triton.route_maps import build_route_maps
from scanroute_triton.scan import exclusive_scan
from scanroute_triton.schedule import build_schedule_triton


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_ms(fn, device: torch.device, *, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    end = time.perf_counter()
    return 1000.0 * (end - start) / iters


def _profile_case(case: dict[str, object], *, iters: int, warmup: int) -> dict[str, float | str]:
    device = torch.device(str(case["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    n = int(case["n"])
    d = int(case["d"])
    k = int(case["k"])
    route_dist = str(case["route_dist"])
    zipf_alpha = float(case.get("zipf_alpha", 1.2))
    block_size = int(case.get("block_size", 128))

    routes = generate_routes(
        n,
        k,
        dist=route_dist,
        device=device,
        zipf_alpha=zipf_alpha,
        block_size=block_size,
    )
    x = torch.randn(n, d, device=device, dtype=torch.float16)
    weight = torch.randn(d, d, device=device, dtype=torch.float16) / (d**0.5)

    counts, _ = histogram_counts(routes, k, prefer_triton=True)
    offsets = exclusive_scan(counts)
    rank_i32 = local_ranks(routes, k, prefer_triton=True, out_dtype=torch.int32)
    slot = slot_ids(routes, offsets, rank_i32, prefer_triton=True)
    sched = build_schedule(routes, num_bins=k, backend="triton_scan")
    x_packed = pack(x, sched)
    y_packed = x_packed @ weight

    histogram_ms = _time_ms(
        lambda: histogram_counts(routes, k, prefer_triton=True),
        device,
        iters=iters,
        warmup=warmup,
    )
    scan_ms = _time_ms(lambda: exclusive_scan(counts), device, iters=iters, warmup=warmup)
    rank_ms = _time_ms(
        lambda: local_ranks(routes, k, prefer_triton=True, out_dtype=torch.int32),
        device,
        iters=iters,
        warmup=warmup,
    )
    slot_ms = _time_ms(
        lambda: slot_ids(routes, offsets, rank_i32, prefer_triton=True),
        device,
        iters=iters,
        warmup=warmup,
    )
    perm_ms = _time_ms(
        lambda: perm_from_slots(slot, n, prefer_triton=True),
        device,
        iters=iters,
        warmup=warmup,
    )
    sorted_routes_ms = _time_ms(
        lambda: routes.index_select(0, sched.perm),
        device,
        iters=iters,
        warmup=warmup,
    )
    route_map_split_ms = _time_ms(
        lambda: build_route_maps(
            routes, offsets, k, prefer_triton=True, validate=False, use_fused=False
        ),
        device,
        iters=iters,
        warmup=warmup,
    )
    route_map_fused_ms = _time_ms(
        lambda: build_route_maps(
            routes, offsets, k, prefer_triton=True, validate=False, use_fused=True
        ),
        device,
        iters=iters,
        warmup=warmup,
    )
    schedule_core_ms = _time_ms(
        lambda: build_schedule(routes, num_bins=k, backend="triton_scan"),
        device,
        iters=iters,
        warmup=warmup,
    )
    schedule_triton_ms = _time_ms(
        lambda: build_schedule_triton(routes, k, check_bounds=True),
        device,
        iters=iters,
        warmup=warmup,
    )
    pack_ms = _time_ms(lambda: pack(x, sched), device, iters=iters, warmup=warmup)
    unpack_ms = _time_ms(lambda: unpack(y_packed, sched), device, iters=iters, warmup=warmup)

    def _routed_with_unpack() -> torch.Tensor:
        s = build_schedule(routes, num_bins=k, backend="triton_scan")
        y = pack(x, s) @ weight
        return unpack(y, s)

    routed_with_unpack_ms = _time_ms(
        _routed_with_unpack,
        device,
        iters=max(10, iters // 2),
        warmup=max(3, warmup // 2),
    )

    return {
        "case": str(case["name"]),
        "device": str(device),
        "n": float(n),
        "d": float(d),
        "k": float(k),
        "route_dist": route_dist,
        "iters": float(iters),
        "warmup": float(warmup),
        "histogram_ms": histogram_ms,
        "scan_ms": scan_ms,
        "rank_ms": rank_ms,
        "slot_ms": slot_ms,
        "perm_from_slots_ms": perm_ms,
        "sorted_routes_ms": sorted_routes_ms,
        "route_map_split_ms": route_map_split_ms,
        "route_map_fused_ms": route_map_fused_ms,
        "schedule_core_ms": schedule_core_ms,
        "schedule_triton_ms": schedule_triton_ms,
        "pack_ms": pack_ms,
        "unpack_ms": unpack_ms,
        "routed_with_unpack_ms": routed_with_unpack_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--output", type=str, default="docs/triton_profile_pass3.csv")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.iters <= 0 or args.warmup < 0:
        raise ValueError("--iters must be > 0 and --warmup must be >= 0")
    if args.seed < 0:
        raise ValueError("--seed must be >= 0")

    torch.manual_seed(args.seed)

    cases = [
        dict(
            name="triton_cuda_uniform",
            device="cuda",
            route_dist="uniform",
            n=131072,
            d=128,
            k=64,
        ),
        dict(
            name="triton_cuda_zipf",
            device="cuda",
            route_dist="zipf",
            zipf_alpha=1.2,
            n=131072,
            d=128,
            k=64,
        ),
        dict(
            name="triton_cuda_block_local",
            device="cuda",
            route_dist="block_local",
            block_size=128,
            n=131072,
            d=128,
            k=64,
        ),
    ]

    rows = [_profile_case(case, iters=args.iters, warmup=args.warmup) for case in cases]
    for row in rows:
        row["seed"] = float(args.seed)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {out_path}")
    for row in rows:
        print(
            row["case"],
            f"schedule_core={row['schedule_core_ms']:.4f}ms",
            f"map_split={row['route_map_split_ms']:.4f}ms",
            f"map_fused={row['route_map_fused_ms']:.4f}ms",
            f"routed={row['routed_with_unpack_ms']:.4f}ms",
        )


if __name__ == "__main__":
    main()
