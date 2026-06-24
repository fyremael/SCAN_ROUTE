from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .core import VALID_RECIPE_IDS
from .runner import RecipeCase, build_recipe_case, env_fingerprint, run_recipe_case


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key in seen:
                continue
            seen.add(key)
            fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", choices=VALID_RECIPE_IDS, required=True)
    parser.add_argument("--backend", type=str, default="torch_sort")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--n", type=int, default=32768)
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--route-dist", type=str, default="uniform")
    parser.add_argument(
        "--unpack-policy",
        choices=("with_unpack", "no_unpack"),
        default="with_unpack",
    )
    parser.add_argument(
        "--schedule-reuse-mode",
        choices=("never", "reuse_if_provided"),
        default="never",
    )
    parser.add_argument("--payload-repeats", type=int, default=2)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--zipf-alpha", type=float, default=1.2)
    parser.add_argument("--collapse-noise-fraction", type=float, default=0.0)
    parser.add_argument("--collapse-bin", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--case-id", type=str, default="recipe_cli_case")
    parser.add_argument("--suite", type=str, default="recipe_cli")
    parser.add_argument("--json-path", type=str, default=None)
    parser.add_argument("--csv-path", type=str, default=None)
    parser.add_argument("--samples-csv-path", type=str, default=None)
    return parser.parse_args()


def _build_case(args: argparse.Namespace) -> RecipeCase:
    return build_recipe_case(
        case=args.case_id,
        suite=args.suite,
        recipe_id=args.recipe,
        backend=args.backend,
        device=args.device,
        dtype=args.dtype,
        n=args.n,
        d=args.d,
        k=args.k,
        route_dist=args.route_dist,
        unpack_policy=args.unpack_policy,
        schedule_reuse_mode=args.schedule_reuse_mode,
        payload_repeats=args.payload_repeats,
        iters=args.iters,
        warmup=args.warmup,
        zipf_alpha=args.zipf_alpha,
        collapse_noise_fraction=args.collapse_noise_fraction,
        collapse_bin=args.collapse_bin,
        block_size=args.block_size,
    )


def main() -> None:
    args = _parse_args()
    if args.samples <= 0:
        raise ValueError("--samples must be > 0")
    if args.seed < 0:
        raise ValueError("--seed must be non-negative")

    case = _build_case(args)
    env = env_fingerprint()
    agg_row, raw_rows = run_recipe_case(
        case=case,
        samples=args.samples,
        case_idx=0,
        global_seed=args.seed,
        env=env,
    )
    if agg_row is None:
        raise RuntimeError("recipe case did not run; check device selection")

    if args.csv_path:
        _write_csv(Path(args.csv_path), [agg_row])
    if args.samples_csv_path:
        _write_csv(Path(args.samples_csv_path), raw_rows)

    payload = {
        "aggregate": agg_row,
        "samples": raw_rows,
    }
    if args.json_path:
        output = Path(args.json_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"recipe={case.recipe_id} backend={case.backend} device={agg_row['device']} "
        f"mode={case.unpack_policy} mean_ms={float(agg_row['routed_mean_ms']):.4f} "
        f"ci95_delta={float(agg_row['routed_ci95_delta_ms']):.4f} "
        f"p90={float(agg_row['routed_p90_ms']):.4f} "
        f"p99={float(agg_row['routed_p99_ms']):.4f} "
        f"max_abs_err={float(agg_row['max_abs_err']):.6f}"
    )


if __name__ == "__main__":
    main()
