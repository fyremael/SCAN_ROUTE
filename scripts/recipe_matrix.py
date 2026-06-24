from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from scanroute.recipes.runner import build_recipe_case, env_fingerprint, run_recipe_cases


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


def _pr_smoke_cases():
    return [
        build_recipe_case(
            case="fallback_cpu_quickstart_dispatch",
            suite="fallback_cpu",
            recipe_id="token_to_expert_dispatch_restore",
            backend="torch_sort",
            device="cpu",
            dtype="float32",
            n=4096,
            d=64,
            k=16,
            route_dist="uniform",
            unpack_policy="with_unpack",
            schedule_reuse_mode="never",
            payload_repeats=1,
            iters=5,
        ),
        build_recipe_case(
            case="canonical_no_unpack_chain_torch_sort_uniform_with_unpack",
            suite="canonical",
            recipe_id="no_unpack_chain",
            backend="torch_sort",
            device="cuda",
            n=8192,
            d=64,
            k=16,
            route_dist="uniform",
            unpack_policy="with_unpack",
            schedule_reuse_mode="never",
            payload_repeats=2,
            iters=5,
        ),
        build_recipe_case(
            case="canonical_no_unpack_chain_triton_scan_uniform_with_unpack",
            suite="canonical",
            recipe_id="no_unpack_chain",
            backend="triton_scan",
            device="cuda",
            n=8192,
            d=64,
            k=16,
            route_dist="uniform",
            unpack_policy="with_unpack",
            schedule_reuse_mode="never",
            payload_repeats=2,
            iters=5,
        ),
        build_recipe_case(
            case="canonical_no_unpack_chain_triton_scan_uniform_no_unpack",
            suite="canonical",
            recipe_id="no_unpack_chain",
            backend="triton_scan",
            device="cuda",
            n=8192,
            d=64,
            k=16,
            route_dist="uniform",
            unpack_policy="no_unpack",
            schedule_reuse_mode="never",
            payload_repeats=2,
            iters=5,
        ),
    ]


def _nightly_cases():
    cases = []
    route_dists = (
        "uniform",
        "zipf",
        "collapsed",
        "round_robin",
        "block_local",
        "near_unique",
    )
    for backend in ("torch_sort", "triton_scan"):
        for route_dist in route_dists:
            for recipe_id, payload_repeats, reuse_mode in (
                ("token_to_expert_dispatch_restore", 1, "never"),
                ("no_unpack_chain", 2, "never"),
                ("schedule_reuse_step", 4, "reuse_if_provided"),
            ):
                for unpack_policy in ("with_unpack", "no_unpack"):
                    # Dispatch recipe is primarily with_unpack, but keep no_unpack row for symmetry.
                    cases.append(
                        build_recipe_case(
                            case=(
                                f"canonical_{recipe_id}_{backend}_{route_dist}_"
                                f"{unpack_policy}"
                            ),
                            suite="canonical",
                            recipe_id=recipe_id,
                            backend=backend,
                            device="cuda",
                            n=32768,
                            d=128,
                            k=32,
                            route_dist=route_dist,
                            unpack_policy=unpack_policy,
                            schedule_reuse_mode=reuse_mode,
                            payload_repeats=payload_repeats,
                            iters=8,
                            zipf_alpha=1.3,
                            collapse_noise_fraction=0.05,
                        )
                    )
    # Keep a deterministic CPU quickstart row in nightly artifacts.
    cases.append(
        build_recipe_case(
            case="fallback_cpu_quickstart_dispatch",
            suite="fallback_cpu",
            recipe_id="token_to_expert_dispatch_restore",
            backend="torch_sort",
            device="cpu",
            dtype="float32",
            n=8192,
            d=64,
            k=16,
            route_dist="uniform",
            unpack_policy="with_unpack",
            schedule_reuse_mode="never",
            payload_repeats=1,
            iters=6,
        )
    )
    return cases


def _check_rows(
    *,
    agg_rows: list[dict[str, object]],
    min_no_unpack_advantage: float,
) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []

    bad_correctness = [
        row
        for row in agg_rows
        if float(row.get("correctness_ok", 0.0)) < 1.0
    ]
    checks.append(
        {
            "check": "recipe_correctness",
            "status": "pass" if not bad_correctness else "fail",
            "detail": (
                "all recipe rows passed"
                if not bad_correctness
                else f"{len(bad_correctness)} rows failed correctness"
            ),
        }
    )

    triton_rows = [
        row
        for row in agg_rows
        if row.get("backend") == "triton_scan" and row.get("device") == "cuda"
    ]
    unhealthy = [
        row for row in triton_rows if float(row.get("triton_runtime_ok_mode", 0.0)) < 1.0
    ]
    checks.append(
        {
            "check": "recipe_triton_runtime_health",
            "status": "pass" if not unhealthy else "fail",
            "detail": (
                "triton runtime healthy across recipe rows"
                if not unhealthy
                else f"{len(unhealthy)} triton rows reported runtime failure"
            ),
        }
    )

    pairs: dict[tuple[str, str, str, str], dict[str, float]] = {}
    for row in agg_rows:
        if row.get("suite") != "canonical":
            continue
        if row.get("backend") != "triton_scan" or row.get("device") != "cuda":
            continue
        key = (
            str(row.get("recipe_id", "")),
            str(row.get("backend", "")),
            str(row.get("route_dist", "")),
            str(row.get("schedule_reuse_mode", "")),
        )
        pairs.setdefault(key, {})
        pairs[key][str(row.get("selected_mode", ""))] = float(row.get("routed_mean_ms", 0.0))

    no_unpack_failures = 0
    compared = 0
    for key, vals in pairs.items():
        recipe_id = key[0]
        if recipe_id not in {"no_unpack_chain", "schedule_reuse_step"}:
            continue
        with_unpack = vals.get("with_unpack")
        no_unpack = vals.get("no_unpack")
        if with_unpack is None or no_unpack is None or no_unpack <= 0:
            continue
        compared += 1
        ratio = with_unpack / no_unpack
        if ratio < min_no_unpack_advantage:
            no_unpack_failures += 1

    checks.append(
        {
            "check": "recipe_no_unpack_advantage",
            "status": "pass" if no_unpack_failures == 0 else "fail",
            "detail": (
                f"all {compared} designated rows >= {min_no_unpack_advantage:.2f}x"
                if no_unpack_failures == 0
                else f"{no_unpack_failures}/{compared} rows below {min_no_unpack_advantage:.2f}x"
            ),
        }
    )
    return checks


def _render_summary(
    *,
    profile: str,
    samples: int,
    agg_rows: list[dict[str, object]],
    checks: list[dict[str, str]],
    env: dict[str, str],
) -> str:
    lines = [
        f"# Recipe Matrix Summary ({profile})",
        "",
        f"- sample_count_per_case: **{samples}**",
        f"- cuda_available: **{env['env_cuda_available']}**",
        f"- gpu_name: **{env['env_gpu_name']}**",
        f"- torch: **{env['env_torch']}**",
        f"- triton: **{env['env_triton']}**",
        "",
        "## Aggregate Rows",
        "",
        "| Case | Recipe | Backend | Device | Mode | Mean ms | CI95 delta | Max err |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    for row in agg_rows[:120]:
        lines.append(
            f"| {row['case']} | {row['recipe_id']} | {row['backend']} | {row['device']} | "
            f"{row['selected_mode']} | {float(row['routed_mean_ms']):.4f} | "
            f"{float(row['routed_ci95_delta_ms']):.4f} | {float(row['max_abs_err']):.6f} |"
        )
    lines.extend(["", "## Checks", "", "| Check | Status | Detail |", "|---|---|---|"])
    for row in checks:
        lines.append(f"| {row['check']} | {row['status']} | {row['detail']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("pr_smoke", "nightly"), default="nightly")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--output", type=str, default="docs/recipe_matrix_agg.csv")
    parser.add_argument("--samples-output", type=str, default="docs/recipe_matrix_samples.csv")
    parser.add_argument("--checks-output", type=str, default="docs/recipe_matrix_checks.csv")
    parser.add_argument("--summary-output", type=str, default="docs/RECIPE_MATRIX_SUMMARY.md")
    parser.add_argument("--min-no-unpack-advantage", type=float, default=0.95)
    args = parser.parse_args()

    if args.seed < 0:
        raise ValueError("--seed must be non-negative")
    default_samples = 20 if args.profile == "nightly" else 8
    samples = default_samples if args.samples is None else args.samples
    if samples <= 0:
        raise ValueError("--samples must be > 0")

    cases = _pr_smoke_cases() if args.profile == "pr_smoke" else _nightly_cases()
    env = env_fingerprint()
    agg_rows, raw_rows = run_recipe_cases(cases=cases, samples=samples, seed=args.seed, env=env)
    checks = _check_rows(
        agg_rows=agg_rows,
        min_no_unpack_advantage=args.min_no_unpack_advantage,
    )

    out_agg = Path(args.output)
    out_samples = Path(args.samples_output)
    out_checks = Path(args.checks_output)
    out_summary = Path(args.summary_output)
    _write_csv(out_agg, agg_rows)
    _write_csv(out_samples, raw_rows)
    _write_csv(out_checks, checks)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(
        _render_summary(
            profile=args.profile,
            samples=samples,
            agg_rows=agg_rows,
            checks=checks,
            env=env,
        ),
        encoding="utf-8",
    )

    print(f"wrote {out_agg}")
    print(f"wrote {out_samples}")
    print(f"wrote {out_checks}")
    print(f"wrote {out_summary}")
    failures = [
        row
        for row in checks
        if row.get("status") == "fail" and row.get("check") == "recipe_correctness"
    ]
    if failures:
        for row in failures:
            print(f"check failed: {row['check']} - {row['detail']}")
        sys.exit(2)


if __name__ == "__main__":
    main()
