from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def _load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"missing csv: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _canonical_cuda_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for row in rows:
        if row.get("suite") != "canonical":
            continue
        if row.get("device") != "cuda":
            continue
        out.append(row)
    return out


def _index_by_case(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        case = row.get("case", "")
        if case:
            out[case] = row
    return out


def _designated_no_unpack_ratios(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, str], float]:
    pairs: dict[tuple[str, str, str, str], dict[str, float]] = {}
    for row in _canonical_cuda_rows(rows):
        if row.get("backend") != "triton_scan":
            continue
        recipe_id = row.get("recipe_id", "")
        if recipe_id not in {"no_unpack_chain", "schedule_reuse_step"}:
            continue
        key = (
            recipe_id,
            row.get("backend", ""),
            row.get("route_dist", ""),
            row.get("schedule_reuse_mode", ""),
        )
        pairs.setdefault(key, {})
        pairs[key][row.get("selected_mode", "")] = _f(row, "routed_mean_ms")

    ratios: dict[tuple[str, str, str, str], float] = {}
    for key, vals in pairs.items():
        with_unpack = vals.get("with_unpack")
        no_unpack = vals.get("no_unpack")
        if with_unpack is None or no_unpack is None or no_unpack <= 0:
            continue
        ratios[key] = with_unpack / no_unpack
    return ratios


def _render_key(key: tuple[str, str, str, str]) -> str:
    recipe_id, backend, route_dist, schedule_reuse_mode = key
    return (
        f"recipe_id={recipe_id} backend={backend} "
        f"route_dist={route_dist} reuse={schedule_reuse_mode}"
    )


def _render_summary(
    *,
    failures: list[str],
    case_checks: list[dict[str, str | float]],
    ratio_checks: list[dict[str, str | float]],
    runtime_checks: list[dict[str, str | float]],
    require_full_coverage: bool,
    baseline_kind: str,
) -> str:
    lines = [
        "# Recipe Guardrail Check",
        "",
        "## Policy",
        "",
        f"- Baseline kind: `{baseline_kind or 'unspecified'}`",
        f"- Coverage mode: `{'full' if require_full_coverage else 'overlap'}`",
        "",
        "## Triton Canonical Regression",
        "",
        "| Case | Baseline mean | Current mean | Regression % | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for row in case_checks:
        lines.append(
            f"| {row['case']} | {float(row['baseline_mean_ms']):.4f} | "
            f"{float(row['current_mean_ms']):.4f} | {float(row['regression_pct']):.2f}% | "
            f"{row['status']} |"
        )

    lines.extend(
        [
            "",
            "## No-Unpack Advantage",
            "",
            "| Key | Baseline ratio | Current ratio | Retention | Status |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for row in ratio_checks:
        lines.append(
            f"| {row['key']} | {float(row['baseline_ratio']):.4f} | "
            f"{float(row['current_ratio']):.4f} | {float(row['retention']):.4f} | "
            f"{row['status']} |"
        )

    lines.extend(
        [
            "",
            "## Triton Runtime Health",
            "",
            "| Case | triton_runtime_ok_mode | Status |",
            "|---|---:|---|",
        ]
    )
    for row in runtime_checks:
        lines.append(
            f"| {row['case']} | {float(row['triton_runtime_ok_mode']):.1f} | {row['status']} |"
        )

    lines.append("")
    if failures:
        lines.append("## Failures")
        lines.append("")
        for item in failures:
            lines.append(f"- {item}")
    else:
        lines.append("All recipe guardrails passed.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=str, required=True)
    parser.add_argument("--current", type=str, required=True)
    parser.add_argument("--summary-output", type=str, default="docs/RECIPE_GUARDRAIL_SUMMARY.md")
    parser.add_argument("--allow-missing-baseline", action="store_true")
    parser.add_argument("--max-regression-pct", type=float, default=10.0)
    parser.add_argument("--min-no-unpack-advantage", type=float, default=0.95)
    parser.add_argument("--min-no-unpack-retention", type=float, default=0.90)
    parser.add_argument("--require-full-coverage", action="store_true")
    args = parser.parse_args()

    baseline_path = Path(args.baseline)
    current_path = Path(args.current)
    summary_path = Path(args.summary_output)
    if not baseline_path.exists():
        if args.allow_missing_baseline:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(
                "# Recipe Guardrail Check\n\nBaseline missing; check skipped.\n",
                encoding="utf-8",
            )
            print(f"wrote {summary_path}")
            return
        raise FileNotFoundError(f"baseline artifact not found: {baseline_path}")

    baseline_rows = _load_rows(baseline_path)
    current_rows = _load_rows(current_path)
    baseline_kinds = sorted(
        {row.get("baseline_kind", "") for row in baseline_rows if row.get("baseline_kind", "")}
    )
    baseline_kind = ",".join(baseline_kinds)
    failures: list[str] = []
    case_checks: list[dict[str, str | float]] = []
    ratio_checks: list[dict[str, str | float]] = []
    runtime_checks: list[dict[str, str | float]] = []

    baseline_triton_rows = [
        row
        for row in _canonical_cuda_rows(baseline_rows)
        if row.get("backend") == "triton_scan"
    ]
    current_triton_rows = [
        row
        for row in _canonical_cuda_rows(current_rows)
        if row.get("backend") == "triton_scan"
    ]
    if not baseline_triton_rows:
        failures.append("baseline has no canonical cuda triton_scan recipe rows")
    if not current_triton_rows:
        failures.append("current has no canonical cuda triton_scan recipe rows")

    base_by_case = _index_by_case(baseline_triton_rows)
    cur_by_case = _index_by_case(current_triton_rows)
    common_cases = set(base_by_case.keys()) & set(cur_by_case.keys())
    if args.require_full_coverage:
        for case in sorted(set(base_by_case.keys()) - set(cur_by_case.keys())):
            failures.append(f"missing current canonical triton recipe case: {case}")
        for case in sorted(set(cur_by_case.keys()) - set(base_by_case.keys())):
            failures.append(f"missing baseline recipe case: {case}")
    if not common_cases:
        failures.append("no overlapping canonical triton recipe cases between baseline and current")

    for case in sorted(common_cases):
        base = base_by_case[case]
        cur = cur_by_case[case]
        base_mean = _f(base, "routed_mean_ms")
        cur_mean = _f(cur, "routed_mean_ms")
        regression_pct = 100.0 * (cur_mean - base_mean) / base_mean if base_mean > 0 else 0.0
        status = "pass" if regression_pct <= args.max_regression_pct else "fail"
        case_checks.append(
            {
                "case": case,
                "baseline_mean_ms": base_mean,
                "current_mean_ms": cur_mean,
                "regression_pct": regression_pct,
                "status": status,
            }
        )
        if status == "fail":
            failures.append(
                f"{case}: mean regression {regression_pct:.2f}% exceeds +{args.max_regression_pct:.2f}%"
            )

    base_ratios = _designated_no_unpack_ratios(baseline_rows)
    cur_ratios = _designated_no_unpack_ratios(current_rows)
    if not base_ratios:
        failures.append("baseline has no designated no-unpack ratio rows")
    if not cur_ratios:
        failures.append("current has no designated no-unpack ratio rows")
    common_ratio_keys = set(base_ratios.keys()) & set(cur_ratios.keys())
    if args.require_full_coverage:
        for key in sorted(set(base_ratios.keys()) - set(cur_ratios.keys())):
            failures.append(f"missing current no-unpack ratio coverage for {_render_key(key)}")
        for key in sorted(set(cur_ratios.keys()) - set(base_ratios.keys())):
            failures.append(f"missing baseline no-unpack ratio for {_render_key(key)}")
    if not common_ratio_keys:
        failures.append("no overlapping no-unpack ratio keys between baseline and current")

    for key in sorted(common_ratio_keys):
        base_ratio = base_ratios[key]
        cur_ratio = cur_ratios[key]
        retention = cur_ratio / base_ratio if base_ratio > 0 else 0.0
        status = "pass"
        if cur_ratio < args.min_no_unpack_advantage:
            status = "fail"
            failures.append(
                f"{_render_key(key)} no-unpack advantage {cur_ratio:.4f} "
                f"is below {args.min_no_unpack_advantage:.2f}"
            )
        if retention < args.min_no_unpack_retention:
            status = "fail"
            failures.append(
                f"{_render_key(key)} no-unpack retention {retention:.4f} "
                f"is below {args.min_no_unpack_retention:.2f}"
            )
        ratio_checks.append(
            {
                "key": _render_key(key),
                "baseline_ratio": base_ratio,
                "current_ratio": cur_ratio,
                "retention": retention,
                "status": status,
            }
        )

    for row in current_triton_rows:
        runtime_ok = float(row.get("triton_runtime_ok_mode", "0"))
        status = "pass" if runtime_ok >= 1.0 else "fail"
        runtime_checks.append(
            {
                "case": row.get("case", ""),
                "triton_runtime_ok_mode": runtime_ok,
                "status": status,
            }
        )
        if status == "fail":
            failures.append(
                f"{row.get('case', '')}: triton runtime health check failed in current rows"
            )

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        _render_summary(
            failures=failures,
            case_checks=case_checks,
            ratio_checks=ratio_checks,
            runtime_checks=runtime_checks,
            require_full_coverage=bool(args.require_full_coverage),
            baseline_kind=baseline_kind,
        ),
        encoding="utf-8",
    )
    print(f"wrote {summary_path}")
    if failures:
        print("recipe guardrail failures:")
        for item in failures:
            print(f"- {item}")
        sys.exit(2)
    print("all recipe guardrails passed")


if __name__ == "__main__":
    main()
