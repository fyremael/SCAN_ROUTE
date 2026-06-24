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


def _index_by_case(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        case = row.get("case", "")
        if case:
            out[case] = row
    return out


def _canonical_rows(rows: list[dict[str, str]], *, backend: str) -> list[dict[str, str]]:
    out = []
    for row in rows:
        if row.get("suite") != "canonical":
            continue
        if row.get("device") != "cuda":
            continue
        if row.get("backend") != backend:
            continue
        out.append(row)
    return out


def _key(row: dict[str, str]) -> tuple[str, str]:
    return (row.get("route_dist", ""), row.get("selected_mode", ""))


def _format_key(key: tuple[str, str]) -> str:
    route_dist, selected_mode = key
    return f"route_dist={route_dist} mode={selected_mode}"


def _torch_vs_triton_ratios(rows: list[dict[str, str]]) -> dict[tuple[str, str], float]:
    by_key: dict[tuple[str, str], dict[str, float]] = {}
    for row in rows:
        if row.get("suite") != "canonical" or row.get("device") != "cuda":
            continue
        k = _key(row)
        by_key.setdefault(k, {})
        by_key[k][row.get("backend", "")] = _f(row, "routed_mean_ms")
    out: dict[tuple[str, str], float] = {}
    for k, vals in by_key.items():
        torch_ms = vals.get("torch_sort")
        triton_ms = vals.get("triton_scan")
        if torch_ms is None or triton_ms is None or triton_ms <= 0:
            continue
        out[k] = torch_ms / triton_ms
    return out


def _render_summary(
    *,
    failures: list[str],
    triton_checks: list[dict[str, str | float]],
    ratio_checks: list[dict[str, str | float]],
) -> str:
    lines = [
        "# Performance Guardrail Check",
        "",
        "## Triton Canonical Checks",
        "",
        "| Case | Baseline mean | Current mean | Regression % | Stability ratio | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in triton_checks:
        lines.append(
            f"| {row['case']} | {float(row['baseline_mean_ms']):.4f} | {float(row['current_mean_ms']):.4f} | "
            f"{float(row['regression_pct']):.2f}% | {float(row['stability_ratio']):.4f} | {row['status']} |"
        )
    lines.extend(
        [
            "",
            "## Relative Advantage Checks",
            "",
            "| Route Dist | Mode | Baseline ratio | Current ratio | Ratio retention | Status |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for row in ratio_checks:
        lines.append(
            f"| {row['route_dist']} | {row['selected_mode']} | {float(row['baseline_ratio']):.4f} | "
            f"{float(row['current_ratio']):.4f} | {float(row['retention']):.4f} | {row['status']} |"
        )

    lines.append("")
    if failures:
        lines.append("## Failures")
        lines.append("")
        for item in failures:
            lines.append(f"- {item}")
    else:
        lines.append("All guardrails passed.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=str, required=True)
    parser.add_argument("--current", type=str, required=True)
    parser.add_argument("--summary-output", type=str, default="docs/PERF_GUARDRAIL_SUMMARY.md")
    parser.add_argument("--allow-missing-baseline", action="store_true")
    args = parser.parse_args()

    baseline_path = Path(args.baseline)
    current_path = Path(args.current)
    summary_path = Path(args.summary_output)

    if not baseline_path.exists():
        if args.allow_missing_baseline:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(
                "# Performance Guardrail Check\n\nBaseline missing; check skipped.\n",
                encoding="utf-8",
            )
            print(f"wrote {summary_path}")
            return
        raise FileNotFoundError(f"baseline artifact not found: {baseline_path}")

    baseline_rows = _load_rows(baseline_path)
    current_rows = _load_rows(current_path)
    failures: list[str] = []
    triton_checks: list[dict[str, str | float]] = []
    baseline_triton_rows = _canonical_rows(baseline_rows, backend="triton_scan")
    current_triton_rows = _canonical_rows(current_rows, backend="triton_scan")

    if not baseline_triton_rows:
        failures.append("baseline has no canonical cuda triton_scan rows")
    if not current_triton_rows:
        failures.append("current has no canonical cuda triton_scan rows")

    baseline_triton_by_case = _index_by_case(baseline_triton_rows)
    current_triton_by_case = _index_by_case(current_triton_rows)

    missing_current_cases = sorted(
        set(baseline_triton_by_case.keys()) - set(current_triton_by_case.keys())
    )
    for case in missing_current_cases:
        failures.append(f"missing current canonical triton case: {case}")

    extra_current_cases = sorted(
        set(current_triton_by_case.keys()) - set(baseline_triton_by_case.keys())
    )
    for case in extra_current_cases:
        failures.append(f"missing baseline case: {case}")

    for case in sorted(baseline_triton_by_case.keys()):
        base = baseline_triton_by_case[case]
        row = current_triton_by_case.get(case)
        if row is None:
            continue
        cur_mean = _f(row, "routed_mean_ms")
        base_mean = _f(base, "routed_mean_ms")
        reg_pct = 100.0 * (cur_mean - base_mean) / base_mean if base_mean > 0 else 0.0

        cur_ci = _f(row, "routed_ci95_delta_ms")
        cur_stability = cur_ci / cur_mean if cur_mean > 0 else 0.0
        base_ci = _f(base, "routed_ci95_delta_ms")
        base_stability = base_ci / base_mean if base_mean > 0 else 0.0

        reg_ok = reg_pct <= 8.0
        stability_ok = (cur_stability <= 0.20) or (
            base_stability > 0 and cur_stability <= (base_stability * 0.85)
        )
        status = "pass" if (reg_ok and stability_ok) else "fail"
        triton_checks.append(
            {
                "case": case,
                "baseline_mean_ms": base_mean,
                "current_mean_ms": cur_mean,
                "regression_pct": reg_pct,
                "stability_ratio": cur_stability,
                "status": status,
            }
        )
        if not reg_ok:
            failures.append(f"{case}: mean regression {reg_pct:.2f}% exceeds +8%")
        if not stability_ok:
            failures.append(
                f"{case}: stability ratio {cur_stability:.4f} fails absolute/improvement guardrail"
            )

    base_ratios = _torch_vs_triton_ratios(baseline_rows)
    cur_ratios = _torch_vs_triton_ratios(current_rows)
    if not base_ratios:
        failures.append("baseline has no canonical torch/triton ratio rows")
    if not cur_ratios:
        failures.append("current has no canonical torch/triton ratio rows")

    base_ratio_keys = set(base_ratios.keys())
    cur_ratio_keys = set(cur_ratios.keys())
    for key in sorted(base_ratio_keys - cur_ratio_keys):
        failures.append(f"missing current ratio coverage for {_format_key(key)}")
    for key in sorted(cur_ratio_keys - base_ratio_keys):
        failures.append(f"missing baseline ratio for {_format_key(key)}")

    ratio_checks: list[dict[str, str | float]] = []
    for key in sorted(base_ratio_keys & cur_ratio_keys):
        cur_ratio = cur_ratios[key]
        base_ratio = base_ratios[key]
        route_dist, selected_mode = key
        ratio_ok = cur_ratio >= 1.10
        retention = cur_ratio / base_ratio if base_ratio > 0 else 0.0
        retention_ok = retention >= 0.90
        status = "pass" if (ratio_ok and retention_ok) else "fail"
        ratio_checks.append(
            {
                "route_dist": route_dist,
                "selected_mode": selected_mode,
                "baseline_ratio": base_ratio,
                "current_ratio": cur_ratio,
                "retention": retention,
                "status": status,
            }
        )
        if not ratio_ok:
            failures.append(
                f"ratio guardrail failed for route_dist={route_dist} mode={selected_mode}: {cur_ratio:.4f} < 1.10"
            )
        if not retention_ok:
            failures.append(
                f"ratio retention failed for route_dist={route_dist} mode={selected_mode}: {retention:.4f} < 0.90"
            )

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary = _render_summary(
        failures=failures,
        triton_checks=triton_checks,
        ratio_checks=ratio_checks,
    )
    summary_path.write_text(summary, encoding="utf-8")
    print(f"wrote {summary_path}")
    if failures:
        print("guardrail failures:")
        for item in failures:
            print(f"- {item}")
        sys.exit(2)
    print("all guardrails passed")


if __name__ == "__main__":
    main()
