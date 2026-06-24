from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _rows(
    *,
    torch_uniform: float,
    triton_uniform: float,
    torch_zipf: float,
    triton_zipf: float,
    ci_delta: float,
) -> list[dict[str, str]]:
    return [
        {
            "case": "canonical_torch_sort_uniform_with_unpack",
            "suite": "canonical",
            "device": "cuda",
            "backend": "torch_sort",
            "route_dist": "uniform",
            "selected_mode": "with_unpack",
            "routed_mean_ms": str(torch_uniform),
            "routed_ci95_delta_ms": str(ci_delta),
        },
        {
            "case": "canonical_triton_scan_uniform_with_unpack",
            "suite": "canonical",
            "device": "cuda",
            "backend": "triton_scan",
            "route_dist": "uniform",
            "selected_mode": "with_unpack",
            "routed_mean_ms": str(triton_uniform),
            "routed_ci95_delta_ms": str(ci_delta),
        },
        {
            "case": "canonical_torch_sort_zipf_no_unpack",
            "suite": "canonical",
            "device": "cuda",
            "backend": "torch_sort",
            "route_dist": "zipf",
            "selected_mode": "no_unpack",
            "routed_mean_ms": str(torch_zipf),
            "routed_ci95_delta_ms": str(ci_delta),
        },
        {
            "case": "canonical_triton_scan_zipf_no_unpack",
            "suite": "canonical",
            "device": "cuda",
            "backend": "triton_scan",
            "route_dist": "zipf",
            "selected_mode": "no_unpack",
            "routed_mean_ms": str(triton_zipf),
            "routed_ci95_delta_ms": str(ci_delta),
        },
    ]


def _run_guardrail(*, baseline: Path, current: Path, summary: Path) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        "scripts/perf_guardrail_check.py",
        "--baseline",
        str(baseline),
        "--current",
        str(current),
        "--summary-output",
        str(summary),
    ]
    return subprocess.run(
        cmd,
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        capture_output=True,
        text=True,
    )


def test_perf_guardrail_check_passes(tmp_path: Path):
    baseline = tmp_path / "baseline.csv"
    current = tmp_path / "current.csv"
    summary = tmp_path / "summary.md"
    _write_csv(
        baseline,
        _rows(
            torch_uniform=1.40,
            triton_uniform=1.00,
            torch_zipf=1.20,
            triton_zipf=0.90,
            ci_delta=0.10,
        ),
    )
    _write_csv(
        current,
        _rows(
            torch_uniform=1.38,
            triton_uniform=1.05,
            torch_zipf=1.18,
            triton_zipf=0.92,
            ci_delta=0.09,
        ),
    )

    result = _run_guardrail(baseline=baseline, current=current, summary=summary)
    assert result.returncode == 0
    assert summary.exists()


def test_perf_guardrail_check_fails_on_large_regression(tmp_path: Path):
    baseline = tmp_path / "baseline.csv"
    current = tmp_path / "current.csv"
    summary = tmp_path / "summary.md"
    _write_csv(
        baseline,
        _rows(
            torch_uniform=1.40,
            triton_uniform=1.00,
            torch_zipf=1.20,
            triton_zipf=0.90,
            ci_delta=0.10,
        ),
    )
    _write_csv(
        current,
        _rows(
            torch_uniform=1.35,
            triton_uniform=1.25,
            torch_zipf=1.19,
            triton_zipf=1.10,
            ci_delta=0.30,
        ),
    )

    result = _run_guardrail(baseline=baseline, current=current, summary=summary)
    assert result.returncode != 0
    assert summary.exists()


def test_perf_guardrail_check_fails_when_current_has_no_triton_canonical_rows(tmp_path: Path):
    baseline = tmp_path / "baseline.csv"
    current = tmp_path / "current.csv"
    summary = tmp_path / "summary.md"
    base_rows = _rows(
        torch_uniform=1.40,
        triton_uniform=1.00,
        torch_zipf=1.20,
        triton_zipf=0.90,
        ci_delta=0.10,
    )
    cur_rows = [row for row in base_rows if row["backend"] == "torch_sort"]
    _write_csv(baseline, base_rows)
    _write_csv(current, cur_rows)

    result = _run_guardrail(baseline=baseline, current=current, summary=summary)
    assert result.returncode != 0
    assert summary.exists()
    assert "current has no canonical cuda triton_scan rows" in summary.read_text(encoding="utf-8")


def test_perf_guardrail_check_fails_when_ratio_coverage_is_missing(tmp_path: Path):
    baseline = tmp_path / "baseline.csv"
    current = tmp_path / "current.csv"
    summary = tmp_path / "summary.md"
    _write_csv(
        baseline,
        _rows(
            torch_uniform=1.40,
            triton_uniform=1.00,
            torch_zipf=1.20,
            triton_zipf=0.90,
            ci_delta=0.10,
        ),
    )
    cur_rows = _rows(
        torch_uniform=1.38,
        triton_uniform=1.05,
        torch_zipf=1.18,
        triton_zipf=0.92,
        ci_delta=0.09,
    )
    cur_rows = [
        row for row in cur_rows if row["case"] != "canonical_torch_sort_zipf_no_unpack"
    ]
    _write_csv(current, cur_rows)

    result = _run_guardrail(baseline=baseline, current=current, summary=summary)
    assert result.returncode != 0
    assert summary.exists()
    assert (
        "missing current ratio coverage for route_dist=zipf mode=no_unpack"
        in summary.read_text(encoding="utf-8")
    )
