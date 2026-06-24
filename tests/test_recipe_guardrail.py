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
    triton_with_unpack: float,
    triton_no_unpack: float,
    triton_runtime_ok: float,
) -> list[dict[str, str]]:
    return [
        {
            "case": "pr_cuda_chain_triton_with_unpack",
            "suite": "canonical",
            "recipe_id": "no_unpack_chain",
            "backend": "triton_scan",
            "device": "cuda",
            "route_dist": "uniform",
            "schedule_reuse_mode": "never",
            "selected_mode": "with_unpack",
            "routed_mean_ms": str(triton_with_unpack),
            "triton_runtime_ok_mode": str(triton_runtime_ok),
        },
        {
            "case": "pr_cuda_chain_triton_no_unpack",
            "suite": "canonical",
            "recipe_id": "no_unpack_chain",
            "backend": "triton_scan",
            "device": "cuda",
            "route_dist": "uniform",
            "schedule_reuse_mode": "never",
            "selected_mode": "no_unpack",
            "routed_mean_ms": str(triton_no_unpack),
            "triton_runtime_ok_mode": str(triton_runtime_ok),
        },
    ]


def _run_guardrail(
    *, baseline: Path, current: Path, summary: Path, require_full_coverage: bool = False
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        "scripts/recipe_guardrail_check.py",
        "--baseline",
        str(baseline),
        "--current",
        str(current),
        "--summary-output",
        str(summary),
    ]
    if require_full_coverage:
        cmd.append("--require-full-coverage")
    return subprocess.run(
        cmd,
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        capture_output=True,
        text=True,
    )


def test_recipe_guardrail_passes(tmp_path: Path):
    baseline = tmp_path / "baseline.csv"
    current = tmp_path / "current.csv"
    summary = tmp_path / "summary.md"
    _write_csv(
        baseline,
        _rows(
            triton_with_unpack=1.00,
            triton_no_unpack=0.80,
            triton_runtime_ok=1.0,
        ),
    )
    _write_csv(
        current,
        _rows(
            triton_with_unpack=1.04,
            triton_no_unpack=0.81,
            triton_runtime_ok=1.0,
        ),
    )
    result = _run_guardrail(baseline=baseline, current=current, summary=summary)
    assert result.returncode == 0
    assert summary.exists()


def test_recipe_guardrail_fails_on_regression(tmp_path: Path):
    baseline = tmp_path / "baseline.csv"
    current = tmp_path / "current.csv"
    summary = tmp_path / "summary.md"
    _write_csv(
        baseline,
        _rows(
            triton_with_unpack=1.00,
            triton_no_unpack=0.80,
            triton_runtime_ok=1.0,
        ),
    )
    _write_csv(
        current,
        _rows(
            triton_with_unpack=1.30,
            triton_no_unpack=1.10,
            triton_runtime_ok=1.0,
        ),
    )
    result = _run_guardrail(baseline=baseline, current=current, summary=summary)
    assert result.returncode != 0
    assert "regression" in summary.read_text(encoding="utf-8")


def test_recipe_guardrail_fails_on_unhealthy_runtime(tmp_path: Path):
    baseline = tmp_path / "baseline.csv"
    current = tmp_path / "current.csv"
    summary = tmp_path / "summary.md"
    _write_csv(
        baseline,
        _rows(
            triton_with_unpack=1.00,
            triton_no_unpack=0.80,
            triton_runtime_ok=1.0,
        ),
    )
    _write_csv(
        current,
        _rows(
            triton_with_unpack=1.02,
            triton_no_unpack=0.82,
            triton_runtime_ok=0.0,
        ),
    )
    result = _run_guardrail(baseline=baseline, current=current, summary=summary)
    assert result.returncode != 0
    assert "runtime health" in summary.read_text(encoding="utf-8")


def test_recipe_guardrail_overlap_mode_allows_extra_current_rows(tmp_path: Path):
    baseline = tmp_path / "baseline.csv"
    current = tmp_path / "current.csv"
    summary = tmp_path / "summary.md"
    base_rows = _rows(
        triton_with_unpack=1.00,
        triton_no_unpack=0.80,
        triton_runtime_ok=1.0,
    )
    extra = dict(base_rows[0])
    extra["case"] = "extra_current_case"
    extra["recipe_id"] = "token_to_expert_dispatch_restore"
    extra["routed_mean_ms"] = "0.50"
    _write_csv(baseline, base_rows)
    _write_csv(current, [*base_rows, extra])

    result = _run_guardrail(baseline=baseline, current=current, summary=summary)
    assert result.returncode == 0
    content = summary.read_text(encoding="utf-8")
    assert "Coverage mode: `overlap`" in content


def test_recipe_guardrail_full_coverage_fails_on_extra_current_rows(tmp_path: Path):
    baseline = tmp_path / "baseline.csv"
    current = tmp_path / "current.csv"
    summary = tmp_path / "summary.md"
    base_rows = _rows(
        triton_with_unpack=1.00,
        triton_no_unpack=0.80,
        triton_runtime_ok=1.0,
    )
    extra = dict(base_rows[0])
    extra["case"] = "extra_current_case"
    extra["recipe_id"] = "token_to_expert_dispatch_restore"
    extra["routed_mean_ms"] = "0.50"
    _write_csv(baseline, base_rows)
    _write_csv(current, [*base_rows, extra])

    result = _run_guardrail(
        baseline=baseline,
        current=current,
        summary=summary,
        require_full_coverage=True,
    )
    assert result.returncode != 0
    content = summary.read_text(encoding="utf-8")
    assert "Coverage mode: `full`" in content
    assert "missing baseline recipe case: extra_current_case" in content
