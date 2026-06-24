from __future__ import annotations

import csv
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / "docs" / "benchmark_matrix_avg.csv"
OUT_PATH = ROOT / "docs" / "PROGRESS_SHOWCASE.md"


def _load_rows() -> list[dict[str, str]]:
    if not MATRIX_PATH.exists():
        raise FileNotFoundError(f"Missing matrix file: {MATRIX_PATH}")
    with MATRIX_PATH.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _row_by_case(rows: list[dict[str, str]], case: str) -> dict[str, str]:
    for row in rows:
        if row["case"] == case:
            return row
    raise KeyError(f"Missing case={case!r} in {MATRIX_PATH}")


def _f(value: str) -> float:
    return float(value)


def _pct_improvement(baseline: float, candidate: float) -> float:
    if baseline == 0:
        return 0.0
    return 100.0 * (baseline - candidate) / baseline


def build() -> str:
    rows = _load_rows()

    torch_uniform = _row_by_case(rows, "torch_uniform_with_unpack")
    triton_uniform = _row_by_case(rows, "triton_uniform_with_unpack")
    torch_block_no_unpack = _row_by_case(rows, "torch_block_local_no_unpack")
    triton_zipf_no_unpack = _row_by_case(rows, "triton_zipf_no_unpack")

    torch_uniform_ms = _f(torch_uniform["routed_mean_ms"])
    triton_uniform_ms = _f(triton_uniform["routed_mean_ms"])
    torch_block_ms = _f(torch_block_no_unpack["routed_mean_ms"])
    triton_zipf_ms = _f(triton_zipf_no_unpack["routed_mean_ms"])
    sample_count = int(float(triton_uniform.get("sample_count", "0")))
    torch_uniform_ci = _f(torch_uniform.get("routed_ci95_delta_ms", "0"))
    triton_uniform_ci = _f(triton_uniform.get("routed_ci95_delta_ms", "0"))

    uniform_gain = _pct_improvement(torch_uniform_ms, triton_uniform_ms)
    no_unpack_gain = _pct_improvement(torch_block_ms, triton_zipf_ms)

    today = date.today().isoformat()
    md = f"""# Progress Showcase (v0.4.0)

Updated: {today}

## What We Achieved

- Re-architected from a single-backend reference into a backend-neutral `scanroute.core` with stable top-level API.
- Brought up JAX adapter prototypes (dynamic + fixed-capacity path) and Triton backend modules.
- Enabled real Triton kernel execution on WSL CUDA with reproducible matrix evidence.
- Removed legacy v0.2 module-path shims (`scanroute.schedule`, `scanroute.ops`) in v0.3.0.
- Added repeat-sampled benchmarking (`docs/benchmark_matrix_avg.csv`) to reduce decision noise.
- Added production-oriented `scanroute.recipes` package and recipe matrix guardrails for community adoption.

## Performance Highlights (Averaged, {sample_count} runs/case)

- CUDA `uniform + with_unpack` routed mean:
  - `torch_sort`: **{torch_uniform_ms:.4f} ms** (95% CI ± {torch_uniform_ci:.4f} ms)
  - `triton_scan`: **{triton_uniform_ms:.4f} ms** (95% CI ± {triton_uniform_ci:.4f} ms)
  - Triton improvement: **{uniform_gain:.1f}% faster**
- CUDA no-unpack comparison from matrix:
  - `torch_sort block_local`: **{torch_block_ms:.4f} ms**
  - `triton_scan zipf`: **{triton_zipf_ms:.4f} ms**
  - Triton improvement: **{no_unpack_gain:.1f}% faster**

Note: no-unpack numbers above come from different route distributions in the matrix
(`block_local` vs `zipf`) and are presented as matrix highlights, not strict
apples-to-apples backend isolation.

## Reproducible Evidence

- Single-run matrix: [benchmark_snapshot.csv](/F:/_codex/SCAN_ROUTE/docs/benchmark_snapshot.csv)
- Averaged matrix: [benchmark_matrix_avg.csv](/F:/_codex/SCAN_ROUTE/docs/benchmark_matrix_avg.csv)
- WSL Triton profile data: [triton_profile_pass3.csv](/F:/_codex/SCAN_ROUTE/docs/triton_profile_pass3.csv)
- Stress aggregate matrix: [stress_matrix_agg.csv](/F:/_codex/SCAN_ROUTE/docs/stress_matrix_agg.csv)
- Stress raw samples: [stress_matrix_samples.csv](/F:/_codex/SCAN_ROUTE/docs/stress_matrix_samples.csv)
- Stress checks: [stress_matrix_checks.csv](/F:/_codex/SCAN_ROUTE/docs/stress_matrix_checks.csv)
- Guardrail summary: [PERF_GUARDRAIL_SUMMARY.md](/F:/_codex/SCAN_ROUTE/docs/PERF_GUARDRAIL_SUMMARY.md)
- Visual dashboard: [PROGRESS_VISUALS.md](/F:/_codex/SCAN_ROUTE/docs/PROGRESS_VISUALS.md)
- Triton profile visuals: [TRITON_PROFILE_VISUALS.md](/F:/_codex/SCAN_ROUTE/docs/TRITON_PROFILE_VISUALS.md)
- Tuning notes: [TRITON_PROFILE_PASS_4.md](/F:/_codex/SCAN_ROUTE/docs/TRITON_PROFILE_PASS_4.md)
- Decision log: [CUDA_CUB_DECISION.md](/F:/_codex/SCAN_ROUTE/docs/CUDA_CUB_DECISION.md)

## Next Public Demo Commands

```bash
python examples/spec_demo.py
python examples/no_unpack_chain_demo.py
python scripts/benchmark_matrix_avg.py --samples 12
python scripts/profile_triton_scan.py
python scripts/stress_matrix.py --profile pr_smoke --samples 8
python scripts/perf_guardrail_check.py --baseline docs/baselines/stress_matrix_baseline.csv --current docs/stress_matrix_agg.csv
python scripts/build_showcase.py
python scripts/build_visuals.py
python scripts/build_triton_profile_visuals.py
```
"""
    return md


def main() -> None:
    content = build()
    OUT_PATH.write_text(content, encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
