# Benchmark Evidence Snapshot (v0.4.0, WSL, Triton Pass 4)

Date captured: May 9, 2026.

Data sources:

- Single-run matrix: `docs/benchmark_snapshot.csv`
- Averaged matrix (12 runs/case + 95% CI): `docs/benchmark_matrix_avg.csv`
- Triton hotspot profile: `docs/triton_profile_pass3.csv`
- Stress aggregate matrix: `docs/stress_matrix_agg.csv`
- Stress raw samples: `docs/stress_matrix_samples.csv`
- Guardrail summary: `docs/PERF_GUARDRAIL_SUMMARY.md`

## Averaged matrix highlights

From `docs/benchmark_matrix_avg.csv`:

| Case | Routed mean ms | 95% CI delta ms | Dense mean ms | Mean speedup vs dense | Histogram impl |
|---|---:|---:|---:|---:|---|
| `torch_uniform_with_unpack` | 1.3359 | 0.0486 | 0.1184 | 0.0886x | `triton_kernel` |
| `triton_uniform_with_unpack` | 0.9949 | 0.1895 | 0.1188 | 0.1194x | `triton_kernel` |
| `torch_block_local_no_unpack` | 1.2665 | 0.0373 | 0.1133 | 0.0895x | `triton_kernel` |
| `triton_zipf_no_unpack` | 0.9147 | 0.2049 | 0.1279 | 0.1398x | `triton_kernel` |
| `torch_cpu_near_unique_with_unpack` | 2.0122 | 0.0963 | 0.5645 | 0.2805x | `torch_fallback` |
| `triton_cpu_near_unique_with_unpack` | 3.0529 | 0.1112 | 0.5548 | 0.1817x | `torch_fallback` |

## Triton tuning interpretation

1. CUDA Triton path remains active (`histogram_backend_mode=triton_kernel`) for CUDA rows.
2. Triton CUDA routed latencies are materially below torch_sort in the showcased CUDA rows.
3. CPU rows remain fallback-oriented and are not a Triton performance target.
4. New packed-chain metric confirms no-unpack transport savings (`packed_chain_no_unpack_speedup > 1.0` in sampled CUDA rows).
5. Stress matrix artifacts include raw sample rows and percentile/stability summaries (`p90`, `p99`, `ci95`) for regression triage.

## Artifact updates in this pass

- `scripts/benchmark_matrix_avg.py` now supports configurable sample count and exports CI columns.
- `scripts/profile_triton_scan.py` adds end-to-end and stage hotspot profiling on WSL.
- `scripts/build_triton_profile_visuals.py` generates profile charts for fused-kernel analysis.
- `docs/TRITON_PROFILE_PASS_4.md` records transport fusion and gather/scatter optimization details.
- `scripts/stress_matrix.py` provides balanced stress matrix + edge/soak validation with raw sample exports.
- `scripts/perf_guardrail_check.py` enforces dual guardrails against pinned baselines.
