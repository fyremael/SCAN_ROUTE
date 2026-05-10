# CUDA/CUB Decision (After Continued Triton Tuning)

Decision date: May 9, 2026.

Status: **No-go for immediate CUDA/CUB implementation.**

## Evidence considered

- `docs/benchmark_snapshot.csv`
- `docs/benchmark_matrix_avg.csv`
- `docs/TRITON_PROFILE_PASS_4.md`
- `docs/triton_profile_pass3.csv`

## Current outcome

1. CUDA host now runs real Triton kernels (`triton_kernel`) in benchmark paths.
2. Continued Triton tuning improved CUDA routed timings in the sampled matrix.
3. Averaged results show `triton_scan` outperforming `torch_sort` on sampled CUDA routed cases.

## Why CUDA/CUB is still deferred

1. Triton path still has active tuning headroom and is delivering gains.
2. Immediate CUDA/CUB escalation would add complexity before Triton optimization plateaus.
3. Current data does not demonstrate a hard Triton ceiling requiring CUB primitives yet.

## Revisit trigger

Re-open CUDA/CUB only after:

1. Triton performance plateaus across expanded matrices and stress workloads.
2. Profiling identifies persistent primitive-level bottlenecks with clear CUB advantage.
3. Expected wins justify extension-build and long-term maintenance cost.
