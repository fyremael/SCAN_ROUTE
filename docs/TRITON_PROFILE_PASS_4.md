# Triton Profile Pass 4 (Transport Fusion + Gather/Scatter Optimization)

Date: May 9, 2026.

Host:

- WSL2 Ubuntu
- NVIDIA GeForce RTX 2080
- CUDA + Triton runtime active

## Goal

Execute the next optimization pass focused on:

1. Reducing gather/scatter overhead in pack/unpack transport.
2. Strengthening no-unpack packed-chain execution evidence.

## What Changed

1. `scanroute.core.ops.pack/unpack` now use a Triton backend fast path when `schedule.backend == "triton_scan"`.
2. Added a Triton unpack kernel in `scanroute_triton.pack` (pack already existed), so both pack and unpack can avoid generic gather/scatter paths on CUDA.
3. Reduced dtype churn in Triton pack helpers with an internal int32 conversion helper.
4. Extended benchmark outputs with explicit packed-chain no-unpack metrics:
   - `packed_chain_with_unpack_ms`
   - `packed_chain_no_unpack_ms`
   - `packed_chain_no_unpack_speedup`

## Key Measurements

### Gather/Scatter Microbenchmark (CUDA, `N=131072, D=128, K=64`)

- `torch_sort` pack: `0.4403 ms`
- `triton_scan` pack: `0.2558 ms`
- `torch_sort` unpack: `0.4341 ms`
- `triton_scan` unpack: `0.2610 ms`

Interpretation: Triton transport path reduces pack/unpack latency by ~41% on this host.

### End-to-End Triton Profile (seeded)

From `docs/triton_profile_pass3.csv` (`seed=0`, 80 iters, 20 warmup):

| Case | Route-map split ms | Route-map fused ms | Schedule core ms | Routed with unpack ms |
|---|---:|---:|---:|---:|
| `uniform` | 0.2963 | 0.1515 | 0.5272 | 1.6173 |
| `zipf` | 0.2782 | 0.1418 | 0.5348 | 1.4056 |
| `block_local` | 0.2992 | 0.1395 | 0.5441 | 1.5170 |

### Packed-chain no-unpack snapshot

From `docs/benchmark_snapshot.csv`:

- `triton_scan` CUDA uniform: `packed_chain_no_unpack_speedup = 1.5233x`
- `triton_scan` CUDA zipf: `packed_chain_no_unpack_speedup = 1.5188x`

Interpretation: keeping computation in packed coordinates and deferring unpack still yields material transport savings in chained payload scenarios.

## Artifacts

- `docs/benchmark_snapshot.csv`
- `docs/benchmark_matrix_avg.csv`
- `docs/triton_profile_pass3.csv`
- `docs/TRITON_PROFILE_VISUALS.md`
