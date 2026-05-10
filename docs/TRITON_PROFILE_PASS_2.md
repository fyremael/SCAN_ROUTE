# Triton Profile Pass 2 (WSL Focused Tuning Loop)

Date: April 29, 2026.

Host:

- WSL2 Ubuntu + NVIDIA RTX 2080
- Triton runtime active (`triton_kernel` confirmed on CUDA paths)

## Goal

Profile `triton_scan` end-to-end and target the largest schedule-path hotspots with low-risk kernel changes.

## Key findings

1. The route-map stages (`rank`, `slot`, `perm`) remained a major contributor to schedule cost.
2. A fully fused route-map kernel was functional but showed inconsistent micro-profile gains.
3. GPU sync checks (`min().item()/max().item()`) inside hot schedule code materially hurt performance.

## Changes applied

1. Added `route_maps.py` with two Triton map paths:
   - `triton_split_map` (default): Triton rank + Triton slot + Triton perm kernels.
   - `triton_fused_slot_perm` (experimental): fused slot/perm mapping kernel.
2. Removed per-call slot bounds sync from hot path, keeping optional validation controls.
3. Set schedule default to the faster, more stable split map path (`use_fused=False` in schedule builder).
4. Added repeatable averaged matrix runner:
   - `scripts/benchmark_matrix_avg.py`
   - outputs `docs/benchmark_matrix_avg.csv`

## Averaged evidence (5 runs/case)

From `docs/benchmark_matrix_avg.csv`:

- `torch_uniform_with_unpack`: mean `2.7069 ms`
- `triton_uniform_with_unpack`: mean `1.8894 ms`
- `torch_block_local_no_unpack`: mean `2.2449 ms`
- `triton_zipf_no_unpack`: mean `1.8699 ms`

Interpretation:

- On CUDA workloads in this matrix, tuned `triton_scan` now outperforms `torch_sort` on the sampled routed timings.
- CPU cases remain slower for `triton_scan` (expected fallback path).

## Status

This pass improves CUDA competitiveness while preserving correctness (`34 tests passed`).
