# Triton Profile Pass 3 (WSL Kernel-Fusion Loop)

Date: May 9, 2026.

Host:

- WSL2 Ubuntu
- NVIDIA GeForce RTX 2080
- CUDA enabled (`torch.cuda.is_available() == True`)
- Triton enabled (`triton 3.6.0`)

## Objective

Profile `triton_scan` end-to-end on WSL and target schedule/rank/pack transport hotspots with a focused kernel-fusion pass.

## Changes Applied

1. Added a fused Triton route-map kernel (`rank + slot + perm/inv`) in `scanroute_triton.route_maps`.
2. Removed autotune from the fused atomic kernel (autotune replays were unsafe for side-effecting cursor state).
3. Switched `triton_scan` schedule builder to fused map path by default, with split fallback preserved.
4. Reduced CUDA schedule overhead in dispatcher path by skipping redundant GPU `min/max` route checks and moving safe bounds verification into the Triton schedule path (`counts.sum() == n` check).
5. Added profiling/visual tooling:
   - `scripts/profile_triton_scan.py`
   - `scripts/build_triton_profile_visuals.py`

## WSL Profiling Evidence

Source: `docs/triton_profile_pass3.csv` (`N=131072, D=128, K=64`, seed=0, 80 iters, 20 warmup)

| Case | Route-map split ms | Route-map fused ms | Schedule core ms | Routed with unpack ms |
|---|---:|---:|---:|---:|
| `uniform` | 0.2963 | 0.1515 | 0.5272 | 1.6173 |
| `zipf` | 0.2782 | 0.1418 | 0.5348 | 1.4056 |
| `block_local` | 0.2992 | 0.1395 | 0.5441 | 1.5170 |

Observations:

- Fused route-map kernel is consistently faster than split map in this profile set.
- Route-map latency is reduced by ~48% to ~53% across the three sampled distributions.
- End-to-end routed latency remains dominated by transport + payload chain, with schedule now consistently sub-millisecond.

## Microbenchmark Delta (Uniform, CUDA)

Controlled before/after measurement on this host (`N=131072, K=64`):

- `build_schedule(..., backend="triton_scan")` improved from ~`1.016 ms` to ~`0.601 ms`.
- Approximate schedule build reduction: ~`40.8%`.

## Visual Artifacts

- `docs/TRITON_PROFILE_VISUALS.md`
- `docs/visuals/05_triton_route_map_split_vs_fused.png`
- `docs/visuals/06_triton_schedule_hotspots.png`
- `docs/visuals/07_triton_end_to_end_stages.png`
