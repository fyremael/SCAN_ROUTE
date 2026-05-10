# RUN_MATRIX.md — Scan-Compiled Routing v0.1

## 1. Correctness matrix

| Test | Backend | Device | Dtype | N | K | Shape | Expected |
|---|---|---:|---:|---:|---:|---:|---|
| pack/unpack identity | torch_sort | CPU/GPU | fp32 | 1k | 8 | `[N,d]` | exact/allclose |
| empty bins | torch_sort | CPU/GPU | fp32 | 1k | 64 | `[N,d]` | offsets valid |
| single bin | torch_sort | CPU/GPU | fp32 | 1k | 1 | `[N,d]` | no loss |
| high imbalance | torch_sort | CPU/GPU | fp32 | 10k | 32 | `[N,d]` | valid stats |
| multidim pack | torch_sort | CPU/GPU | fp16/bf16/fp32 | 4k | 16 | `[B,N,d]` | dim pack works |
| backend alias | sort/torch_sort | CPU/GPU | fp32 | 1k | 8 | `[N,d]` | same semantics |
| planned backend refusal | jax_scan/triton_scan/cuda_cub | CPU/GPU | fp32 | 1k | 8 | `[N,d]` | clear NotImplementedError |

## 2. Cross-backend equivalence matrix

When a backend is added, compare it to `torch_sort` as oracle.

| Backend under test | Required equivalence | Allowed differences |
|---|---|---|
| jax_scan | counts, offsets, segment validity, pack/unpack result | intra-segment order if declared unstable |
| triton_scan | counts, offsets, segment validity, pack/unpack result | intra-segment order if declared unstable |
| cuda_cub | counts, offsets, segment validity, pack/unpack result | sort stability if using radix partition |

## 3. Performance matrix

| Family | N | d | K | Route distribution | Payload | Backends |
|---|---:|---:|---:|---|---|---|
| tiny | 1k | 64 | 8 | uniform | elementwise | torch_sort |
| small | 16k | 128 | 16 | uniform | linear | torch_sort, jax_scan |
| medium | 128k | 256 | 64 | uniform | linear | torch_sort, jax_scan, triton_scan |
| imbalanced | 128k | 256 | 64 | Zipf | linear | torch_sort, triton_scan |
| many bins | 128k | 128 | 1024 | uniform | segment sum | torch_sort, triton_scan, cuda_cub |
| repeated schedule | 128k | 256 | 64 | uniform | 4× linear | all implemented |
| no-unpack chain | 128k | 256 | 64 | uniform | 3 routed ops | all implemented |
| capacity constrained | 128k | 256 | 64 | top-2 MoE | grouped linear | torch_sort, triton_scan |

## 4. Baselines

1. Naive gather/scatter.
2. PyTorch sort-backed schedule + pack/compute/unpack.
3. JAX/XLA scan/segment schedule once available.
4. Triton histogram-scan-rank schedule once available.
5. CUDA/CUB scan/sort primitive backend if needed.
6. Schedule reused across multiple payload ops.
7. No-unpack packed-layout chain.
8. Block-constrained routes.

## 5. Key ablations

### Schedule rebuild frequency

- rebuild every layer;
- rebuild every block;
- rebuild every `m` steps;
- freeze schedule for inference window;
- carry schedule across multiple packed operators.

### Payload intensity

- elementwise only;
- small MLP;
- expert linear;
- attention-like block op;
- grouped GEMM;
- block-sparse payload.

### Route entropy

- one-hot collapse;
- low entropy;
- uniform;
- Zipf/skewed;
- high-cardinality near-unique.

### Bin capacity policy

- no capacity;
- top-capacity truncation;
- overflow bucket;
- secondary routing;
- fixed-capacity masked layout for JAX/XLA.

### Backend implementation

- `torch_sort` reference;
- `jax_scan` fixed-shape scan/segment;
- `triton_scan` histogram/scan/rank/pack;
- `cuda_cub` scan/sort primitives.

## 6. Success criteria

v0.1 is successful if:

1. schedule correctness is robust across edge cases;
2. route imbalance is measurable;
3. packing overhead is explicit;
4. repeated-schedule scenarios show plausible amortization;
5. no-unpack mode demonstrates when transport coordinates are worth preserving;
6. backend names and contracts are stable before optimized kernels are introduced;
7. the API can be swapped to JAX, Triton, or CUDA/CUB without changing model-level code.
