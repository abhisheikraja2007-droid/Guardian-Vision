# Stage 1 DataLoader & Performance Benchmark

## DataLoader Worker Benchmark (32 cached samples, `batch_size=4`, `crop_size=512`)

| `num_workers` | First Batch | Total (8 batches) | Avg Batch | Selected |
| :---: | :---: | :---: | :---: | :---: |
| `0` | `1.631s` | `3.144s` | `0.393s` | No |
| `2` | `2.508s` | `2.829s` | `0.354s` | **Yes** |
| `4` | `2.756s` | `3.012s` | `0.377s` | No |

## End-to-End 8-Iteration Sanity Run Comparison
- **Baseline (on-the-fly KNN density):** `1,536.4s` (8 train + 20 val samples)
- **Recovery (cached `.npz` + `num_workers=2` + `bfloat16`):** `14.84s` (32 train + 20 val samples, ~103x faster)
