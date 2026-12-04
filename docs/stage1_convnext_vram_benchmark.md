# Stage 1 ConvNeXt-Tiny RTX 5050 VRAM Benchmark

- **GPU:** `NVIDIA GeForce RTX 5050 Laptop GPU` (8,123 MB total, CUDA 12.8, PyTorch 2.11.0+cu128)
- **Backbone:** `convnext_tiny` (`ConvNeXt_Tiny_Weights.IMAGENET1K_V1`) + FPN (`fpn_dim=128`)
- **Precision:** `bfloat16` autocast, `float32` loss reductions
- **Resolution:** `512 x 512`

| Batch Size | Peak Allocated | Peak Reserved | Headroom | Iter Time | Images/sec | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `762.4 MB` | `834.0 MB` | `7289.8 MB` | `0.2878 s` | `3.47` | `OK` |
| `2` | `1121.8 MB` | `1164.0 MB` | `6959.8 MB` | `0.3110 s` | `6.43` | `OK` |
| `4` (**selected**) | `1810.7 MB` | `1882.0 MB` | `6241.8 MB` | `0.3153 s` | `12.69` | `OK` |
| `8` | `3191.4 MB` | `3340.0 MB` | `4783.8 MB` | `0.4061 s` | `19.70` | `OK` |

## Selection Rationale
Selected **Configuration B (`batch_size: 4`, `grad_accum_steps: 4`, effective batch size `16`)**: nearly 2x throughput over `batch_size=2` (`12.69` vs `6.43` img/s) while keeping `6.24 GB` VRAM headroom on Windows 11.
