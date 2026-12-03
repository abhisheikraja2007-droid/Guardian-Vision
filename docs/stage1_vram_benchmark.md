# Stage 1 RTX 5050 VRAM Benchmark

- **GPU:** `NVIDIA GeForce RTX 5050 Laptop GPU` (8,151 MiB)
- **Precision:** `bfloat16` (`torch.cuda.is_bf16_supported() == True`)
- **Input Size:** `512 x 512`, `CrowdFluxBackboneFPN(custom_cnn, fpn_dim=128)` + `compute_stage1_losses`

| Batch Size | Alloc (MB) | Reserved (MB) | Peak VRAM (MB) | Iter Time (s) | Grads Finite |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `38.2` | `108.0` | `82.9` | `3.4773` (warmup) | `True` |
| `2` (**recommended**) | `51.0` | `188.0` | `161.8` | `0.3838` | `True` |
| `4` | `74.2` | `406.0` | `304.0` | `0.3706` | `True` |
