# Stage 1 Density & Scale Cache Report

- **Script:** [precompute_stage1_cache.py](file:///E:/GRD/scripts/precompute_stage1_cache.py)
- **Cache Directory:** `E:\GRD\data\cache\stage1\`
- **Samples Requested:** `3,460` (`300` ShanghaiTech A, `400` ShanghaiTech B, `2,263` JHU train, `497` JHU valid)
- **Samples Cached:** `3,460` (`0` failed, `0` skipped)
- **Total Cache Size:** `54,064,415,876` bytes (~50.35 GB)
- **Total Generation Time:** `365.64s` (`0.1057s` average per sample)
- **Mass Invariant:** Verified `|sum(D) - N_points| < 1e-2` for every sample during generation and in [test_stage1_cache.py](file:///E:/GRD/tests/test_stage1_cache.py).
