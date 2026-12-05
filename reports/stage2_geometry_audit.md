# Stage 2 Geometry & Flow Semantics Audit

**Status:** `PASS`  
**Tests Executed:** [test_stage2_geometry.py](file:///E:/GRD/tests/test_stage2_geometry.py) & [test_stage2_collapse_audit.py](file:///E:/GRD/tests/test_stage2_collapse_audit.py) (`5 passed in 4.29s`)

---

## 1. Implementation Audit (`models/correlation_continuity.py`)

- **`compute_jacobian_det(flow_uv)`:** Computes forward finite differences in `float32` (`u[:, :, :, 1:] - u[:, :, :, :-1]`, zero-padded on the right/bottom boundary by 1 pixel) and returns `(1 + du/dx)(1 + dv/dy) - (du/dy)(dv/dx)`.
- **`fold_loss`:** `F.relu(0.1 - det_j).mean()` penalizes `det_J < 0.1`.
- **`smooth_loss`:** Mean L1 spatial gradient (`|du/dx| + |du/dy|`).
- **`warp_grid_units`:** Resolution-aware flow rescaling (`wt/wf`, `ht/hf`) when `flow_is_pixels=True`, `align_corners=True`, `padding_mode="zeros"`.

## 2. Synthetic Verification Results (CPU)

| Case | Expected `det_J` | Observed Result | Status |
|---|---|---|---|
| 1. Identity (`0, 0`) | `1.0` | `1.0` (`atol=1e-5`) | `PASS` |
| 2. Horizontal translation (`u=+3.0`) | `1.0` (interior) | `1.0` (`atol=1e-5`) | `PASS` |
| 3. Vertical translation (`v=-2.5`) | `1.0` (interior) | `1.0` (`atol=1e-5`) | `PASS` |
| 4. Expansion (`0.2x, 0.2y`) | `1.44` (interior) | `1.44` (`atol=1e-4`) | `PASS` |
| 5. Compression (`-0.2x, -0.2y`) | `0.64` (interior) | `0.64` (`atol=1e-4`) | `PASS` |
| 6. Folding (`u=-1.5x`) | `-0.5 < 0` (interior) | `-0.5 < 0` (`atol=1e-4`) | `PASS` |

## 3. Conclusion

`PASS` — All geometric operators (`warp_grid_units`, `compute_jacobian_det`, `fold_loss`, `smooth_loss`) are mathematically sound.
