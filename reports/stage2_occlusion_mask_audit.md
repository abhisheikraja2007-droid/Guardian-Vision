# Stage 2 Occlusion-Mask Audit

**Status:** `PASS` (No Foreground Exclusion / Mask Gaming) | `WARNING` (Mask Degenerates to Bounds Check Because `flow_bwd == 0`)  
**Checkpoint Audited:** `E:\GRD\runs\stage2_continuity\checkpoints\last_model.pt` (Epoch 15)  
**Diagnostic Data:** [stage2_cpu_audit_raw.json](file:///E:/GRD/reports/stage2_cpu_audit_raw.json)

---

## 1. Implementation Audit

In [correlation_continuity.py](file:///E:/GRD/models/correlation_continuity.py):
- `compute_fb_occlusion_mask(flow_fwd, flow_bwd, fb_thresh=1.5)` warps `flow_bwd` by `flow_fwd` using `warp_grid_units(..., flow_is_pixels=True)` and computes `in_bounds * (||flow_fwd + flow_bwd_warped|| <= 1.5).float()`.
- Applied to `continuity_loss` (nearest-upsampled to `576x1024`) and `feature_cosine_loss` (multiplied by `feat_in_bounds` at `144x256`).

---

## 2. Empirical Foreground vs. Background Mask Ratios (HT21 `gt.txt` Head Boxes)

| Scene & Stride | Global `valid_mask_ratio` | `in_bounds_ratio` | Foreground (`fg_valid_mask_ratio`) | Background (`bg_valid_mask_ratio`) | `fb_err_mean` |
|---|---:|---:|---:|---:|---:|
| `HT21-01` Stride 1 | `0.9892` | `0.9892` | **`1.0000`** | `0.9889` | `0.1399` |
| `HT21-01` Stride 3 | `0.9892` | `0.9892` | **`1.0000`** | `0.9889` | `0.1405` |
| `HT21-04` Stride 1 | `0.9892` | `0.9892` | **`1.0000`** | `0.9871` | `0.1387` |
| `HT21-04` Stride 3 | `0.9892` | `0.9892` | **`1.0000`** | `0.9871` | `0.1389` |

- **Interpretation:** Foreground pedestrians are **100% retained** (`fg_valid_mask_ratio = 1.0000`); the `1.08%` invalid fraction (`1 - 0.9892`) is solely the right-edge pixel column going out-of-bounds under `u ≈ +0.138`.
- **Why `valid_mask_ratio` froze at `0.9892` in Epochs 7–15:** Because `flow_bwd == 0` and `||flow_fwd|| ≈ 0.14 <= 1.5`, the FB threshold never triggers.

## 3. Conclusion

`PASS` on occlusion-mask gaming (no foreground exclusion), with `WARNING` that the FB check is effectively inactive while `flow_bwd == 0`.
