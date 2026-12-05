# Stage 2 Flow Collapse Audit

**Status:** `FAIL` (Confirmed Dead Backward Head & Unresponsive Constant-Bias Forward Flow)  
**Checkpoint Audited:** `E:\GRD\runs\stage2_continuity\checkpoints\last_model.pt` (Epoch 15)  
**Diagnostic Data:** [stage2_cpu_audit_raw.json](file:///E:/GRD/reports/stage2_cpu_audit_raw.json)

---

## 1. Flow Tensor & Coordinate Audit

- **Flow Resolution:** `(B, 2, 144, 256)` at FPN `p2` stride 4 (`576x1024` input).
- **Coordinate Convention:** Displacement `(u, v)` in **stride-4 feature-grid cells** (`flow_is_pixels=True` in `warp_grid_units`, normalized via `2 / (W_t - 1)` when `flow_uv` matches `p2` size, and rescaled by `W_t / W_f` when warping full-res `density`).
- **Critical Architectural Bug (`flow_bwd`):** In [correlation_continuity.py](file:///E:/GRD/models/correlation_continuity.py), `flow_bwd` is ONLY passed to `compute_fb_occlusion_mask` (`(fb_err <= 1.5).float()`), which is **non-differentiable**. Consequently, `flow_bwd_head` receives **zero gradients** and remains identically `0.0` (`flow_bwd_mag_mean = 0.000000`).

---

## 2. Empirical Flow Statistics (Epoch 15)

| Test Case | Expected Motion | `flow_fwd_mag_mean` | `flow_fwd_mag_median` | `flow_fwd_u_mean` | `flow_bwd_mag_mean` |
|---|---|---:|---:|---:|---:|
| Synthetic `static` | `0` cells | `0.1384` | `0.1386` | `+0.1381` | `0.0000` |
| Synthetic `translate_x12` | **`+3.00` cells** | `0.1406` | `0.1386` | **`+0.1391`** | `0.0000` |
| Synthetic `expand` | `1.06x` radial | `0.1446` | `0.1386` | `+0.1383` | `0.0000` |
| Synthetic `compress` | `0.94x` radial | `0.1434` | `0.1386` | `+0.1379` | `0.0000` |
| `HT21-01` Stride 1 | `0.04 s` | `0.1399` | `0.1386` | `+0.1390` | `0.0000` |
| `HT21-01` Stride 3 | `0.12 s` (3×) | `0.1405` | `0.1386` | `+0.1380` | `0.0000` |
| `HT21-04` Stride 3 | `0.12 s` | `0.1389` | `0.1386` | `+0.1375` | `0.0000` |

- **Foreground vs. Background (`HT21-04` Stride 3):** `fg_flow_mag_mean = 0.1386` vs. `bg_flow_mag_mean = 0.1389` — foreground pedestrians receive the exact same constant bias as static background.
- **Zero-Gradient Confirmation:** `flow_bwd_mag_mean = 0.0` across all real and synthetic tests.

## 3. Conclusion

`FAIL` — The flow predictor has collapsed to a nearly constant bias `(u ≈ +0.138, v ≈ +0.005)` unresponsive to `+3.0` cell synthetic translations or `3×` stride changes, and `flow_bwd_head` is completely untrained (`0.0`).
