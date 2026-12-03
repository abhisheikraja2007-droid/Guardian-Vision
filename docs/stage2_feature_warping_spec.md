# Stage 2 Masked Feature Cosine Warping Specification

- **Module:** [models/correlation_continuity.py](file:///E:/GRD/models/correlation_continuity.py) (`warp_grid_units`, `compute_fb_occlusion_mask`, `compute_jacobian_det`, `compute_stage2_continuity_loss`)
- **Resolution Conversion:** `warp_grid_units` resizes `flow_uv` from `(H_f, W_f)` to target `(H_t, W_t)` and scales pixel displacements by `(W_t / W_f, H_t / H_f)` before normalizing to `[-1, 1]` (`align_corners=True`).
- **Occlusion Mask:** `in_bounds * (||flow_fwd + warp(flow_bwd, flow_fwd)|| <= fb_thresh)`.
- **Zero-Mask Safety:** `mask.sum() + eps` prevents NaN/Inf when `valid_mask.sum() == 0`.
- **Weights:** `continuity=1.0`, `feature_cosine=0.5`, `fold=1.0` ($\tau=0.1$), `smoothness=0.1`.
