# Stage 2 Architecture Audit

- **Stage 1 Backbone (`CrowdFluxBackboneFPN`, `convnext_tiny`):**
  - `features.*` (ConvNeXt-Tiny stages): **FROZEN** in all Stage 2 epochs (1–35).
  - `lat2`, `lat3`, `lat4`, `lat5`, `smooth4`, `smooth3`, `smooth2` (FPN): **FROZEN** Epochs 1–5; **UNFROZEN** Epochs 6–35 (`lr = 2e-5`).
  - `density_head.*`, `scale_head.*`: **FROZEN** in all Stage 2 epochs (1–35).
- **Stage 2 Continuity Module (`CoarseToFineCorrelationContinuity`):**
  - Input: `(p2_t, p2_t1)` of shape `(B, 128, H/4, W/4)` (`144 x 256` for `576 x 1024` input).
  - Outputs: `flow_fwd` `(B, 2, H/4, W/4)`, `flow_bwd` `(B, 2, H/4, W/4)` in `p2` pixel displacement units (4x downsampled from input).
  - **TRAINED** Epochs 1–35 (`lr = 2e-4`).
- **Coordinate & Warping Convention:**
  - `warp_grid_units(tensor, flow_uv, flow_is_pixels=True)` resizes `flow_uv` to target `(H_t, W_t)` and rescales displacements by `(W_t / W_f, H_t / H_f)` before normalizing to `[-1, 1]` (`align_corners=True`).
  - `det_J` is computed in `float32` on `flow_fwd`; identity/pure-translation flow yields `det_J = 1.0`.
