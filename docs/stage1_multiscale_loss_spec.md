# Stage 1 Multi-Scale Spatial Loss Specification

- **Module:** [models/backbone_fpn.py](file:///E:/GRD/models/backbone_fpn.py) (`CrowdFluxBackboneFPN`, `exact_patch_sums`, `compute_stage1_losses`)
- **Global Count Loss:** $L_{\text{count}} = \frac{1}{B}\sum_b \frac{|\sum \hat D_b - N_b|}{N_b + 10.0}$ (float32)
- **Exact Patch Counts:** Integer row/column partitioning at grids $g \in \{8, 16, 32\}$; `SmoothL1(P_pred^(g), P_gt^(g))` averaged across grids. Dimensions smaller than $g$ raise `ValueError`.
- **Scale Supervision:** Log-space L1 masked by `scale_valid_mask` (enabled only for JHU-CROWD++ where bounding boxes exist; returns `0.0` for ShanghaiTech).
- **Scale Smoothness:** Horizontal first-order + vertical second-order smoothness on `scale_map`.
- **Weights:** `count=1.0`, `patch=1.5`, `scale=2.5`, `smooth=0.5`.
