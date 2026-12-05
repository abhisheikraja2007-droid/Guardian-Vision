# Stage 2 Exp1 — Final Scientific Report

**Experiment ID:** `stage2_exp1`  
**Overall Status:** **`PASS`** (Two-Epoch Gate `PASS`; Full 18-Epoch Training `COMPLETE`)  
**Best / Final Checkpoint:** `E:\GRD\runs\stage2_exp1\checkpoints\best_model.pt` (Epoch 18)  
**Epoch 18 SHA-256:** `2521D5AB2EE8F25CC8640385430F74988025CFBC1BC7456895B101A7BACD86DF`  
**Project Root:** `E:\GRD`

---

## 1. Previous Experiment (`stage2_continuity` / Exp0) Failure Analysis
Preserved in [stage2_exp0_failure_analysis.md](file:///E:/GRD/reports/stage2_exp0_failure_analysis.md) (`Epoch 15` SHA-256: `97E808E6A09B8A004C1598EEC849AE7C2FDBD9ED991C983B1B6E15A57FA60BFC`). Exp0 suffered (1) FPN representation collapse after Epoch 6 unfreezing (`HT21-01` `spatial_var_mean` dropped `15.1×`, `cos_p90=0.99998`), and (2) dead `flow_bwd_head` (`0.0000` output, zero gradient path) with `flow_fwd` collapsing to constant bias `u≈+0.138`.

## 2. Stage 1 Initialization Checkpoint
- **Path:** `E:\GRD\runs\stage1_spatial\checkpoints\best_model.pt` (`epoch=5`, `convnext_tiny`, `fpn_dim=128`)
- **SHA-256:** `49DA927D6A09579501D9C7E934FAE279A2E247CC039A59ABD19B15FBA458A3D9` (`strict=True`).

## 3. Frozen-Backbone Verification
In [stage2_exp1.py](file:///E:/GRD/trainers/stage2_exp1.py), `freeze_spatial_completely` keeps `spatial_model` in `.eval()` with `requires_grad=False` across all ConvNeXt, FPN, density-head, and scale-head parameters, detaching `p2` and `density` before `corr_model`. Verified by [test_stage2_exp1.py](file:///E:/GRD/tests/test_stage2_exp1.py) and [epoch18_final_eval.json](file:///E:/GRD/runs/stage2_exp1/diagnostics/epoch18_final_eval.json):
- `HT21-01` `spatial_var_mean`: `0.322776` (Stage 1) → `0.322769` (Epoch 18); `density_mass`: `31.0587` → `31.0537`
- `HT21-04` `spatial_var_mean`: `0.205718` (Stage 1) → `0.205730` (Epoch 18); `density_mass`: `167.4452` → `167.4217`

## 4–6. Symmetric Bidirectional & Photometric Losses
Implemented in [correlation_continuity.py](file:///E:/GRD/models/correlation_continuity.py) (`prepare_photometric_rgb`, `masked_ssim_charbonnier_loss`, `compute_stage2_exp1_loss`) with weights `1.0 * photo_sym + 0.5 * feat_sym + 0.5 * cont_sym + 1.0 * fold_sym + 0.1 * smooth_sym`. Both `flow_fwd_head` and `flow_bwd_head` maintained symmetric nonzero gradients throughout all 18 epochs (Epoch 18: `grad_norm_flow_fwd_head=0.02164`, `grad_norm_flow_bwd_head=0.02152`).  
*Limitations of photometric loss:* sensitive to illumination changes, textureless regions, repetitive patterns, occlusions, and fast camera motion.

## 7–8. Occlusion Mask & Geometry Validation
- **Occlusion Mask (Epoch 18):** `valid_ratio_fwd=0.9939`, `valid_ratio_bwd=0.9935`; on real stride-3 scenes: `fg_valid_mask_ratio=1.0000` (`HT21-01`) and `0.9980` (`HT21-04`), `fb_err_mean=0.0286` (`HT21-01`) / `0.0646` (`HT21-04`).
- **Geometry & Sign Convention:** `7 passed in 3.69s` ([test_stage2_exp1.py](file:///E:/GRD/tests/test_stage2_exp1.py), [test_stage2_collapse_audit.py](file:///E:/GRD/tests/test_stage2_collapse_audit.py), [test_stage2_geometry.py](file:///E:/GRD/tests/test_stage2_geometry.py)).

## 9. Two-Epoch Gate & Final Epoch 18 Motion-Sanity Results

| Metric | Epoch 2 Gate | Epoch 18 Final |
|---|---:|---:|
| `translate_x12` (`+3.0` cells) `fwd_u_median` / `p90` | `+0.8859` / `+2.6600` | **`+2.3193` / `+2.9409`** |
| `translate_x12` `fwd_dir_agree_frac` | `92.30%` | **`98.87%`** |
| `translate_x12` `bwd_u_median` / `bwd_dir_agree` | `-0.9079` / `93.18%` | **`-2.3342` / `99.55%`** |
| `translate_x12` `photo_loss` (`before -> fwd / bwd`) | `0.2488 -> 0.1543 / 0.1526` | **`0.2488 -> 0.0617 / 0.0599`** |
| `HT21-01` Stride 3 `fg_flow` vs `bg_flow` | `0.2771 > 0.2245` | **`0.5215 > 0.1845` (2.83×)** |
| `HT21-04` Stride 3 `fg_flow` vs `bg_flow` | `0.4783 > 0.3382` | **`0.6228 > 0.4047` (1.54×)** |

## 10–12. Full Training Convergence & Runtime (`Epochs 1–18`)
- **Convergence:** `train_loss` decreased `0.13519` (Ep 1) → **`0.09353`** (Ep 18); unseen `val_loss` decreased `0.08219` (Ep 1) → `0.06867` (Ep 2) → **`0.05580`** (Ep 18, `val_loss_photo=0.02917`, `val_loss_feat=0.04015`).
- **Flow Symmetry:** `flow_fwd_mag_mean=0.5862`, `flow_bwd_mag_mean=0.5856`, `det_j_mean=0.9988`.
- **Runtime & VRAM:** ~`17.0–17.5 min/epoch` at normal thermal state (`1022.88s` Ep 18, `data_wait_s=13.26s`, `compute_s=812.21s`), `peak_vram_mb=2816.2 MB`.

## 13. Ablation Comparison

| Experiment | Spatial backbone | Flow supervision | Photometric loss | Outcome |
|---|---|---|---|---|
| Stage 2 Exp0 | FPN unfrozen after Epoch 5 | Asymmetric / dead `flow_bwd_head` (`0.0` grad) | None | **`FAIL`** — Feature (`15.1×` var drop) & backward-flow collapse |
| Stage 2 Exp1 | Fully frozen (`Stage 1` `49DA927D...`) | Symmetric forward/backward (`grad_norm=0.0216/0.0215`) | Masked SSIM + Charbonnier | **`PASS`** — Invariant features, `+2.32/-2.33` cell synthetic alignment, `2.83×` FG/BG motion contrast |

## 14. Remaining Limitations
- HT21 provides head bounding boxes/tracks rather than dense pixel optical-flow ground truth; real-scene motion accuracy is measured via foreground/background flow contrast, FB consistency (`fb_err_mean=0.029–0.065`), and unseen-scene photometric/feature warp losses.
- `CoarseToFineCorrelationContinuity` uses `max_displacement=3` stride-4 cells (`12 px`), which limits direct correlation range for very fast camera pans at stride 6 (`0.24 s`).
