# Stage 2 FPN Feature Collapse Audit

**Status:** `FAIL` (Confirmed FPN Representation Collapse after Epoch 6 Unfreezing)  
**Checkpoint Audited:** `E:\GRD\runs\stage2_continuity\checkpoints\last_model.pt` (Epoch 15, SHA-256: `97E808E6A09B8A004C1598EEC849AE7C2FDBD9ED991C983B1B6E15A57FA60BFC`) vs. `E:\GRD\runs\stage1_spatial\checkpoints\best_model.pt` (Stage 1 / pre-Epoch 6 frozen FPN)  
**Diagnostic Data:** [stage2_cpu_audit_raw.json](file:///E:/GRD/reports/stage2_cpu_audit_raw.json)

---

## 1. Computation Graph Audit

In [backbone_fpn.py](file:///E:/GRD/models/backbone_fpn.py) and [stage2_continuity.py](file:///E:/GRD/trainers/stage2_continuity.py):
- `spatial_model(img)` outputs `{"density", "scale_map", "p2"}` where `p2` has shape `(B, 128, 144, 256)` (stride 4).
- At Epoch 6 (`unfreeze_fpn_epoch: 6`), `apply_freeze_schedule` unfreezes **17 parameter tensors** (`lat2..lat5`, `smooth2..smooth4`) at `lr=2e-5`.
- In `compute_stage2_continuity_loss` ([correlation_continuity.py](file:///E:/GRD/models/correlation_continuity.py)), `feat_loss` computes `1 - cosine_similarity(p2_t, warp(p2_t1, flow_fwd))`.
- **Structural Flaw:** Both `p2_t` and `p2_t1` receive gradients from `feat_loss` with **zero variance, contrastive, or Stage 1 density-anchoring loss**. Making `p2` spatially constant drives `cos_sim(p2_t, warp(p2_t1, flow_fwd)) -> 1.0` and `loss_feat -> 0.0` regardless of motion.

---

## 2. Empirical Feature Diversity (CPU Inference on Real HT21 Validation Scenes)

| Scene | Metric | Stage 1 FPN (Pre-Epoch 6) | Stage 2 Epoch 15 FPN | Change |
|---|---|---:|---:|---|
| `HT21-01` | `spatial_var_mean` | `0.3228` | **`0.0213`** | **-93.4% (15.1× drop)** |
| `HT21-01` | `random_pair_cos_mean` | `0.4172` | **`0.8982`** | Collapsed toward parallel |
| `HT21-01` | `random_pair_cos_p90` | `0.6790` | **`0.99998`** | Nearly identical vectors |
| `HT21-01` | Distinct pairs (`cos < 0.999` / 512) | `512 / 512` | **`197 / 512`** | **61.5% collapsed** |
| `HT21-04` | `spatial_var_mean` | `0.2057` | **`0.1189`** | -42.2% |
| `HT21-04` | `random_pair_cos_mean` | `0.5147` | **`0.7910`** | Collapsed toward parallel |
| `HT21-04` | `random_pair_cos_p90` | `0.8365` | **`0.999994`** | Nearly identical vectors |
| `HT21-04` | Distinct pairs (`cos < 0.999` / 512) | `512 / 512` | **`162 / 512`** | **68.4% collapsed** |

- **FPN Weight Drift:** `smooth2.block.1.bias` shifted by **`13.09×`**, `smooth4.block.1.bias` by **`16.14×`**, `smooth3.block.1.bias` by **`11.48×`**, and `lat2.weight` by **`0.59×`** relative to Stage 1 norms.
- **Density Map Side-Effect:** On `HT21-04`, `density_std` dropped `3.4×` (`0.000355 -> 0.000104`), simultaneously driving `loss_continuity -> 0.0`.
- **Log Correlation:** Immediately upon Epoch 6 unfreezing, `loss_feat` plunged `0.0722 -> 0.0041 -> 0.0000` (Epochs 5–14).

## 3. Conclusion

`FAIL` — Unfreezing the FPN without a variance/contrastive/density anchor caused severe spatial representation collapse (`cos_p90 ≈ 0.99999`, `162–197 / 512` distinct spatial vectors).
