# Stage 2 Exp0 Failure Analysis

**Status:** Preserved (Do NOT resume or overwrite)  
**Previous Run Directory:** `E:\GRD\runs\stage2_continuity\`  
**Preserved Checkpoint (Epoch 15):** `E:\GRD\runs\stage2_continuity\checkpoints\last_model.pt`  
**Epoch 15 SHA-256:** `97E808E6A09B8A004C1598EEC849AE7C2FDBD9ED991C983B1B6E15A57FA60BFC`  
**Best Val Loss Checkpoint:** `E:\GRD\runs\stage2_continuity\checkpoints\best_model.pt`  
**Config:** [stage2_continuity.yaml](file:///E:/GRD/configs/stage2_continuity.yaml)  
**Metrics Log:** [metrics.jsonl](file:///E:/GRD/runs/stage2_continuity/logs/metrics.jsonl)  
**Git Base Revision:** `699f977` (Stage 1 locked milestone) with local Stage 2 cache/sampling optimization updates

---

## Observed Experimental Findings (Exp0)

These findings are observed properties of the `stage2_continuity` run (`Epoch 15` vs. `Stage 1` baseline), not universal properties of the architecture:

1. **FPN Representation Collapse After Epoch 6 Unfreezing (`FAIL`):**
   - `HT21-01` `spatial_var_mean` dropped **15.1×** (`0.322776` in Stage 1 → `0.021345` at Epoch 15).
   - `random_pair_cos_p90` reached **`0.99998`** (`HT21-01`) and **`0.999994`** (`HT21-04`), reducing distinct spatial vectors (`cos < 0.999` out of `512`) from `512/512` to `197/512` (`HT21-01`) and `162/512` (`HT21-04`).
   - `smooth2/3/4.block.1.bias` drifted `11.48×–16.14×` relative to Stage 1 norms.
   - **Root cause:** `compute_stage2_continuity_loss` minimized `1 - cosine_similarity(p2_t, warp(p2_t1, flow_fwd))` with both `p2_t` and `p2_t1` receiving gradients from unfrozen FPN layers (`lat2..5`, `smooth2..4`) and no variance, contrastive, or density-anchor constraint.

2. **Dead Backward-Flow Head & Constant-Bias Forward Flow (`FAIL`):**
   - In [correlation_continuity.py](file:///E:/GRD/models/correlation_continuity.py), `flow_bwd` was only passed to `compute_fb_occlusion_mask` (`(fb_err <= 1.5).float()`), which is non-differentiable. Consequently, `flow_bwd_head` received **zero gradients** and produced `flow_bwd_mag_mean = 0.000000` across all real and synthetic inputs.
   - `flow_fwd` collapsed to a nearly constant spatial bias `(u ≈ +0.138, v ≈ +0.005)` stride-4 cells: `translate_x12` (`+3.0` cells) yielded `u_mean = +0.1391`, and `HT21-04` foreground vs. background yielded `0.1386` vs. `0.1389`.

3. **Supporting Audits Preserved:**
   - [stage2_epoch5_14_metrics.csv](file:///E:/GRD/reports/stage2_epoch5_14_metrics.csv) & [stage2_epoch5_14_metrics.png](file:///E:/GRD/reports/stage2_epoch5_14_metrics.png)
   - [stage2_feature_collapse_audit.md](file:///E:/GRD/reports/stage2_feature_collapse_audit.md)
   - [stage2_flow_collapse_audit.md](file:///E:/GRD/reports/stage2_flow_collapse_audit.md)
   - [stage2_occlusion_mask_audit.md](file:///E:/GRD/reports/stage2_occlusion_mask_audit.md)
   - [stage2_geometry_audit.md](file:///E:/GRD/reports/stage2_geometry_audit.md)
   - [stage2_cpu_audit_raw.json](file:///E:/GRD/reports/stage2_cpu_audit_raw.json)
