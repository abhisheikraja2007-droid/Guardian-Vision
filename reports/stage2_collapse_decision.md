# Stage 2 Collapse Decision Report

**Decision:** **Outcome C — CONFIRMED COLLAPSE**  
**Active Run Status:** `task-652` was gracefully stopped **after** Epoch 15 completed and wrote `last_model.pt` cleanly (no checkpoints or configs modified).

---

## 1. Verified Checkpoint & Run State

- **Preserved Checkpoint:** `E:\GRD\runs\stage2_continuity\checkpoints\last_model.pt` (Epoch 15)
- **SHA-256:** `97E808E6A09B8A004C1598EEC849AE7C2FDBD9ED991C983B1B6E15A57FA60BFC`
- **Epoch 5–14 Metrics CSV & Plot:** [stage2_epoch5_14_metrics.csv](file:///E:/GRD/reports/stage2_epoch5_14_metrics.csv), [stage2_epoch5_14_metrics.png](file:///E:/GRD/reports/stage2_epoch5_14_metrics.png)
- **Raw CPU Audit JSON:** [stage2_cpu_audit_raw.json](file:///E:/GRD/reports/stage2_cpu_audit_raw.json)

---

## 2. Audit Summary Across Modes

| Audit Axis | Status | Key Evidence |
|---|---|---|
| FPN Feature Collapse | `FAIL` | After Epoch 6 unfreezing, `HT21-01` `spatial_var_mean` dropped `15.1×` (`0.3228 -> 0.0213`), `random_pair_cos_p90` hit `0.99998`, distinct spatial pairs fell from `512/512` to `162–197/512`. |
| Flow / Identity Collapse | `FAIL` | `flow_fwd` collapsed to constant bias `u≈+0.138` (`translate_x12` `+3.0` cell shift predicted `u=+0.1391`); `flow_bwd_head` has zero gradient path in `compute_stage2_continuity_loss` and outputs `0.0`. |
| Occlusion-Mask Gaming | `PASS` | `fg_valid_mask_ratio = 1.0000`, `bg_valid_mask_ratio = 0.9871–0.9889` (no foreground exclusion; `WARNING` that `flow_bwd == 0` makes FB check trivial). |
| Geometry & Jacobian | `PASS` | All 6 synthetic geometry tests (identity, H/V translation, expansion, compression, folding) pass (`5 passed in 4.29s`). |

---

## 3. Recommended Next Action (Phase 8 Controlled Experiments)

Do **not** resume `runs/stage2_continuity` from Epoch 15. Start a **separate experimental run directory** (e.g. `runs/stage2_exp1/`) from **Stage 1 `best_model.pt`** (since Stage 2 FPN weights collapsed after Epoch 6), changing one variable at a time:
1. **Fix `flow_bwd` zero-gradient bug (required):** Add symmetric backward continuity + backward feature consistency + backward smoothness loss on `flow_bwd` (or compute `flow_bwd = corr_model(p2_t1, p2_t)["flow_fwd"]` with shared weights), plus photometric/image-gradient warp consistency so correspondence is grounded in image structure.
2. **Prevent FPN collapse:** Either keep FPN frozen (`unfreeze_fpn_epoch: 999`) or detach `feat_t` in `feat_loss` + add a feature-variance/VICReg-style hinge loss + Stage 1 density-consistency anchor.
3. **Add Phase 9 telemetry:** Log `feat_spatial_var_t/t1`, `flow_mag_mean/median/p90`, `flow_bwd_mag_mean`, `valid_ratio_fg/bg`, `det_J_p01/p99`, and run [audit_stage2_motion_sanity.py](file:///E:/GRD/scripts/audit_stage2_motion_sanity.py) at the end of Epoch 1 and Epoch 6.
