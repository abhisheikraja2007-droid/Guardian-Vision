# PETS 2009 Zero-Shot Evaluation

**Zero-Shot Eligibility:** `PASS` (PETS 2009 was never used in Stage 1, Stage 2, or Stage 3 training/tuning/checkpointing)  
**ROC-AUC Status:** **`NOT_COMPUTABLE_NO_REFERENCE_LABELS`** (binary anomaly labels absent; `S3` frames on disk: `0`, `S2` frames on disk: `5565`)  
**Stage 1 SHA-256:** `49da927d6a09579501d9c7e934fae279a2e247cc039a59abd19b15fba458a3d9`  
**Stage 2 Exp1 SHA-256:** `2521d5ab2ee8f25cc8640385430f74988025cfbc1bc7456895b101a7bacd86df`  

## Frozen Zero-Shot Inference Summary

- **Evaluated Subset:** `S2/L1/View_001 (S3 absent on disk)` (`120` frames, `7.0` FPS)
- **Mean Predicted Count:** `4.0`
- **Mean Spatial Dispersion (Radius of Gyration^2):** `39637.81`
- **Mean Speed (`stride4_cells/sec`):** `0.8774`
- **Regime B P90 Max Divergence (`div_v`):** `1.4613`

## Limitations
- PETS 2009 `S3` (panic/evacuation) is not present in `data/raw/pets2009` (`S2` walking scenes only), and no frame-level binary anomaly annotations are included; therefore ROC-AUC is reported as `NOT_COMPUTABLE_NO_REFERENCE_LABELS`.
