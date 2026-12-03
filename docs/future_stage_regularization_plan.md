# Future-Stage Regularization & Validation Plan (Stage 2 & Stage 3)

## Stage 2 — CroHD Video Continuity
- Split strictly by complete camera sequence; never split random frames from the same sequence.
- Hold out entire sequences for validation after verifying sequence availability.
- Freeze the spatial backbone for initial epochs, then unfreeze selected FPN layers on a documented schedule.

## Stage 3 — Temporal GRU
- Evaluate dropout in the 2-layer temporal GRU.
- Test Gaussian noise ($\sigma = 0.05$) on pooled grid features as a controlled experiment.
- Keep PETS S3 held out strictly for zero-shot evaluation (never used for training or model selection).
