# PETS 2009 S3 Zero-Shot Evaluation Report

- **Evaluator:** [eval/evaluate_pets_zero_shot.py](file:///E:/GRD/eval/evaluate_pets_zero_shot.py)
- **Zero-Shot Isolation:** PETS 2009 was excluded from Stage 1 and Stage 2 training, validation, and model selection.
- **Audit Results (`--audit-only`):**
  - `total_pets_samples`: `5,565`
  - `s3_samples`: `0` (in current `parse_pets2009` index)
  - `has_binary_anomaly_labels`: `false`
  - `roc_auc_available`: `false` (ROC-AUC cannot be fabricated without binary ground-truth anomaly labels; unsupervised `compute_spatial_dispersion` is implemented and tested).
