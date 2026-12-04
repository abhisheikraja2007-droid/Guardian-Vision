# JHU-CROWD++ Locked Test Evaluation Report

- **Status:** `COMPLETE — LOCKED OFFICIAL GPU EVALUATION`
- **Evaluation Timestamp (UTC):** `2026-12-03T19:27:17.028218+00:00`
- **GPU / Environment:** `NVIDIA GeForce RTX 5050 Laptop GPU`, PyTorch `2.11.0+cu128`, CUDA `12.8`, Python `3.11.9`

## Dataset Integrity
- **Test Images / Annotations:** `1,600` / `1,600` (`516,344` annotated people, `0` missing, `0` corrupt, `0` duplicates, `0` leakage vs train/valid)

## Model
- **Backbone:** `convnext_tiny` (`ConvNeXt_Tiny_Weights.IMAGENET1K_V1`), `fpn_dim=128`
- **Checkpoint SHA-256:** `49da927d6a09579501d9c7e934fae279a2e247cc039a59abd19b15fba458a3d9`

## Official Test Metrics
- **Evaluated / Failed:** `1,600` / `0`
- **MAE:** `142.14`
- **RMSE:** `565.19`
- **Mean Predicted Count:** `219.28`
- **Mean Ground-Truth Count:** `322.72`
- **Signed Bias:** `-103.44`
- **Median AE:** `24.00`
- **90th Percentile AE:** `230.93`
- **Max AE:** `8,941.35`

## Outputs
- [per_image_predictions.csv](file:///E:/GRD/runs/jhu_test_evaluation/per_image_predictions.csv)
- [failed_images.csv](file:///E:/GRD/runs/jhu_test_evaluation/failed_images.csv)
- [evaluation_metadata.json](file:///E:/GRD/runs/jhu_test_evaluation/evaluation_metadata.json)
- [CONFERENCE_RESULTS_LOCK.md](file:///E:/GRD/docs/CONFERENCE_RESULTS_LOCK.md)
