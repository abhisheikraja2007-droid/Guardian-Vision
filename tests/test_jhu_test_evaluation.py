import csv
import json
from pathlib import Path

import pytest
import torch

from models.backbone_fpn import CrowdFluxBackboneFPN
from scripts.evaluate_jhu_test import (
    compute_metrics,
    save_csv_outputs,
    validate_and_load_checkpoint,
)


def test_metrics_manual_values():
    records = [
        {"ground_truth_count": 10.0, "predicted_count": 12.0, "absolute_error": 2.0, "signed_error": 2.0, "squared_error": 4.0},
        {"ground_truth_count": 20.0, "predicted_count": 16.0, "absolute_error": 4.0, "signed_error": -4.0, "squared_error": 16.0},
        {"ground_truth_count": 30.0, "predicted_count": 30.0, "absolute_error": 0.0, "signed_error": 0.0, "squared_error": 0.0},
    ]
    m = compute_metrics(records, failed_count=0)
    assert m["evaluated_images"] == 3
    assert abs(m["mae"] - 2.0) < 1e-6
    assert abs(m["rmse"] - ((20.0 / 3.0) ** 0.5)) < 1e-6
    assert abs(m["mean_signed_error"] - (-2.0 / 3.0)) < 1e-6
    assert abs(m["median_ae"] - 2.0) < 1e-6
    assert abs(m["max_ae"] - 4.0) < 1e-6


def test_empty_evaluation_handling():
    m = compute_metrics([], failed_count=2)
    assert m["evaluated_images"] == 0
    assert m["failed_images"] == 2
    assert m["mae"] is None


def test_checkpoint_validation_strict_and_mismatch(tmp_path):
    model = CrowdFluxBackboneFPN(backbone_name="convnext_tiny", pretrained=False, fpn_dim=128)
    good_ckpt = tmp_path / "good.pt"
    torch.save({
        "model_state": model.state_dict(),
        "backbone": "convnext_tiny",
        "weight_id": "ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
        "fpn_dim": 128,
        "config": {"model": {"dropout2d": 0.15}},
    }, good_ckpt)
    loaded, meta = validate_and_load_checkpoint(good_ckpt, torch.device("cpu"))
    assert meta["backbone"] == "convnext_tiny"
    assert not loaded.training

    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"model_state": model.state_dict(), "backbone": "custom_cnn"}, bad_ckpt)
    with pytest.raises(ValueError):
        validate_and_load_checkpoint(bad_ckpt, torch.device("cpu"))


def test_csv_schema_and_failed_images(tmp_path):
    recs = [{
        "image_id": "img_001",
        "ground_truth_count": 5.0,
        "predicted_count": 6.0,
        "absolute_error": 1.0,
        "signed_error": 1.0,
        "squared_error": 1.0,
        "original_width": 640,
        "original_height": 480,
        "prediction_width": 512,
        "prediction_height": 512,
        "inference_status": "OK",
    }]
    failed = [{"image_id": "img_002", "image_path": "bad.jpg", "error": "corrupt"}]
    save_csv_outputs(tmp_path, recs, failed)
    with open(tmp_path / "per_image_predictions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["image_id"] == "img_001"
    with open(tmp_path / "failed_images.csv", encoding="utf-8") as f:
        frows = list(csv.DictReader(f))
        assert len(frows) == 1
        assert frows[0]["image_id"] == "img_002"
