import numpy as np

from datasets.perspective import compute_scale_targets_from_boxes, validate_perspective_alignment


def test_scale_targets_missing_boxes():
    scales, mask = compute_scale_targets_from_boxes([])
    assert scales.shape == (0,)
    assert mask.shape == (0,)


def test_scale_targets_valid_and_invalid():
    boxes = [[10.0, 10.0, 19.0, 20.0], [0.0, 0.0, 0.5, 5.0]]
    scales, mask = compute_scale_targets_from_boxes(boxes, calibration_const=0.19, min_box_size_px=2.0)
    assert mask.tolist() == [True, False]
    assert np.isclose(scales[0], 0.01)


def test_perspective_alignment():
    pmap = np.ones((100, 200), dtype=np.float32)
    res_ok = validate_perspective_alignment(pmap, 100, 200)
    assert res_ok["aligned"] is True
    res_bad = validate_perspective_alignment(pmap, 120, 200)
    assert res_bad["aligned"] is False
