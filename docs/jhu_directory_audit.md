# JHU-CROWD++ Directory & Annotation Audit

- **Dataset Root:** `E:\GRD\data\raw\jhu_crowd`
- **Source:** Kaggle (`hoangxuanviet/jhu-crowd`)
- **Splits Discovered:** `train/`, `valid/`, `test/`
- **Subdirectories per Split:** `images/` (`.jpg`), `labels/` (`.txt`)

## Annotation Format Discovered

The downloaded mirror uses **YOLO normalized bounding-box format** (5 space-separated columns per line):

```text
<class_id> <x_center_norm> <y_center_norm> <width_norm> <height_norm>
```

Representative lines from `train/labels/0001_jpg.rf.4585333e2c6dcae0ad8028ccaa7dd787.txt`:

```text
0 0.14520547945205478 0.2222222222222222 0.03287671232876712 0.04873294346978557
0 0.9657534246575342 0.1539961013645224 0.026027397260273973 0.04093567251461988
```

## Root Cause of Previous Parser Mismatch

1. `datasets/parsers/jhu_crowd.py` looked for `split_dir / "gt"` instead of `split_dir / "labels"`.
2. `_parse_jhu_gt_txt` assumed pixel `(x, y, w, h)` instead of YOLO `(class_id, xc_norm, yc_norm, w_norm, h_norm)`.
3. Validation split is named `valid/` rather than `val/`.
