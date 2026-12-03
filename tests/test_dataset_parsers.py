import numpy as np
from PIL import Image
from scipy.io import savemat

from datasets.parsers.crohd import parse_crohd
from datasets.parsers.jhu_crowd import parse_jhu_crowd
from datasets.parsers.shanghaitech import parse_shanghaitech


def test_parse_shanghaitech_synthetic(tmp_path):
    img_dir = tmp_path / "part_A" / "train_data" / "images"
    gt_dir = tmp_path / "part_A" / "train_data" / "ground-truth"
    img_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)

    Image.new("RGB", (100, 80)).save(img_dir / "IMG_1.jpg")
    pts = np.array([[10.0, 20.0], [50.0, 40.0], [150.0, 10.0]], dtype=np.float32)
    savemat(str(gt_dir / "GT_IMG_1.mat"), {"annPoints": pts})

    res = parse_shanghaitech(tmp_path, part="part_A", split="train_data")
    assert res["status"] == "ok"
    assert len(res["samples"]) == 1
    assert len(res["samples"][0].points) == 2
    assert len(res["malformed"]) == 1


def test_parse_jhu_synthetic(tmp_path):
    img_dir = tmp_path / "train" / "images"
    gt_dir = tmp_path / "train" / "gt"
    img_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)

    Image.new("RGB", (120, 90)).save(img_dir / "0001.jpg")
    (gt_dir / "0001.txt").write_text("30 40 10 12\n60 50\n", encoding="utf-8")

    res = parse_jhu_crowd(tmp_path, split="train")
    assert res["status"] == "ok"
    assert len(res["samples"]) == 1
    assert len(res["samples"][0].points) == 2
    assert res["samples"][0].scale_supervision_available is True


def test_parse_crohd_synthetic(tmp_path):
    seq_dir = tmp_path / "train" / "HT21-01"
    img_dir = seq_dir / "img1"
    gt_dir = seq_dir / "gt"
    img_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)

    Image.new("RGB", (200, 150)).save(img_dir / "000001.jpg")
    Image.new("RGB", (200, 150)).save(img_dir / "000002.jpg")
    (gt_dir / "gt.txt").write_text("1,1,10,20,30,40,1,1,1.0\n2,1,12,22,30,40,1,1,1.0\n", encoding="utf-8")

    res = parse_crohd(tmp_path, split="train")
    assert res["status"] == "ok"
    assert len(res["samples"]) == 2
    assert res["samples"][0].frame_id == 1
    assert len(res["samples"][0].tracks) == 1
