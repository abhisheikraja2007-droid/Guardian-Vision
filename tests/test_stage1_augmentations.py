import numpy as np

from datasets.spatial_crowd_dataset import SpatialCrowdDataset


def test_resize_and_crop_alignment():
    ds = SpatialCrowdDataset([], crop_size=64, train=True, seed=42)
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    dmap = np.zeros((100, 120), dtype=np.float32)
    dmap[50, 60] = 10.0
    smap = np.zeros((100, 120), dtype=np.float32)
    smap[40:60, 50:70] = 0.02
    smask = np.zeros((100, 120), dtype=np.uint8)
    smask[40:60, 50:70] = 1

    img_r, dmap_r, smap_r, smask_r = ds._resize_all(img, dmap, smap, smask, 200, 240)
    assert img_r.shape == (200, 240, 3)
    assert abs(float(dmap_r.sum()) - 10.0) < 1e-3
    assert smap_r is not None and smask_r is not None
    assert abs(float(smap_r[smask_r > 0].mean()) - 0.01) < 1e-4
