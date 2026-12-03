import numpy as np

from datasets.density_map import generate_density_map


def test_density_map_mass_preservation_adaptive():
    pts = [[20.0, 30.0], [50.0, 60.0], [80.0, 40.0], [35.0, 70.0]]
    dmap = generate_density_map(100, 100, pts, method="adaptive")
    assert dmap.shape == (100, 100)
    assert abs(float(dmap.sum()) - len(pts)) < 0.05


def test_density_map_zero_points():
    dmap = generate_density_map(64, 64, [], method="adaptive")
    assert dmap.shape == (64, 64)
    assert float(dmap.sum()) == 0.0


def test_density_map_fixed_and_downsample():
    pts = [[16.0, 16.0], [48.0, 48.0]]
    dmap = generate_density_map(64, 64, pts, method="fixed", fixed_sigma=4.0, downsample_factor=2)
    assert dmap.shape == (32, 32)
    assert abs(float(dmap.sum()) - len(pts)) < 0.05
