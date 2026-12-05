import numpy as np

from eval.evaluate_pets_zero_shot import compute_spatial_dispersion


def test_spatial_dispersion_concentrated_vs_spread():
    conc = np.zeros((32, 32), dtype=np.float32)
    conc[15:17, 15:17] = 1.0
    spread = np.ones((32, 32), dtype=np.float32) / (32 * 32)
    assert compute_spatial_dispersion(spread) > compute_spatial_dispersion(conc)
    assert compute_spatial_dispersion(np.zeros((8, 8), dtype=np.float32)) == 0.0
