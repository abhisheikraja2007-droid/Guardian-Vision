import numpy as np

from physics.bottleneck_simulation import run_bottleneck_simulation
from physics.pressure_validation import compute_compression_proxy, validate_simulation_outputs


def test_bottleneck_simulation_stability_and_reproducibility():
    res1 = run_bottleneck_simulation(num_pedestrians=8, steps=20, seed=42)
    res2 = run_bottleneck_simulation(num_pedestrians=8, steps=20, seed=42)
    assert np.allclose(res1["states"], res2["states"])

    val = validate_simulation_outputs(res1["states"])
    assert val["finite"] is True
    assert val["stable"] is True

    proxy = compute_compression_proxy(res1["states"], bottleneck_x=0.0)
    assert proxy["peak_local_count"] >= 0.0
    assert proxy["mean_speed_model"] >= 0.0
