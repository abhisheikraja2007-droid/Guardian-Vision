from typing import Any

import numpy as np

from physics.social_force import run_basic_social_force


def run_bottleneck_simulation(
    num_pedestrians: int = 12,
    steps: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-6.0, -1.5, size=(num_pedestrians, 1))
    y = rng.uniform(-2.0, 2.0, size=(num_pedestrians, 1))
    vx = np.full((num_pedestrians, 1), 0.5, dtype=np.float64)
    vy = np.zeros((num_pedestrians, 1), dtype=np.float64)
    gx = np.full((num_pedestrians, 1), 6.0, dtype=np.float64)
    gy = np.zeros((num_pedestrians, 1), dtype=np.float64)
    initial_state = np.hstack([x, y, vx, vy, gx, gy])

    # Two wall segments forming a bottleneck at x=0 with gap y in [-0.8, 0.8]
    obstacles = [
        (0.0, 0.0, 0.8, 4.0),
        (0.0, 0.0, -4.0, -0.8),
    ]
    res = run_basic_social_force(initial_state, obstacles=obstacles, steps=steps, seed=seed)
    res["bottleneck_x"] = 0.0
    res["gap_width_m_model"] = 1.6
    return res
