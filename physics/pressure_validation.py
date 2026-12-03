from typing import Any

import numpy as np


def compute_compression_proxy(states: np.ndarray, bottleneck_x: float = 0.0, radius: float = 1.5) -> dict[str, float]:
    positions = states[:, :, :2]
    velocities = states[:, :, 2:4]
    speeds = np.linalg.norm(velocities, axis=-1)

    near_mask = np.abs(positions[:, :, 0] - bottleneck_x) <= radius
    near_counts = np.sum(near_mask, axis=1)
    peak_local_count = float(np.max(near_counts))
    mean_speed = float(np.mean(speeds))
    min_speed = float(np.min(speeds))

    return {
        "peak_local_count": peak_local_count,
        "mean_speed_model": mean_speed,
        "min_speed_model": min_speed,
        "compression_proxy": peak_local_count / max(mean_speed, 1e-4),
    }


def validate_simulation_outputs(states: np.ndarray) -> dict[str, Any]:
    finite = bool(np.all(np.isfinite(states)))
    positions = states[:, :, :2]
    max_coord = float(np.max(np.abs(positions))) if states.size > 0 else 0.0
    return {
        "finite": finite,
        "max_abs_coord": max_coord,
        "stable": finite and max_coord < 1e4,
    }
