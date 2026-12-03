from typing import Any, Optional

import numpy as np
import pysocialforce as psf


def run_basic_social_force(
    initial_state: np.ndarray,
    groups: Optional[list[list[int]]] = None,
    obstacles: Optional[list[tuple[float, float, float, float]]] = None,
    steps: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    np.random.seed(seed)
    sim = psf.Simulator(
        initial_state,
        groups=groups,
        obstacles=obstacles,
    )
    sim.step(steps)
    states, group_states = sim.get_states()
    return {
        "states": states,
        "group_states": group_states,
        "num_steps": int(states.shape[0]),
        "num_pedestrians": int(states.shape[1]),
        "units_note": "pysocialforce outputs dimensionless/model-scaled coordinates and velocities, not calibrated N/m wall pressure.",
    }
