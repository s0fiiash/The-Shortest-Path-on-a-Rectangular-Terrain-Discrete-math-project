"""
Generates test map just for visualization
"""

import numpy as np


def generate_map(rows, cols, seed=67, max_height=10000, smooth=30):
    """
    Height map generation
    """
    rng = np.random.default_rng(seed)
    M = rng.random((rows, cols))

    for _ in range(smooth):
        M = (
            M
            + np.roll(M, 1, axis=0)
            + np.roll(M, -1, axis=0)
            + np.roll(M, 1, axis=1)
            + np.roll(M, -1, axis=1)
        ) / 5

    M = (M - M.min()) / (M.max() - M.min())
    return M * max_height
