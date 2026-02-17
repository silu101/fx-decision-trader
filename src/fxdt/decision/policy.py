from __future__ import annotations

import numpy as np



def prob_edge_policy(p: np.ndarray, edge: float = 0.05) -> np.ndarray:
    """
    Trade only when probability is far from 0.5
    """
    pos = np.zeros_like(p)

    pos[p >= 0.5 + edge] = 1
    pos[p <= 0.5 - edge] = -1

    return pos
