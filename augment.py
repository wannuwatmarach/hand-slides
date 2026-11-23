"""Data augmentation for hand landmarks: make new, slightly different hands from the
ones we have, so the model also knows tilted / wider / shaky hands without anyone
having to record them.

Each copy of a hand gets
  - rotation around the wrist   (+-20 degrees: hand tilted left / right)
  - stretch in x and y          (0.9 - 1.1: different hand shapes, camera aspect)
  - small noise on every point  (landmark jitter from the camera)
and is then normalised again by palm size, exactly like common.features.
Only the TRAINING data is augmented; the test data stays real.
"""
import numpy as np
import pandas as pd

from common import MIDDLE_MCP
from db import FEATURE_COLS

MAX_ROTATION = 20     # degrees
STRETCH = 0.10
NOISE = 0.02


def augment(df, copies=2, seed=0):
    """df + `copies` augmented versions of every row (session = 'augmented')."""
    if len(df) == 0 or copies <= 0:
        return df
    rng = np.random.default_rng(seed)
    pts = df[FEATURE_COLS].to_numpy(np.float32).reshape(-1, 21, 2)
    n = len(pts)
    out = [df]
    for _ in range(copies):
        a = np.deg2rad(rng.uniform(-MAX_ROTATION, MAX_ROTATION, n))
        rot = np.stack([np.stack([np.cos(a), -np.sin(a)], 1), np.stack([np.sin(a), np.cos(a)], 1)], 1)
        p = np.einsum("nij,nkj->nki", rot, pts)                       # rotate around the wrist (origin)
        p = p * rng.uniform(1 - STRETCH, 1 + STRETCH, (n, 1, 2))      # stretch x / y
        p = p + rng.normal(0, NOISE, p.shape)                         # jitter
        p[:, 0] = 0                                                   # wrist stays the origin
        p = p / (np.linalg.norm(p[:, MIDDLE_MCP], axis=1)[:, None, None] + 1e-6)
        new = df.copy()
        new[FEATURE_COLS] = p.reshape(n, -1)
        new["session"] = "augmented"
        out.append(new)
    return pd.concat(out, ignore_index=True)
