"""Public hand-landmark datasets in data/public, in our feature format.

data/public/kinivi/keypoint.csv          (Apache 2.0)   4,787 hands, 4 gestures
    Open, Close, Pointer, OK -> open, fist, point, pinch
data/public/hagrid/hagrid_landmarks.csv  (CC BY-SA 4.0) 15,000 hands from 6,771 people, all 6 gestures
    (already converted by data/public/hagrid/convert_hagrid.py)

The column "session" tells where a row came from: "kinivi", "hagrid-train" or "hagrid-test"
(HaGRID's own split by person - train.py uses hagrid-test as unseen people).
"""
import os

import numpy as np
import pandas as pd

from common import MIDDLE_MCP
from db import FEATURE_COLS, META_COLS

HERE = os.path.dirname(os.path.abspath(__file__))
KINIVI = os.path.join(HERE, "data", "public", "kinivi", "keypoint.csv")
KINIVI_LABELS = {0: "open", 1: "fist", 2: "point", 3: "pinch"}
HAGRID = os.path.join(HERE, "data", "public", "hagrid", "hagrid_landmarks.csv")


def _normalise(xy):
    """(n, 21, 2) wrist-relative points -> divided by palm size, like common.features."""
    palm = np.linalg.norm(xy[:, MIDDLE_MCP, :], axis=1, keepdims=True)[:, :, None] + 1e-6
    return xy / palm


def _frame(xy, labels, person, session):
    df = pd.DataFrame(xy.reshape(len(xy), -1), columns=FEATURE_COLS)
    df.insert(0, "created_at", "")
    df.insert(0, "session", session)
    df.insert(0, "hand", "")
    df.insert(0, "label", labels)
    df.insert(0, "person", person)
    return df


def load_kinivi():
    if not os.path.exists(KINIVI):
        return pd.DataFrame(columns=META_COLS + FEATURE_COLS)
    raw = pd.read_csv(KINIVI, header=None)
    raw = raw[raw[0].isin(KINIVI_LABELS)]
    xy = _normalise(raw.iloc[:, 1:43].to_numpy(dtype=np.float32).reshape(-1, 21, 2))
    return _frame(xy, raw[0].map(KINIVI_LABELS).to_numpy(), "public:kinivi", "kinivi")


def load_hagrid():
    if not os.path.exists(HAGRID):
        return pd.DataFrame(columns=META_COLS + FEATURE_COLS)
    raw = pd.read_csv(HAGRID)
    xy = raw[FEATURE_COLS].to_numpy(np.float32).reshape(-1, 21, 2)
    return _frame(xy, raw["label"].to_numpy(), ("hagrid:" + raw["user"].astype(str)).to_numpy(),
                  ("hagrid-" + raw["split"].astype(str)).to_numpy())


def mirror(df):
    """df + a left/right mirrored copy of every row (public data doesn't say which hand)."""
    flipped = df.copy()
    flipped[[c for c in FEATURE_COLS if c.startswith("x")]] *= -1
    return pd.concat([df, flipped], ignore_index=True)


def load_public(mirror_copies=False, mirror=None):
    """All public data in the same columns as db.load_samples()."""
    if mirror is not None:          # old keyword name
        mirror_copies = mirror
    df = pd.concat([load_kinivi(), load_hagrid()], ignore_index=True)
    return globals()["mirror"](df) if mirror_copies else df


def summary():
    df = load_public()
    return {"rows": len(df), "per_label": df["label"].value_counts().to_dict(),
            "sources": df["session"].str.split("-").str[0].value_counts().to_dict()}
