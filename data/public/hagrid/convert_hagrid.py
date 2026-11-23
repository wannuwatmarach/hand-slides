"""Turn HaGRID v2 annotations into a small CSV of hand landmarks in Hand Slides' format.

HaGRID gives MediaPipe landmarks in 0..1 image coordinates but not the image size, so x and y
are stretched differently for portrait / landscape photos. The palm (wrist + 4 knuckles) is
rigid whatever the gesture, so its proportions tell us each user's photo aspect ratio.
"""
import json, os, sys, zipfile
from collections import defaultdict
import numpy as np, pandas as pd

zip_path, proj, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, proj)
from public_data import load_public
from db import FEATURE_COLS

PER_CLASS = 2500
CLASSES = {  # HaGRID label -> our gesture
    "palm": "open", "stop": "open",
    "fist": "fist",
    "one": "point", "point": "point",
    "peace": "two", "two_up": "two",
    "ok": "pinch",
    "no_gesture": "other", "call": "other", "like": "other", "dislike": "other",
    "rock": "other", "mute": "other",
}
ASPECTS = np.array([9 / 16, 3 / 4, 1.0, 4 / 3, 16 / 9])   # width / height of usual photos

# ---- palm proportion in real (pixel-shaped) hands, from the kinivi data
kin = load_public(mirror=False)[FEATURE_COLS].to_numpy().reshape(-1, 21, 2)
r0 = float(np.median(np.linalg.norm(kin[:, 17] - kin[:, 5], axis=1) / np.linalg.norm(kin[:, 9] - kin[:, 0], axis=1)))
print(f"palm width / palm length in real hands: {r0:.3f}")

zf = zipfile.ZipFile(zip_path)
rows = []
rng = np.random.default_rng(0)
for name in sorted(zf.namelist()):
    if "checkpoint" in name or not name.endswith(".json") or "/train/" not in name and "/test/" not in name:
        continue
    cls = os.path.splitext(os.path.basename(name))[0]
    if cls not in CLASSES:
        continue
    split = "train" if "/train/" in name else "test"
    data = json.loads(zf.read(name))
    for img_id, ann in data.items():
        for lab, lm in zip(ann.get("labels", []), ann.get("hand_landmarks", [])):
            if lab in CLASSES and lm and len(lm) == 21:
                rows.append((CLASSES[lab], lab, ann.get("user_id", "?"), split, np.asarray(lm, np.float32)))
    print(f"read {name}: total hands so far {len(rows)}")
    del data

# ---- per-user photo aspect from the rigid palm
def aspect_estimate(p):
    v1, v2 = p[17] - p[5], p[9] - p[0]
    num = r0 ** 2 * v2[1] ** 2 - v1[1] ** 2
    den = v1[0] ** 2 - r0 ** 2 * v2[0] ** 2
    return np.sqrt(num / den) if num > 0 and den > 0 else np.nan

by_user = defaultdict(list)
for i, r in enumerate(rows):
    by_user[r[2]].append(aspect_estimate(r[4]))
user_aspect = {}
for u, vals in by_user.items():
    v = np.array([x for x in vals if np.isfinite(x) and 0.3 < x < 3])
    if len(v) >= 3:
        user_aspect[u] = ASPECTS[np.argmin(np.abs(np.log(ASPECTS) - np.log(np.median(v))))]
glob = float(np.median([a for a in user_aspect.values()])) if user_aspect else 9 / 16
print("users:", len(by_user), "| aspect found for", len(user_aspect),
      "| aspects:", pd.Series(list(user_aspect.values())).round(3).value_counts().to_dict())

def to_features(p, a):
    q = p - p[0]
    q[:, 0] *= a
    return (q / (np.linalg.norm(q[9]) + 1e-6)).reshape(-1)

# ---- balanced sample: up to PER_CLASS hands per gesture, spread over many users
df = pd.DataFrame([(g, l, u, s, i) for i, (g, l, u, s, _) in enumerate(rows)],
                  columns=["label", "hagrid_label", "user", "split", "idx"])
picked = []
for g, part in df.groupby("label"):
    part = part.sample(frac=1, random_state=0)
    part = part.groupby("user", group_keys=False).head(3)          # at most 3 hands per person
    picked.append(part.head(PER_CLASS))
df = pd.concat(picked, ignore_index=True)

feat = np.stack([to_features(rows[i][4], user_aspect.get(rows[i][2], glob)) for i in df["idx"]])
flat = np.stack([to_features(rows[i][4], 1.0) for i in df["idx"]])          # no aspect fix, for comparison
out = pd.DataFrame(feat.round(4), columns=FEATURE_COLS)
out.insert(0, "split", df["split"].values)
out.insert(0, "user", df["user"].str[:12].values)
out.insert(0, "hagrid_label", df["hagrid_label"].values)
out.insert(0, "label", df["label"].values)
os.makedirs(os.path.dirname(out_csv), exist_ok=True)
out.to_csv(out_csv, index=False)
print("\nsaved", out_csv, f"{os.path.getsize(out_csv) / 1e6:.1f} MB", "| per gesture:", out["label"].value_counts().to_dict(),
      "| people:", out["user"].nunique())

# ---- check: a model trained on kinivi should recognise HaGRID hands of the same 4 gestures
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from public_data import mirror
k = mirror(load_public(mirror=False))
m = make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=800, random_state=42))
m.fit(k[FEATURE_COLS].to_numpy(np.float32), k["label"])
mask = out["label"].isin(["open", "fist", "point", "pinch"]).to_numpy()
y = out["label"].to_numpy()[mask]
print(f"kinivi model on HaGRID (4 shared gestures): with aspect fix {np.mean(m.predict(feat[mask]) == y):.3f}"
      f"  |  without {np.mean(m.predict(flat[mask]) == y):.3f}")
