"""Hand tracking (MediaPipe), gesture features, rule-based + ML classifier."""
import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")
DATA_CSV = os.path.join(HERE, "data", "gestures.csv")
CLF_PATH = os.path.join(HERE, "gesture_model.joblib")

# (key while collecting, label, what it does in the app)
GESTURES = [
    ("1", "open",  "open palm   - hold 1s: lock / unlock, swipe: change slide"),
    ("2", "point", "index finger - laser pointer"),
    ("3", "pinch", "thumb+index pinch - draw on the slide"),
    ("4", "two",   "two fingers - hold 1s: clear drawing"),
    ("5", "fist",  "fist        - hold 1s: black screen"),
    ("6", "other", "anything else (resting hand, half gestures)"),
]
LABELS = [g[1] for g in GESTURES]
KEY_TO_LABEL = {ord(g[0]): g[1] for g in GESTURES}

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]  # (tip, pip) index..pinky
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


# ---------------------------------------------------------------- tracking
def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand_landmarker.task ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


class HandTracker:
    """detect(frame) -> list of (points[21,3] in 0..1 image coords, 'Left'/'Right')"""

    def __init__(self, num_hands=1):
        ensure_model()
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.lm = vision.HandLandmarker.create_from_options(options)
        self.last_ts = 0

    def detect(self, frame_bgr):
        global FRAME_ASPECT
        FRAME_ASPECT = frame_bgr.shape[1] / frame_bgr.shape[0]
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)
        self.last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        hands = []
        for lms, handed in zip(res.hand_landmarks, res.handedness):
            pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            hands.append((pts, handed[0].category_name))
        # biggest hand first = the presenter (closest to the camera)
        hands.sort(key=lambda h: -np.ptp(h[0][:, 0]) * np.ptp(h[0][:, 1]))
        return hands


# ---------------------------------------------------------------- gestures
FRAME_ASPECT = 4 / 3   # width / height of the last camera frame (set by HandTracker)


def features(pts, handed, aspect=None):
    """42 numbers (x, y of the 21 points) that don't depend on where the hand is,
    how far it is from the camera, or which hand it is:
      - relative to the wrist
      - x times the frame's width/height, so the hand keeps its real shape
        (MediaPipe gives 0..1 for both axes; public datasets use pixel shapes)
      - divided by the palm size (wrist -> middle-finger knuckle)
      - left hands mirrored, so one model works for both hands
    Same format as the public dataset in data/public (see public_data.py)."""
    p = (pts[:, :2] - pts[WRIST, :2]).astype(np.float32)
    p[:, 0] *= aspect or FRAME_ASPECT
    p = p / (np.linalg.norm(p[MIDDLE_MCP]) + 1e-6)
    if handed == "Left":
        p[:, 0] *= -1
    return p.flatten()


def rule_gesture(pts):
    """Hand-written rules - works before any training (baseline to compare)."""
    d = lambda a, b: float(np.linalg.norm(pts[a, :2] - pts[b, :2]))
    palm = d(WRIST, MIDDLE_MCP) + 1e-6
    ext = [d(WRIST, tip) > d(WRIST, pip) * 1.1 for tip, pip in FINGERS]
    if d(THUMB_TIP, INDEX_TIP) < 0.35 * palm:
        return "pinch"
    if all(ext):
        return "open"
    if ext == [True, False, False, False]:
        return "point"
    if ext == [True, True, False, False]:
        return "two"
    if not any(ext):
        return "fist"
    return "other"


class GestureClassifier:
    """Uses the trained model if gesture_model.joblib exists, otherwise rules."""

    def __init__(self, use_model=True):
        self.model = None
        if use_model and os.path.exists(CLF_PATH):
            import joblib
            self.model = joblib.load(CLF_PATH)
        self.source = "ML model" if self.model is not None else "rules"

    def predict(self, pts, handed):
        rule = rule_gesture(pts)
        if self.model is None:
            return rule, 1.0
        # a gesture the model was never taught (e.g. trained only on the public
        # dataset, which has no "two" / "other") falls back to the rules
        if rule not in self.model.classes_:
            return rule, 1.0
        proba = self.model.predict_proba(features(pts, handed).reshape(1, -1))[0]
        k = int(np.argmax(proba))
        return self.model.classes_[k], float(proba[k])


def draw_hand(img, pts, color=(0, 255, 0)):
    h, w = img.shape[:2]
    xy = [(int(x * w), int(y * h)) for x, y, _ in pts]
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, xy[a], xy[b], color, 2)
    for p in xy:
        cv2.circle(img, p, 3, (255, 255, 255), -1)


# ---------------------------------------------------------------- unicode-safe image IO
def imread(path):
    """cv2.imread fails on Thai / non-ASCII paths on Windows."""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if ok:
        buf.tofile(path)
    return ok
