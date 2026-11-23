"""Presenters: scan each team member's face once, then only people the camera
recognises (name above their head) can control the slides.

Models (in models/, both from the OpenCV Model Zoo):
  YuNet  face_detection_yunet_2023mar.onnx    - finds faces          (MIT)
  SFace  face_recognition_sface_2021dec.onnx  - 128-number face code (Apache 2.0)
Same idea as the face_recognition library from class, but needs no dlib install.

Registered faces: data/presenters/<name>.npy  (portable with the project folder)
Setting on/off:   data/settings.json  {"presenters_only": true}
"""
import glob
import json
import os
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
DET_MODEL = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")
REC_MODEL = os.path.join(HERE, "models", "face_recognition_sface_2021dec.onnx")
FACES_DIR = os.path.join(HERE, "data", "presenters")
SETTINGS = os.path.join(HERE, "data", "settings.json")
MATCH = 0.40          # cosine similarity to count as the same person (OpenCV suggests 0.363)


# ---------------------------------------------------------------- settings
def load_settings():
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(**changes):
    data = {**load_settings(), **changes}
    os.makedirs(os.path.dirname(SETTINGS), exist_ok=True)
    with open(SETTINGS, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def presenters_only():
    return bool(load_settings().get("presenters_only", False))


# ---------------------------------------------------------------- registered people
def safe_name(name):
    """Thai names are fine; only characters Windows can't put in a file name are removed."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip()[:40]


PENDING = "_pending"   # a face scanned but not named yet (scan first, then type the name)


def list_people():
    """{name: number of face samples}"""
    out = {}
    for path in sorted(glob.glob(os.path.join(FACES_DIR, "*.npy"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if not name.startswith("_"):
            out[name] = len(np.load(path))
    return out


def has_pending():
    return os.path.exists(os.path.join(FACES_DIR, PENDING + ".npy"))


def name_pending(name):
    """Give the face that was just scanned its name."""
    src = os.path.join(FACES_DIR, PENDING + ".npy")
    os.replace(src, os.path.join(FACES_DIR, safe_name(name) + ".npy"))


def drop_pending():
    path = os.path.join(FACES_DIR, PENDING + ".npy")
    if os.path.exists(path):
        os.remove(path)


def save_person(name, codes):
    os.makedirs(FACES_DIR, exist_ok=True)
    np.save(os.path.join(FACES_DIR, (safe_name(name) if name != PENDING else PENDING) + ".npy"),
            np.asarray(codes, np.float32))


def delete_person(name):
    path = os.path.join(FACES_DIR, safe_name(name) + ".npy")
    if os.path.exists(path):
        os.remove(path)


def load_people():
    people = {}
    for name in list_people():
        codes = np.load(os.path.join(FACES_DIR, name + ".npy")).astype(np.float32)
        people[name] = codes / (np.linalg.norm(codes, axis=1, keepdims=True) + 1e-9)
    return people


# ---------------------------------------------------------------- detection + recognition
class FaceID:
    def __init__(self):
        self.det = cv2.FaceDetectorYN.create(DET_MODEL, "", (320, 320), 0.8, 0.3, 50)
        self.rec = cv2.FaceRecognizerSF.create(REC_MODEL, "")
        self.people = load_people()

    def detect(self, frame):
        """Face rows: x, y, w, h, 5 landmarks (x, y), score."""
        h, w = frame.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(frame)
        return faces if faces is not None else np.zeros((0, 15), np.float32)

    def code(self, frame, face):
        """128 numbers describing this face (unit length)."""
        f = self.rec.feature(self.rec.alignCrop(frame, face)).flatten()
        return f / (np.linalg.norm(f) + 1e-9)

    def identify(self, code):
        best, score = None, -1.0
        for name, codes in self.people.items():
            s = float(np.max(codes @ code))
            if s > score:
                best, score = name, s
        return (best, score) if score >= MATCH else (None, score)

    def recognise(self, frame):
        out = []
        for face in self.detect(frame):
            name, score = self.identify(self.code(frame, face))
            out.append({"box": tuple(int(v) for v in face[:4]), "name": name, "score": score})
        return out


class PresenterGate:
    """Decides which hand (if any) belongs to a registered presenter."""

    def __init__(self, faceid, every=3):
        self.faceid = faceid
        self.every = every
        self.n = 0
        self.faces = []

    def update(self, frame):
        if self.n % self.every == 0:           # face recognition every few frames is enough
            self.faces = self.faceid.recognise(frame)
        self.n += 1

    def owner(self, pts, shape):
        """Name of the person whose face is closest to this hand's wrist (None = stranger / nobody)."""
        h, w = shape[:2]
        wx, wy = pts[0, 0] * w, pts[0, 1] * h
        best, best_d = None, 1e9
        for f in self.faces:
            x, y, fw, fh = f["box"]
            cx, cy = x + fw / 2, y + fh / 2
            if wy < y - fh:                     # hand far above that head: not theirs
                continue
            d = np.hypot((wx - cx) / fw, (wy - cy) / (2 * fw))
            if d < best_d:
                best, best_d = f, d
        if best is None or best_d > 6.0:        # hand too far from every face (a swipe reaches wide)
            return None
        return best["name"]

    def pick(self, hands, shape):
        """First hand (biggest first) that belongs to a named presenter -> (pts, handed, name)."""
        for pts, handed in hands:
            name = self.owner(pts, shape)
            if name:
                return pts, handed, name
        return None

    def any_presenter(self):
        return any(f["name"] for f in self.faces)

    def draw(self, img, active=None):
        """Focus-corner frame on each face + a name tag floating above the head.
        green = can control, orange = the one controlling now, grey = not scanned."""
        if self.faces:
            draw_face_tags(img, [(f["box"], f["name"], f["name"] is not None and f["name"] == active)
                                 for f in self.faces])


# ---------------------------------------------------------------- Thai text on OpenCV images
_FONTS = [r"C:\Windows\Fonts\LeelawUI.ttf", r"C:\Windows\Fonts\tahoma.ttf",
          "/System/Library/Fonts/Supplemental/Tahoma.ttf",
          "/usr/share/fonts/truetype/tlwg/Garuda.ttf"]
_BOLD_FONTS = [r"C:\Windows\Fonts\LeelaUIb.ttf", r"C:\Windows\Fonts\tahomabd.ttf",
               "/System/Library/Fonts/Supplemental/Tahoma Bold.ttf",
               "/usr/share/fonts/truetype/tlwg/Garuda-Bold.ttf"] + _FONTS
_font_cache = {}


def _font(size, bold=False):
    key = (size, bold)
    if key not in _font_cache:
        for path in (_BOLD_FONTS if bold else _FONTS):
            if os.path.exists(path):
                _font_cache[key] = ImageFont.truetype(path, size)
                break
        else:
            _font_cache[key] = ImageFont.load_default(size)
    return _font_cache[key]


def put_text(img, text, xy, size, color_bgr, bold=False):
    """Plain Thai-capable text (no background) at top-left xy. Returns its width."""
    f = _font(size, bold)
    l, t, r, b = f.getbbox(text)
    x, y = int(xy[0]), int(xy[1])
    x2, y2 = min(img.shape[1], x + r - l + 4), min(img.shape[0], y + b - t + 4)
    if x2 <= x or y2 <= y:
        return 0
    pil = Image.fromarray(cv2.cvtColor(img[y:y2, x:x2], cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text((-l, -t), text, font=f, fill=tuple(int(c) for c in color_bgr[::-1]))
    img[y:y2, x:x2] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return r - l


TAG_GREEN, TAG_ORANGE, TAG_GREY =(34, 160, 91), (255, 122, 69), (120, 126, 145)   # RGB


def draw_face_tags(img, items):
    """items = [(box (x, y, w, h), name or None, is_active)] -> drawn on the BGR image in place."""
    H, W = img.shape[:2]
    base = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for (x, y, w, h), name, active in items:
        col = TAG_ORANGE if active else TAG_GREEN if name else TAG_GREY

        # focus corners instead of a full box
        L, t = max(8, int(min(w, h) * 0.22)), max(2, int(w / 45))
        for cx, cy, dx, dy in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
            d.line([(cx, cy), (cx + dx * L, cy)], fill=col + (255,), width=t)
            d.line([(cx, cy), (cx, cy + dy * L)], fill=col + (255,), width=t)

        # name tag: rounded pill centred above the head, with a little pointer
        size = int(np.clip(w * 0.2, 14, 40))
        text = name if name else "ไม่รู้จัก"
        f = _font(size, bold=True)
        small = _font(max(10, int(size * 0.55)))
        l, tp, r, b = f.getbbox(text)
        sub = "กำลังสั่ง" if active else ""
        sl, st, sr, sb = small.getbbox(sub) if sub else (0, 0, 0, 0)
        padx, pady = int(size * 0.55), int(size * 0.32)
        dot = int(size * 0.42) if name else 0
        gap = int(size * 0.35) if name else 0
        tw = max(r - l, sr - sl)
        th = (b - tp) + ((sb - st) + int(size * 0.15) if sub else 0)
        pw, ph = tw + 2 * padx + dot + gap, th + 2 * pady
        arrow = int(size * 0.35)
        px = int(np.clip(x + w / 2 - pw / 2, 2, W - pw - 2))
        py = int(max(2, y - ph - arrow - int(size * 0.2)))
        d.rounded_rectangle([px + 2, py + 3, px + pw + 2, py + ph + 3], radius=ph // 2, fill=(0, 0, 0, 70))  # shadow
        d.rounded_rectangle([px, py, px + pw, py + ph], radius=min(ph // 2, size), fill=col + (235,))
        ax = int(np.clip(x + w / 2, px + ph // 2, px + pw - ph // 2))
        if py + ph + arrow < y + 4:
            d.polygon([(ax - arrow, py + ph - 1), (ax + arrow, py + ph - 1), (ax, py + ph + arrow)], fill=col + (235,))
        tx = px + padx
        if name:   # white dot = recognised
            cy = py + ph // 2
            d.ellipse([tx, cy - dot // 2, tx + dot, cy + dot // 2], fill=(255, 255, 255, 255))
            tx += dot + gap
        d.text((tx - l, py + pady - tp), text, font=f, fill=(255, 255, 255, 255))
        if sub:
            d.text((tx - sl, py + pady + (b - tp) + int(size * 0.15) - st), sub, font=small,
                   fill=(255, 255, 255, 220))
    out = Image.alpha_composite(base, layer).convert("RGB")
    img[:] = cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)


def draw_text(img, text, xy, size, color_bgr):
    """cv2.putText can't draw Thai - draw a small label with Pillow instead."""
    font = _font(size)
    l, t, r, b = font.getbbox(text)
    tw, th = r - l + 12, b - t + 10
    x, y = int(xy[0]), int(xy[1])
    x2, y2 = min(img.shape[1], x + tw), min(img.shape[0], y + th)
    if x2 <= x or y2 <= y:
        return
    roi = img[y:y2, x:x2]
    pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, tw, th], fill=tuple(int(c) for c in color_bgr[::-1]))
    d.text((6 - l, 5 - t), text, font=font, fill=(255, 255, 255))
    img[y:y2, x:x2] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
