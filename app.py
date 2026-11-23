"""Hand Slides - present PDF slides and control them with your hand.

    python app.py                 # pick a PDF / image with a file dialog
    python app.py my_slides.pdf   # or pass it directly (.pdf .pptx .key .odp, image, folder)
    python app.py "https://docs.google.com/presentation/d/..."   # Google Slides link
    python app.py --rules         # ignore the trained model, use hand-written rules

Gestures (hand in front of the webcam):
    point to the RIGHT, hold 0.4s -> next slide   point to the LEFT -> previous
                                     (keep pointing = one more slide every 1.3 s)
    swipe hand left / right       -> next / previous (optional: launcher "เปลี่ยนหน้าด้วย")
    index finger UP               -> laser pointer
    pinch thumb + index     -> draw on the slide
    two fingers, hold 1s    -> clear drawing on this slide
    fist, hold 1s           -> black screen on / off
    open palm, hold 1s      -> lock / unlock gestures (so talking hands do nothing)

Keyboard: -> / PageDown / Space next, <- / PageUp previous, c camera preview,
          l lock, b black, x clear, e export PDF with drawings, f fullscreen, t timer,
          [ / ] swipe sensitivity lower / higher, q / Esc quit

Presenters only (setting in the launcher, or --presenters-only): each team member scans
their face once (faces_register.py); their name shows above their head and only their
hands control the slides - anyone else's hand is ignored (drawn grey).

When the app closes, the session (time per slide, every action and whether it came
from a gesture or the keyboard) is saved to data/presentations.jsonl (+ MongoDB mirror).
"""
import argparse
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

import faces
from camera import open_camera
from common import GestureClassifier, HandTracker, draw_hand
from slides import SUPPORTED, export_pdf, load_slides

# ---- tuning
STABLE_FRAMES = 4            # same gesture this many frames before it counts
HOLD_SECONDS = {"open": 1.0, "fist": 1.0, "two": 1.0}
STILL_DIST = 0.04            # wrist movement that still counts as "holding still"
SENSITIVITY = {"low": 1.35, "normal": 1.0, "high": 0.75}   # multiplies the swipe distance
NAV_MODES = ("point", "swipe", "both")   # how slides change (launcher setting "nav_mode")
ACTIVE_ZONE = (0.15, 0.10, 0.85, 0.75)  # camera area mapped to the whole slide
SMOOTH = 0.35                # pointer smoothing (lower = smoother, slower)
PEN_COLOR = (0, 140, 255)
PEN_WIDTH = 6
WIN = "Hand Slides"

KEY_RIGHT, KEY_LEFT, KEY_PGUP, KEY_PGDN = 2555904, 2424832, 2162688, 2228224


def outlined_text(img, text, org, scale, color):
    """Text readable on both white and dark slides."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


class PointNav:
    """Point the index finger sideways and hold it -> change slide.

    A still pose, so it works even with a slow / low-fps camera (no motion to catch).
    Pointing UP stays the laser; only a finger within 35 degrees of horizontal counts.
    Detected from the finger angles directly (no training needed):
      index straight and long, middle / ring / pinky folded, thumb doesn't matter.
    """
    HOLD = 0.4        # s pointing before the first slide change
    REPEAT = 1.3      # s: keep pointing = one more slide every REPEAT seconds
    GAP = 0.2         # s: a few misread frames don't restart the hold
    MAX_ANGLE = 35    # degrees from horizontal

    def __init__(self):
        self.dir, self.start, self.last_seen, self.fired_at = 0, None, None, None

    @classmethod
    def direction(cls, pts):
        """+1 pointing right (next), -1 pointing left (previous), 0 not pointing sideways."""
        import common
        P = pts[:, :2] * np.array([common.FRAME_ASPECT, 1.0])
        w = P[0]
        dist = lambda i: float(np.linalg.norm(P[i] - w))
        palm = float(np.linalg.norm(P[9] - w)) or 1e-6
        a, b = P[6] - P[5], P[8] - P[6]
        straight = float(a @ b) / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1e-6) > 0.8
        index_out = straight and dist(8) > dist(6) * 1.1 and np.linalg.norm(P[8] - P[5]) > 0.55 * palm
        others_folded = all(dist(t) < dist(p) * 1.1 for p, t in ((10, 12), (14, 16), (18, 20)))
        if not (index_out and others_folded):
            return 0
        v = P[8] - P[5]
        if abs(v[1]) > np.tan(np.radians(cls.MAX_ANGLE)) * abs(v[0]):
            return 0
        return 1 if v[0] > 0 else -1       # picture is mirrored: your right = picture right

    def update(self, pts, now, allowed=True):
        """Feed one frame (pts None = no hand). Returns +1 / -1 to change slide, else 0."""
        d = self.direction(pts) if pts is not None else 0
        if d == 0:
            if self.last_seen is not None and now - self.last_seen > self.GAP:
                self.dir, self.start, self.last_seen, self.fired_at = 0, None, None, None
            return 0
        if d != self.dir or self.last_seen is None or now - self.last_seen > self.GAP:
            self.dir, self.start, self.fired_at = d, now, None
        self.last_seen = now
        if not allowed:
            self.start, self.fired_at = now, None
            return 0
        if (self.fired_at is None and now - self.start >= self.HOLD) or \
                (self.fired_at is not None and now - self.fired_at >= self.REPEAT):
            self.fired_at = now
            return d
        return 0

    def active(self, now):
        return self.dir != 0 and self.last_seen is not None and now - self.last_seen <= self.GAP

    def progress(self, now):
        if not self.active(now):
            return 0.0
        if self.fired_at is None:
            return min(1.0, (now - self.start) / self.HOLD)
        return min(1.0, (now - self.fired_at) / self.REPEAT)


class SwipeDetector:
    """Left / right swipe that does not fire by accident.

    - follows the palm centre (5 points), lightly smoothed - steadier than the wrist alone
    - distance is measured in palm sizes, so it works near or far from the camera
    - must be fast, straight (mostly one direction) and mostly sideways
    - the hand flying back after a swipe never counts: the opposite direction is blocked
      until the hand stops for a moment (or 1.2 s passes)
    - a jump to another hand (left/right hand, another person) restarts, never swipes
    - a hand just entering the picture can't swipe; motion blur up to 0.3 s is tolerated
    """
    WINDOW = 0.6          # s: the whole swipe has to happen within this time
    PALMS = 1.8           # distance: this many palm lengths ...
    MIN_D, MAX_D = 0.12, 0.25   # ... but at least / at most this fraction of the picture width
    POINT_FACTOR = 2.0    # while pointing the laser the swipe must be this much bigger
    MIN_SPEED = 0.35      # picture widths per second at the fastest moment
    STRAIGHT = 0.75       # net sideways move / total sideways path
    SLOPE = 0.7           # |dy| must be below SLOPE * |dx|
    REST_SPEED = 0.25     # slower than this = the hand is resting
    REST_TIME = 0.15      # resting this long re-arms the opposite direction
    RETURN_BLOCK = 1.2    # s: opposite direction blocked at most this long
    SAME_GAP = 0.45       # s: two swipes in the same direction need this gap
    LOST_GRACE = 0.3      # s: hand may vanish this long (motion blur) mid-swipe
    SETTLE = 0.2          # s: a newly appeared hand must be seen this long first

    def __init__(self, scale=1.0):
        self.scale = scale
        self.hist = deque()                # (t, x, y) smoothed palm centre
        self.smooth = None
        self.seen_since = None
        self.lost_at = None
        self.rest_since = None
        self.rested = True
        self.last_dir, self.last_t = 0, -10.0
        self.meter = 0.0

    def reset(self):
        self.hist.clear()
        self.smooth = None
        self.meter = 0.0

    def lost(self, now):
        if self.lost_at is None:
            self.lost_at = now
        elif now - self.lost_at > 0.5:
            self.rested = True             # hand put down = deliberate stop
        if now - self.lost_at > self.LOST_GRACE:
            self.reset()
            self.seen_since = None
        self.meter = 0.0

    def update(self, pts, now, pointing=False, allowed=True):
        """Feed one frame. Returns +1 (next), -1 (previous) or 0."""
        import common
        aspect = common.FRAME_ASPECT
        c = pts[[0, 5, 9, 13, 17], :2].mean(axis=0)
        palm = float(np.hypot((pts[9, 0] - pts[0, 0]) * aspect, pts[9, 1] - pts[0, 1]) / aspect)
        self.lost_at = None
        if self.seen_since is None:
            self.seen_since = now
        # jumped to another hand -> start over
        if self.smooth is not None and np.hypot(*(c - self.smooth)) > max(0.22, 2.5 * palm):
            self.reset()
            self.seen_since = now
        self.smooth = c if self.smooth is None else self.smooth + 0.65 * (c - self.smooth)
        x, y = float(self.smooth[0]), float(self.smooth[1])
        if now - self.seen_since < self.SETTLE:
            self.hist.clear()              # a hand coming into view: motion only counts after it settles
        self.hist.append((now, x, y))
        while self.hist and now - self.hist[0][0] > self.WINDOW:
            self.hist.popleft()

        # resting? then the swipe starts from here
        recent = [h for h in self.hist if now - h[0] <= 0.12]
        speed_now = 0.0
        if len(recent) >= 2 and recent[-1][0] > recent[0][0]:
            speed_now = np.hypot(recent[-1][1] - recent[0][1], recent[-1][2] - recent[0][2]) \
                / (recent[-1][0] - recent[0][0])
        if speed_now < self.REST_SPEED:
            self.rest_since = self.rest_since or now
            if now - self.rest_since >= self.REST_TIME:
                self.rested = True
                while len(self.hist) > 2 and now - self.hist[0][0] > 0.1:
                    self.hist.popleft()
        else:
            self.rest_since = None

        t0, x0, y0 = self.hist[0]
        dx, dy = x - x0, y - y0
        need = float(np.clip(self.PALMS * palm, self.MIN_D, self.MAX_D)) * self.scale
        if pointing:
            need *= self.POINT_FACTOR
        sideways = abs(dy) < abs(dx) * self.SLOPE
        self.meter = float(np.clip(dx / need, -1, 1)) if sideways else 0.0
        if not allowed or now - self.seen_since < self.SETTLE or abs(dx) <= need or not sideways:
            return 0
        xs = [h[1] for h in self.hist]
        path = float(np.abs(np.diff(xs)).sum()) or 1e-6
        if abs(dx) / path < self.STRAIGHT:
            return 0                       # waving back and forth, not a swipe
        steps = [(abs(b[1] - a[1]) / (b[0] - a[0])) for a, b in zip(self.hist, list(self.hist)[1:])
                 if b[0] > a[0]]
        if not steps or max(steps) < self.MIN_SPEED:
            return 0                       # too slow (drifting hand)
        d = +1 if dx < 0 else -1           # hand moves left = next (like a phone)
        if d == -self.last_dir and not self.rested and now - self.last_t < self.RETURN_BLOCK:
            self.meter = 0.0
            return 0                       # the hand flying back after a swipe
        if d == self.last_dir and now - self.last_t < self.SAME_GAP:
            return 0
        self.last_dir, self.last_t, self.rested = d, now, False
        self.rest_since = None
        self.hist.clear()
        self.hist.append((now, x, y))
        self.meter = 0.0
        return d


class Presenter:
    def __init__(self, slides, sensitivity="normal", nav_mode="point"):
        self.slides = slides
        self.H, self.W = slides[0].shape[:2]
        self.i = 0
        self.ink = {}                      # slide index -> (colour layer, mask)
        self.locked = False
        self.black = False
        self.raw = deque(maxlen=STABLE_FRAMES)
        self.gesture = "none"
        self.mode = "hand"
        self.wrist = deque()               # (t, x, y) - for "holding still"
        self.hold_label, self.hold_start, self.hold_done = None, 0.0, False
        self.pointer = None                # smoothed (x, y) on the slide
        self.cursor = None                 # ("laser" | "pen", (x, y))
        self.trail = deque(maxlen=10)
        self.last_pen = None
        self.toast, self.toast_until = "", 0.0
        # session log (saved to MongoDB when the app closes)
        self.started = time.time()
        self.slide_since = self.started
        self.slide_seconds = [0.0] * len(slides)
        self.events = []                   # (seconds, action, slide no., "gesture"/"keyboard", who)
        self.show_timer = True
        self.sensitivity = sensitivity if sensitivity in SENSITIVITY else "normal"
        self.swipe = SwipeDetector(SENSITIVITY[self.sensitivity])
        self.nav_mode = nav_mode if nav_mode in NAV_MODES else "point"
        self.nav = PointNav()
        self.swipe_meter = 0.0             # -1..1: how far the current swipe has got
        self.speaker = None                # name of the presenter whose hand is in control
        self.note = ""                     # small status line under the camera preview

    # ---------------- actions
    # `now` is given by the gesture logic and left out by the keyboard,
    # which is how the log tells the two apart
    def log(self, action, now=None):
        t = now or time.time()
        by_hand = now is not None
        self.events.append((round(t - self.started, 2), action, self.i + 1,
                            "gesture" if by_hand else "keyboard", self.speaker if by_hand else None))

    def say(self, msg, now=None):
        self.toast, self.toast_until = msg, (now or time.time()) + 1.0

    def go(self, step, now=None):
        j = min(max(self.i + step, 0), len(self.slides) - 1)
        if j != self.i:
            t = now or time.time()
            self.slide_seconds[self.i] += max(0.0, t - self.slide_since)
            self.slide_since = t
            self.log("next" if step > 0 else "prev", now)
            self.i = j
            self.say("NEXT  >" if step > 0 else "<  PREV", now)
        self.last_pen = None

    def set_sensitivity(self, level):
        self.sensitivity = level
        self.swipe.scale = SENSITIVITY[level]
        self.say(f"SWIPE: {level.upper()}")

    def clear(self, now=None):
        self.ink.pop(self.i, None)
        self.log("clear", now)
        self.say("CLEARED", now)

    def toggle_lock(self, now=None):
        self.locked = not self.locked
        self.log("lock" if self.locked else "unlock", now)
        self.say("LOCKED" if self.locked else "UNLOCKED", now)

    def toggle_black(self, now=None):
        self.black = not self.black
        self.log("black" if self.black else "unblack", now)

    def summary(self, source):
        """Everything about this presentation, for MongoDB (hand_slides.presentations)."""
        end = time.time()
        seconds = list(self.slide_seconds)
        seconds[self.i] += end - self.slide_since
        counts, people = {}, {}
        for _, action, _, how, who in self.events:
            key = f"{action}_{how}"
            counts[key] = counts.get(key, 0) + 1
            if who:
                people[who] = people.get(who, 0) + 1
        return {
            "file": source,
            "slides": len(self.slides),
            "duration_s": round(end - self.started, 1),
            "seconds_per_slide": [round(s, 1) for s in seconds],
            "action_counts": counts,
            "actions_by_presenter": people,
            "events": [{"t": t, "action": a, "slide": s, "by": how, "who": who}
                       for t, a, s, how, who in self.events],
        }

    def _layer(self):
        if self.i not in self.ink:
            self.ink[self.i] = (np.zeros((self.H, self.W, 3), np.uint8),
                                np.zeros((self.H, self.W), np.uint8))
        return self.ink[self.i]

    def _map(self, p):
        x0, y0, x1, y1 = ACTIVE_ZONE
        x = np.clip((p[0] - x0) / (x1 - x0), 0, 1) * (self.W - 1)
        y = np.clip((p[1] - y0) / (y1 - y0), 0, 1) * (self.H - 1)
        if self.pointer is None:
            self.pointer = (x, y)
        else:
            px, py = self.pointer
            self.pointer = (px + SMOOTH * (x - px), py + SMOOTH * (y - py))
        return int(self.pointer[0]), int(self.pointer[1])

    # ---------------- per-frame gesture logic
    def update(self, pts, label, now):
        if pts is None:
            # the swipe detector keeps its history briefly: a fast swipe blurs the hand
            self.swipe.lost(now)
            self.nav.update(None, now)
            self.raw.clear()
            self.wrist.clear()
            self.gesture = "none"
            self.pointer = self.cursor = self.last_pen = None
            self.hold_label = None
            self.swipe_meter = 0.0
            return

        self.raw.append(label)
        if len(self.raw) == STABLE_FRAMES and len(set(self.raw)) == 1:
            self.gesture = label
        g = self.gesture
        # starting / stopping drawing = fresh motion history (the pinch point jumps)
        mode = "pinch" if g == "pinch" else "hand"
        if mode != self.mode:
            self.mode = mode
            self.swipe.reset()

        free = not self.locked and not self.black
        # point sideways + hold: a still pose, reliable even with a slow camera
        if self.nav_mode in ("point", "both"):
            d = self.nav.update(pts, now, allowed=free and label != "pinch")
            if d:
                self.go(d, now)
            if self.nav.active(now):           # pointing sideways: no laser, no holds, no swipe
                self.pointer = self.cursor = self.last_pen = None
                self.trail.clear()
                self.hold_label = None
                self.swipe_meter = 0.0
                self.swipe.reset()
                return

        # swipe: any hand shape (a blurred moving hand is often misread), except while
        # drawing; while pointing the laser the swipe has to be much bigger
        d = 0
        if self.nav_mode in ("swipe", "both"):
            d = self.swipe.update(pts, now, pointing=(g == "point"),
                                  allowed=free and g != "pinch" and label != "pinch")
        self.swipe_meter = 0.0 if (self.locked or g == "pinch" or self.nav_mode == "point") \
            else self.swipe.meter
        if d:
            self.go(d, now)
            self.wrist.clear()
            self.hold_label = None
            self.swipe_meter = 0.0
            return

        wx, wy = float(pts[0, 0]), float(pts[0, 1])
        self.wrist.append((now, wx, wy))
        while self.wrist and now - self.wrist[0][0] > 0.5:
            self.wrist.popleft()
        moving = np.hypot(wx - self.wrist[0][1], wy - self.wrist[0][2]) > STILL_DIST

        # hold gestures
        if g in HOLD_SECONDS and not moving:
            if self.hold_label != g:
                self.hold_label, self.hold_start, self.hold_done = g, now, False
            elif not self.hold_done and now - self.hold_start >= HOLD_SECONDS[g]:
                self.hold_done = True
                if g == "open":
                    self.toggle_lock(now)
                elif not self.locked and g == "fist":
                    self.toggle_black(now)
                elif not self.locked and not self.black and g == "two":
                    self.clear(now)
        else:
            self.hold_label = None

        # laser / pen
        if self.locked or self.black or g not in ("point", "pinch"):
            self.pointer = self.cursor = self.last_pen = None
            self.trail.clear()
            return
        before = self.cursor[0] if self.cursor else None
        if before != ("laser" if g == "point" else "pen"):
            self.log("laser" if g == "point" else "pen", now)
        if g == "point":
            pos = self._map(pts[8])
            self.cursor = ("laser", pos)
            self.trail.append(pos)
            self.last_pen = None
        else:
            pos = self._map((pts[4] + pts[8]) / 2)
            self.cursor = ("pen", pos)
            self.trail.clear()
            color, mask = self._layer()
            start = self.last_pen or pos
            cv2.line(color, start, pos, PEN_COLOR, PEN_WIDTH, cv2.LINE_AA)
            cv2.line(mask, start, pos, 255, PEN_WIDTH, cv2.LINE_AA)
            self.last_pen = pos

    def hold_progress(self, now):
        if self.hold_label is None or self.hold_done:
            return 0.0
        return min(1.0, (now - self.hold_start) / HOLD_SECONDS[self.hold_label])

    # ---------------- drawing
    def slide_with_ink(self, i):
        img = self.slides[i].copy()
        if i in self.ink:
            color, mask = self.ink[i]
            m = mask > 0
            img[m] = color[m]
        return img

    def render(self, cam=None, now=None, source=""):
        now = now or time.time()
        out = np.zeros_like(self.slides[0]) if self.black else self.slide_with_ink(self.i)
        H, W = out.shape[:2]

        if self.cursor:
            kind, (x, y) = self.cursor
            if kind == "laser":
                for k, (tx, ty) in enumerate(self.trail):
                    cv2.circle(out, (tx, ty), 3 + k, (0, 0, 200), -1, cv2.LINE_AA)
                cv2.circle(out, (x, y), 16, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(out, (x, y), 6, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(out, (x, y), PEN_WIDTH + 6, PEN_COLOR, 2, cv2.LINE_AA)

        # camera preview + hold ring (top-right)
        if cam is not None:
            pw = W // 5
            ph = int(cam.shape[0] * pw / cam.shape[1])
            x0, y0 = W - pw - 24, 24
            small = cv2.resize(cam, (pw, ph), interpolation=cv2.INTER_AREA)

            # status bar inside the bottom of the preview
            bar_h = max(28, ph // 7)
            band = small[ph - bar_h:]
            band[:] = (band * 0.35 + np.array([46, 26, 20]) * 0.65).astype(np.uint8)
            fs = bar_h / 48
            state = "LOCKED" if self.locked else (self.speaker or self.gesture)   # name may be Thai
            faces.put_text(small, state, (12, ph - bar_h + int(bar_h * 0.18)), int(bar_h * 0.55),
                           (110, 110, 255) if self.locked else (245, 243, 236), bold=True)
            right = f"{self.gesture}  |  {source}" if self.speaker and not self.locked else source
            (tw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, 1)
            cv2.putText(small, right, (pw - tw - 12, ph - int(bar_h * 0.32)), cv2.FONT_HERSHEY_SIMPLEX,
                        fs * 0.8, (185, 192, 216), 1, cv2.LINE_AA)
            if self.note:   # warning strip on top of the preview
                top = small[:bar_h]
                top[:] = (top * 0.3 + np.array([69, 122, 255]) * 0.7).astype(np.uint8)
                cv2.putText(small, self.note, (12, int(bar_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.85,
                            (255, 255, 255), 2, cv2.LINE_AA)
            # swipe meter: fills toward the side the hand is moving; full = slide changes
            m = self.swipe_meter
            if abs(m) > 0.15 and not self.locked:
                cx, by, half = pw // 2, ph - bar_h - 10, pw // 3
                cv2.line(small, (cx - half, by), (cx + half, by), (90, 90, 90), 6, cv2.LINE_AA)
                cv2.line(small, (cx, by), (cx + int(half * m), by),
                         (69, 210, 255) if abs(m) < 1 else (80, 200, 80), 6, cv2.LINE_AA)
                tip = (cx + int(half * m), by)
                cv2.circle(small, tip, 7, (255, 255, 255), -1, cv2.LINE_AA)
            prog = self.hold_progress(now)
            if prog > 0:
                r = ph // 6
                cv2.ellipse(small, (pw // 2, (ph - bar_h) // 2), (r, r), -90, 0, int(360 * prog),
                            (69, 210, 255), max(4, r // 6), cv2.LINE_AA)
            # pointing sideways: ring fills, arrow shows which way the slide will go
            nprog = self.nav.progress(now) if self.nav_mode != "swipe" and not self.locked else 0.0
            if nprog > 0:
                r = ph // 5
                c = (pw // 2, (ph - bar_h) // 2)
                cv2.circle(small, c, r, (60, 60, 60), max(4, r // 6), cv2.LINE_AA)
                cv2.ellipse(small, c, (r, r), -90, 0, int(360 * nprog), (80, 200, 80) if
                            self.nav.fired_at else (69, 160, 255), max(4, r // 6), cv2.LINE_AA)
                a = int(r * 0.55) * self.nav.dir
                cv2.arrowedLine(small, (c[0] - a, c[1]), (c[0] + a, c[1]), (255, 255, 255),
                                max(3, r // 7), cv2.LINE_AA, tipLength=0.45)

            # rounded corners + soft shadow + thin border
            radius = max(12, pw // 22)
            mask = np.zeros((ph, pw), np.uint8)
            cv2.rectangle(mask, (radius, 0), (pw - radius, ph), 255, -1)
            cv2.rectangle(mask, (0, radius), (pw, ph - radius), 255, -1)
            for cx, cy in ((radius, radius), (pw - radius - 1, radius), (radius, ph - radius - 1),
                           (pw - radius - 1, ph - radius - 1)):
                cv2.circle(mask, (cx, cy), radius, 255, -1, cv2.LINE_AA)
            sh = out[y0 + 8:y0 + ph + 8, x0 + 4:x0 + pw + 4]
            soft = cv2.GaussianBlur(mask, (0, 0), 8)[:sh.shape[0], :sh.shape[1], None] / 255.0
            sh[:] = (sh * (1 - 0.45 * soft)).astype(np.uint8)
            border = (90, 90, 230) if self.locked else (69, 122, 255) if self.speaker else (236, 231, 221)
            frame_img = np.full((ph, pw, 3), border, np.uint8)
            frame_img[3:-3, 3:-3] = small[3:-3, 3:-3]
            a = (mask / 255.0)[:, :, None]
            roi = out[y0:y0 + ph, x0:x0 + pw]
            roi[:] = (frame_img * a + roi * (1 - a)).astype(np.uint8)

        # page number + presentation timer
        outlined_text(out, f"{self.i + 1} / {len(self.slides)}", (W - 150, H - 24), 0.9,
                      (255, 255, 255))
        if self.show_timer:
            m, s = divmod(int(now - self.started), 60)
            outlined_text(out, f"{m:02d}:{s:02d}", (24, H - 24), 0.9, (255, 255, 255))

        # toast
        if now < self.toast_until:
            (tw, th), _ = cv2.getTextSize(self.toast, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4)
            x, y = (W - tw) // 2, H - 80
            box = out[y - th - 20:y + 20, x - 30:x + tw + 30]
            box[:] = (box * 0.35).astype(np.uint8)
            cv2.putText(out, self.toast, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.6,
                        (255, 255, 255), 4, cv2.LINE_AA)
        return out


def screen_size():
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return size
    except Exception:
        return 1280, 720


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose slides (PDF, PowerPoint, Keynote, image ...)",
        filetypes=[("Slides", " ".join("*" + e for e in SUPPORTED)), ("All files", "*.*")])
    root.destroy()
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slides", nargs="?", help="PDF, image or folder of images")
    ap.add_argument("--camera", default="auto",
                    help="camera number (0, 1, ...) or 'auto' to find the computer's camera")
    ap.add_argument("--rules", action="store_true", help="use rules instead of the trained model")
    ap.add_argument("--presenters-only", action="store_true",
                    help="only people whose face was scanned can control (default: data/settings.json)")
    ap.add_argument("--anyone", action="store_true", help="anyone can control, ignore the setting")
    ap.add_argument("--quit-after", type=float, default=0, help=argparse.SUPPRESS)  # for testing
    args = ap.parse_args()

    path = args.slides or pick_file()
    if not path:
        sys.exit("No slides chosen.")
    W, H = screen_size()
    slides = load_slides(path, W, H)
    print(f"Loaded {len(slides)} slides from {path}")

    settings = faces.load_settings()
    p = Presenter(slides, settings.get("swipe_sensitivity", "normal"), settings.get("nav_mode", "point"))
    print("Change slides by:", p.nav_mode, "| swipe sensitivity:", p.sensitivity)
    clf = GestureClassifier(use_model=not args.rules)
    print("Gesture classifier:", clf.source)

    # presenters-only mode: names above heads, only those people control the slides
    gate = None
    only = args.presenters_only or (faces.presenters_only() and not args.anyone)
    if only:
        people = faces.list_people()
        if people:
            gate = faces.PresenterGate(faces.FaceID())
            print("Presenters only:", ", ".join(people))
        else:
            print("Presenters-only is on but nobody's face is scanned yet - anyone can control")
            p.say("NO PRESENTER SCANNED")
    tracker = HandTracker(num_hands=6 if gate else 1)   # see every hand, then keep a presenter's
    cap = open_camera(args.camera)
    if cap is None:
        print("No camera found on this computer - keyboard only (arrow keys / PageUp / PageDown)")
        p.say("NO CAMERA - USE KEYBOARD")
    show_cam, fullscreen = True, True
    started = time.time()

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while True:
        if args.quit_after and time.time() - started > args.quit_after:
            break
        frame = None
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped - keyboard only")
                cap.release()
                cap, frame = None, None
        now = time.time()
        if frame is not None:
            frame = cv2.flip(frame, 1)  # mirror, like looking in a mirror
        hands = tracker.detect(frame) if frame is not None else []
        chosen = hands[0] if hands else None
        if gate is not None and frame is not None:
            # only a hand that belongs to a face with a name above it may control
            gate.update(frame)
            picked = gate.pick(hands, frame.shape)
            chosen = picked[:2] if picked else None
            p.speaker = picked[2] if picked else None
            p.note = "" if gate.any_presenter() else "NO PRESENTER IN VIEW"
            if show_cam:
                for other, _ in hands:
                    if chosen is None or other is not chosen[0]:
                        draw_hand(frame, other, (150, 150, 150))   # grey = ignored hand
                gate.draw(frame, active=p.speaker)
        if chosen:
            pts, handed = chosen
            label, conf = clf.predict(pts, handed)
            p.update(pts, label, now)
            if show_cam:
                draw_hand(frame, pts, (0, 0, 255) if p.locked else (0, 255, 0))
        else:
            p.update(None, None, now)

        cv2.imshow(WIN, p.render(frame if show_cam else None, now, clf.source))
        key = cv2.waitKeyEx(1 if cap is not None else 30)
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:  # window closed with X
            break
        if key in (ord("q"), 27):
            break
        elif key in (KEY_RIGHT, KEY_PGDN, ord(" ")):
            p.go(+1)
        elif key in (KEY_LEFT, KEY_PGUP):
            p.go(-1)
        elif key == ord("c"):
            show_cam = not show_cam
        elif key == ord("l"):
            p.toggle_lock()
        elif key == ord("b"):
            p.toggle_black()
        elif key == ord("x"):
            p.clear()
        elif key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        elif key == ord("e"):
            base = "slides" if path.lower().startswith("http") else \
                os.path.splitext(os.path.abspath(path))[0]
            out = base + time.strftime("_notes_%H%M%S.pdf")
            export_pdf([p.slide_with_ink(i) for i in range(len(slides))], out)
            p.log("export")
            p.say("EXPORTED PDF")
            print("saved", out)
        elif key == ord("t"):
            p.show_timer = not p.show_timer
        elif key in (ord("["), ord("]")):       # swipe sensitivity down / up
            order = ["low", "normal", "high"]
            k = order.index(p.sensitivity) + (1 if key == ord("]") else -1)
            p.set_sensitivity(order[min(max(k, 0), 2)])
            faces.save_settings(swipe_sensitivity=p.sensitivity)

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()

    # save how the presentation went (MongoDB hand_slides.presentations)
    info = p.summary("Google Slides" if path.lower().startswith("http") else os.path.basename(path))
    info.update({"classifier": clf.source, "camera": cap is not None or frame is not None})
    m, s = divmod(int(info["duration_s"]), 60)
    print(f"Presented {info['slides']} slides in {m}:{s:02d}  actions: {info['action_counts']}")
    try:
        import db
        db.save_presentation(info)
        print("session saved to data/presentations.jsonl"
              + (f" and MongoDB {db.DB_NAME}.presentations" if db.get_db() is not None else ""))
    except Exception as e:
        print("could not save session:", e)


if __name__ == "__main__":
    main()
