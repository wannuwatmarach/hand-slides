"""Step 1 - collect hand gesture data, guided: no keys needed.

    python collect.py --person beer

The screen tells you which gesture to make (in Thai), counts down 3-2-1, then records
60 frames - only while a hand is visible. 6 gestures x 2 rounds (round 2: the other hand)
= 120 samples per gesture. Gestures that already reached the goal are skipped.

Keys (optional): SPACE pause / continue, S skip this gesture, ESC finish.
Saved to data/gestures.csv (+ MongoDB mirror).
"""
import argparse
import time

import cv2
import numpy as np

import db
from camera import open_camera
from common import HandTracker, draw_hand, features
from faces import put_text

SAMPLES = 60       # frames per gesture per round
ROUNDS = 2
GOAL = SAMPLES * ROUNDS
COUNTDOWN = 3.0    # seconds to get ready
WIN = "Hand Slides - collect (ESC = finish)"

STEPS = [  # label, what to do (Thai), tip
    ("open",  "แบมือ",                "กางนิ้วทั้ง 5 หันฝ่ามือเข้ากล้อง"),
    ("point", "ชูนิ้วชี้",             "ชูแค่นิ้วชี้ นิ้วอื่นพับ"),
    ("pinch", "จีบนิ้วโป้งกับนิ้วชี้",  "ปลายนิ้วโป้งแตะปลายนิ้วชี้"),
    ("two",   "ชูสองนิ้ว (V)",         "ชูนิ้วชี้กับนิ้วกลาง"),
    ("fist",  "กำมือ",                "กำมือหันเข้ากล้อง"),
    ("other", "ท่าอื่น ๆ / มือตอนพูด",  "วางมือสบาย ๆ ขยับไปมาเหมือนตอนพูด"),
]
SHORT = {"open": "แบมือ", "point": "ชี้นิ้ว", "pinch": "จีบนิ้ว", "two": "สองนิ้ว", "fist": "กำมือ",
         "other": "ท่าอื่น"}

ORANGE, GREEN, WHITE, SOFT = (69, 122, 255), (91, 160, 34), (236, 243, 246), (200, 192, 185)


def panel(img, x1, y1, x2, y2, alpha=0.6):
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha) + np.array([46, 26, 20]) * alpha).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True)
    ap.add_argument("--camera", default="auto", help="camera number, or 'auto'")
    args = ap.parse_args()

    cap = open_camera(args.camera)
    if cap is None:
        raise SystemExit("No camera found on this computer - plug in a webcam and try again")
    print("Saving to:", db.backend())
    counts = db.count_by_person().get(args.person, {})          # continue where this person stopped
    session = time.strftime("%Y-%m-%d %H:%M:%S")
    tracker = HandTracker(num_hands=1)

    # the plan: every gesture, round 1 then round 2, skipping what is already done
    plan = [(r, s) for r in range(1, ROUNDS + 1) for s in STEPS if counts.get(s[0], 0) < SAMPLES * r]
    step, phase, t_phase, buffer, paused = 0, "ready", time.time(), [], False

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 960, 720)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]
        now = time.time()
        hands = tracker.detect(frame)
        if hands:
            draw_hand(frame, hands[0][0], ORANGE if phase == "rec" else GREEN)

        big, small = max(22, H // 15), max(14, H // 30)
        if step >= len(plan):                                   # all done
            panel(frame, 0, 0, W, H // 4)
            put_text(frame, "เสร็จแล้ว ✓  ขอบคุณ " + args.person, (24, 20), big, (120, 220, 120), bold=True)
            put_text(frame, "ปิดหน้าต่างหรือกด ESC แล้วไปกด 'เทรนโมเดล'", (24, 30 + big), small, WHITE)
            phase = "done"
        else:
            rnd, (label, thai, tip) = plan[step]
            if not paused and phase == "ready" and now - t_phase >= COUNTDOWN:
                phase, buffer = "rec", []
            if not paused and phase == "rec" and hands:
                pts, handed = hands[0]
                buffer.append((handed, features(pts, handed)))
                if len(buffer) >= SAMPLES:                      # this gesture done -> save, next one
                    db.save_samples(args.person, label, buffer, session)
                    counts[label] = counts.get(label, 0) + len(buffer)
                    print(f"saved {len(buffer)} x {label}")
                    step, phase, t_phase, buffer = step + 1, "ready", now, []
                    continue

            # instruction panel
            panel(frame, 0, 0, W, int(H * 0.27))
            hand_hint = "  (รอบ 2: ใช้อีกมือ)" if rnd == 2 else ""
            put_text(frame, f"ท่าที่ {step + 1}/{len(plan)}{hand_hint}", (24, 14), small, SOFT)
            put_text(frame, thai, (24, 18 + small), big, WHITE, bold=True)
            put_text(frame, tip + " · ขยับ/หมุนมือเล็กน้อย", (24, 26 + small + big), small, SOFT)
            if paused:
                put_text(frame, "หยุดชั่วคราว  (กด SPACE เพื่อทำต่อ)", (24, int(H * 0.27) + 12), small, ORANGE, bold=True)
            elif phase == "ready":
                n = int(np.ceil(COUNTDOWN - (now - t_phase)))
                put_text(frame, str(max(n, 1)), (W // 2 - big, H // 2 - big), big * 3, ORANGE, bold=True)
                put_text(frame, "เตรียมทำท่า…", (W // 2 - big * 2, H // 2 + big * 2), small + 4, WHITE, bold=True)
            elif not hands:
                put_text(frame, "ไม่เห็นมือ ยกมือขึ้นให้อยู่ในกล้อง", (24, int(H * 0.27) + 12), small, ORANGE, bold=True)
            # recording bar
            done = len(buffer) / SAMPLES if phase == "rec" else 0
            cv2.rectangle(frame, (0, H - 14), (W, H), (60, 60, 60), -1)
            cv2.rectangle(frame, (0, H - 14), (int(W * done), H), ORANGE, -1)
            if phase == "rec":
                cv2.circle(frame, (W - 30, 30), 10, (0, 0, 255), -1, cv2.LINE_AA)

        # per-gesture progress (right side)
        x0 = W - 230
        panel(frame, x0 - 10, int(H * 0.30), W, int(H * 0.30) + 26 * len(STEPS) + 34)
        put_text(frame, f"{args.person}  เป้า {GOAL}/ท่า", (x0, int(H * 0.30) + 6), 14, SOFT)
        for i, (label, thai, _) in enumerate(STEPS):
            y = int(H * 0.30) + 30 + i * 26
            n = counts.get(label, 0) + (len(buffer) if phase == "rec" and plan and step < len(plan)
                                        and plan[step][1][0] == label else 0)
            col = GREEN if n >= GOAL else WHITE
            put_text(frame, SHORT[label], (x0, y), 14, col)
            cv2.rectangle(frame, (x0 + 110, y + 4), (x0 + 190, y + 14), (90, 90, 90), -1)
            cv2.rectangle(frame, (x0 + 110, y + 4), (x0 + 110 + int(80 * min(n, GOAL) / GOAL), y + 14),
                          GREEN if n >= GOAL else ORANGE, -1)
            put_text(frame, str(n), (x0 + 196, y), 13, col)

        cv2.imshow(WIN, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" ") and phase != "done":
            paused = not paused
            if not paused:
                phase, t_phase, buffer = "ready", time.time(), []
        elif key in (ord("s"), ord("S")) and phase != "done":
            step, phase, t_phase, buffer = step + 1, "ready", time.time(), []

    if phase == "rec" and len(buffer) >= 10 and step < len(plan):     # keep a half-finished gesture
        db.save_samples(args.person, plan[step][1][0], buffer, session)
    cap.release()
    cv2.destroyAllWindows()
    print("collected:", {k: v for k, v in db.count_by_person().get(args.person, {}).items()})


if __name__ == "__main__":
    main()
