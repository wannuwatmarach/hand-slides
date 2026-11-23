"""Scan one presenter's face.

    python faces_register.py --name บีม
    python faces_register.py            # scan first, the launcher asks the name afterwards

Look at the camera; when exactly one face is in view the scan starts by itself
and takes 20 samples (turn your head a little). ESC = cancel.
Saved to data/presenters/<name>.npy
"""
import argparse

import cv2

from camera import open_camera
from faces import PENDING, FaceID, draw_text, safe_name, save_person

SAMPLES = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="", help="leave out to scan first and name the face afterwards")
    ap.add_argument("--camera", default="auto")
    args = ap.parse_args()
    name = safe_name(args.name) or PENDING
    shown = "" if name == PENDING else name

    cap = open_camera(args.camera)
    if cap is None:
        raise SystemExit("No camera found on this computer")
    fid = FaceID()
    codes, n = [], 0
    while len(codes) < SAMPLES:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        faces = fid.detect(frame)
        if len(faces) == 1:
            x, y, w, h = (int(v) for v in faces[0][:4])
            cv2.rectangle(frame, (x, y), (x + w, y + h), (69, 122, 255), 2)
            if n % 3 == 0:
                codes.append(fid.code(frame, faces[0]))
            n += 1
            msg = f"กำลังสแกน {shown}  {len(codes)}/{SAMPLES}  (หันหน้าซ้าย-ขวาเล็กน้อย)"
        elif len(faces) == 0:
            msg = "มองกล้องตรง ๆ"
        else:
            msg = "ให้มีหน้าในกล้องแค่คนเดียว"
        draw_text(frame, msg, (10, 10), 22, (40, 40, 40))
        bar = int(frame.shape[1] * len(codes) / SAMPLES)
        cv2.rectangle(frame, (0, frame.shape[0] - 8), (bar, frame.shape[0]), (69, 122, 255), -1)
        cv2.imshow("scan face - ESC to cancel", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            codes = []
            break
    cap.release()
    cv2.destroyAllWindows()
    if len(codes) < SAMPLES:
        raise SystemExit("Scan cancelled - nothing saved")
    save_person(name, codes)
    print(f"face scanned ({len(codes)} samples)" + (f" and saved as {name}" if shown else " - waiting for a name"))


if __name__ == "__main__":
    main()
