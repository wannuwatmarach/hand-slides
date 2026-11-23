"""The computer's own camera (built-in webcam or a USB webcam), found automatically."""
import cv2

try:  # don't print errors while trying camera numbers that don't exist
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass


def find_camera(max_index=4):
    """Number of the first camera that really gives a picture, or None."""
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            return i
    return None


def open_camera(index="auto"):
    """Open camera `index` ("auto" = find it). Returns a cv2.VideoCapture, or None."""
    if str(index) == "auto":
        index = find_camera()
        if index is None:
            return None
    cap = cv2.VideoCapture(int(index))
    if not cap.isOpened():
        cap.release()
        return None
    # smooth motion matters for swipes: ask for 640x480 at 30 fps and the newest frame only
    for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, 640), (cv2.CAP_PROP_FRAME_HEIGHT, 480),
                        (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_BUFFERSIZE, 1)):
        try:
            cap.set(prop, value)
        except Exception:
            pass
    return cap
