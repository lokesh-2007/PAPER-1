"""Optional live pulse-only demo. Does NOT implement live fall detection.

Requires opencv-python and numpy. Opens a camera only when explicitly run.
No video is written to disk. Quality checks are engineering heuristics.
"""
import argparse
import time
from collections import deque
import numpy as np
from core import estimate_pulse


def main():
    import cv2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise RuntimeError("OpenCV face detector data unavailable")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Camera cannot be opened; check permission and camera index")
    cap.set(cv2.CAP_PROP_FPS, 30)
    buffer = deque()
    last_update, last_box = 0.0, None
    display = "Collecting: face clearly visible, minimal movement"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.monotonic()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(90, 90))
            if len(faces) != 1:
                buffer.clear()
                last_box = None
                display = "Unavailable: need exactly one visible face"
            else:
                x, y, w, h = map(int, faces[0])
                center = np.array([x + w / 2, y + h / 2, w], float)
                if last_box is not None and np.linalg.norm(center - last_box) > 0.12 * w:
                    buffer.clear()
                    display = "Unavailable: face movement; restarting window"
                last_box = center
                # Central forehead region. This is a rough ROI, not validated skin segmentation.
                roi = frame[y + int(h * .15):y + int(h * .35),
                            x + int(w * .25):x + int(w * .75)]
                roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                brightness = float(roi_gray.mean())
                blur = float(cv2.Laplacian(roi_gray, cv2.CV_64F).var())
                if brightness < 25 or brightness > 230 or blur < 5:
                    buffer.clear()
                    display = "Unavailable: lighting or blur"
                else:
                    rgb = roi.mean(axis=(0, 1))[::-1]
                    buffer.append((now, rgb))
                    while buffer and now - buffer[0][0] > 20:
                        buffer.popleft()
                    if now - last_update > 1:
                        result = estimate_pulse([v[0] for v in buffer], [v[1] for v in buffer])
                        display = (f"Research pulse: {result.bpm:.0f} bpm" if result.bpm is not None
                                   else "Unavailable: " + result.reason)
                        last_update = now
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 220, 0), 2)
            cv2.putText(frame, display, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 1)
            cv2.putText(frame, "Unvalidated pulse-only demo | Q to quit | no recording", (12, 52),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1)
            cv2.imshow("Research demo", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
