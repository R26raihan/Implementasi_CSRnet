"""
Interactive ROI Polygon Drawer.
Jalankan:
    python scripts/create_roi.py
"""

from __future__ import annotations

from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np

from config.paths import DEFAULT_SAMPLE_VIDEO_PATH

roi_polygon = []
drawing = False
frame = None


def draw_roi(event, x, y, flags, param):
    """Fungsi callback untuk mendeteksi klik mouse."""
    global roi_polygon, drawing

    if event == cv2.EVENT_LBUTTONDOWN:
        roi_polygon.append([x, y])
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing and frame is not None:
        temp_polygon = roi_polygon.copy()
        temp_polygon.append([x, y])
        cv2.polylines(frame, [np.array(temp_polygon)], isClosed=False, color=(0, 0, 255), thickness=2)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
    elif event == cv2.EVENT_RBUTTONDOWN:
        roi_polygon.clear()


def main():
    global frame
    video_path = str(DEFAULT_SAMPLE_VIDEO_PATH)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Gagal membuka video: {video_path}")
        return

    new_width, new_height = 1080, 720
    cv2.namedWindow("Frame")
    cv2.setMouseCallback("Frame", draw_roi)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Tidak dapat membaca frame. Mungkin video telah selesai.")
            break

        frame = cv2.resize(frame, (new_width, new_height))

        if len(roi_polygon) > 0:
            cv2.polylines(frame, [np.array(roi_polygon)], isClosed=True, color=(0, 0, 255), thickness=2)
            if len(roi_polygon) >= 3:
                cv2.putText(
                    frame,
                    "Tekan 's' untuk simpan ROI",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

        cv2.imshow("Frame", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s") and len(roi_polygon) >= 3:
            print("ROI disimpan:")
            print(np.array(roi_polygon))
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
