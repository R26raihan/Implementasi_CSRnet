"""
Visual test script for standalone CSRNet + Heatmap overlay in ROI.
Jalankan:
    python scripts/test_csrnet_visual.py
"""

from __future__ import annotations

from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np
import PIL.Image as Image
import torch
from torchvision import transforms

from config.paths import (
    CSRNET_WEIGHTS_PATH,
    DEFAULT_SAMPLE_VIDEO_PATH,
    ROI_POLYGONS,
)
from src.models.csrnet import CSRNet


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    model = CSRNet(load_weights=True).to(device)
    checkpoint = torch.load(str(CSRNET_WEIGHTS_PATH), map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    print(f"Model CSRNet berhasil dimuat dari: {CSRNET_WEIGHTS_PATH}")

    video_path = str(DEFAULT_SAMPLE_VIDEO_PATH)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Gagal membuka video: {video_path}")
        return

    new_width, new_height = 1080, 720
    roi_polygon = ROI_POLYGONS["Patung Kuda"]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Tidak dapat membaca frame. Mungkin video telah selesai.")
            break

        frame = cv2.resize(frame, (new_width, new_height))
        original_frame = frame.copy()

        mask = np.zeros_like(frame[:, :, 0])
        cv2.fillPoly(mask, [roi_polygon], 255)
        roi_frame = cv2.bitwise_and(frame, frame, mask=mask)

        img = Image.fromarray(cv2.cvtColor(roi_frame, cv2.COLOR_BGR2RGB))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_tensor)

        predicted_count = int(output.detach().cpu().sum().numpy())
        print("Predicted Count in ROI:", predicted_count)

        text = f"Jumlah Masa Demo: {predicted_count}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        font_thickness = 2
        text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]

        text_x, text_y = 10, 40
        cv2.rectangle(
            original_frame,
            (text_x - 5, text_y - text_size[1] - 5),
            (text_x + text_size[0] + 5, text_y + 5),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            original_frame,
            text,
            (text_x, text_y),
            font,
            font_scale,
            (0, 255, 0),
            font_thickness,
            cv2.LINE_AA,
        )
        cv2.polylines(original_frame, [roi_polygon], isClosed=True, color=(0, 0, 255), thickness=2)

        temp = np.asarray(output.detach().cpu().reshape(output.shape[2], output.shape[3]))
        temp = (temp - temp.min()) / (temp.max() - temp.min() + 1e-5)
        temp = (temp * 255).astype(np.uint8)

        heatmap_resized = cv2.resize(
            temp, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_CUBIC
        )
        heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        heatmap_colored = cv2.GaussianBlur(heatmap_colored, (15, 15), 0)

        frame = cv2.addWeighted(frame, 0.5, heatmap_colored, 0.5, 0)
        original_frame = cv2.copyMakeBorder(
            original_frame, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=[255, 255, 255]
        )
        frame = cv2.copyMakeBorder(
            frame, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=[255, 255, 255]
        )

        cv2.imshow("Original Frame", original_frame)
        cv2.imshow("Frame with Heatmap in ROI", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
