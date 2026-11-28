"""
Legacy/Standalone CSRNet CCTV & Sample Video FastAPI Server.
Jalankan:
    python -m src.apps.cctv_api
    # atau untuk mode live CCTV Selenium:
    $env:USE_SAMPLE_VIDEO="false"; python -m src.apps.cctv_api
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import threading
import time

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image
from selenium import webdriver
import torch
from torchvision import transforms

from config.paths import (
    CCTV_URLS,
    CSRNET_WEIGHTS_PATH,
    DEFAULT_SAMPLE_VIDEO_PATH,
    ROI_POLYGONS,
)
from src.models.csrnet import CSRNet

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

app = FastAPI(title="CSRNet CCTV Crowd Counting API")

WEIGHTS_PATH = str(CSRNET_WEIGHTS_PATH)
SAMPLE_VIDEO_PATH = str(DEFAULT_SAMPLE_VIDEO_PATH)

# Set env USE_SAMPLE_VIDEO=false jika ingin kembali memakai live CCTV via Selenium
USE_SAMPLE_VIDEO = os.getenv("USE_SAMPLE_VIDEO", "true").lower() == "true"

# Inisialisasi model CSRNet
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.info(f"Using device: {device}")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

try:
    model = CSRNet(load_weights=True).to(device)
    checkpoint = torch.load(WEIGHTS_PATH, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    logging.info("Model CSRNet berhasil dimuat dari: %s", WEIGHTS_PATH)
except Exception as e:
    logging.error(f"Gagal memuat model: {e}")
    raise SystemExit(1)

model_lock = threading.Lock()

cctv_urls = dict(CCTV_URLS)
sample_videos = {location: SAMPLE_VIDEO_PATH for location in cctv_urls.keys()}
roi_polygons = ROI_POLYGONS
latest_predictions = {location: {"predicted_count": 0} for location in cctv_urls.keys()}

new_width = 1080
new_height = 720


def predict_frame(location: str, frame: np.ndarray) -> int:
    frame = cv2.resize(frame, (new_width, new_height))

    roi_frame = frame
    roi_polygon = roi_polygons.get(location, roi_polygons["default"])
    if roi_polygon is not None:
        mask = np.zeros_like(frame[:, :, 0])
        cv2.fillPoly(mask, [roi_polygon], 255)
        roi_frame = cv2.bitwise_and(frame, frame, mask=mask)

    img = Image.fromarray(cv2.cvtColor(roi_frame, cv2.COLOR_BGR2RGB))
    img_tensor = transform(img).unsqueeze(0).to(device)

    with model_lock, torch.no_grad():
        output = model(img_tensor)
    return int(output.detach().cpu().sum().numpy())


def capture_from_video_and_predict(location: str, video_path: str) -> None:
    global latest_predictions
    if not os.path.exists(video_path):
        logging.error(f"Video sample tidak ditemukan untuk {location}: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    logging.info(f"Memulai prediksi dari video sample untuk {location}: {video_path}")
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            predicted_count = predict_frame(location, frame)
            latest_predictions[location] = {"predicted_count": predicted_count}
            logging.info(f"{location} Predicted Count: {predicted_count}")
            time.sleep(5)
    except Exception as e:
        logging.error(f"Error in {location}: {e}")
    finally:
        cap.release()


def capture_and_predict(location: str, url: str) -> None:
    global latest_predictions
    driver = None
    try:
        driver = webdriver.Chrome()
        driver.get(url)
        logging.info(f"Berhasil membuka URL CCTV untuk {location}")
        time.sleep(5)

        while True:
            try:
                screenshot_path = f"screenshot_{location}.png"
                if not driver.save_screenshot(screenshot_path):
                    logging.error(f"Gagal mengambil screenshot untuk {location}")
                    break

                frame = cv2.imread(screenshot_path)
                if frame is None:
                    logging.error(f"Tidak dapat membaca frame untuk {location}")
                    break

                predicted_count = predict_frame(location, frame)
                latest_predictions[location] = {"predicted_count": predicted_count}
                logging.info(f"{location} Predicted Count: {predicted_count}")
                time.sleep(10)
            except Exception as e:
                logging.error(f"Error in {location}: {e}")
                break
    except Exception as e:
        logging.error(f"Gagal menginisialisasi driver untuk {location}: {e}")
    finally:
        if driver is not None:
            driver.quit()
        screenshot_path = f"screenshot_{location}.png"
        if os.path.exists(screenshot_path):
            os.remove(screenshot_path)


def start_workers() -> None:
    if USE_SAMPLE_VIDEO:
        for location, video_path in sample_videos.items():
            threading.Thread(
                target=capture_from_video_and_predict,
                args=(location, video_path),
                daemon=True,
            ).start()
    else:
        for location, url in cctv_urls.items():
            threading.Thread(
                target=capture_and_predict,
                args=(location, url),
                daemon=True,
            ).start()


@app.get("/get_predictions")
def get_predictions():
    return JSONResponse(content=latest_predictions)


if __name__ == "__main__":
    import uvicorn

    start_workers()
    uvicorn.run(app, host="0.0.0.0", port=8000)
