"""
Standalone CSRNet CCTV & Sample Video FastAPI Server (selaras BAB III & IV Skripsi).
Mendukung kalkulasi okupansi ROI (C_max = A_ROI / 1200, threshold 50%) dan integrasi rute OSRM.

Jalankan:
    python -m src.apps.cctv_api
    # atau untuk mode live CCTV Selenium:
    $env:USE_SAMPLE_VIDEO="false"; python -m src.apps.cctv_api
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image
from selenium import webdriver
import torch
from torchvision import transforms

from config.paths import (
    ALPHA_PX_PER_PERSON,
    CAMERA_LOCATIONS,
    CCTV_URLS,
    CRITICAL_OCCUPANCY_PCT,
    CSRNET_WEIGHTS_PATH,
    DEFAULT_SAMPLE_VIDEO_PATH,
    HAVERSINE_DANGER_RADIUS_M,
    OCCUPANCY_THRESHOLD_PCT,
    OSRM_BASE_URL,
    ROI_POLYGONS,
)
from src.models.csrnet import CSRNet
from src.routing.osrm_router import OSRMDynamicRouter, extract_blocked_nodes

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

app = FastAPI(title="CSRNet CCTV Crowd Counting & OSRM Routing API")
router = OSRMDynamicRouter(base_url=OSRM_BASE_URL)

WEIGHTS_PATH = str(CSRNET_WEIGHTS_PATH)
SAMPLE_VIDEO_PATH = str(DEFAULT_SAMPLE_VIDEO_PATH)
USE_SAMPLE_VIDEO = os.getenv("USE_SAMPLE_VIDEO", "true").lower() == "true"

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
latest_predictions: Dict[str, Dict[str, Any]] = {
    location: {
        "predicted_count": 0,
        "csrnet_count": 0.0,
        "c_max": 0.0,
        "occupancy_pct": 0.0,
        "road_status": "AMAN",
        "is_blocked": False,
    }
    for location in cctv_urls.keys()
}

new_width = 1080
new_height = 720


def predict_frame(location: str, frame: np.ndarray) -> Dict[str, Any]:
    frame = cv2.resize(frame, (new_width, new_height))
    roi_polygon = roi_polygons.get(location, roi_polygons["default"])

    mask = None
    roi_frame = frame
    if roi_polygon is not None:
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [roi_polygon], 255)
        roi_frame = cv2.bitwise_and(frame, frame, mask=mask)
        roi_area_px = int(cv2.countNonZero(mask))
    else:
        roi_area_px = int(frame.shape[0] * frame.shape[1])

    img = Image.fromarray(cv2.cvtColor(roi_frame, cv2.COLOR_BGR2RGB))
    img_tensor = transform(img).unsqueeze(0).to(device)

    with model_lock, torch.no_grad():
        output = model(img_tensor)

    density_map = output.detach().cpu().squeeze().numpy()
    if mask is not None:
        mask_resized = cv2.resize(
            mask, (density_map.shape[1], density_map.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        c_roi = round(max(0.0, float(density_map[mask_resized > 0].sum())), 1)
    else:
        c_roi = round(max(0.0, float(density_map.sum())), 1)

    c_max = max(1.0, roi_area_px / ALPHA_PX_PER_PERSON)
    occupancy_pct = round(min(100.0, (c_roi / c_max) * 100.0), 2)
    min_closure_count = int(math.ceil((OCCUPANCY_THRESHOLD_PCT / 100.0) * c_max))

    if occupancy_pct >= CRITICAL_OCCUPANCY_PCT:
        road_status = "KRITIS_TERBLOKIR"
        is_blocked = True
    elif occupancy_pct >= OCCUPANCY_THRESHOLD_PCT:
        road_status = "TERPADATI_DEMO"
        is_blocked = True
    else:
        road_status = "AMAN"
        is_blocked = False

    gps = CAMERA_LOCATIONS.get(location)
    return {
        "predicted_count": int(round(c_roi)),
        "csrnet_count": c_roi,
        "roi_area_px": roi_area_px,
        "c_max": round(c_max, 1),
        "min_closure_count": min_closure_count,
        "occupancy_pct": occupancy_pct,
        "road_status": road_status,
        "is_blocked": is_blocked,
        "gps": {"latitude": gps[0], "longitude": gps[1]} if gps else None,
    }


def capture_from_video_and_predict(location: str, video_path: str) -> None:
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

            res = predict_frame(location, frame)
            latest_predictions[location] = res
            logging.info(
                "%s | C_ROI=%.1f | P=%.2f%% (%s)",
                location,
                res["csrnet_count"],
                res["occupancy_pct"],
                res["road_status"],
            )
            time.sleep(5)
    except Exception as e:
        logging.error(f"Error in {location}: {e}")
    finally:
        cap.release()


def capture_and_predict(location: str, url: str) -> None:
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

                res = predict_frame(location, frame)
                latest_predictions[location] = res
                logging.info(
                    "%s | C_ROI=%.1f | P=%.2f%% (%s)",
                    location,
                    res["csrnet_count"],
                    res["occupancy_pct"],
                    res["road_status"],
                )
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


@app.get("/blocked_areas")
def get_blocked_areas(threshold_pct: float = Query(default=OCCUPANCY_THRESHOLD_PCT, ge=1.0, le=100.0)):
    blocked = extract_blocked_nodes(latest_predictions, threshold_occupancy_pct=threshold_pct)
    return JSONResponse(
        content={
            "threshold_occupancy_pct": threshold_pct,
            "blocked_count": len(blocked),
            "blocked_nodes": [n.to_dict() for n in blocked],
        }
    )


@app.get("/route")
def get_route(
    start_lat: float = Query(...),
    start_lon: float = Query(...),
    end_lat: float = Query(...),
    end_lon: float = Query(...),
    threshold_occupancy_pct: float = Query(default=OCCUPANCY_THRESHOLD_PCT, ge=1.0, le=100.0),
    threshold_distance_m: float = Query(default=HAVERSINE_DANGER_RADIUS_M, ge=1.0, le=2000.0),
):
    blocked = extract_blocked_nodes(
        latest_predictions,
        threshold_occupancy_pct=threshold_occupancy_pct,
        danger_radius_m=threshold_distance_m,
    )
    try:
        res = router.compute_safe_route(
            start_lat=start_lat,
            start_lon=start_lon,
            end_lat=end_lat,
            end_lon=end_lon,
            blocked_nodes=blocked,
            threshold_distance_m=threshold_distance_m,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gagal menghitung rute OSRM: {exc}") from exc
    return JSONResponse(content=res)


if __name__ == "__main__":
    import uvicorn

    start_workers()
    uvicorn.run(app, host="0.0.0.0", port=8000)
