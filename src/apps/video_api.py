"""
Standalone Multi-Video CSRNet FastAPI Server.
Jalankan:
    python -m src.apps.video_api
"""

from __future__ import annotations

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
from PIL import Image
import torch
from torchvision import transforms

from config.paths import (
    CSRNET_WEIGHTS_PATH,
    DEFAULT_LOCATIONS,
    DEFAULT_SAMPLE_VIDEO_PATH,
)
from src.models.csrnet import CSRNet

app = FastAPI(title="CSRNet Multi-Video Crowd Counting API")

WEIGHTS_PATH = str(CSRNET_WEIGHTS_PATH)
SAMPLE_VIDEO_PATH = str(DEFAULT_SAMPLE_VIDEO_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

model = CSRNet(load_weights=True).to(device)
checkpoint = torch.load(WEIGHTS_PATH, map_location=device)
model.load_state_dict(checkpoint)
model.eval()
model_lock = threading.Lock()

# Video input diarahkan ke video sample lokal
video_sources = {loc: SAMPLE_VIDEO_PATH for loc in DEFAULT_LOCATIONS}
latest_predictions = {loc: {"predicted_count": 0} for loc in video_sources}


def capture_and_predict(location: str, video_path: str) -> None:
    global latest_predictions
    if not os.path.exists(video_path):
        print(f"Video untuk {location} tidak ditemukan di: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        try:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            frame = cv2.resize(frame, (1080, 720))
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img_tensor = transform(img).unsqueeze(0).to(device)

            with model_lock, torch.no_grad():
                output = model(img_tensor)
            predicted_count = int(output.detach().cpu().sum().numpy())

            latest_predictions[location] = {"predicted_count": predicted_count}
            print(f"{location} - Predicted Count: {predicted_count}")
            time.sleep(5)
        except Exception as e:
            print(f"Error at {location}: {e}")
            break
    cap.release()


def start_workers() -> None:
    for loc, path in video_sources.items():
        threading.Thread(target=capture_and_predict, args=(loc, path), daemon=True).start()


@app.get("/get_predictions")
def get_predictions():
    return JSONResponse(content=latest_predictions)


if __name__ == "__main__":
    import uvicorn

    start_workers()
    uvicorn.run(app, host="0.0.0.0", port=8000)
