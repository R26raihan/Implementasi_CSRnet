from fastapi import FastAPI
from fastapi.responses import JSONResponse
import cv2
import torch
from torchvision import transforms
from model import CSRNet
from PIL import Image
import numpy as np
import threading
import time
import os

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "weights.pth")
SAMPLE_VIDEO_PATH = os.path.join(
    BASE_DIR,
    "test_video_sample",
    "JPO-Merdeka-Barat-507357_9 - Google Chrome 2025-02-20 16-44-13.mp4",
)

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
video_sources = {
    "DPR": SAMPLE_VIDEO_PATH,
    "Bundaran HI": SAMPLE_VIDEO_PATH,
    "Monas": SAMPLE_VIDEO_PATH,
    "Patung Kuda": SAMPLE_VIDEO_PATH,
    "Pospol Istana Negara": SAMPLE_VIDEO_PATH,
}

latest_predictions = {loc: {"predicted_count": 0} for loc in video_sources}

def capture_and_predict(location, video_path):
    global latest_predictions
    if not os.path.exists(video_path):
        print(f"Video untuk {location} tidak ditemukan di: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        try:
            ret, frame = cap.read()
            if not ret:
                # Ulangi video dari awal saat sudah selesai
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

# Jalankan thread untuk setiap video
for loc, path in video_sources.items():
    threading.Thread(target=capture_and_predict, args=(loc, path), daemon=True).start()

@app.get("/get_predictions")
def get_predictions():
    return JSONResponse(content=latest_predictions)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)