from fastapi import FastAPI
from fastapi.responses import JSONResponse
import cv2
import torch
from torchvision import transforms
from model import CSRNet
from PIL import Image
import numpy as np
from selenium import webdriver
import time
import threading
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "weights.pth")
SAMPLE_VIDEO_PATH = os.path.join(
    BASE_DIR,
    "test_video_sample",
    "JPO-Merdeka-Barat-507357_9 - Google Chrome 2025-02-20 16-44-13.mp4",
)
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
    logging.info("Model CSRNet berhasil dimuat.")
except Exception as e:
    logging.error(f"Gagal memuat model: {e}")
    exit(1)

model_lock = threading.Lock()

# Daftar URL CCTV (dipakai saat USE_SAMPLE_VIDEO=false)
cctv_urls = {
    "DPR": "https://cctv.balitower.co.id/Bendungan-Hilir-003-700014_1/embed.html",
    "Bundaran HI": "https://cctv.balitower.co.id/Menteng-001-700123_5/embed.html",
    "Monas": "https://cctv.balitower.co.id/Monas-Barat-009-506632_2/embed.html",
    "Patung Kuda": "https://cctv.balitower.co.id/JPO-Merdeka-Barat-507357_9/embed.html",
    "Pospol Istana Negara": "https://cctv.balitower.co.id/Pospol-Merdeka-Utara-506818_1/embed.html",
}

# Sumber video sample lokal (dipakai saat USE_SAMPLE_VIDEO=true)
sample_videos = {location: SAMPLE_VIDEO_PATH for location in cctv_urls.keys()}

# Definisi ROI untuk Patung Kuda dan DPR
roi_polygons = {
    "Patung Kuda": np.array([
        [224, 675],
        [392, 383],
        [644, 377],
        [970, 671]
    ], dtype=np.int32),
    "DPR": np.array([
        [7, 346],
        [1067, 375],
        [1070, 513],
        [5, 454]
    ], dtype=np.int32),
    # Default ROI untuk lokasi lain (full frame)
    "default": None
}

# Variabel global untuk menyimpan hasil prediksi terbaru
latest_predictions = {location: {"predicted_count": 0} for location in cctv_urls.keys()}

# Tentukan ukuran frame
new_width = 1080
new_height = 720

def predict_frame(location, frame):
    frame = cv2.resize(frame, (new_width, new_height))

    # Terapkan ROI jika ada
    roi_frame = frame
    roi_polygon = roi_polygons.get(location, roi_polygons["default"])
    if roi_polygon is not None:
        mask = np.zeros_like(frame[:, :, 0])  # Mask hitam
        cv2.fillPoly(mask, [roi_polygon], 255)  # Isi poligon dengan putih
        roi_frame = cv2.bitwise_and(frame, frame, mask=mask)

    # Convert ke PIL Image
    img = Image.fromarray(cv2.cvtColor(roi_frame, cv2.COLOR_BGR2RGB))
    img_tensor = transform(img).unsqueeze(0).to(device)

    # Prediksi
    with model_lock, torch.no_grad():
        output = model(img_tensor)
    return int(output.detach().cpu().sum().numpy())

def capture_from_video_and_predict(location, video_path):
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
                # Ulangi video dari awal saat selesai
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

def capture_and_predict(location, url):
    global latest_predictions
    driver = None
    try:
        driver = webdriver.Chrome()
        driver.get(url)
        logging.info(f"Berhasil membuka URL CCTV untuk {location}")
        time.sleep(5)  # Tunggu video dimuat

        while True:
            try:
                # Ambil screenshot
                screenshot_path = f'screenshot_{location}.png'
                if not driver.save_screenshot(screenshot_path):
                    logging.error(f"Gagal mengambil screenshot untuk {location}")
                    break

                # Baca screenshot
                frame = cv2.imread(screenshot_path)
                if frame is None:
                    logging.error(f"Tidak dapat membaca frame untuk {location}")
                    break

                predicted_count = predict_frame(location, frame)

                # Simpan hasil prediksi
                latest_predictions[location] = {"predicted_count": predicted_count}
                logging.info(f"{location} Predicted Count: {predicted_count}")

                time.sleep(10)  # Tunggu sebelum screenshot berikutnya

            except Exception as e:
                logging.error(f"Error in {location}: {e}")
                break

    except Exception as e:
        logging.error(f"Gagal menginisialisasi driver untuk {location}: {e}")

    finally:
        if driver is not None:
            driver.quit()
        # Hapus file screenshot
        screenshot_path = f'screenshot_{location}.png'
        if os.path.exists(screenshot_path):
            os.remove(screenshot_path)

# Jalankan thread untuk setiap lokasi
if USE_SAMPLE_VIDEO:
    for location, video_path in sample_videos.items():
        threading.Thread(target=capture_from_video_and_predict, args=(location, video_path), daemon=True).start()
else:
    for location, url in cctv_urls.items():
        threading.Thread(target=capture_and_predict, args=(location, url), daemon=True).start()

@app.get("/get_predictions")
def get_predictions():
    return JSONResponse(content=latest_predictions)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)