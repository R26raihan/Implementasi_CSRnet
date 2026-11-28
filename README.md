# Implementasi CSRNet & Hybrid Crowd Monitoring

Sistem pemantauan kepadatan kerumunan (*crowd counting*) dan pelacakan orang (*multi-object person tracking*) berbasis **YOLO26 + DeepSORT + CSRNet** dengan *Hybrid Fusion Engine* serta REST API **FastAPI**.

## Struktur Proyek

```text
Implementasi_CSRnet/
├── main.py                              # Entrypoint utama (Visual OpenCV & FastAPI Hybrid)
├── requirements.txt                     # Dependensi Python
├── README.md                            # Dokumentasi proyek
├── .gitignore
│
├── config/
│   └── paths.py                         # Konfigurasi terpusat: path weights, video, ROI, & URL CCTV
│
├── src/
│   ├── models/
│   │   └── csrnet.py                    # Arsitektur jaringan CSRNet (PyTorch)
│   └── apps/
│       ├── full_architecture.py         # Pipeline Hybrid: YOLO26 + DeepSORT + CSRNet + FastAPI
│       ├── cctv_api.py                  # FastAPI CSRNet (Sample Video / Live CCTV Selenium)
│       └── video_api.py                 # FastAPI CSRNet Multi-Video
│
├── scripts/
│   ├── create_roi.py                    # Tool interaktif menggambar poligon ROI
│   └── test_csrnet_visual.py            # Pengujian visual CSRNet + heatmap OpenCV
│
├── weights/                             # Seluruh model weights terstruktur per arsitektur
│   ├── README.md
│   ├── csrnet/
│   │   └── csrnet_weights.pth
│   └── yolo/
│       └── yolo26m.pt
│
├── data/
│   └── sample_videos/                   # Video sample lokal untuk pengujian
│
├── drivers/
│   └── chromedriver-win64/              # ChromeDriver (opsional untuk mode Selenium manual)
│
└── outputs/                             # Folder default hasil rekaman/output inferensi
```

## Instalasi Environment

```powershell
# 1. Buat virtual environment (Python 3.11)
python -m venv .venv

# 2. Pasang PyTorch dengan CUDA 12.8 (untuk GPU NVIDIA RTX)
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Pasang seluruh dependensi proyek
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Cara Menjalankan

### 1. Full Architecture (YOLO26 + DeepSORT + CSRNet) — Rekomendasi
```powershell
# Mode Visual (OpenCV)
.\.venv\Scripts\python.exe main.py

# Mode Visual tanpa ROI dengan video tertentu + rekam output
.\.venv\Scripts\python.exe main.py --source "data/sample_videos/Screen Recording 2026-11-28 175810.mp4" --no-roi --save-output outputs/output_tracking.mp4

# Mode FastAPI Server (port 8000)
.\.venv\Scripts\python.exe main.py --mode api --port 8000
```

### 2. Server API Standalone CSRNet
```powershell
# Mode Sample Video (default)
.\.venv\Scripts\python.exe -m src.apps.cctv_api

# Mode Live CCTV (Selenium)
$env:USE_SAMPLE_VIDEO="false"; .\.venv\Scripts\python.exe -m src.apps.cctv_api

# Multi-Video CSRNet API
.\.venv\Scripts\python.exe -m src.apps.video_api
```

### 3. Utilitas & Pengujian Visual
```powershell
# Menggambar titik ROI baru
.\.venv\Scripts\python.exe scripts/create_roi.py

# Pengujian visual CSRNet + Heatmap
.\.venv\Scripts\python.exe scripts/test_csrnet_visual.py
```
