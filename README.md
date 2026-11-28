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
├── docs/
│   └── skripsi_bab3_bab4.md             # Ringkasan & spesifikasi teknis BAB III & IV skripsi
│
├── config/
│   └── paths.py                         # Konfigurasi terpusat: weights, video, ROI, GPS, & konstanta skripsi
│
├── src/
│   ├── models/
│   │   └── csrnet.py                    # Arsitektur jaringan CSRNet (PyTorch)
│   ├── routing/
│   │   └── osrm_router.py               # OSRM Dynamic Routing + Haversine Proximity Checking (<= 50 m)
│   ├── utils/
│   │   └── video_source.py              # Pengelola switch sumber video lokal, webcam, RTSP, & CCTV web
│   └── apps/
│       ├── full_architecture.py         # Pipeline Hybrid + Live Switcher + MJPEG Streaming + OSRM API/WS
│       ├── cctv_api.py                  # FastAPI CSRNet + Okupansi ROI + OSRM Route
│       └── video_api.py                 # FastAPI CSRNet Multi-Video
│
├── scripts/
│   ├── crop_video.py                    # Tool potong (crop) frame video (buang header Chrome/border)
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

## Dataset Training, Bobot Model (Jakarta), & Video Pengujian

Karena ukuran berkas dataset, bobot model, dan rekaman video cukup besar (serta dikecualikan dari repositori Git di `.gitignore`), seluruh aset tersebut disimpan di Google Drive dan dapat diunduh melalui tautan berikut:

| Aset | Deskripsi | Tautan Unduhan | Lokasi Penempatan Lokal |
| --- | --- | --- | --- |
| **Data Training & Bobot Model (Jakarta)** | Dataset kustom foto kerumunan/aksi demonstrasi Jakarta (beserta anotasi/ground truth) dan file bobot hasil pelatihan CSRNet (`csrnet_weights.pth`) | [Download di Google Drive](https://drive.google.com/drive/folders/1-4ONIoKu9C0SZM3KOxZtbL61uGAdUGC3?usp=sharing) | Bobot CSRNet ke `weights/csrnet/csrnet_weights.pth` |
| **Video Pengujian / Sample CCTV** | Rekaman video pengujian CCTV (seperti kawasan Patung Kuda / JPO Merdeka Barat, Jakarta) | [Download di Google Drive](https://drive.google.com/drive/folders/1rpd5uY4PxazzIvp7jTHvMay362jNWsIH?usp=drive_link) | `data/sample_videos/` |

### Informasi Data Training & Bobot CSRNet (Dataset Jakarta)

- **Sumber Data Pelatihan**:
  1. **Pre-training**: *ShanghaiTech Crowd Counting Dataset* (Part A untuk kerumunan padat & Part B untuk kerumunan sedang).
  2. **Fine-tuning (Data Jakarta)**: Dataset kustom foto aksi demonstrasi di Jakarta dengan anotasi titik kepala manual yang dikonversi menjadi *ground truth density map* menggunakan *Gaussian kernel*, serta augmentasi **9 patches + horizontal mirroring** (18 sampel per frame).
- **Ringkasan Performa Evaluasi Bobot**:
  - Uji *standalone* pada citra pengujian: **MAE `58,76`**, **RMSE `108,35`**.
  - Uji keseluruhan pada dataset demonstrasi Jakarta: **MAE `301,8`**, **RMSE `896,3`**.
- **Cara Penempatan Aset Setelah Diunduh**:
  1. Unduh bobot CSRNet dari [folder Data Training & Bobot Jakarta](https://drive.google.com/drive/folders/1-4ONIoKu9C0SZM3KOxZtbL61uGAdUGC3?usp=sharing), lalu simpan ke:
     ```text
     weights/csrnet/csrnet_weights.pth
     ```
     *(Path ini dikonfigurasi terpusat pada `CSRNET_WEIGHTS_PATH` di `config/paths.py`.)*
  2. Unduh video pengujian dari [folder Video Pengujian](https://drive.google.com/drive/folders/1rpd5uY4PxazzIvp7jTHvMay362jNWsIH?usp=drive_link), lalu letakkan di dalam folder:
     ```text
     data/sample_videos/
     ```
     Anda dapat langsung mengarahkannya lewat flag `--source "data/sample_videos/<nama_video>.mp4"` saat menjalankan `main.py`, atau mengubah `DEFAULT_SAMPLE_VIDEO_PATH` di `config/paths.py`.

## Cara Menjalankan

### 1. Full Architecture (CSRNet + YOLO26 + DeepSORT + Live Switcher & Streaming) — Rekomendasi
```powershell
# Lihat semua daftar preset video & live streaming
.\.venv\Scripts\python.exe main.py --list-sources

# Mode Visual (OpenCV) — tekan tombol 1-5 atau n/p untuk switch video/stream langsung!
.\.venv\Scripts\python.exe main.py --preset patung_kuda --loop --heatmap
.\.venv\Scripts\python.exe main.py --preset screen_recording --loop
.\.venv\Scripts\python.exe main.py --preset webcam
.\.venv\Scripts\python.exe main.py --source "rtsp://user:pass@ip:554/stream"

# Mode FastAPI + Live MJPEG Streaming + Web Switcher (buka http://localhost:8000/stream)
.\.venv\Scripts\python.exe main.py --mode api --port 8000
```

**Hotkeys Switch di Mode Visual OpenCV:**
- `1`: Video 1 — Patung Kuda (Cropped) | `2`: Video 2 — Screen Recording 175810 | `3`: Video 3 — Patung Kuda (Original)
- `4`: Live Webcam (0) | `5`: Live CCTV BaliTower Patung Kuda
- `n` / `p`: Next / Previous sumber | `h`: Heatmap | `t`: Trail | `r`: ROI | `Space`: Pause | `q`: Keluar

**Endpoint API, Live Streaming & WebSocket:**
- `GET /stream` — dashboard web live streaming + tombol switch video/streaming (1-klik)
- `GET /video_feed` — live MJPEG video stream beranotasi (`multipart/x-mixed-replace`)
- `GET /sources` — daftar semua preset & sumber aktif saat ini
- `POST /switch_source?preset=screen_recording` (atau `?source=rtsp://...`) — switch video/stream live tanpa restart
- `GET /health` — status server, GPU, sumber aktif, dan parameter ambang batas
- `GET /get_predictions` — estimasi $C_{\text{ROI}}$, $C_{\max}$, okupansi $P\%$, status jalan (`AMAN` / `TERPADATI_DEMO` / `KRITIS_TERBLOKIR`), YOLO, DeepSORT, & arah aliran massa (*crowd flow*)
- `GET /blocked_areas` — daftar node kamera dengan okupansi $\ge 50\%$ beserta koordinat GPS & radius $50\ \text{m}$
- `GET /route?start_lat=-6.193667&start_lon=106.823024&end_lat=-6.167737&end_lon=106.824040` — rute dinamis OSRM + validasi Haversine ($\le 50\ \text{m}$)
- `WS /ws/predictions` — stream real-time prediksi & node terblokir ke aplikasi mobile Flutter
- `GET /tracks/{location}` — daftar track ID aktif & lintasan DeepSORT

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
# Potong (crop) header Chrome / border video (mode interaktif pakai mouse)
.\.venv\Scripts\python.exe scripts/crop_video.py --input "data/sample_videos/Screen Recording 2026-11-28 175810.mp4"

# Atau potong cepat berdasarkan margin piksel (mis. buang 120px atas)
.\.venv\Scripts\python.exe scripts/crop_video.py --input "data/sample_videos/Screen Recording 2026-11-28 175810.mp4" --top 120

# Menggambar titik ROI baru
.\.venv\Scripts\python.exe scripts/create_roi.py

# Pengujian visual CSRNet + Heatmap
.\.venv\Scripts\python.exe scripts/test_csrnet_visual.py
```
