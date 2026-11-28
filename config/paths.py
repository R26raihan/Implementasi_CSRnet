"""
Centralized project paths, ROI configurations, GPS coordinates, and thesis parameters.
Single source of truth aligned with BAB III & BAB IV of the thesis (docs/skripsi_bab3_bab4.md).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Project Directories & Binary Assets
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Model weights directories & files
WEIGHTS_DIR: Path = PROJECT_ROOT / "weights"
CSRNET_WEIGHTS_DIR: Path = WEIGHTS_DIR / "csrnet"
YOLO_WEIGHTS_DIR: Path = WEIGHTS_DIR / "yolo"

CSRNET_WEIGHTS_PATH: Path = CSRNET_WEIGHTS_DIR / "csrnet_weights.pth"
DEFAULT_YOLO_WEIGHTS_PATH: Path = YOLO_WEIGHTS_DIR / "yolo26m.pt"

# Data & output directories
DATA_DIR: Path = PROJECT_ROOT / "data"
SAMPLE_VIDEOS_DIR: Path = DATA_DIR / "sample_videos"
DEFAULT_SAMPLE_VIDEO_PATH: Path = (
    SAMPLE_VIDEOS_DIR
    / "JPO-Merdeka-Barat-507357_9 - Google Chrome 2025-02-20 16-44-13_cropped.mp4"
)
SCREEN_RECORDING_VIDEO_PATH: Path = (
    SAMPLE_VIDEOS_DIR / "Screen Recording 2026-11-28 175810.mp4"
)
RAW_PATUNG_KUDA_VIDEO_PATH: Path = (
    SAMPLE_VIDEOS_DIR
    / "JPO-Merdeka-Barat-507357_9 - Google Chrome 2025-02-20 16-44-13.mp4"
)
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

# Browser drivers (optional fallback for Selenium live CCTV)
DRIVERS_DIR: Path = PROJECT_ROOT / "drivers"
CHROMEDRIVER_PATH: Path = DRIVERS_DIR / "chromedriver-win64" / "chromedriver.exe"

# ---------------------------------------------------------------------------
# Thesis Parameters (BAB III & BAB IV)
# ---------------------------------------------------------------------------
# Konstanta kalibrasi kebutuhan ruang per individu (Persamaan 3.1: C_max = A_ROI / alpha)
ALPHA_PX_PER_PERSON: float = 1200.0

# Ambang batas okupansi penutupan jalan & trigger detour OSRM (Bab 3.4 & 4.3)
OCCUPANCY_THRESHOLD_PCT: float = 50.0  # >= 50%: TERPADATI_DEMO (jalan tertutup, trigger OSRM detour)
CRITICAL_OCCUPANCY_PCT: float = 80.0   # >= 80%: KRITIS_TERBLOKIR (terkunci absolut)

# Radius bahaya validasi jarak rute terhadap node kamera terblokir via Haversine (Gambar 3.15)
HAVERSINE_DANGER_RADIUS_M: float = 50.0

# Endpoint OSRM Routing Engine (dapat diarahkan ke server OSRM lokal lewat env OSRM_BASE_URL)
OSRM_BASE_URL: str = os.getenv("OSRM_BASE_URL", "https://router.project-osrm.org").rstrip("/")

# ---------------------------------------------------------------------------
# Monitoring Locations, GPS Coordinates & ROI Polygons
# ---------------------------------------------------------------------------
DEFAULT_LOCATIONS: List[str] = [
    "Patung Kuda",
    "DPR",
    "Bundaran HI",
    "Monas",
    "Pospol Istana Negara",
]

# Koordinat geografis (latitude, longitude) setiap titik CCTV
CAMERA_LOCATIONS: Dict[str, Tuple[float, float]] = {
    "Patung Kuda": (-6.179948845136005, 106.82279130325084),
    "DPR": (-6.208850173927415, 106.79959567661034),
    "Bundaran HI": (-6.193667, 106.823024),
    "Monas": (-6.175392, 106.827153),
    "Pospol Istana Negara": (-6.167737356665106, 106.82403961997375),
}

# CCTV embed URLs (dipakai saat USE_SAMPLE_VIDEO=false)
CCTV_URLS: Dict[str, str] = {
    "DPR": "https://cctv.balitower.co.id/Bendungan-Hilir-003-700014_1/embed.html",
    "Bundaran HI": "https://cctv.balitower.co.id/Menteng-001-700123_5/embed.html",
    "Monas": "https://cctv.balitower.co.id/Monas-Barat-009-506632_2/embed.html",
    "Patung Kuda": "https://cctv.balitower.co.id/JPO-Merdeka-Barat-507357_9/embed.html",
    "Pospol Istana Negara": "https://cctv.balitower.co.id/Pospol-Merdeka-Utara-506818_1/embed.html",
}

# ROI polygon definitions (calibrated for 1080x720 frame resolution)
ROI_POLYGONS: Dict[str, Optional[np.ndarray]] = {
    "Patung Kuda": np.array(
        [
            [224, 675],
            [392, 383],
            [644, 377],
            [970, 671],
        ],
        dtype=np.int32,
    ),
    "DPR": np.array(
        [
            [7, 346],
            [1067, 375],
            [1070, 513],
            [5, 454],
        ],
        dtype=np.int32,
    ),
    "default": None,
}

# ---------------------------------------------------------------------------
# Video & Live Streaming Presets (Switchable di Visual Mode & API Mode)
# ---------------------------------------------------------------------------
SOURCE_PRESETS: Dict[str, Dict[str, object]] = {
    "patung_kuda": {
        "label": "Video 1: Patung Kuda (Cropped)",
        "type": "video",
        "source": str(DEFAULT_SAMPLE_VIDEO_PATH),
        "location": "Patung Kuda",
        "use_roi": True,
        "c_max": 421.0,
    },
    "screen_recording": {
        "label": "Video 2: Screen Recording 175810",
        "type": "video",
        "source": str(SCREEN_RECORDING_VIDEO_PATH),
        "location": "Patung Kuda",
        "use_roi": False,
        "c_max": 0.0,
    },
    "patung_kuda_raw": {
        "label": "Video 3: Patung Kuda (Original)",
        "type": "video",
        "source": str(RAW_PATUNG_KUDA_VIDEO_PATH),
        "location": "Patung Kuda",
        "use_roi": True,
        "c_max": 421.0,
    },
    "webcam": {
        "label": "Live Stream: Webcam (0)",
        "type": "webcam",
        "source": 0,
        "location": "Patung Kuda",
        "use_roi": False,
        "c_max": 0.0,
    },
    "cctv_patung_kuda": {
        "label": "Live CCTV: BaliTower Patung Kuda",
        "type": "cctv_web",
        "source": CCTV_URLS["Patung Kuda"],
        "location": "Patung Kuda",
        "use_roi": True,
        "c_max": 421.0,
    },
    "cctv_dpr": {
        "label": "Live CCTV: BaliTower DPR",
        "type": "cctv_web",
        "source": CCTV_URLS["DPR"],
        "location": "DPR",
        "use_roi": True,
        "c_max": 0.0,
    },
    "cctv_bundaran_hi": {
        "label": "Live CCTV: BaliTower Bundaran HI",
        "type": "cctv_web",
        "source": CCTV_URLS["Bundaran HI"],
        "location": "Bundaran HI",
        "use_roi": False,
        "c_max": 0.0,
    },
    "cctv_monas": {
        "label": "Live CCTV: BaliTower Monas",
        "type": "cctv_web",
        "source": CCTV_URLS["Monas"],
        "location": "Monas",
        "use_roi": False,
        "c_max": 0.0,
    },
    "cctv_istana": {
        "label": "Live CCTV: BaliTower Pospol Istana",
        "type": "cctv_web",
        "source": CCTV_URLS["Pospol Istana Negara"],
        "location": "Pospol Istana Negara",
        "use_roi": False,
        "c_max": 0.0,
    },
}

DEFAULT_PRESET_ORDER: List[str] = [
    "patung_kuda",
    "screen_recording",
    "patung_kuda_raw",
    "webcam",
    "cctv_patung_kuda",
]
