"""
Centralized project paths and ROI configurations.
Single source of truth for model weights, sample datasets, outputs, and drivers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Root directory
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
    / "JPO-Merdeka-Barat-507357_9 - Google Chrome 2025-02-20 16-44-13.mp4"
)
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

# Browser drivers (optional fallback for Selenium live CCTV)
DRIVERS_DIR: Path = PROJECT_ROOT / "drivers"
CHROMEDRIVER_PATH: Path = DRIVERS_DIR / "chromedriver-win64" / "chromedriver.exe"

# Default monitoring locations
DEFAULT_LOCATIONS: List[str] = [
    "Patung Kuda",
    "DPR",
    "Bundaran HI",
    "Monas",
    "Pospol Istana Negara",
]

# CCTV embed URLs (used when USE_SAMPLE_VIDEO=false)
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
