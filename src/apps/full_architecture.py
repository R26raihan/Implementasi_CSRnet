"""
Full Architecture: Hybrid Crowd Monitoring & Person Tracking
============================================================
Menggabungkan 3 komponen utama untuk pemantauan kerumunan CCTV:
1. YOLO26 (Ultralytics)  : Deteksi objek orang (person detection) berakurasi tinggi (mendukung juga YOLO11/YOLOv8).
2. DeepSORT              : Multi-Object Tracking (MOT) untuk melacak ID unik & lintasan setiap orang.
3. CSRNet                : Estimasi kepadatan massa (crowd density map) untuk kondisi padat/oklusi tinggi.
4. Hybrid Fusion Engine  : Menggabungkan hasil deteksi/tracking dengan estimasi densitas CSRNet secara adaptif.

Cara menjalankan:
- Mode Visual (Desktop OpenCV):
    python main.py
    python main.py --source "data/sample_videos/Screen Recording 2026-11-28 175810.mp4" --no-roi
    python main.py --model weights/yolo/yolo26m.pt --save-output outputs/output_tracking.mp4

- Mode API (FastAPI Server):
    python main.py --mode api --port 8000
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

# Pastikan root proyek ada di sys.path saat dijalankan langsung sebagai skrip
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from ultralytics import YOLO

from config.paths import (
    ALPHA_PX_PER_PERSON,
    CAMERA_LOCATIONS,
    CRITICAL_OCCUPANCY_PCT,
    CSRNET_WEIGHTS_PATH as _CSRNET_WEIGHTS_PATH,
    DEFAULT_LOCATIONS,
    DEFAULT_PRESET_ORDER,
    DEFAULT_SAMPLE_VIDEO_PATH as _DEFAULT_VIDEO_PATH,
    DEFAULT_YOLO_WEIGHTS_PATH as _DEFAULT_YOLO_MODEL,
    HAVERSINE_DANGER_RADIUS_M,
    OCCUPANCY_THRESHOLD_PCT,
    OSRM_BASE_URL,
    PROJECT_ROOT,
    ROI_POLYGONS,
    SOURCE_PRESETS,
    YOLO_WEIGHTS_DIR,
)
from src.models.csrnet import CSRNet
from src.routing.osrm_router import (
    OSRMDynamicRouter,
    extract_blocked_nodes,
)
from src.utils.video_source import (
    SourceSpec,
    VideoSourceManager,
    list_available_presets,
    resolve_source_spec,
)

# ---------------------------------------------------------------------------
# Logging & Paths
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("FullArchitecture")

BASE_DIR = str(PROJECT_ROOT)
CSRNET_WEIGHTS_PATH = str(_CSRNET_WEIGHTS_PATH)
DEFAULT_YOLO_MODEL = str(_DEFAULT_YOLO_MODEL)
DEFAULT_VIDEO_PATH = str(_DEFAULT_VIDEO_PATH)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class ArchitectureConfig:
    yolo_model_path: str = DEFAULT_YOLO_MODEL
    csrnet_weights_path: str = CSRNET_WEIGHTS_PATH
    frame_width: int = 1080
    frame_height: int = 720
    yolo_conf: float = 0.35
    yolo_iou: float = 0.45
    yolo_imgsz: int = 640
    # DeepSORT parameters (Bab 3.4.1: tahan occlusion hingga 30 frame)
    deepsort_max_age: int = 30
    deepsort_n_init: int = 3
    deepsort_max_cosine_distance: float = 0.35
    deepsort_nn_budget: int = 100
    deepsort_embedder: str = "mobilenet"
    # CSRNet, ROI Capacity & Road Passability parameters (Bab 3.4 & Bab 4.3)
    enable_csrnet: bool = True
    csrnet_interval: int = 3
    alpha_px_per_person: float = ALPHA_PX_PER_PERSON
    occupancy_threshold_pct: float = OCCUPANCY_THRESHOLD_PCT
    critical_occupancy_pct: float = CRITICAL_OCCUPANCY_PCT
    c_max_override: float = 0.0
    medium_density_threshold: int = 25
    high_density_threshold: int = 60
    very_high_density_threshold: int = 120
    # OSRM Routing parameters (Bab 3.4.3 & 3.4.5)
    osrm_base_url: str = OSRM_BASE_URL
    haversine_danger_radius_m: float = HAVERSINE_DANGER_RADIUS_M
    # Visualization
    trail_length: int = 30
    show_heatmap: bool = False
    show_trails: bool = True


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def point_in_roi(point: Tuple[float, float], roi_polygon: Optional[np.ndarray]) -> bool:
    if roi_polygon is None:
        return True
    return cv2.pointPolygonTest(roi_polygon, point, False) >= 0


def build_roi_mask(frame_shape: Tuple[int, ...], roi_polygon: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if roi_polygon is None:
        return None
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [roi_polygon], 255)
    return mask


def apply_roi_mask(frame: np.ndarray, roi_polygon: Optional[np.ndarray]) -> np.ndarray:
    mask = build_roi_mask(frame.shape, roi_polygon)
    if mask is None:
        return frame
    return cv2.bitwise_and(frame, frame, mask=mask)


def compute_roi_occupancy(
    frame_shape: Tuple[int, ...],
    roi_polygon: Optional[np.ndarray],
    crowd_count: float,
    alpha_px_per_person: float = ALPHA_PX_PER_PERSON,
    threshold_pct: float = OCCUPANCY_THRESHOLD_PCT,
    critical_pct: float = CRITICAL_OCCUPANCY_PCT,
    c_max_override: float = 0.0,
) -> Dict[str, Any]:
    """
    Menghitung metrik kapasitas & okupansi jalan sesuai Persamaan (3.1), (3.2),
    Gambar 3.8, dan Bab 4.3:
        C_max = A_ROI / alpha
        P     = min(100%, (C_ROI / C_max) * 100%)
    """
    mask = build_roi_mask(frame_shape, roi_polygon)
    roi_area_px = int(cv2.countNonZero(mask)) if mask is not None else int(frame_shape[0] * frame_shape[1])

    if c_max_override > 0:
        c_max = float(c_max_override)
    else:
        c_max = max(1.0, roi_area_px / max(1.0, float(alpha_px_per_person)))

    min_closure_count = int(math.ceil((threshold_pct / 100.0) * c_max))
    occupancy_pct = min(100.0, max(0.0, (float(crowd_count) / c_max) * 100.0))

    if occupancy_pct >= critical_pct:
        road_status = "KRITIS_TERBLOKIR"
        is_blocked = True
        osrm_action = "DETOUR_EXCLUDE_NODE"
    elif occupancy_pct >= threshold_pct:
        road_status = "TERPADATI_DEMO"
        is_blocked = True
        osrm_action = "DETOUR_EXCLUDE_NODE"
    else:
        road_status = "AMAN"
        is_blocked = False
        osrm_action = "RUTE_STANDAR"

    return {
        "roi_area_px": roi_area_px,
        "alpha_px_per_person": float(alpha_px_per_person),
        "c_max": round(c_max, 1),
        "min_closure_count": min_closure_count,
        "occupancy_pct": round(occupancy_pct, 2),
        "road_status": road_status,
        "is_blocked": is_blocked,
        "osrm_action": osrm_action,
    }


def track_color(track_id: str) -> Tuple[int, int, int]:
    """Generate warna konsisten & kontras untuk setiap ID tracking."""
    seed = abs(hash(str(track_id))) % (2**32)
    rng = np.random.default_rng(seed)
    b, g, r = rng.integers(70, 255, size=3)
    return int(b), int(g), int(r)


# ---------------------------------------------------------------------------
# 1. YOLO Person Detector
# ---------------------------------------------------------------------------
class YOLOPersonDetector:
    """Detektor khusus kelas 'person' (COCO class 0) menggunakan Ultralytics YOLO."""

    PERSON_CLASS_ID = 0

    def __init__(self, config: ArchitectureConfig, device: torch.device):
        self.config = config
        self.device = device
        self.use_half = device.type == "cuda"

        model_source = config.yolo_model_path
        if not os.path.exists(model_source):
            candidate_in_weights = YOLO_WEIGHTS_DIR / os.path.basename(model_source)
            if candidate_in_weights.exists():
                model_source = str(candidate_in_weights)
            else:
                # Jika belum ada di weights/yolo/, Ultralytics otomatis mengunduh berdasarkan nama file
                model_source = os.path.basename(model_source)

        logger.info("Memuat model YOLO: %s (device=%s)", model_source, device)
        self.model = YOLO(model_source)
        self.model.to(str(device))
        self.lock = threading.Lock()
        logger.info("Model YOLO berhasil dimuat.")

    def detect(
        self,
        frame: np.ndarray,
        roi_polygon: Optional[np.ndarray] = None,
    ) -> List[Tuple[List[float], float, str]]:
        """
        Mengembalikan daftar deteksi dalam format DeepSORT:
        [([left, top, width, height], confidence, "person"), ...]
        """
        with self.lock:
            results = self.model.predict(
                source=frame,
                classes=[self.PERSON_CLASS_ID],
                conf=self.config.yolo_conf,
                iou=self.config.yolo_iou,
                imgsz=self.config.yolo_imgsz,
                device=0 if self.device.type == "cuda" else "cpu",
                half=self.use_half,
                verbose=False,
            )

        detections: List[Tuple[List[float], float, str]] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_list = boxes.xyxy.detach().cpu().numpy()
        conf_list = boxes.conf.detach().cpu().numpy()

        for (x1, y1, x2, y2), conf in zip(xyxy_list, conf_list):
            w = float(x2 - x1)
            h = float(y2 - y1)
            if w <= 2.0 or h <= 2.0:
                continue

            # Gunakan titik kaki (bottom-center) untuk mengecek apakah orang berada di dalam ROI
            footpoint = (float((x1 + x2) / 2.0), float(y2))
            if not point_in_roi(footpoint, roi_polygon):
                continue

            detections.append(([float(x1), float(y1), w, h], float(conf), "person"))

        return detections


# ---------------------------------------------------------------------------
# 2. DeepSORT Person Tracker
# ---------------------------------------------------------------------------
class DeepSORTPersonTracker:
    """Multi-Object Tracker untuk person menggunakan DeepSORT + appearance embedder."""

    def __init__(self, config: ArchitectureConfig, device: torch.device):
        self.config = config
        use_cuda = device.type == "cuda"
        logger.info(
            "Inisialisasi DeepSORT (embedder=%s, gpu=%s)",
            config.deepsort_embedder,
            use_cuda,
        )
        self.tracker = DeepSort(
            max_age=config.deepsort_max_age,
            n_init=config.deepsort_n_init,
            max_cosine_distance=config.deepsort_max_cosine_distance,
            nn_budget=config.deepsort_nn_budget,
            embedder=config.deepsort_embedder,
            half=use_cuda,
            bgr=True,
            embedder_gpu=use_cuda,
        )
        self.unique_ids: set[str] = set()
        self.track_history: Dict[str, deque[Tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=config.trail_length)
        )
        self.dwell_frames: Dict[str, int] = defaultdict(int)

    def reset(self) -> None:
        self.tracker.delete_all_tracks()
        self.unique_ids.clear()
        self.track_history.clear()
        self.dwell_frames.clear()

    def update(
        self,
        detections: List[Tuple[List[float], float, str]],
        frame: np.ndarray,
    ) -> List[Dict[str, Any]]:
        tracks = self.tracker.update_tracks(detections, frame=frame)
        active_tracks: List[Dict[str, Any]] = []

        for track in tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue

            track_id = str(track.track_id)
            x1, y1, x2, y2 = track.to_ltrb()
            x1_i, y1_i, x2_i, y2_i = int(x1), int(y1), int(x2), int(y2)
            cx = int((x1_i + x2_i) / 2)
            cy = y2_i

            self.unique_ids.add(track_id)
            self.track_history[track_id].append((cx, cy))
            self.dwell_frames[track_id] += 1

            conf = track.get_det_conf()
            active_tracks.append(
                {
                    "track_id": track_id,
                    "bbox": [x1_i, y1_i, x2_i, y2_i],
                    "footpoint": [cx, cy],
                    "confidence": round(float(conf), 3) if conf is not None else None,
                    "dwell_frames": self.dwell_frames[track_id],
                }
            )

        return active_tracks

    def compute_crowd_flow(self, active_tracks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analisis aliran massa directional (Bab 3.4.1 & 3.4.4 Cabang Bawah):
        menghitung vektor perpindahan rata-rata (dx, dy) dari lintasan track aktif.
        """
        dxs: List[float] = []
        dys: List[float] = []
        for trk in active_tracks:
            pts = self.track_history.get(trk["track_id"])
            if pts and len(pts) >= 3:
                dxs.append(float(pts[-1][0] - pts[0][0]) / len(pts))
                dys.append(float(pts[-1][1] - pts[0][1]) / len(pts))

        if not dxs:
            return {"dx": 0.0, "dy": 0.0, "speed_px": 0.0, "direction": "Statis"}

        mean_dx = float(np.mean(dxs))
        mean_dy = float(np.mean(dys))
        speed = float(math.hypot(mean_dx, mean_dy))

        if speed < 0.6:
            direction = "Statis"
        elif abs(mean_dx) >= abs(mean_dy):
            direction = "Kanan (Timur)" if mean_dx > 0 else "Kiri (Barat)"
        else:
            direction = "Bawah (Selatan)" if mean_dy > 0 else "Atas (Utara)"

        return {
            "dx": round(mean_dx, 2),
            "dy": round(mean_dy, 2),
            "speed_px": round(speed, 2),
            "direction": direction,
        }


# ---------------------------------------------------------------------------
# 3. CSRNet Crowd Density Estimator
# ---------------------------------------------------------------------------
class CSRNetDensityEstimator:
    """Estimasi jumlah massa & density map menggunakan model CSRNet."""

    def __init__(self, weights_path: str, device: torch.device):
        self.device = device
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Bobot CSRNet tidak ditemukan: {weights_path}")

        logger.info("Memuat model CSRNet: %s (device=%s)", weights_path, device)
        self.model = CSRNet(load_weights=True).to(device)
        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
        self.model.load_state_dict(checkpoint)
        self.model.eval()
        self.lock = threading.Lock()
        logger.info("Model CSRNet berhasil dimuat.")

    def estimate(
        self,
        frame: np.ndarray,
        roi_polygon: Optional[np.ndarray] = None,
    ) -> Tuple[float, np.ndarray]:
        roi_mask = build_roi_mask(frame.shape, roi_polygon)
        roi_frame = cv2.bitwise_and(frame, frame, mask=roi_mask) if roi_mask is not None else frame
        img = Image.fromarray(cv2.cvtColor(roi_frame, cv2.COLOR_BGR2RGB))
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)

        with self.lock, torch.no_grad():
            output = self.model(img_tensor)

        density_map = output.detach().cpu().squeeze().numpy()
        if roi_mask is not None:
            # Sesuai Gambar 3.8: sesuaikan resolusi mask biner dengan density map, lalu jumlahkan piksel ROI
            mask_resized = cv2.resize(
                roi_mask,
                (density_map.shape[1], density_map.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            roi_sum = float(density_map[mask_resized > 0].sum())
        else:
            roi_sum = float(density_map.sum())

        count = round(max(0.0, roi_sum), 1)
        return count, density_map

    @staticmethod
    def build_heatmap_overlay(
        frame: np.ndarray,
        density_map: Optional[np.ndarray],
        roi_polygon: Optional[np.ndarray] = None,
        alpha: float = 0.45,
    ) -> np.ndarray:
        if density_map is None:
            return frame

        d_min = float(density_map.min())
        d_max = float(density_map.max())
        norm = (density_map - d_min) / (d_max - d_min + 1e-5)
        heat_u8 = (norm * 255).astype(np.uint8)
        heat_resized = cv2.resize(
            heat_u8,
            (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_CUBIC,
        )
        heat_color = cv2.applyColorMap(heat_resized, cv2.COLORMAP_JET)
        heat_color = cv2.GaussianBlur(heat_color, (15, 15), 0)

        if roi_polygon is not None:
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [roi_polygon], 255)
            blended = cv2.addWeighted(frame, 1.0 - alpha, heat_color, alpha, 0)
            result = frame.copy()
            result[mask > 0] = blended[mask > 0]
            return result

        return cv2.addWeighted(frame, 1.0 - alpha, heat_color, alpha, 0)


# ---------------------------------------------------------------------------
# 4. Hybrid Fusion Engine
# ---------------------------------------------------------------------------
class HybridCrowdFusion:
    """
    Strategi adaptif penggabungan YOLO+DeepSORT dan CSRNet:
    - Kerumunan rendah   : prioritaskan YOLO + DeepSORT (presisi tinggi untuk individu).
    - Kerumunan sedang   : rata-rata berbobot YOLO dan CSRNet.
    - Kerumunan padat    : prioritaskan CSRNet karena detektor bounding-box terpengaruh oklusi.
    """

    def __init__(self, config: ArchitectureConfig):
        self.config = config

    def fuse(
        self,
        yolo_count: int,
        active_tracks_count: int,
        csrnet_count: Optional[float],
    ) -> Dict[str, Any]:
        det_track_count = max(yolo_count, active_tracks_count)

        if csrnet_count is None:
            final_count = det_track_count
            strategy = "YOLO + DeepSORT Only"
        elif (
            csrnet_count >= self.config.high_density_threshold
            or (
                csrnet_count >= self.config.medium_density_threshold
                and csrnet_count > max(1, yolo_count) * 1.6
            )
        ):
            final_count = int(round(csrnet_count))
            strategy = "CSRNet Dominant (High Density / Occlusion)"
        elif (
            det_track_count >= self.config.medium_density_threshold
            or csrnet_count >= self.config.medium_density_threshold
        ):
            final_count = int(round(0.5 * det_track_count + 0.5 * csrnet_count))
            strategy = "Hybrid Weighted Fusion (YOLO+DeepSORT + CSRNet)"
        else:
            final_count = det_track_count
            strategy = "YOLO + DeepSORT Dominant (Low Density)"

        if final_count < self.config.medium_density_threshold:
            crowd_level = "Rendah"
        elif final_count < self.config.high_density_threshold:
            crowd_level = "Sedang"
        elif final_count < self.config.very_high_density_threshold:
            crowd_level = "Tinggi"
        else:
            crowd_level = "Sangat Padat"

        return {
            "predicted_count": final_count,
            "hybrid_strategy": strategy,
            "crowd_level": crowd_level,
        }


# ---------------------------------------------------------------------------
# 5. Full Architecture Pipeline
# ---------------------------------------------------------------------------
@dataclass
class FrameAnalysisResult:
    location: str
    frame_index: int
    yolo_person_count: int
    deepsort_active_tracks: int
    deepsort_unique_ids: int
    csrnet_count: Optional[float]
    predicted_count: int
    roi_area_px: int
    c_max: float
    min_closure_count: int
    occupancy_pct: float
    road_status: str
    is_blocked: bool
    osrm_action: str
    crowd_flow: Dict[str, Any]
    hybrid_strategy: str
    crowd_level: str
    fps: float
    tracks: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self, include_tracks: bool = False) -> Dict[str, Any]:
        gps = CAMERA_LOCATIONS.get(self.location)
        payload: Dict[str, Any] = {
            "location": self.location,
            "frame_index": self.frame_index,
            "predicted_count": self.predicted_count,
            "csrnet_count": self.csrnet_count,
            "roi_area_px": self.roi_area_px,
            "c_max": self.c_max,
            "min_closure_count": self.min_closure_count,
            "occupancy_pct": self.occupancy_pct,
            "road_status": self.road_status,
            "is_blocked": self.is_blocked,
            "osrm_action": self.osrm_action,
            "yolo_person_count": self.yolo_person_count,
            "deepsort_active_tracks": self.deepsort_active_tracks,
            "deepsort_unique_ids": self.deepsort_unique_ids,
            "crowd_flow": self.crowd_flow,
            "hybrid_strategy": self.hybrid_strategy,
            "crowd_level": self.crowd_level,
            "gps": {"latitude": gps[0], "longitude": gps[1]} if gps else None,
            "fps": round(self.fps, 2),
        }
        if include_tracks:
            payload["tracks"] = self.tracks
        return payload


class FullArchitecturePipeline:
    """Pipeline lengkap: Resize -> ROI -> (CSRNet || YOLO+DeepSORT) -> Okupansi ROI -> OSRM Trigger."""

    def __init__(
        self,
        config: ArchitectureConfig,
        detector: Optional[YOLOPersonDetector] = None,
        csrnet: Optional[CSRNetDensityEstimator] = None,
        device: Optional[torch.device] = None,
    ):
        self.config = config
        self.device = device or get_device()
        self.detector = detector or YOLOPersonDetector(config, self.device)
        self.tracker = DeepSORTPersonTracker(config, self.device)
        self.csrnet = csrnet
        if self.csrnet is None and config.enable_csrnet:
            self.csrnet = CSRNetDensityEstimator(config.csrnet_weights_path, self.device)
        self.fusion = HybridCrowdFusion(config)

        self.frame_index = 0
        self.last_csrnet_count: Optional[float] = None
        self.last_density_map: Optional[np.ndarray] = None
        self._fps_ema: float = 0.0

    def reset_state(self) -> None:
        """Reset state tracker DeepSORT dan cache CSRNet saat berpindah video/stream."""
        self.tracker.reset()
        self.frame_index = 0
        self.last_csrnet_count = None
        self.last_density_map = None
        self._fps_ema = 0.0

    def process_frame(
        self,
        raw_frame: np.ndarray,
        location: str = "Patung Kuda",
        roi_polygon: Optional[np.ndarray] = None,
        render: bool = True,
        show_heatmap: Optional[bool] = None,
        show_trails: Optional[bool] = None,
        source_label: str = "",
    ) -> Tuple[FrameAnalysisResult, Optional[np.ndarray]]:
        t0 = time.perf_counter()
        self.frame_index += 1

        frame = cv2.resize(
            raw_frame,
            (self.config.frame_width, self.config.frame_height),
        )

        # 1. Deteksi person dengan YOLO (di dalam ROI jika aktif)
        detections = self.detector.detect(frame, roi_polygon=roi_polygon)
        yolo_count = len(detections)

        # 2. Tracking person & analisis aliran massa (Cabang Bawah - DeepSORT)
        active_tracks = self.tracker.update(detections, frame)
        active_tracks_count = len(active_tracks)
        unique_ids_count = len(self.tracker.unique_ids)
        crowd_flow = self.tracker.compute_crowd_flow(active_tracks)

        # 3. Estimasi kepadatan massa (Cabang Atas - CSRNet)
        if self.csrnet is not None and (
            self.last_csrnet_count is None
            or self.frame_index % max(1, self.config.csrnet_interval) == 0
        ):
            self.last_csrnet_count, self.last_density_map = self.csrnet.estimate(
                frame,
                roi_polygon=roi_polygon,
            )

        # 4. Hybrid Fusion + Kalkulasi Okupansi ROI & Road Passability (Persamaan 3.1 & 3.2)
        fused = self.fusion.fuse(
            yolo_count=yolo_count,
            active_tracks_count=active_tracks_count,
            csrnet_count=self.last_csrnet_count,
        )

        # Sesuai Bab 3.4 & 4.3: gunakan C_ROI (CSRNet jika aktif, jika tidak gunakan hybrid count)
        c_roi_value = (
            float(self.last_csrnet_count)
            if self.last_csrnet_count is not None
            else float(fused["predicted_count"])
        )
        roi_metrics = compute_roi_occupancy(
            frame_shape=frame.shape,
            roi_polygon=roi_polygon,
            crowd_count=c_roi_value,
            alpha_px_per_person=self.config.alpha_px_per_person,
            threshold_pct=self.config.occupancy_threshold_pct,
            critical_pct=self.config.critical_occupancy_pct,
            c_max_override=self.config.c_max_override,
        )

        elapsed = max(1e-6, time.perf_counter() - t0)
        inst_fps = 1.0 / elapsed
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)

        result = FrameAnalysisResult(
            location=location,
            frame_index=self.frame_index,
            yolo_person_count=yolo_count,
            deepsort_active_tracks=active_tracks_count,
            deepsort_unique_ids=unique_ids_count,
            csrnet_count=self.last_csrnet_count,
            predicted_count=fused["predicted_count"],
            roi_area_px=roi_metrics["roi_area_px"],
            c_max=roi_metrics["c_max"],
            min_closure_count=roi_metrics["min_closure_count"],
            occupancy_pct=roi_metrics["occupancy_pct"],
            road_status=roi_metrics["road_status"],
            is_blocked=roi_metrics["is_blocked"],
            osrm_action=roi_metrics["osrm_action"],
            crowd_flow=crowd_flow,
            hybrid_strategy=fused["hybrid_strategy"],
            crowd_level=fused["crowd_level"],
            fps=self._fps_ema,
            tracks=active_tracks,
        )

        if not render:
            return result, None

        annotated = self._render(
            frame=frame,
            result=result,
            roi_polygon=roi_polygon,
            show_heatmap=self.config.show_heatmap if show_heatmap is None else show_heatmap,
            show_trails=self.config.show_trails if show_trails is None else show_trails,
            source_label=source_label,
        )
        return result, annotated

    def _render(
        self,
        frame: np.ndarray,
        result: FrameAnalysisResult,
        roi_polygon: Optional[np.ndarray],
        show_heatmap: bool,
        show_trails: bool,
        source_label: str = "",
    ) -> np.ndarray:
        canvas = frame.copy()

        # Heatmap CSRNet (opsional, toggle tombol 'h')
        if show_heatmap and self.last_density_map is not None:
            canvas = CSRNetDensityEstimator.build_heatmap_overlay(
                canvas,
                self.last_density_map,
                roi_polygon=roi_polygon,
                alpha=0.45,
            )

        # Poligon ROI (hijau saat AMAN sesuai Gambar 3.7 & 4.3, merah saat TERPADATI_DEMO >= 50%)
        if roi_polygon is not None:
            roi_color = (0, 60, 255) if result.is_blocked else (0, 255, 0)
            cv2.polylines(canvas, [roi_polygon], isClosed=True, color=roi_color, thickness=2)

        # Bounding box & lintasan DeepSORT
        for trk in result.tracks:
            tid = trk["track_id"]
            x1, y1, x2, y2 = trk["bbox"]
            color = track_color(tid)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"ID #{tid}"
            if trk["confidence"] is not None:
                label += f" {trk['confidence']:.2f}"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y = max(th + 8, y1)
            cv2.rectangle(canvas, (x1, label_y - th - 8), (x1 + tw + 8, label_y), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, label_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 15, 15),
                2,
                cv2.LINE_AA,
            )

            # Lintasan pergerakan (motion trail)
            if show_trails:
                pts = list(self.tracker.track_history[tid])
                for i in range(1, len(pts)):
                    cv2.line(canvas, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)

        # HUD Panel semi-transparan di kiri atas (selaras dengan Gambar 3.7, 4.3, & Bab 4.3)
        overlay = canvas.copy()
        panel_w, panel_h = 540, 296
        cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), (20, 20, 25), -1)
        canvas = cv2.addWeighted(overlay, 0.74, canvas, 0.26, 0)
        border_color = (60, 60, 255) if result.is_blocked else (80, 230, 120)
        cv2.rectangle(canvas, (12, 12), (12 + panel_w, 12 + panel_h), border_color, 2)

        csr_str = f"{result.csrnet_count:.1f}" if result.csrnet_count is not None else "OFF"
        status_colors = {
            "AMAN": (80, 230, 120),
            "TERPADATI_DEMO": (0, 165, 255),
            "KRITIS_TERBLOKIR": (60, 60, 255),
        }
        status_color = status_colors.get(result.road_status, (255, 255, 255))
        osrm_text = (
            "DETOUR AKTIF (Exclude Node OSRM)"
            if result.is_blocked
            else "RUTE STANDAR (Jalan Dapat Dilalui)"
        )
        flow_dir = result.crowd_flow.get("direction", "Statis")
        src_display = source_label if source_label else result.location

        lines = [
            (f"FULL ARSITEKTUR | {result.location}", (80, 220, 255), 0.64, 2),
            (f"Source : {src_display[:48]}", (255, 225, 130), 0.48, 1),
            (
                f"Estimasi ROI (C_ROI) : {csr_str} org  | Hybrid: {result.predicted_count}",
                (245, 245, 245),
                0.56,
                2,
            ),
            (
                f"Kepadatan ROI (P)    : {result.occupancy_pct:.2f}%  [{result.road_status}]",
                status_color,
                0.58,
                2,
            ),
            (
                f"Kapasitas (C_max)    : {result.c_max:.0f} org (Batas Tutup 50%: {result.min_closure_count})",
                (215, 215, 215),
                0.50,
                1,
            ),
            (
                f"OSRM Routing         : {osrm_text}",
                status_color,
                0.50,
                1,
            ),
            (
                f"YOLO + DeepSORT      : {result.yolo_person_count} det | {result.deepsort_active_tracks} aktif | {result.deepsort_unique_ids} unik",
                (230, 230, 230),
                0.50,
                1,
            ),
            (
                f"Aliran Massa (Flow)  : {flow_dir} ({result.crowd_flow.get('speed_px', 0.0):.1f} px/f)",
                (190, 220, 255),
                0.49,
                1,
            ),
            (
                f"Mode: {result.hybrid_strategy[:46]}",
                (180, 205, 235),
                0.45,
                1,
            ),
            (
                f"FPS: {result.fps:.1f} | [1-5/n/p] Switch [h] Heat [t] Trail [r] ROI [q] Exit",
                (175, 175, 175),
                0.42,
                1,
            ),
        ]

        y_cursor = 38
        for text, color, scale, thickness in lines:
            cv2.putText(
                canvas,
                text,
                (24, y_cursor),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
            y_cursor += 28

        # Panah indikator arah aliran massa (kanan atas) saat ada pergerakan
        if result.crowd_flow.get("speed_px", 0.0) >= 0.6:
            cx, cy = frame.shape[1] - 65, 65
            dx = float(result.crowd_flow["dx"])
            dy = float(result.crowd_flow["dy"])
            mag = max(1e-5, math.hypot(dx, dy))
            ex = int(cx + (dx / mag) * 32)
            ey = int(cy + (dy / mag) * 32)
            cv2.circle(canvas, (cx, cy), 40, (20, 20, 25), -1)
            cv2.circle(canvas, (cx, cy), 40, (80, 220, 255), 1)
            cv2.arrowedLine(canvas, (cx, cy), (ex, ey), (0, 255, 200), 3, tipLength=0.35)

        return canvas


# ---------------------------------------------------------------------------
# 6. Visual Mode Runner (Dengan Live Switch Video & Streaming)
# ---------------------------------------------------------------------------
def _apply_source_spec_to_runtime(
    spec: SourceSpec,
    config: ArchitectureConfig,
    pipeline: FullArchitecturePipeline,
    force_no_roi: bool = False,
    c_max_cli: float = 0.0,
) -> Tuple[str, Optional[np.ndarray], bool]:
    pipeline.reset_state()
    location = spec.location
    roi_polygon = ROI_POLYGONS.get(location, ROI_POLYGONS["default"])
    use_roi = False if force_no_roi else (spec.use_roi and roi_polygon is not None)
    config.c_max_override = c_max_cli if c_max_cli > 0 else spec.c_max
    return location, roi_polygon, use_roi


def print_available_sources() -> None:
    print("\nDaftar Preset Video & Live Streaming yang Tersedia:")
    print("-" * 74)
    for idx, item in enumerate(list_available_presets(), start=1):
        status = "READY" if item["available"] else "MISSING"
        print(
            f"  {idx}. --preset {item['key']:<18} | {item['label']:<34} | {item['type']:<8} | {status}"
        )
    print("-" * 74)
    print("Atau pakai --source <path_video | rtsp://... | http://...m3u8 | 0 (webcam)>\n")


def run_visual_mode(args: argparse.Namespace) -> None:
    if args.list_sources:
        print_available_sources()
        return

    initial_spec = resolve_source_spec(
        preset=args.preset or None,
        source=args.source if not args.preset else None,
        location=args.location if args.location else None,
        use_roi=False if args.no_roi else None,
        c_max=args.c_max if args.c_max > 0 else None,
    )

    config = ArchitectureConfig(
        yolo_model_path=args.model,
        yolo_conf=args.conf,
        yolo_iou=args.iou,
        enable_csrnet=not args.no_csrnet,
        csrnet_interval=args.csrnet_interval,
        alpha_px_per_person=args.alpha,
        occupancy_threshold_pct=args.threshold_pct,
        c_max_override=args.c_max if args.c_max > 0 else initial_spec.c_max,
        show_heatmap=args.heatmap,
    )

    device = get_device()
    logger.info("Menjalankan Mode Visual di device: %s", device)
    pipeline = FullArchitecturePipeline(config=config, device=device)

    source_manager = VideoSourceManager(initial_spec=initial_spec)
    active_spec = source_manager.open(initial_spec)
    active_location, roi_polygon, use_roi = _apply_source_spec_to_runtime(
        active_spec, config, pipeline, force_no_roi=args.no_roi, c_max_cli=args.c_max
    )

    show_heatmap = args.heatmap
    show_trails = True
    paused = False

    writer: Optional[cv2.VideoWriter] = None
    if args.save_output:
        src_fps = source_manager.get_fps()
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            args.save_output,
            fourcc,
            src_fps,
            (config.frame_width, config.frame_height),
        )
        logger.info("Merekam output video ke: %s", args.save_output)

    window_name = "Full Architecture - YOLO26 + DeepSORT + CSRNet"
    frame_processed = 0
    last_result: Optional[FrameAnalysisResult] = None
    last_annotated: Optional[np.ndarray] = None

    hotkey_presets = {
        ord("1"): "patung_kuda",
        ord("2"): "screen_recording",
        ord("3"): "patung_kuda_raw",
        ord("4"): "webcam",
        ord("5"): "cctv_patung_kuda",
    }

    try:
        while True:
            if not paused:
                ret, frame = source_manager.read(loop=args.loop and not args.max_frames)
                if not ret or frame is None:
                    logger.info("Sumber video selesai atau tidak tersedia.")
                    break

                active_roi = roi_polygon if use_roi else None
                last_result, last_annotated = pipeline.process_frame(
                    raw_frame=frame,
                    location=active_location,
                    roi_polygon=active_roi,
                    render=not args.headless or writer is not None,
                    show_heatmap=show_heatmap,
                    show_trails=show_trails,
                    source_label=source_manager.current_spec.label,
                )
                frame_processed += 1

                if frame_processed == 1 or frame_processed % 15 == 0:
                    logger.info(
                        "[%s] Frame %d | C_ROI=%s (P=%.2f%% %s, C_max=%.0f) | Hybrid=%d | YOLO=%d | DeepSORT=%d (unik=%d, flow=%s) | FPS=%.1f",
                        source_manager.current_spec.key,
                        last_result.frame_index,
                        last_result.csrnet_count,
                        last_result.occupancy_pct,
                        last_result.road_status,
                        last_result.c_max,
                        last_result.predicted_count,
                        last_result.yolo_person_count,
                        last_result.deepsort_active_tracks,
                        last_result.deepsort_unique_ids,
                        last_result.crowd_flow.get("direction", "Statis"),
                        last_result.fps,
                    )

                if writer is not None and last_annotated is not None:
                    writer.write(last_annotated)

                if args.max_frames and frame_processed >= args.max_frames:
                    logger.info("Batas max_frames (%d) tercapai.", args.max_frames)
                    break

            if not args.headless and last_annotated is not None:
                cv2.imshow(window_name, last_annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
                elif key == ord("h"):
                    show_heatmap = not show_heatmap
                    logger.info("Heatmap CSRNet: %s", "ON" if show_heatmap else "OFF")
                elif key == ord("t"):
                    show_trails = not show_trails
                    logger.info("Motion trails: %s", "ON" if show_trails else "OFF")
                elif key == ord("r"):
                    use_roi = not use_roi
                    logger.info("Filter ROI: %s", "ON" if use_roi else "OFF")
                elif key == ord(" "):
                    paused = not paused
                elif key in hotkey_presets:
                    ok, msg, new_spec = source_manager.switch(preset=hotkey_presets[key])
                    logger.info(msg)
                    if ok:
                        active_location, roi_polygon, use_roi = _apply_source_spec_to_runtime(
                            new_spec, config, pipeline, force_no_roi=False, c_max_cli=args.c_max
                        )
                elif key in (ord("n"), ord("]")):
                    ok, msg, new_spec = source_manager.switch_step(+1)
                    logger.info(msg)
                    if ok:
                        active_location, roi_polygon, use_roi = _apply_source_spec_to_runtime(
                            new_spec, config, pipeline, force_no_roi=False, c_max_cli=args.c_max
                        )
                elif key in (ord("p"), ord("[")):
                    ok, msg, new_spec = source_manager.switch_step(-1)
                    logger.info(msg)
                    if ok:
                        active_location, roi_polygon, use_roi = _apply_source_spec_to_runtime(
                            new_spec, config, pipeline, force_no_roi=False, c_max_cli=args.c_max
                        )
    finally:
        source_manager.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if last_result is not None:
        logger.info("Ringkasan Akhir: %s", last_result.to_dict(include_tracks=False))


# ---------------------------------------------------------------------------
# 7. FastAPI Server & Live MJPEG Streaming Mode (Dengan Runtime Source Switcher)
# ---------------------------------------------------------------------------
api_state_lock = threading.Lock()
api_stop_event = threading.Event()
latest_predictions: Dict[str, Dict[str, Any]] = {}
latest_tracks: Dict[str, List[Dict[str, Any]]] = {}


class LiveStreamController:
    """Mengelola 1 stream aktif beranotasi (MJPEG /video_feed) yang bisa di-switch secara live."""

    def __init__(self, initial_spec: SourceSpec, config: ArchitectureConfig):
        self.config = config
        self.source_manager = VideoSourceManager(initial_spec=initial_spec)
        self.pipeline: Optional[FullArchitecturePipeline] = None
        self.state_lock = threading.Lock()
        self.show_heatmap: bool = config.show_heatmap
        self.show_trails: bool = config.show_trails
        self.use_roi: bool = initial_spec.use_roi
        self.latest_jpeg: Optional[bytes] = None
        self.latest_result: Optional[Dict[str, Any]] = None
        self._thread: Optional[threading.Thread] = None

    def start(
        self,
        shared_detector: YOLOPersonDetector,
        shared_csrnet: Optional[CSRNetDensityEstimator],
        device: torch.device,
        interval_sec: float = 0.03,
    ) -> None:
        self.pipeline = FullArchitecturePipeline(
            config=self.config,
            detector=shared_detector,
            csrnet=shared_csrnet,
            device=device,
        )
        spec = self.source_manager.open(self.source_manager.current_spec)
        with self.state_lock:
            self.use_roi = spec.use_roi and (ROI_POLYGONS.get(spec.location) is not None)
            if self.config.c_max_override <= 0 and spec.c_max > 0:
                self.config.c_max_override = spec.c_max

        self._thread = threading.Thread(
            target=self._loop,
            args=(interval_sec,),
            daemon=True,
        )
        self._thread.start()

    def _loop(self, interval_sec: float) -> None:
        assert self.pipeline is not None
        while not api_stop_event.is_set():
            ret, frame = self.source_manager.read(loop=True)
            if not ret or frame is None:
                time.sleep(0.2)
                continue

            spec = self.source_manager.current_spec
            with self.state_lock:
                use_roi = self.use_roi
                show_heatmap = self.show_heatmap
                show_trails = self.show_trails

            roi_polygon = ROI_POLYGONS.get(spec.location, ROI_POLYGONS["default"]) if use_roi else None
            result, annotated = self.pipeline.process_frame(
                raw_frame=frame,
                location=spec.location,
                roi_polygon=roi_polygon,
                render=True,
                show_heatmap=show_heatmap,
                show_trails=show_trails,
                source_label=spec.label,
            )

            res_dict = result.to_dict(include_tracks=False)
            res_dict["source_key"] = spec.key
            res_dict["source_label"] = spec.label
            res_dict["source_type"] = spec.source_type

            jpeg_bytes: Optional[bytes] = None
            if annotated is not None:
                ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_enc:
                    jpeg_bytes = buf.tobytes()

            with self.state_lock:
                self.latest_result = res_dict
                if jpeg_bytes is not None:
                    self.latest_jpeg = jpeg_bytes

            with api_state_lock:
                latest_predictions[spec.location] = res_dict
                latest_tracks[spec.location] = result.tracks

            if interval_sec > 0:
                time.sleep(interval_sec)

    def switch_source(
        self,
        preset: Optional[str] = None,
        source: Optional[str] = None,
        location: Optional[str] = None,
        use_roi: Optional[bool] = None,
        show_heatmap: Optional[bool] = None,
        show_trails: Optional[bool] = None,
        c_max: Optional[float] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        ok = True
        msg = "Pengaturan visual diperbarui."
        spec = self.source_manager.current_spec

        if preset or source:
            ok, msg, spec = self.source_manager.switch(
                preset=preset,
                source=source,
                location=location,
                use_roi=use_roi,
                c_max=c_max,
            )
            if ok and self.pipeline is not None:
                self.pipeline.reset_state()

        with self.state_lock:
            if ok and (preset or source):
                self.use_roi = spec.use_roi if use_roi is None else bool(use_roi)
                self.config.c_max_override = float(c_max) if c_max is not None else spec.c_max
            elif use_roi is not None:
                self.use_roi = bool(use_roi)
            if show_heatmap is not None:
                self.show_heatmap = bool(show_heatmap)
            if show_trails is not None:
                self.show_trails = bool(show_trails)
            if c_max is not None and not (preset or source):
                self.config.c_max_override = float(c_max)

            state = {
                "active_source": spec.to_dict(),
                "use_roi": self.use_roi,
                "show_heatmap": self.show_heatmap,
                "show_trails": self.show_trails,
                "c_max_override": self.config.c_max_override,
            }
        return ok, msg, state

    def stop(self) -> None:
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.source_manager.release()


STREAM_VIEWER_HTML = """<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Live Stream & Video Switcher - CSRNet + YOLO26 + DeepSORT</title>
  <style>
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; }
    header { padding: 14px 20px; background: #161b22; border-bottom: 1px solid #30363d; display: flex; justify-content: space-between; align-items: center; }
    header h1 { margin: 0; font-size: 18px; color: #58a6ff; }
    .layout { display: grid; grid-template-columns: 1fr 340px; gap: 16px; padding: 16px; max-width: 1520px; margin: 0 auto; }
    @media (max-width: 980px) { .layout { grid-template-columns: 1fr; } }
    .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; }
    .video-wrap img { width: 100%; border-radius: 8px; display: block; background: #010409; min-height: 360px; object-fit: contain; }
    h2 { margin: 0 0 10px 0; font-size: 14px; text-transform: uppercase; letter-spacing: 0.04em; color: #8b949e; }
    .btn-grid { display: flex; flex-direction: column; gap: 8px; margin-bottom: 14px; }
    button { cursor: pointer; border: 1px solid #30363d; background: #21262d; color: #e6edf3; padding: 9px 12px; border-radius: 6px; font-size: 13px; text-align: left; transition: 0.15s; }
    button:hover { background: #30363d; border-color: #58a6ff; }
    button.active { background: #1f6feb; border-color: #58a6ff; font-weight: 600; }
    .toggles { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 14px; }
    .custom-row { display: flex; gap: 6px; margin-bottom: 14px; }
    input[type=text] { flex: 1; padding: 8px; border-radius: 6px; border: 1px solid #30363d; background: #0d1117; color: #e6edf3; font-size: 12px; }
    .metrics { font-family: ui-monospace, monospace; font-size: 12px; line-height: 1.6; background: #0d1117; padding: 10px; border-radius: 6px; border: 1px solid #30363d; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 700; }
    .AMAN { background: #1a7f37; color: #fff; }
    .TERPADATI_DEMO { background: #d29922; color: #000; }
    .KRITIS_TERBLOKIR { background: #da3633; color: #fff; }
    #msg { font-size: 12px; color: #79c0ff; min-height: 18px; margin-bottom: 10px; }
  </style>
</head>
<body>
  <header>
    <h1>Full Architecture Live Stream & Video Switcher (CSRNet + YOLO26 + DeepSORT + OSRM)</h1>
    <span id="activeLabel" style="font-size:13px;color:#ffd33d;">Memuat...</span>
  </header>
  <div class="layout">
    <div class="card video-wrap">
      <img id="feed" src="/video_feed" alt="Live Video Stream" />
    </div>
    <div class="card">
      <h2>Switch Video / Live Stream</h2>
      <div id="msg"></div>
      <div id="presetBtns" class="btn-grid"></div>
      <h2>Custom RTSP / Video Path</h2>
      <div class="custom-row">
        <input id="customSrc" type="text" placeholder="rtsp://... atau path video .mp4 atau 0" />
        <button onclick="switchCustom()">Go</button>
      </div>
      <h2>Kontrol Visual</h2>
      <div class="toggles">
        <button id="btnHeat" onclick="toggleFlag('show_heatmap')">Heatmap: OFF</button>
        <button id="btnRoi" onclick="toggleFlag('use_roi')">ROI: ON</button>
      </div>
      <h2>Status Real-Time</h2>
      <div id="metrics" class="metrics">Menunggu data...</div>
    </div>
  </div>
  <script>
    let state = { active_key: '', show_heatmap: false, use_roi: true };
    async function loadSources() {
      const r = await fetch('/sources');
      const data = await r.json();
      state.active_key = data.active_source.key;
      state.show_heatmap = data.show_heatmap;
      state.use_roi = data.use_roi;
      document.getElementById('activeLabel').textContent = data.active_source.label;
      document.getElementById('btnHeat').textContent = 'Heatmap: ' + (state.show_heatmap ? 'ON' : 'OFF');
      document.getElementById('btnRoi').textContent = 'ROI: ' + (state.use_roi ? 'ON' : 'OFF');
      const box = document.getElementById('presetBtns');
      box.innerHTML = '';
      data.presets.forEach(p => {
        const b = document.createElement('button');
        b.textContent = p.label + (p.available ? '' : ' (file tidak ada)');
        b.disabled = !p.available;
        if (p.key === state.active_key) b.className = 'active';
        b.onclick = () => switchPreset(p.key);
        box.appendChild(b);
      });
    }
    async function switchPreset(key) {
      document.getElementById('msg').textContent = 'Mengganti sumber ke ' + key + '...';
      const r = await fetch('/switch_source?preset=' + encodeURIComponent(key), { method: 'POST' });
      const d = await r.json();
      document.getElementById('msg').textContent = d.message || d.detail || '';
      await loadSources();
    }
    async function switchCustom() {
      const val = document.getElementById('customSrc').value.trim();
      if (!val) return;
      document.getElementById('msg').textContent = 'Membuka sumber custom...';
      const r = await fetch('/switch_source?source=' + encodeURIComponent(val), { method: 'POST' });
      const d = await r.json();
      document.getElementById('msg').textContent = d.message || d.detail || '';
      await loadSources();
    }
    async function toggleFlag(flag) {
      const nextVal = !state[flag];
      await fetch('/switch_source?' + flag + '=' + nextVal, { method: 'POST' });
      await loadSources();
    }
    async function pollStats() {
      try {
        const r = await fetch('/get_predictions');
        const data = await r.json();
        const keys = Object.keys(data);
        const first = data['Patung Kuda'] || (keys.length ? data[keys[0]] : null);
        if (first) {
          const st = first.road_status || 'AMAN';
          document.getElementById('metrics').innerHTML =
            `Lokasi      : ${first.location || '-'}<br>` +
            `Status      : <span class="badge ${st}">${st}</span><br>` +
            `C_ROI       : ${first.csrnet_count ?? '-'} org<br>` +
            `Okupansi P  : ${first.occupancy_pct ?? 0}% (C_max: ${first.c_max ?? '-'})<br>` +
            `OSRM Action : ${first.osrm_action || '-'}<br>` +
            `YOLO/Track  : ${first.yolo_person_count ?? 0} det / ${first.deepsort_active_tracks ?? 0} aktif (${first.deepsort_unique_ids ?? 0} unik)<br>` +
            `Crowd Flow  : ${(first.crowd_flow && first.crowd_flow.direction) || 'Statis'}<br>` +
            `FPS         : ${first.fps ?? 0}`;
        }
      } catch (e) {}
    }
    loadSources();
    setInterval(pollStats, 1000);
  </script>
</body>
</html>
"""


def _api_worker(
    location: str,
    video_path: str,
    config: ArchitectureConfig,
    shared_detector: YOLOPersonDetector,
    shared_csrnet: Optional[CSRNetDensityEstimator],
    device: torch.device,
    interval_sec: float,
) -> None:
    if not os.path.exists(video_path):
        logger.error("Video tidak ditemukan untuk %s: %s", location, video_path)
        return

    pipeline = FullArchitecturePipeline(
        config=config,
        detector=shared_detector,
        csrnet=shared_csrnet,
        device=device,
    )
    roi_polygon = ROI_POLYGONS.get(location, ROI_POLYGONS["default"])
    cap = cv2.VideoCapture(video_path)
    logger.info("Worker API aktif untuk lokasi: %s", location)

    try:
        while not api_stop_event.is_set() and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            result, _ = pipeline.process_frame(
                raw_frame=frame,
                location=location,
                roi_polygon=roi_polygon,
                render=False,
            )

            with api_state_lock:
                latest_predictions[location] = result.to_dict(include_tracks=False)
                latest_tracks[location] = result.tracks

            if interval_sec > 0:
                time.sleep(interval_sec)
    except Exception as exc:
        logger.exception("Worker error pada lokasi %s: %s", location, exc)
    finally:
        cap.release()


def create_app(
    video_sources: Optional[Dict[str, str]] = None,
    config: Optional[ArchitectureConfig] = None,
    interval_sec: float = 0.2,
    initial_stream_spec: Optional[SourceSpec] = None,
) -> FastAPI:
    cfg = config or ArchitectureConfig()
    stream_spec = initial_stream_spec or resolve_source_spec(preset="patung_kuda")
    sources = video_sources or {loc: DEFAULT_VIDEO_PATH for loc in DEFAULT_LOCATIONS}
    stream_controller = LiveStreamController(initial_spec=stream_spec, config=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        api_stop_event.clear()
        device = get_device()
        shared_detector = YOLOPersonDetector(cfg, device)
        shared_csrnet = (
            CSRNetDensityEstimator(cfg.csrnet_weights_path, device)
            if cfg.enable_csrnet
            else None
        )

        # 1. Jalankan live stream controller (switchable video/stream + /video_feed)
        stream_controller.start(
            shared_detector=shared_detector,
            shared_csrnet=shared_csrnet,
            device=device,
            interval_sec=0.02,
        )

        # 2. Jalankan worker background untuk lokasi lain yang tidak sedang dipegang live stream
        threads: List[threading.Thread] = []
        for loc, path in sources.items():
            with api_state_lock:
                latest_predictions.setdefault(loc, {"location": loc, "predicted_count": 0})
                latest_tracks.setdefault(loc, [])
            if loc == stream_spec.location:
                continue
            th = threading.Thread(
                target=_api_worker,
                args=(loc, path, cfg, shared_detector, shared_csrnet, device, interval_sec),
                daemon=True,
            )
            th.start()
            threads.append(th)

        yield

        api_stop_event.set()
        stream_controller.stop()
        for th in threads:
            th.join(timeout=2.0)

    fastapi_app = FastAPI(
        title="Full Architecture Crowd Monitoring, Live Streaming & OSRM Routing API",
        description="CSRNet (ROI Occupancy) + YOLO26 + DeepSORT (Crowd Flow) + Live Video Switcher + OSRM Avoidance Routing",
        version="2.1.0",
        lifespan=lifespan,
    )
    router = OSRMDynamicRouter(base_url=cfg.osrm_base_url)

    @fastapi_app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse(
            content={
                "status": "ok",
                "device": str(get_device()),
                "locations": list(sources.keys()),
                "active_source": stream_controller.source_manager.current_spec.to_dict(),
                "osrm_base_url": cfg.osrm_base_url,
                "occupancy_threshold_pct": cfg.occupancy_threshold_pct,
                "alpha_px_per_person": cfg.alpha_px_per_person,
                "haversine_danger_radius_m": cfg.haversine_danger_radius_m,
            }
        )

    @fastapi_app.get("/sources")
    def get_sources() -> JSONResponse:
        with stream_controller.state_lock:
            return JSONResponse(
                content={
                    "active_source": stream_controller.source_manager.current_spec.to_dict(),
                    "use_roi": stream_controller.use_roi,
                    "show_heatmap": stream_controller.show_heatmap,
                    "show_trails": stream_controller.show_trails,
                    "presets": list_available_presets(),
                }
            )

    @fastapi_app.api_route("/switch_source", methods=["GET", "POST"])
    def switch_source(
        preset: Optional[str] = Query(default=None, description="Nama preset: patung_kuda, screen_recording, patung_kuda_raw, webcam, cctv_patung_kuda, dll."),
        source: Optional[str] = Query(default=None, description="Path video lokal, URL RTSP/HLS, atau indeks webcam (0)."),
        location: Optional[str] = Query(default=None, description="Override nama lokasi ROI."),
        use_roi: Optional[bool] = Query(default=None, description="Aktifkan/nonaktifkan masking ROI."),
        show_heatmap: Optional[bool] = Query(default=None, description="Aktifkan/nonaktifkan overlay heatmap CSRNet."),
        show_trails: Optional[bool] = Query(default=None, description="Aktifkan/nonaktifkan lintasan tracking."),
        c_max: Optional[float] = Query(default=None, description="Override kapasitas C_max (0 = otomatis A_ROI/1200)."),
    ) -> JSONResponse:
        ok, msg, state = stream_controller.switch_source(
            preset=preset,
            source=source,
            location=location,
            use_roi=use_roi,
            show_heatmap=show_heatmap,
            show_trails=show_trails,
            c_max=c_max,
        )
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return JSONResponse(content={"ok": True, "message": msg, **state})

    @fastapi_app.get("/video_feed")
    async def video_feed() -> StreamingResponse:
        """Live MJPEG streaming frame beranotasi (YOLO26 + DeepSORT + CSRNet + ROI)."""
        async def frame_generator():
            while not api_stop_event.is_set():
                with stream_controller.state_lock:
                    frame_bytes = stream_controller.latest_jpeg
                if frame_bytes is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                    )
                await asyncio.sleep(0.04)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @fastapi_app.get("/stream", response_class=HTMLResponse)
    def stream_viewer() -> HTMLResponse:
        """Antarmuka web bawaan untuk menonton live stream dan switch video/streaming."""
        return HTMLResponse(content=STREAM_VIEWER_HTML)

    @fastapi_app.get("/get_predictions")
    def get_predictions() -> JSONResponse:
        with api_state_lock:
            return JSONResponse(content=dict(latest_predictions))

    @fastapi_app.get("/blocked_areas")
    def get_blocked_areas(
        threshold_pct: float = Query(
            default=cfg.occupancy_threshold_pct,
            ge=1.0,
            le=100.0,
            description="Ambang batas persentase okupansi ROI penutupan jalan (default 50%).",
        ),
    ) -> JSONResponse:
        with api_state_lock:
            snapshot = dict(latest_predictions)
        blocked = extract_blocked_nodes(
            snapshot,
            threshold_occupancy_pct=threshold_pct,
            danger_radius_m=cfg.haversine_danger_radius_m,
        )
        return JSONResponse(
            content={
                "threshold_occupancy_pct": threshold_pct,
                "blocked_count": len(blocked),
                "blocked_nodes": [node.to_dict() for node in blocked],
            }
        )

    @fastapi_app.get("/route")
    def get_safe_route(
        start_lat: float = Query(..., description="Latitude titik asal (A)."),
        start_lon: float = Query(..., description="Longitude titik asal (A)."),
        end_lat: float = Query(..., description="Latitude titik tujuan (B)."),
        end_lon: float = Query(..., description="Longitude titik tujuan (B)."),
        threshold_occupancy_pct: float = Query(
            default=cfg.occupancy_threshold_pct,
            ge=1.0,
            le=100.0,
            description="Ambang batas okupansi ROI (%) untuk memblokir node kamera (default 50%).",
        ),
        threshold_distance_m: float = Query(
            default=cfg.haversine_danger_radius_m,
            ge=1.0,
            le=2000.0,
            description="Radius validasi Haversine (meter) dari titik rute ke node terblokir (default 50 m).",
        ),
    ) -> JSONResponse:
        """
        Endpoint Perutean Dinamis OSRM + Haversine (Gambar 3.12, 3.13, 3.15 & Bab 4.5).
        """
        with api_state_lock:
            snapshot = dict(latest_predictions)

        blocked_nodes = extract_blocked_nodes(
            snapshot,
            threshold_occupancy_pct=threshold_occupancy_pct,
            danger_radius_m=threshold_distance_m,
        )
        try:
            route_result = router.compute_safe_route(
                start_lat=start_lat,
                start_lon=start_lon,
                end_lat=end_lat,
                end_lon=end_lon,
                blocked_nodes=blocked_nodes,
                threshold_distance_m=threshold_distance_m,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Gagal menghitung rute OSRM: {exc}") from exc

        return JSONResponse(content=route_result)

    @fastapi_app.get("/tracks/{location}")
    def get_tracks(location: str) -> JSONResponse:
        with api_state_lock:
            if location not in latest_tracks:
                raise HTTPException(status_code=404, detail=f"Lokasi '{location}' tidak ditemukan.")
            return JSONResponse(
                content={
                    "location": location,
                    "active_tracks_count": len(latest_tracks[location]),
                    "tracks": latest_tracks[location],
                }
            )

    @fastapi_app.websocket("/ws/predictions")
    async def ws_predictions(websocket: WebSocket) -> None:
        """Transmisi real-time prediksi & status blokir jalan ke aplikasi mobile (Bab 3.1)."""
        await websocket.accept()
        try:
            while True:
                with api_state_lock:
                    snapshot = dict(latest_predictions)
                blocked = extract_blocked_nodes(
                    snapshot,
                    threshold_occupancy_pct=cfg.occupancy_threshold_pct,
                    danger_radius_m=cfg.haversine_danger_radius_m,
                )
                await websocket.send_json(
                    {
                        "active_source": stream_controller.source_manager.current_spec.to_dict(),
                        "predictions": snapshot,
                        "blocked_nodes": [node.to_dict() for node in blocked],
                    }
                )
                await asyncio.sleep(1.0)
        except WebSocketDisconnect:
            logger.info("Klien WebSocket /ws/predictions terputus.")

    return fastapi_app


# Expose ASGI app untuk dijalankan via: uvicorn main:app --reload
app = create_app()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full Architecture: CSRNet (ROI Occupancy) + YOLO26 + DeepSORT + Live Switcher + OSRM Routing"
    )
    parser.add_argument(
        "--mode",
        choices=["visual", "api"],
        default="visual",
        help="Mode eksekusi: 'visual' (OpenCV window) atau 'api' (FastAPI + Live MJPEG Stream).",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(SOURCE_PRESETS.keys()),
        default="",
        help="Pilih preset sumber video/streaming (mis. patung_kuda, screen_recording, webcam, cctv_patung_kuda).",
    )
    parser.add_argument(
        "--list-sources",
        action="store_true",
        help="Tampilkan daftar seluruh preset video & live streaming lalu keluar.",
    )
    parser.add_argument(
        "--source",
        default=DEFAULT_VIDEO_PATH,
        help="Path video lokal, RTSP/HLS URL, atau indeks webcam (mis. 0).",
    )
    parser.add_argument(
        "--location",
        default="",
        help="Override nama lokasi ROI (Patung Kuda, DPR, Bundaran HI, Monas, Pospol Istana Negara).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_YOLO_MODEL,
        help="Model YOLO yang digunakan (mis. weights/yolo/yolo26m.pt).",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold YOLO.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold YOLO.")
    parser.add_argument(
        "--csrnet-interval",
        type=int,
        default=3,
        help="Jalankan CSRNet setiap N frame untuk menjaga FPS tetap tinggi.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=ALPHA_PX_PER_PERSON,
        help="Konstanta kalibrasi ruang per individu (Persamaan 3.1, default 1200 piksel/orang).",
    )
    parser.add_argument(
        "--threshold-pct",
        type=float,
        default=OCCUPANCY_THRESHOLD_PCT,
        help="Ambang batas okupansi ROI (%) pemicu penutupan jalan & detour OSRM (default 50%).",
    )
    parser.add_argument(
        "--c-max",
        type=float,
        default=0.0,
        help="Override kapasitas maksimal C_max secara manual (0 = ikut preset/A_ROI/alpha; mis. 421 untuk Patung Kuda).",
    )
    parser.add_argument("--no-csrnet", action="store_true", help="Nonaktifkan CSRNet (YOLO+DeepSORT saja).")
    parser.add_argument("--no-roi", action="store_true", help="Nonaktifkan masking/filtering ROI.")
    parser.add_argument("--heatmap", action="store_true", help="Aktifkan overlay heatmap CSRNet sejak awal.")
    parser.add_argument("--loop", action="store_true", help="Ulangi video secara terus-menerus.")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa membuka jendela OpenCV.")
    parser.add_argument("--max-frames", type=int, default=0, help="Batasi jumlah frame yang diproses (0 = semua).")
    parser.add_argument("--save-output", default="", help="Simpan hasil video beranotasi ke path MP4.")
    parser.add_argument("--host", default="0.0.0.0", help="Host untuk mode API.")
    parser.add_argument("--port", type=int, default=8000, help="Port untuk mode API.")
    return parser.parse_args()


def run_cli(cli_args: Optional[argparse.Namespace] = None) -> None:
    args = cli_args or parse_args()
    if args.list_sources:
        print_available_sources()
        return

    if args.mode == "api":
        import uvicorn

        initial_spec = resolve_source_spec(
            preset=args.preset or None,
            source=args.source if not args.preset else None,
            location=args.location if args.location else None,
            use_roi=False if args.no_roi else None,
            c_max=args.c_max if args.c_max > 0 else None,
        )
        api_config = ArchitectureConfig(
            yolo_model_path=args.model,
            yolo_conf=args.conf,
            yolo_iou=args.iou,
            enable_csrnet=not args.no_csrnet,
            csrnet_interval=args.csrnet_interval,
            alpha_px_per_person=args.alpha,
            occupancy_threshold_pct=args.threshold_pct,
            c_max_override=args.c_max if args.c_max > 0 else initial_spec.c_max,
            show_heatmap=args.heatmap,
        )
        custom_app = create_app(
            config=api_config,
            initial_stream_spec=initial_spec,
        )
        uvicorn.run(custom_app, host=args.host, port=args.port)
    else:
        run_visual_mode(args)


if __name__ == "__main__":
    run_cli()
