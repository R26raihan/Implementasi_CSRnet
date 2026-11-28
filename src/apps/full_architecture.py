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
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import logging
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
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from ultralytics import YOLO

from config.paths import (
    CSRNET_WEIGHTS_PATH as _CSRNET_WEIGHTS_PATH,
    DEFAULT_LOCATIONS,
    DEFAULT_SAMPLE_VIDEO_PATH as _DEFAULT_VIDEO_PATH,
    DEFAULT_YOLO_WEIGHTS_PATH as _DEFAULT_YOLO_MODEL,
    PROJECT_ROOT,
    ROI_POLYGONS,
    YOLO_WEIGHTS_DIR,
)
from src.models.csrnet import CSRNet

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
    # DeepSORT parameters
    deepsort_max_age: int = 30
    deepsort_n_init: int = 3
    deepsort_max_cosine_distance: float = 0.35
    deepsort_nn_budget: int = 100
    deepsort_embedder: str = "mobilenet"
    # CSRNet & Hybrid fusion parameters
    enable_csrnet: bool = True
    csrnet_interval: int = 3
    medium_density_threshold: int = 25
    high_density_threshold: int = 60
    very_high_density_threshold: int = 120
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


def apply_roi_mask(frame: np.ndarray, roi_polygon: Optional[np.ndarray]) -> np.ndarray:
    if roi_polygon is None:
        return frame
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [roi_polygon], 255)
    return cv2.bitwise_and(frame, frame, mask=mask)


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
    ) -> Tuple[int, np.ndarray]:
        roi_frame = apply_roi_mask(frame, roi_polygon)
        img = Image.fromarray(cv2.cvtColor(roi_frame, cv2.COLOR_BGR2RGB))
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)

        with self.lock, torch.no_grad():
            output = self.model(img_tensor)

        density_map = output.detach().cpu().squeeze().numpy()
        count = max(0, int(round(float(density_map.sum()))))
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
        csrnet_count: Optional[int],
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
            final_count = csrnet_count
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
    csrnet_count: Optional[int]
    predicted_count: int
    hybrid_strategy: str
    crowd_level: str
    fps: float
    tracks: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self, include_tracks: bool = False) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "location": self.location,
            "frame_index": self.frame_index,
            "predicted_count": self.predicted_count,
            "yolo_person_count": self.yolo_person_count,
            "deepsort_active_tracks": self.deepsort_active_tracks,
            "deepsort_unique_ids": self.deepsort_unique_ids,
            "csrnet_count": self.csrnet_count,
            "hybrid_strategy": self.hybrid_strategy,
            "crowd_level": self.crowd_level,
            "fps": round(self.fps, 2),
        }
        if include_tracks:
            payload["tracks"] = self.tracks
        return payload


class FullArchitecturePipeline:
    """Pipeline lengkap: Resize -> ROI -> YOLO -> DeepSORT -> CSRNet -> Hybrid Fusion -> Render."""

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
        self.last_csrnet_count: Optional[int] = None
        self.last_density_map: Optional[np.ndarray] = None
        self._fps_ema: float = 0.0

    def process_frame(
        self,
        raw_frame: np.ndarray,
        location: str = "Patung Kuda",
        roi_polygon: Optional[np.ndarray] = None,
        render: bool = True,
        show_heatmap: Optional[bool] = None,
        show_trails: Optional[bool] = None,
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

        # 2. Tracking person dengan DeepSORT
        active_tracks = self.tracker.update(detections, frame)
        active_tracks_count = len(active_tracks)
        unique_ids_count = len(self.tracker.unique_ids)

        # 3. Estimasi kepadatan massa dengan CSRNet (setiap N frame untuk efisiensi FPS)
        if self.csrnet is not None and (
            self.last_csrnet_count is None
            or self.frame_index % max(1, self.config.csrnet_interval) == 0
        ):
            self.last_csrnet_count, self.last_density_map = self.csrnet.estimate(
                frame,
                roi_polygon=roi_polygon,
            )

        # 4. Hybrid Fusion
        fused = self.fusion.fuse(
            yolo_count=yolo_count,
            active_tracks_count=active_tracks_count,
            csrnet_count=self.last_csrnet_count,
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
        )
        return result, annotated

    def _render(
        self,
        frame: np.ndarray,
        result: FrameAnalysisResult,
        roi_polygon: Optional[np.ndarray],
        show_heatmap: bool,
        show_trails: bool,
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

        # Poligon ROI
        if roi_polygon is not None:
            cv2.polylines(canvas, [roi_polygon], isClosed=True, color=(0, 215, 255), thickness=2)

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

        # HUD Panel semi-transparan di kiri atas
        overlay = canvas.copy()
        panel_w, panel_h = 445, 215
        cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), (20, 20, 25), -1)
        canvas = cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0)
        cv2.rectangle(canvas, (12, 12), (12 + panel_w, 12 + panel_h), (80, 200, 255), 1)

        csr_str = str(result.csrnet_count) if result.csrnet_count is not None else "OFF"
        level_colors = {
            "Rendah": (80, 230, 120),
            "Sedang": (0, 215, 255),
            "Tinggi": (0, 140, 255),
            "Sangat Padat": (60, 60, 255),
        }
        level_color = level_colors.get(result.crowd_level, (255, 255, 255))

        lines = [
            (f"FULL ARSITEKTUR | {result.location}", (80, 220, 255), 0.65, 2),
            (f"Hybrid Final Count : {result.predicted_count}  [{result.crowd_level}]", level_color, 0.62, 2),
            (f"YOLO Person Count  : {result.yolo_person_count}", (235, 235, 235), 0.56, 1),
            (
                f"DeepSORT Active/ID : {result.deepsort_active_tracks} aktif | {result.deepsort_unique_ids} unik",
                (235, 235, 235),
                0.56,
                1,
            ),
            (f"CSRNet Density Est : {csr_str}", (235, 235, 235), 0.56, 1),
            (f"Mode : {result.hybrid_strategy[:42]}", (190, 220, 255), 0.48, 1),
            (
                f"FPS: {result.fps:.1f} | [h] Heatmap [t] Trail [r] ROI [q] Keluar",
                (180, 180, 180),
                0.45,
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

        return canvas


# ---------------------------------------------------------------------------
# 6. Visual Mode Runner
# ---------------------------------------------------------------------------
def run_visual_mode(args: argparse.Namespace) -> None:
    config = ArchitectureConfig(
        yolo_model_path=args.model,
        yolo_conf=args.conf,
        yolo_iou=args.iou,
        enable_csrnet=not args.no_csrnet,
        csrnet_interval=args.csrnet_interval,
        show_heatmap=args.heatmap,
    )

    device = get_device()
    logger.info("Menjalankan Mode Visual di device: %s", device)
    pipeline = FullArchitecturePipeline(config=config, device=device)

    source: Any = int(args.source) if str(args.source).isdigit() else args.source
    if isinstance(source, str) and not os.path.exists(source):
        raise FileNotFoundError(f"Sumber video tidak ditemukan: {source}")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka sumber video: {source}")

    use_roi = not args.no_roi
    roi_polygon = ROI_POLYGONS.get(args.location, ROI_POLYGONS["default"])
    show_heatmap = args.heatmap
    show_trails = True
    paused = False

    writer: Optional[cv2.VideoWriter] = None
    if args.save_output:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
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

    try:
        while cap.isOpened():
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    if args.loop and not args.max_frames:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    logger.info("Video selesai diproses.")
                    break

                active_roi = roi_polygon if use_roi else None
                last_result, last_annotated = pipeline.process_frame(
                    raw_frame=frame,
                    location=args.location,
                    roi_polygon=active_roi,
                    render=not args.headless or writer is not None,
                    show_heatmap=show_heatmap,
                    show_trails=show_trails,
                )
                frame_processed += 1

                if frame_processed == 1 or frame_processed % 15 == 0:
                    logger.info(
                        "Frame %d | Hybrid=%d (%s) | YOLO=%d | DeepSORT=%d (unik=%d) | CSRNet=%s | FPS=%.1f",
                        last_result.frame_index,
                        last_result.predicted_count,
                        last_result.crowd_level,
                        last_result.yolo_person_count,
                        last_result.deepsort_active_tracks,
                        last_result.deepsort_unique_ids,
                        last_result.csrnet_count,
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
                if key == ord("q"):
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
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if last_result is not None:
        logger.info("Ringkasan Akhir: %s", last_result.to_dict(include_tracks=False))


# ---------------------------------------------------------------------------
# 7. FastAPI Server Mode
# ---------------------------------------------------------------------------
api_state_lock = threading.Lock()
api_stop_event = threading.Event()
latest_predictions: Dict[str, Dict[str, Any]] = {}
latest_tracks: Dict[str, List[Dict[str, Any]]] = {}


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

    # Setiap lokasi memiliki tracker DeepSORT sendiri agar ID tidak bercampur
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
) -> FastAPI:
    cfg = config or ArchitectureConfig()
    sources = video_sources or {loc: DEFAULT_VIDEO_PATH for loc in DEFAULT_LOCATIONS}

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

        threads: List[threading.Thread] = []
        for loc, path in sources.items():
            with api_state_lock:
                latest_predictions[loc] = {"location": loc, "predicted_count": 0}
                latest_tracks[loc] = []
            th = threading.Thread(
                target=_api_worker,
                args=(loc, path, cfg, shared_detector, shared_csrnet, device, interval_sec),
                daemon=True,
            )
            th.start()
            threads.append(th)

        yield

        api_stop_event.set()
        for th in threads:
            th.join(timeout=2.0)

    fastapi_app = FastAPI(
        title="Full Architecture Crowd Monitoring API",
        description="YOLO26 + DeepSORT Person Tracking + CSRNet Crowd Density Estimation",
        version="1.0.0",
        lifespan=lifespan,
    )

    @fastapi_app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse(
            content={
                "status": "ok",
                "device": str(get_device()),
                "locations": list(sources.keys()),
            }
        )

    @fastapi_app.get("/get_predictions")
    def get_predictions() -> JSONResponse:
        with api_state_lock:
            return JSONResponse(content=dict(latest_predictions))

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

    return fastapi_app


# Expose ASGI app untuk dijalankan via: uvicorn main_full_architecture:app --reload
app = create_app()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full Architecture: YOLO26 + DeepSORT Person Tracking + CSRNet Crowd Density"
    )
    parser.add_argument(
        "--mode",
        choices=["visual", "api"],
        default="visual",
        help="Mode eksekusi: 'visual' (OpenCV window) atau 'api' (FastAPI server).",
    )
    parser.add_argument(
        "--source",
        default=DEFAULT_VIDEO_PATH,
        help="Path video lokal, RTSP URL, atau indeks webcam (mis. 0).",
    )
    parser.add_argument(
        "--location",
        default="Patung Kuda",
        help="Nama lokasi untuk memilih ROI poligon (Patung Kuda, DPR, atau lainnya).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_YOLO_MODEL,
        help="Model YOLO yang digunakan (mis. yolo26m.pt, yolo11m.pt, yolo11l.pt).",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold YOLO.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold YOLO.")
    parser.add_argument(
        "--csrnet-interval",
        type=int,
        default=3,
        help="Jalankan CSRNet setiap N frame untuk menjaga FPS tetap tinggi.",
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


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.mode == "api":
        import uvicorn

        api_config = ArchitectureConfig(
            yolo_model_path=cli_args.model,
            yolo_conf=cli_args.conf,
            yolo_iou=cli_args.iou,
            enable_csrnet=not cli_args.no_csrnet,
            csrnet_interval=cli_args.csrnet_interval,
        )
        custom_app = create_app(
            video_sources={cli_args.location: cli_args.source}
            if cli_args.source != DEFAULT_VIDEO_PATH
            else None,
            config=api_config,
        )
        uvicorn.run(custom_app, host=cli_args.host, port=cli_args.port)
    else:
        run_visual_mode(cli_args)
