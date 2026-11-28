"""
Unified Video & Live Streaming Source Manager
=============================================
Mendukung perpindahan sumber secara langsung (hot-swap) tanpa restart aplikasi antara:
- Video lokal MP4/AVI/MKV (mis. Patung Kuda Cropped, Screen Recording 175810, dll.)
- Live Streaming RTSP / RTMP / HTTP-HLS (.m3u8)
- Live Webcam (indeks 0, 1, ...)
- Live CCTV Web Embed (BaliTower via Selenium Chrome headless)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config.paths import (
    DEFAULT_PRESET_ORDER,
    DEFAULT_SAMPLE_VIDEO_PATH,
    SOURCE_PRESETS,
)

logger = logging.getLogger("VideoSourceManager")


@dataclass
class SourceSpec:
    key: str
    label: str
    source_type: str  # "video" | "rtsp" | "webcam" | "cctv_web"
    source: Any
    location: str = "Patung Kuda"
    use_roi: bool = True
    c_max: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _infer_source_type(source: Any) -> Tuple[str, Any]:
    if isinstance(source, int):
        return "webcam", source

    src_str = str(source).strip()
    if src_str.isdigit():
        return "webcam", int(src_str)

    lower = src_str.lower()
    if lower.startswith(("rtsp://", "rtmp://", "udp://")):
        return "rtsp", src_str
    if lower.startswith(("http://", "https://")):
        if "embed.html" in lower or lower.endswith(".html"):
            return "cctv_web", src_str
        return "rtsp", src_str

    return "video", src_str


def list_available_presets() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for key, meta in SOURCE_PRESETS.items():
        src = meta["source"]
        src_type = str(meta["type"])
        available = True
        if src_type == "video":
            available = os.path.exists(str(src))
        items.append(
            {
                "key": key,
                "label": str(meta["label"]),
                "type": src_type,
                "source": src,
                "location": str(meta["location"]),
                "use_roi": bool(meta["use_roi"]),
                "c_max": float(meta.get("c_max", 0.0)),
                "available": available,
            }
        )
    return items


def resolve_source_spec(
    preset: Optional[str] = None,
    source: Optional[Any] = None,
    location: Optional[str] = None,
    use_roi: Optional[bool] = None,
    c_max: Optional[float] = None,
) -> SourceSpec:
    """
    Menyelesaikan nama preset atau path/URL custom menjadi SourceSpec terstruktur.
    """
    if preset and preset in SOURCE_PRESETS:
        meta = SOURCE_PRESETS[preset]
        return SourceSpec(
            key=preset,
            label=str(meta["label"]),
            source_type=str(meta["type"]),
            source=meta["source"],
            location=location or str(meta["location"]),
            use_roi=bool(meta["use_roi"]) if use_roi is None else bool(use_roi),
            c_max=float(meta.get("c_max", 0.0)) if c_max is None else float(c_max),
        )

    if source is not None and str(source).strip() != "":
        # Cek jika source sama dengan salah satu preset lokal
        norm_source = os.path.normcase(os.path.abspath(str(source))) if os.path.exists(str(source)) else str(source)
        for key, meta in SOURCE_PRESETS.items():
            meta_src = str(meta["source"])
            if meta["type"] == "video" and os.path.exists(meta_src):
                if os.path.normcase(os.path.abspath(meta_src)) == norm_source:
                    return SourceSpec(
                        key=key,
                        label=str(meta["label"]),
                        source_type="video",
                        source=meta_src,
                        location=location or str(meta["location"]),
                        use_roi=bool(meta["use_roi"]) if use_roi is None else bool(use_roi),
                        c_max=float(meta.get("c_max", 0.0)) if c_max is None else float(c_max),
                    )

        src_type, parsed_src = _infer_source_type(source)
        if src_type == "webcam":
            label = f"Live Stream: Webcam ({parsed_src})"
            default_roi = False
        elif src_type == "rtsp":
            label = f"Live Stream: {str(parsed_src)[:42]}"
            default_roi = False
        elif src_type == "cctv_web":
            label = f"Live CCTV Web: {location or 'Custom'}"
            default_roi = True
        else:
            label = f"Video: {os.path.basename(str(parsed_src))}"
            default_roi = False

        return SourceSpec(
            key="custom",
            label=label,
            source_type=src_type,
            source=parsed_src,
            location=location or "Patung Kuda",
            use_roi=default_roi if use_roi is None else bool(use_roi),
            c_max=0.0 if c_max is None else float(c_max),
        )

    # Default fallback -> preset patung_kuda
    return resolve_source_spec(
        preset="patung_kuda" if "patung_kuda" in SOURCE_PRESETS else None,
        source=str(DEFAULT_SAMPLE_VIDEO_PATH),
        location=location,
        use_roi=use_roi,
        c_max=c_max,
    )


class VideoSourceManager:
    """
    Pengelola sumber video & live streaming yang mendukung hot-swap (ganti sumber saat berjalan).
    """

    def __init__(self, initial_spec: Optional[SourceSpec] = None):
        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._driver: Any = None
        self.current_spec: SourceSpec = initial_spec or resolve_source_spec(preset="patung_kuda")
        self._preset_order: List[str] = [k for k in DEFAULT_PRESET_ORDER if k in SOURCE_PRESETS]

    def _close_handles_unlocked(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        if self._driver is not None:
            try:
                self._driver.quit()
            except Exception:
                pass
            self._driver = None

    def _open_spec_unlocked(self, spec: SourceSpec) -> Tuple[Optional[cv2.VideoCapture], Any]:
        if spec.source_type == "video":
            if not os.path.exists(str(spec.source)):
                raise FileNotFoundError(f"File video tidak ditemukan: {spec.source}")
            cap = cv2.VideoCapture(str(spec.source))
            if not cap.isOpened():
                raise RuntimeError(f"Gagal membuka video: {spec.source}")
            return cap, None

        if spec.source_type in ("webcam", "rtsp"):
            src = int(spec.source) if spec.source_type == "webcam" else str(spec.source)
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                raise RuntimeError(f"Gagal membuka stream/webcam: {src}")
            return cap, None

        if spec.source_type == "cctv_web":
            try:
                from selenium import webdriver

                options = webdriver.ChromeOptions()
                options.add_argument("--headless=new")
                options.add_argument("--no-sandbox")
                options.add_argument("--disable-dev-shm-usage")
                options.add_argument("--window-size=1280,720")
                driver = webdriver.Chrome(options=options)
                driver.get(str(spec.source))
                time.sleep(3.0)
                return None, driver
            except Exception as exc:
                raise RuntimeError(
                    f"Gagal membuka Live CCTV Web ({spec.source}). "
                    f"Pastikan Google Chrome terpasang untuk mode Selenium: {exc}"
                ) from exc

        raise ValueError(f"Tipe sumber tidak didukung: {spec.source_type}")

    def open(self, spec: Optional[SourceSpec] = None) -> SourceSpec:
        target = spec or self.current_spec
        with self._lock:
            cap, driver = self._open_spec_unlocked(target)
            self._close_handles_unlocked()
            self._cap = cap
            self._driver = driver
            self.current_spec = target
            logger.info("Sumber aktif dibuka: [%s] %s (%s)", target.key, target.label, target.source_type)
            return target

    def switch(
        self,
        preset: Optional[str] = None,
        source: Optional[Any] = None,
        location: Optional[str] = None,
        use_roi: Optional[bool] = None,
        c_max: Optional[float] = None,
    ) -> Tuple[bool, str, SourceSpec]:
        """
        Ganti sumber video/streaming secara langsung.
        Jika sumber baru gagal dibuka, sumber lama tetap dipertahankan agar aplikasi tidak crash.
        """
        new_spec = resolve_source_spec(
            preset=preset,
            source=source,
            location=location,
            use_roi=use_roi,
            c_max=c_max,
        )
        with self._lock:
            try:
                new_cap, new_driver = self._open_spec_unlocked(new_spec)
            except Exception as exc:
                msg = f"Gagal switch ke '{new_spec.label}': {exc}"
                logger.warning(msg)
                return False, msg, self.current_spec

            self._close_handles_unlocked()
            self._cap = new_cap
            self._driver = new_driver
            self.current_spec = new_spec
            msg = f"Berhasil switch ke: {new_spec.label}"
            logger.info(msg)
            return True, msg, new_spec

    def switch_step(self, step: int = 1) -> Tuple[bool, str, SourceSpec]:
        """Berpindah ke preset berikutnya (+1) atau sebelumnya (-1) yang tersedia."""
        if not self._preset_order:
            return False, "Tidak ada preset terdaftar.", self.current_spec

        try:
            idx = self._preset_order.index(self.current_spec.key)
        except ValueError:
            idx = -1

        total = len(self._preset_order)
        for offset in range(1, total + 1):
            candidate_key = self._preset_order[(idx + step * offset) % total]
            ok, msg, spec = self.switch(preset=candidate_key)
            if ok:
                return ok, msg, spec

        return False, "Tidak ada sumber preset lain yang dapat dibuka.", self.current_spec

    def read(self, loop: bool = True) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            spec = self.current_spec
            if spec.source_type == "cctv_web":
                if self._driver is None:
                    return False, None
                try:
                    png_bytes = self._driver.get_screenshot_as_png()
                    arr = np.frombuffer(png_bytes, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    return (frame is not None), frame
                except Exception as exc:
                    logger.warning("Gagal mengambil frame CCTV Web: %s", exc)
                    return False, None

            if self._cap is None or not self._cap.isOpened():
                return False, None

            ret, frame = self._cap.read()
            if not ret:
                if spec.source_type == "video" and loop:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self._cap.read()
                    return ret, frame
                if spec.source_type == "rtsp":
                    # Coba reconnect otomatis untuk live RTSP/HTTP stream
                    logger.warning("Koneksi stream terputus, mencoba reconnect: %s", spec.source)
                    self._cap.release()
                    self._cap = cv2.VideoCapture(str(spec.source))
                    if self._cap.isOpened():
                        return self._cap.read()
                return False, None

            return True, frame

    def get_fps(self) -> float:
        with self._lock:
            if self._cap is not None:
                fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
                if fps > 1.0:
                    return fps
            return 25.0

    def release(self) -> None:
        with self._lock:
            self._close_handles_unlocked()
