"""
Entrypoint utama proyek Crowd Monitoring (CSRNet + YOLO26 + DeepSORT + OSRM)
dengan fitur Live Video Switcher & MJPEG Streaming.

Cara menjalankan:
- Lihat seluruh preset video & live streaming:
    python main.py --list-sources

- Mode Visual (OpenCV — bisa langsung switch pakai tombol 1-5 / n / p):
    python main.py --preset patung_kuda --loop
    python main.py --preset screen_recording --loop
    python main.py --preset webcam
    python main.py --source "rtsp://..."

- Mode API + Live Streaming Web Viewer (http://localhost:8000/stream):
    python main.py --mode api --port 8000
    python main.py --mode api --preset screen_recording --port 8000
"""

from src.apps.full_architecture import (
    ArchitectureConfig,
    app,
    create_app,
    run_cli,
)

__all__ = ["app", "create_app", "ArchitectureConfig", "run_cli"]

if __name__ == "__main__":
    run_cli()
