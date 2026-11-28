"""
Video Frame Cropper Utility
===========================
Memotong area yang tidak diinginkan pada video rekaman layar (seperti header/tab/address bar Chrome,
border samping, atau taskbar) agar tersisa area video CCTV murni.

Cara menjalankan:
1. Mode Interaktif (drag kotak area video pakai mouse, lalu tekan ENTER/SPACE):
    python scripts/crop_video.py --input "data/sample_videos/JPO-Merdeka-Barat-507357_9 - Google Chrome 2025-02-20 16-44-13.mp4"
    python scripts/crop_video.py --input "data/sample_videos/Screen Recording 2026-11-28 175810.mp4"

2. Mode Margin Cepat (misalnya buang 120px header Chrome di atas):
    python scripts/crop_video.py --input "data/sample_videos/JPO-Merdeka-Barat-507357_9 - Google Chrome 2025-02-20 16-44-13.mp4" --top 120

3. Mode Koordinat Eksak (x,y,w,h):
    python scripts/crop_video.py --input "data/sample_videos/Screen Recording 2026-11-28 175810.mp4" --box 0,90,1414,618

4. Preview 1 frame hasil crop saja (tanpa memproses seluruh video):
    python scripts/crop_video.py --input "data/sample_videos/JPO-Merdeka-Barat-507357_9 - Google Chrome 2025-02-20 16-44-13.mp4" --top 120 --preview-only
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np

from config.paths import DEFAULT_SAMPLE_VIDEO_PATH, OUTPUTS_DIR


def parse_box(box_str: str) -> Tuple[int, int, int, int]:
    parts = [int(p.strip()) for p in box_str.split(",")]
    if len(parts) != 4:
        raise ValueError("Format --box harus 'x,y,w,h' (contoh: 0,120,1920,900).")
    return parts[0], parts[1], parts[2], parts[3]


def read_preview_frame(video_path: Path, frame_index: int) -> Tuple[np.ndarray, int, int, float, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    target_idx = max(0, min(frame_index, max(0, total_frames - 1)))
    if target_idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)

    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise RuntimeError(f"Tidak dapat membaca frame dari video: {video_path}")

    return frame, width, height, fps, total_frames


def select_crop_interactive(frame: np.ndarray, max_display_w: int = 1280, max_display_h: int = 720) -> Tuple[int, int, int, int]:
    orig_h, orig_w = frame.shape[:2]
    scale = min(1.0, max_display_w / orig_w, max_display_h / orig_h)
    disp = (
        cv2.resize(frame, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else frame.copy()
    )

    # Tampilkan petunjuk singkat di layar preview
    guide = disp.copy()
    cv2.rectangle(guide, (8, 8), (620, 44), (15, 15, 15), -1)
    cv2.putText(
        guide,
        "Drag area video bersih -> tekan ENTER/SPACE (ESC batal)",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 180),
        2,
        cv2.LINE_AA,
    )

    window_name = "Pilih Area Crop Video (Drag Mouse -> ENTER)"
    rx, ry, rw, rh = cv2.selectROI(window_name, guide, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(window_name)

    if rw <= 0 or rh <= 0:
        raise RuntimeError("Pemilihan area crop dibatalkan oleh pengguna.")

    x = int(round(rx / scale))
    y = int(round(ry / scale))
    w = int(round(rw / scale))
    h = int(round(rh / scale))

    # Pastikan tetap dalam batas dimensi asli
    x = max(0, min(x, orig_w - 2))
    y = max(0, min(y, orig_h - 2))
    w = max(2, min(w, orig_w - x))
    h = max(2, min(h, orig_h - y))
    return x, y, w, h


def resolve_crop_box(
    args: argparse.Namespace,
    frame: np.ndarray,
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    if args.box:
        x, y, w, h = parse_box(args.box)
    elif any(v > 0 for v in (args.top, args.bottom, args.left, args.right)):
        x = args.left
        y = args.top
        w = width - args.left - args.right
        h = height - args.top - args.bottom
    else:
        print("Membuka jendela pemilihan area crop interaktif...")
        x, y, w, h = select_crop_interactive(frame)

    if x < 0 or y < 0 or w <= 0 or h <= 0 or (x + w) > width or (y + h) > height:
        raise ValueError(
            f"Koordinat crop tidak valid: x={x}, y={y}, w={w}, h={h} untuk video {width}x{height}."
        )

    # Beberapa codec MP4 bekerja lebih stabil dengan dimensi genap
    if args.even_dims:
        w = w - (w % 2)
        h = h - (h % 2)

    return x, y, w, h


def crop_video(
    input_path: Path,
    output_path: Path,
    box: Tuple[int, int, int, int],
    fps: float,
    total_frames: int,
) -> None:
    x, y, w, h = box
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video input: {input_path}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Gagal membuat video output: {output_path}")

    processed = 0
    t0 = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cropped = frame[y : y + h, x : x + w]
            writer.write(cropped)
            processed += 1

            if processed == 1 or processed % 100 == 0 or (total_frames > 0 and processed == total_frames):
                pct = (processed / total_frames * 100.0) if total_frames > 0 else 0.0
                elapsed = time.perf_counter() - t0
                print(f"Progress: {processed}/{total_frames} frame ({pct:.1f}%) - {elapsed:.1f}s")
    finally:
        cap.release()
        writer.release()

    total_time = time.perf_counter() - t0
    print("\nCrop video selesai!")
    print(f"  Input  : {input_path}")
    print(f"  Output : {output_path}")
    print(f"  Ukuran : {w}x{h} @ {fps:.2f} FPS ({processed} frame, {total_time:.1f}s)")


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_cropped{input_path.suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Potong (crop) frame video untuk menghapus header Chrome / border rekaman layar."
    )
    parser.add_argument(
        "--input",
        "-i",
        default=str(DEFAULT_SAMPLE_VIDEO_PATH),
        help="Path video input yang ingin dipotong.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="",
        help="Path video hasil crop (default: <nama_asli>_cropped.mp4 di folder yang sama).",
    )
    parser.add_argument("--top", type=int, default=0, help="Jumlah piksel dipotong dari atas (mis. header Chrome).")
    parser.add_argument("--bottom", type=int, default=0, help="Jumlah piksel dipotong dari bawah (mis. taskbar).")
    parser.add_argument("--left", type=int, default=0, help="Jumlah piksel dipotong dari kiri.")
    parser.add_argument("--right", type=int, default=0, help="Jumlah piksel dipotong dari kanan.")
    parser.add_argument(
        "--box",
        default="",
        help="Koordinat crop eksak format 'x,y,w,h' (melewati mode interaktif).",
    )
    parser.add_argument(
        "--preview-frame",
        type=int,
        default=30,
        help="Nomor frame untuk preview pemilihan area crop (default: 30).",
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Hanya simpan 1 gambar preview hasil crop ke outputs/crop_preview.jpg tanpa memproses seluruh video.",
    )
    parser.add_argument(
        "--no-even-dims",
        dest="even_dims",
        action="store_false",
        help="Jangan bulatkan lebar/tinggi hasil crop ke angka genap.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Video input tidak ditemukan: {input_path}")

    frame, width, height, fps, total_frames = read_preview_frame(input_path, args.preview_frame)
    print(f"Video input: {input_path.name} ({width}x{height} @ {fps:.2f} FPS, {total_frames} frame)")

    x, y, w, h = resolve_crop_box(args, frame, width, height)
    top, bottom = y, height - (y + h)
    left, right = x, width - (x + w)

    print(f"Area crop terpilih: box={x},{y},{w},{h} | margin: --top {top} --bottom {bottom} --left {left} --right {right}")

    if args.preview_only:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        preview_out = OUTPUTS_DIR / f"{input_path.stem}_crop_preview.jpg"
        cropped_preview = frame[y : y + h, x : x + w]
        cv2.imwrite(str(preview_out), cropped_preview)
        print(f"Preview frame tersimpan di: {preview_out} ({w}x{h})")
        return

    output_path = Path(args.output).resolve() if args.output else default_output_path(input_path)
    crop_video(input_path, output_path, (x, y, w, h), fps, total_frames)


if __name__ == "__main__":
    main()
