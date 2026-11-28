"""
Entrypoint utama proyek Crowd Monitoring (YOLO26 + DeepSORT + CSRNet).

Cara menjalankan:
- Mode Visual (OpenCV):
    python main.py
    python main.py --source "data/sample_videos/Screen Recording 2026-11-28 175810.mp4" --no-roi
    python main.py --save-output outputs/result.mp4

- Mode API (FastAPI):
    python main.py --mode api --port 8000
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

from src.apps.full_architecture import (
    ArchitectureConfig,
    DEFAULT_VIDEO_PATH,
    app,
    create_app,
    parse_args,
    run_visual_mode,
)

__all__ = ["app", "create_app", "ArchitectureConfig"]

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
