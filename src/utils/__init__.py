"""Utility modules (video/stream source switching, etc.)."""

from src.utils.video_source import (
    SourceSpec,
    VideoSourceManager,
    list_available_presets,
    resolve_source_spec,
)

__all__ = [
    "SourceSpec",
    "VideoSourceManager",
    "list_available_presets",
    "resolve_source_spec",
]
