"""Pluggable nudity / NSFW detector backends."""
from __future__ import annotations

from .base import BaseDetector, Detection, FrameResult
from .registry import create_detector, get_available

__all__ = [
    "BaseDetector",
    "Detection",
    "FrameResult",
    "create_detector",
    "get_available",
]
