"""Abstract base class and data structures for frame-level detectors."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Detection:
    """A single per-region detection (localization models like NudeNet)."""

    label: str          # normalized category e.g. "FEMALE_BREAST_EXPOSED"
    score: float        # 0.0-1.0
    detector: str       # name of detector that produced this


@dataclass
class FrameResult:
    """Combined result from a single detector on a single frame."""

    detections: list[Detection] = field(default_factory=list)
    is_nsfw: bool = False       # frame-level flag (classification models)
    nsfw_score: float = 0.0     # frame-level probability


class BaseDetector(ABC):
    """Abstract base for all frame-level detectors."""

    name: str = "base"
    weight: float = 1.0

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory."""

    @abstractmethod
    def detect(self, frame_path: Path) -> FrameResult:
        """Run detection on a single frame image."""

    def unload(self) -> None:
        """Release model resources (optional)."""
