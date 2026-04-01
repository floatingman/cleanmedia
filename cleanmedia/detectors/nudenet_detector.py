"""NudeNet detector backend."""
from __future__ import annotations

from pathlib import Path

from .base import BaseDetector, Detection, FrameResult


class NudeNetDetector(BaseDetector):
    """Wraps the nudenet NudeDetector for per-region body-part detection."""

    name = "nudenet"

    def __init__(self) -> None:
        self._model = None

    def load(self) -> None:
        try:
            from nudenet import NudeDetector  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "nudenet is not installed. Run: pip install nudenet"
            ) from exc
        self._model = NudeDetector()

    def detect(self, frame_path: Path) -> FrameResult:
        assert self._model is not None, "call load() first"
        raw = self._model.detect(str(frame_path))
        detections = [
            Detection(
                label=d["class"],
                score=float(d.get("score", 0)),
                detector=self.name,
            )
            for d in raw
        ]
        return FrameResult(detections=detections)

    def unload(self) -> None:
        self._model = None
