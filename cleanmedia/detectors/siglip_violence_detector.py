"""SigLIP2-based violence/gore image classification detector."""
from __future__ import annotations

from pathlib import Path

from .base import BaseDetector, FrameResult


class SigLIPViolenceDetector(BaseDetector):
    """Wraps Ateeqq/nsfw-image-detection SigLIP2 multi-label classifier."""

    name = "siglip_violence"

    def __init__(
        self,
        model_id: str = "Ateeqq/nsfw-image-detection",
        device: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._pipeline = None

    def load(self) -> None:
        try:
            from transformers import pipeline as hf_pipeline  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "transformers is not installed. Run: pip install transformers Pillow"
            ) from exc

        device_arg: int | str
        if self.device == "auto":
            try:
                import torch
                device_arg = 0 if torch.cuda.is_available() else "cpu"
            except ImportError:
                device_arg = "cpu"
        elif self.device == "cuda":
            device_arg = 0
        else:
            device_arg = "cpu"

        self._pipeline = hf_pipeline(
            "image-classification",
            model=self.model_id,
            device=device_arg,
        )

    def detect(self, frame_path: Path) -> FrameResult:
        assert self._pipeline is not None, "call load() first"
        from PIL import Image  # type: ignore[import-untyped]

        img = Image.open(frame_path).convert("RGB")
        results = self._pipeline(img)

        nsfw_score = 0.0
        for r in results:
            if r["label"].lower() == "gore_bloodshed_violent":
                nsfw_score = float(r["score"])
                break

        return FrameResult(
            detections=[],
            is_nsfw=nsfw_score > 0.5,
            nsfw_score=nsfw_score,
        )

    def unload(self) -> None:
        self._pipeline = None
