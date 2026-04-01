"""Detector discovery and lazy instantiation."""
from __future__ import annotations

from .base import BaseDetector


def get_available() -> list[str]:
    """Return names of detectors whose dependencies are importable."""
    available: list[str] = []

    try:
        import nudenet  # type: ignore[import-untyped] # noqa: F401
        available.append("nudenet")
    except ImportError:
        pass

    try:
        import transformers  # type: ignore[import-untyped] # noqa: F401
        available.append("vit_nsfw")
        available.append("siglip_violence")
        available.append("vit_violence")
    except ImportError:
        pass

    return available


def create_detector(name: str, **kwargs) -> BaseDetector:
    """Create a detector instance by name. Raises ValueError for unknown names."""
    if name == "nudenet":
        from .nudenet_detector import NudeNetDetector
        return NudeNetDetector()
    elif name == "vit_nsfw":
        from .vit_detector import ViTNSFWDetector
        return ViTNSFWDetector(
            model_id=kwargs.get("model_id", "falconsai/nsfw_image_detection"),
            device=kwargs.get("device", "auto"),
        )
    elif name == "siglip_violence":
        from .siglip_violence_detector import SigLIPViolenceDetector
        return SigLIPViolenceDetector(
            model_id=kwargs.get("model_id", "Ateeqq/nsfw-image-detection"),
            device=kwargs.get("device", "auto"),
        )
    elif name == "vit_violence":
        from .vit_violence_detector import ViTViolenceDetector
        return ViTViolenceDetector(
            model_id=kwargs.get("model_id", "jaranohaal/vit-base-violence-detection"),
            device=kwargs.get("device", "auto"),
        )
    else:
        raise ValueError(f"Unknown detector: {name!r}")
