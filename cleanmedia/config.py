"""Load and hold runtime configuration."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

_DEFAULT_PROFANITY = Path(__file__).parent.parent / "config" / "profanity.json"
_DEFAULT_NUDITY = Path(__file__).parent.parent / "config" / "nudity.json"
_DEFAULT_VIOLENCE = Path(__file__).parent.parent / "config" / "violence.json"


@dataclass
class Config:
    """Profanity / audio detection configuration."""

    words: list[str] = field(default_factory=list)
    phrases: list[str] = field(default_factory=list)
    padding_ms: int = 200
    whisper_model: str = "base"
    hybrid_window_padding_sec: float = 5.0

    @property
    def padding_sec(self) -> float:
        return self.padding_ms / 1000.0

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        source = path if (path and path.exists()) else _DEFAULT_PROFANITY
        if not source.exists():
            return cls()
        data = json.loads(source.read_text())
        return cls(
            words=[w.lower() for w in data.get("words", [])],
            phrases=[p.lower() for p in data.get("phrases", [])],
            padding_ms=int(data.get("padding_ms", 200)),
            whisper_model=data.get("whisper_model", "base"),
            hybrid_window_padding_sec=float(data.get("hybrid_window_padding_sec", 5.0)),
        )


@dataclass
class NudityConfig:
    """Nudity / video detection configuration."""

    enabled_categories: list[str] = field(default_factory=lambda: [
        "FEMALE_BREAST_EXPOSED",
        "FEMALE_GENITALIA_EXPOSED",
        "MALE_GENITALIA_EXPOSED",
        "ANUS_EXPOSED",
        "BUTTOCKS_EXPOSED",
    ])
    confidence_threshold: float = 0.5
    sample_fps: float = 2.0
    padding_ms: int = 500
    scene_merge_gap_ms: int = 5000
    frame_width: int = 640

    # Multi-detector / ensemble
    detectors: list[str] = field(default_factory=lambda: ["nudenet"])
    detector_weights: dict[str, float] = field(default_factory=dict)
    ensemble_strategy: str = "weighted_average"  # "weighted_average"|"unanimous"|"any"

    # Temporal consistency
    temporal_enabled: bool = False
    temporal_window: int = 5
    temporal_min_flagged: int = 3

    # Frame extraction
    extraction_mode: str = "fixed_fps"  # "fixed_fps"|"keyframe"|"auto"
    keyframe_scene_threshold: float = 30.0
    keyframe_max_interval_sec: float = 2.0
    keyframe_min_interval_sec: float = 0.5

    # Device
    device: str = "auto"  # "auto"|"cpu"|"cuda"

    @property
    def padding_sec(self) -> float:
        return self.padding_ms / 1000.0

    @property
    def scene_merge_gap_sec(self) -> float:
        return self.scene_merge_gap_ms / 1000.0

    @classmethod
    def load(cls, path: Path | None = None) -> "NudityConfig":
        source = path if (path and path.exists()) else _DEFAULT_NUDITY
        if not source.exists():
            return cls()
        data = json.loads(source.read_text())
        return cls(
            enabled_categories=data.get("enabled_categories", cls().enabled_categories),
            confidence_threshold=float(data.get("confidence_threshold", 0.5)),
            sample_fps=float(data.get("sample_fps", 2.0)),
            padding_ms=int(data.get("padding_ms", 500)),
            scene_merge_gap_ms=int(data.get("scene_merge_gap_ms", 5000)),
            frame_width=int(data.get("frame_width", 640)),
            detectors=data.get("detectors", ["nudenet"]),
            detector_weights=data.get("detector_weights", {}),
            ensemble_strategy=data.get("ensemble_strategy", "weighted_average"),
            temporal_enabled=bool(data.get("temporal_enabled", False)),
            temporal_window=int(data.get("temporal_window", 5)),
            temporal_min_flagged=int(data.get("temporal_min_flagged", 3)),
            extraction_mode=data.get("extraction_mode", "fixed_fps"),
            keyframe_scene_threshold=float(data.get("keyframe_scene_threshold", 30.0)),
            keyframe_max_interval_sec=float(data.get("keyframe_max_interval_sec", 2.0)),
            keyframe_min_interval_sec=float(data.get("keyframe_min_interval_sec", 0.5)),
            device=data.get("device", "auto"),
        )


@dataclass
class ViolenceConfig:
    """Violence / gore detection configuration."""

    enabled_categories: list[str] = field(default_factory=lambda: [
        "GORE_BLOODSHED",
        "VIOLENCE_FIGHTING",
    ])
    confidence_threshold: float = 0.5
    sample_fps: float = 2.0
    padding_ms: int = 500
    scene_merge_gap_ms: int = 5000
    frame_width: int = 640

    # Multi-detector / ensemble
    detectors: list[str] = field(default_factory=lambda: ["siglip_violence"])
    detector_weights: dict[str, float] = field(default_factory=dict)
    ensemble_strategy: str = "weighted_average"

    # Temporal consistency
    temporal_enabled: bool = False
    temporal_window: int = 5
    temporal_min_flagged: int = 3

    # Frame extraction
    extraction_mode: str = "fixed_fps"
    keyframe_scene_threshold: float = 30.0
    keyframe_max_interval_sec: float = 2.0
    keyframe_min_interval_sec: float = 0.5

    # Device
    device: str = "auto"

    @property
    def padding_sec(self) -> float:
        return self.padding_ms / 1000.0

    @property
    def scene_merge_gap_sec(self) -> float:
        return self.scene_merge_gap_ms / 1000.0

    @classmethod
    def load(cls, path: Path | None = None) -> "ViolenceConfig":
        source = path if (path and path.exists()) else _DEFAULT_VIOLENCE
        if not source.exists():
            return cls()
        data = json.loads(source.read_text())
        return cls(
            enabled_categories=data.get("enabled_categories", cls().enabled_categories),
            confidence_threshold=float(data.get("confidence_threshold", 0.5)),
            sample_fps=float(data.get("sample_fps", 2.0)),
            padding_ms=int(data.get("padding_ms", 500)),
            scene_merge_gap_ms=int(data.get("scene_merge_gap_ms", 5000)),
            frame_width=int(data.get("frame_width", 640)),
            detectors=data.get("detectors", ["siglip_violence"]),
            detector_weights=data.get("detector_weights", {}),
            ensemble_strategy=data.get("ensemble_strategy", "weighted_average"),
            temporal_enabled=bool(data.get("temporal_enabled", False)),
            temporal_window=int(data.get("temporal_window", 5)),
            temporal_min_flagged=int(data.get("temporal_min_flagged", 3)),
            extraction_mode=data.get("extraction_mode", "fixed_fps"),
            keyframe_scene_threshold=float(data.get("keyframe_scene_threshold", 30.0)),
            keyframe_max_interval_sec=float(data.get("keyframe_max_interval_sec", 2.0)),
            keyframe_min_interval_sec=float(data.get("keyframe_min_interval_sec", 0.5)),
            device=data.get("device", "auto"),
        )
