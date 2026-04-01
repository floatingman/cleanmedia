"""Shared data structures."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class TimeInterval:
    """A half-open time window [start, end) in seconds."""

    start: float
    end: float
    matched_text: str = ""
    matched_words: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "matched_text": self.matched_text,
            "matched_words": self.matched_words,
        }


@dataclass
class SubtitleEntry:
    """One subtitle cue with its timing."""

    start: float  # seconds
    end: float
    text: str


@dataclass
class TranscriptWord:
    word: str
    start: float
    end: float


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    words: list[TranscriptWord] = field(default_factory=list)


@dataclass
class ScanResult:
    """Complete scan output – persisted as the sidecar JSON."""

    input_file: str
    input_hash: str
    duration_seconds: float
    analysis_source: str  # "subtitle_sidecar" | "subtitle_embedded" | "whisper"
    intervals: list[TimeInterval]
    nudity_intervals: list[TimeInterval] = field(default_factory=list)
    nudity_source: str = ""  # "nudenet" or ""
    violence_intervals: list[TimeInterval] = field(default_factory=list)
    violence_source: str = ""
    output_file: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "input_file": self.input_file,
            "input_hash": self.input_hash,
            "duration_seconds": round(self.duration_seconds, 3),
            "analysis_source": self.analysis_source,
            "intervals": [iv.to_dict() for iv in self.intervals],
            "nudity_source": self.nudity_source,
            "nudity_intervals": [iv.to_dict() for iv in self.nudity_intervals],
            "violence_source": self.violence_source,
            "violence_intervals": [iv.to_dict() for iv in self.violence_intervals],
            "output_file": self.output_file,
            "created_at": self.created_at,
        }

    def save(self, path: Path) -> None:
        """Write JSON sidecar to *path*."""
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "ScanResult":
        """Load a previously saved sidecar file."""
        data = json.loads(path.read_text())

        def _load_intervals(key: str) -> list[TimeInterval]:
            return [
                TimeInterval(
                    start=iv["start"],
                    end=iv["end"],
                    matched_text=iv.get("matched_text", ""),
                    matched_words=iv.get("matched_words", []),
                )
                for iv in data.get(key, [])
            ]

        return cls(
            input_file=data["input_file"],
            input_hash=data["input_hash"],
            duration_seconds=data["duration_seconds"],
            analysis_source=data["analysis_source"],
            intervals=_load_intervals("intervals"),
            nudity_intervals=_load_intervals("nudity_intervals"),
            nudity_source=data.get("nudity_source", ""),
            violence_intervals=_load_intervals("violence_intervals"),
            violence_source=data.get("violence_source", ""),
            output_file=data.get("output_file"),
            created_at=data.get("created_at", ""),
        )
