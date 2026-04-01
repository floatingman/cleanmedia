"""Probe a media file with ffprobe and compute a stable fingerprint."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


class ProbeError(RuntimeError):
    pass


def probe(file_path: Path) -> dict[str, Any]:
    """Return the full ffprobe JSON output for *file_path*."""
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        raise ProbeError(f"ffprobe failed: {exc.stderr.strip()}") from exc
    return json.loads(result.stdout)


def get_duration(probe_data: dict[str, Any]) -> float:
    """Extract total duration in seconds from ffprobe output."""
    fmt = probe_data.get("format", {})
    if "duration" in fmt:
        return float(fmt["duration"])
    # Fall back to the first stream that carries duration
    for stream in probe_data.get("streams", []):
        if "duration" in stream:
            return float(stream["duration"])
    raise ProbeError("Could not determine file duration from ffprobe output.")


def get_subtitle_tracks(probe_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Return all subtitle stream entries from *probe_data*."""
    return [
        s for s in probe_data.get("streams", [])
        if s.get("codec_type") == "subtitle"
    ]


def get_audio_tracks(probe_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Return all audio stream entries from *probe_data*."""
    return [
        s for s in probe_data.get("streams", [])
        if s.get("codec_type") == "audio"
    ]


_ENGLISH_TAGS = {"eng", "en", "english"}


def pick_english_stream(streams: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the best English stream from *streams*, or None if empty.

    Priority:
      1. Stream tagged as default AND English
      2. First stream tagged as English
      3. First stream with no language tag (assume English)
      4. First stream overall (last resort)
    """
    if not streams:
        return None

    def lang(s: dict) -> str:
        return s.get("tags", {}).get("language", "").lower().strip()

    def is_english(s: dict) -> bool:
        return lang(s) in _ENGLISH_TAGS

    def is_default(s: dict) -> bool:
        return s.get("disposition", {}).get("default", 0) == 1

    # 1. Default + English
    for s in streams:
        if is_default(s) and is_english(s):
            return s
    # 2. Any English
    for s in streams:
        if is_english(s):
            return s
    # 3. No language tag (assume English)
    for s in streams:
        if not lang(s):
            return s
    # 4. Fallback
    return streams[0]


def is_text_subtitle(stream: dict[str, Any]) -> bool:
    """Return True for codecs we can parse as text (SRT/ASS/SSA/WebVTT)."""
    text_codecs = {"subrip", "ass", "ssa", "webvtt", "mov_text", "text"}
    return stream.get("codec_name", "").lower() in text_codecs


def compute_hash(file_path: Path, chunk_size: int = 10 * 1024 * 1024) -> str:
    """Return a SHA-256 hex digest of the first *chunk_size* bytes.

    Reading only the first 10 MB keeps this fast on large files while still
    producing a stable fingerprint for the same file.
    """
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        data = fh.read(chunk_size)
        h.update(data)
    return h.hexdigest()
