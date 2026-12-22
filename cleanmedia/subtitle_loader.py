"""Load subtitle cues from sidecar SRT files or embedded subtitle tracks."""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from .models import SubtitleEntry


# ---------------------------------------------------------------------------
# SRT / ASS / SSA parsing
# ---------------------------------------------------------------------------

_SRT_TIMESTAMP = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
_HTML_TAG = re.compile(r"<[^>]+>")
_ASS_STYLE_PREFIX = re.compile(r"^\{[^}]*\}")  # {override blocks}


def _ts_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _clean_text(raw: str) -> str:
    """Strip HTML tags and ASS override blocks, collapse whitespace."""
    text = _HTML_TAG.sub("", raw)
    text = _ASS_STYLE_PREFIX.sub("", text)
    return " ".join(text.split())


def parse_srt(text: str) -> list[SubtitleEntry]:
    """Parse an SRT (or extracted-SRT) string into SubtitleEntry objects."""
    entries: list[SubtitleEntry] = []
    # Split on blank lines; each block is one cue
    blocks = re.split(r"\n\s*\n", text.strip())
    for block in blocks:
        lines = block.strip().splitlines()
        if len(lines) < 2:
            continue
        # Find the timing line
        timing_line = None
        text_start = 0
        for idx, line in enumerate(lines):
            if "-->" in line:
                timing_line = line
                text_start = idx + 1
                break
        if timing_line is None:
            continue
        timestamps = _SRT_TIMESTAMP.findall(timing_line)
        if len(timestamps) < 2:
            continue
        start = _ts_to_sec(*timestamps[0])
        end = _ts_to_sec(*timestamps[1])
        raw_text = " ".join(lines[text_start:])
        cleaned = _clean_text(raw_text)
        if cleaned:
            entries.append(SubtitleEntry(start=start, end=end, text=cleaned))
    return entries


def parse_ass(text: str) -> list[SubtitleEntry]:
    """Parse ASS/SSA subtitle format into SubtitleEntry objects."""
    entries: list[SubtitleEntry] = []
    in_events = False
    format_fields: list[str] = []

    for line in text.splitlines():
        line = line.strip()
        if line.lower() == "[events]":
            in_events = True
            continue
        if in_events and line.lower().startswith("format:"):
            format_fields = [f.strip().lower() for f in line[7:].split(",")]
            continue
        if in_events and line.lower().startswith("dialogue:"):
            if not format_fields:
                continue
            values = line[9:].split(",", len(format_fields) - 1)
            row = dict(zip(format_fields, values))
            start_raw = row.get("start", "")
            end_raw = row.get("end", "")
            text_raw = row.get("text", "")
            try:
                start = _ass_ts(start_raw.strip())
                end = _ass_ts(end_raw.strip())
            except ValueError:
                continue
            cleaned = _clean_text(text_raw.replace("\\N", " ").replace("\\n", " "))
            if cleaned:
                entries.append(SubtitleEntry(start=start, end=end, text=cleaned))
    return entries


def _ass_ts(ts: str) -> float:
    """Convert ASS timestamp H:MM:SS.cc to seconds."""
    m = re.match(r"(\d+):(\d{2}):(\d{2})\.(\d{2})", ts)
    if not m:
        raise ValueError(f"Bad ASS timestamp: {ts!r}")
    h, mn, s, cs = m.groups()
    return int(h) * 3600 + int(mn) * 60 + int(s) + int(cs) / 100.0


# ---------------------------------------------------------------------------
# Loading from file or extraction
# ---------------------------------------------------------------------------

def load_sidecar(video_path: Path) -> list[SubtitleEntry] | None:
    """Try to load a sidecar subtitle file next to *video_path*.

    Checks for .srt, .ass, .ssa with the same stem.
    Returns None if nothing found.
    """
    stem = video_path.with_suffix("")
    for ext, parser in [(".srt", parse_srt), (".ass", parse_ass), (".ssa", parse_ass)]:
        # String concat, not with_suffix(): with_suffix replaces the last dot
        # segment, so "Release.480P.Group.mkv" would look up "Release.480P.srt"
        # and never find the real sidecar "Release.480P.Group.srt".
        candidate = Path(f"{stem}{ext}")
        if candidate.exists():
            raw = candidate.read_text(errors="replace")
            entries = parser(raw)
            if entries:
                return entries
    return None


def extract_embedded(video_path: Path, stream_index: int) -> list[SubtitleEntry] | None:
    """Extract subtitle stream *stream_index* from *video_path* to a temp SRT.

    Returns None on failure or if the result is empty.
    """
    with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-map", f"0:{stream_index}",
        "-c:s", "srt",
        str(tmp_path),
    ]
    try:
        subprocess.run(
            cmd, capture_output=True, check=True, timeout=120
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        tmp_path.unlink(missing_ok=True)
        return None

    try:
        raw = tmp_path.read_text(errors="replace")
        entries = parse_srt(raw)
        return entries if entries else None
    finally:
        tmp_path.unlink(missing_ok=True)
