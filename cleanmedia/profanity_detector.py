"""Match profanity against subtitle cues or transcript segments."""
from __future__ import annotations

import re
from typing import Union

from .config import Config
from .models import SubtitleEntry, TimeInterval, TranscriptSegment, TranscriptWord


def compute_whisper_windows(
    hits: list[TimeInterval],
    window_padding_sec: float = 5.0,
    duration: float = float("inf"),
) -> list[tuple[float, float]]:
    """Convert profanity hits into merged time windows for Whisper transcription.

    Each hit is expanded by *window_padding_sec* on both sides, clamped to
    ``[0, duration]``, then overlapping windows are merged.
    """
    if not hits:
        return []

    raw = [
        (max(0.0, h.start - window_padding_sec), min(duration, h.end + window_padding_sec))
        for h in hits
    ]
    raw.sort()

    merged: list[tuple[float, float]] = [raw[0]]
    for start, end in raw[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    return merged


def _normalize(text: str) -> str:
    """Lowercase and strip punctuation for matching."""
    return re.sub(r"[^\w\s]", "", text.lower())


def _find_matches(text: str, config: Config) -> list[str]:
    """Return all blacklisted words/phrases found in *text*."""
    normalized = _normalize(text)
    found: list[str] = []
    # Phrase matching first (longer matches take priority visually)
    for phrase in config.phrases:
        if phrase in normalized:
            found.append(phrase)
    # Word matching (whole-word boundary)
    tokens = set(normalized.split())
    for word in config.words:
        if word in tokens:
            found.append(word)
    return found


def detect_from_subtitles(
    entries: list[SubtitleEntry], config: Config
) -> list[TimeInterval]:
    """Produce mute intervals from subtitle cues."""
    intervals: list[TimeInterval] = []
    for entry in entries:
        matches = _find_matches(entry.text, config)
        if matches:
            intervals.append(
                TimeInterval(
                    start=entry.start,
                    end=entry.end,
                    matched_text=entry.text,
                    matched_words=matches,
                )
            )
    return intervals


def detect_from_transcript(
    segments: list[TranscriptSegment], config: Config
) -> list[TimeInterval]:
    """Produce mute intervals from Whisper transcript segments.

    When word-level timestamps are present, we mute only the individual word
    window rather than the entire segment, keeping silence surgical.
    """
    intervals: list[TimeInterval] = []

    for seg in segments:
        matches = _find_matches(seg.text, config)
        if not matches:
            continue

        if seg.words:
            # Word-level: find the specific words and mute their windows
            intervals.extend(_word_level_intervals(seg, config))
        else:
            # Segment-level fallback: mute the whole segment
            intervals.append(
                TimeInterval(
                    start=seg.start,
                    end=seg.end,
                    matched_text=seg.text,
                    matched_words=matches,
                )
            )

    return intervals


def _word_level_intervals(
    seg: TranscriptSegment, config: Config
) -> list[TimeInterval]:
    """Return per-word mute intervals for a segment that has word timestamps."""
    intervals: list[TimeInterval] = []
    all_terms = set(config.words) | set(config.phrases)

    # Build a sliding window over word tokens to catch multi-word phrases
    words: list[TranscriptWord] = seg.words
    n = len(words)

    matched_indices: set[int] = set()

    # Check phrases (multi-word) first
    for phrase in config.phrases:
        phrase_tokens = phrase.split()
        plen = len(phrase_tokens)
        for i in range(n - plen + 1):
            window_text = " ".join(
                _normalize(w.word) for w in words[i : i + plen]
            )
            if window_text == phrase:
                start = words[i].start
                end = words[i + plen - 1].end
                intervals.append(
                    TimeInterval(
                        start=start,
                        end=end,
                        matched_text=window_text,
                        matched_words=[phrase],
                    )
                )
                for j in range(i, i + plen):
                    matched_indices.add(j)

    # Single-word matches
    for i, w in enumerate(words):
        if i in matched_indices:
            continue
        norm = _normalize(w.word)
        if norm in config.words:
            intervals.append(
                TimeInterval(
                    start=w.start,
                    end=w.end,
                    matched_text=w.word,
                    matched_words=[norm],
                )
            )

    return intervals
