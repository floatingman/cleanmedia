"""Interval arithmetic: padding, merging, and cleanup."""
from __future__ import annotations

from .models import TimeInterval


def add_padding(
    intervals: list[TimeInterval],
    padding_sec: float,
    duration: float,
) -> list[TimeInterval]:
    """Expand each interval by *padding_sec* on both sides, clamped to [0, duration]."""
    result: list[TimeInterval] = []
    for iv in intervals:
        result.append(
            TimeInterval(
                start=max(0.0, iv.start - padding_sec),
                end=min(duration, iv.end + padding_sec),
                matched_text=iv.matched_text,
                matched_words=iv.matched_words,
            )
        )
    return result


def merge_overlapping(intervals: list[TimeInterval]) -> list[TimeInterval]:
    """Sort and merge any overlapping or adjacent intervals.

    The matched_words lists are combined; matched_text is taken from the
    first interval in each merged group.
    """
    if not intervals:
        return []

    sorted_ivs = sorted(intervals, key=lambda iv: iv.start)
    merged: list[TimeInterval] = [
        TimeInterval(
            start=sorted_ivs[0].start,
            end=sorted_ivs[0].end,
            matched_text=sorted_ivs[0].matched_text,
            matched_words=list(sorted_ivs[0].matched_words),
        )
    ]

    for iv in sorted_ivs[1:]:
        current = merged[-1]
        if iv.start <= current.end:
            # Overlapping or touching – extend the current window
            current.end = max(current.end, iv.end)
            current.matched_words = list(
                dict.fromkeys(current.matched_words + iv.matched_words)
            )
        else:
            merged.append(
                TimeInterval(
                    start=iv.start,
                    end=iv.end,
                    matched_text=iv.matched_text,
                    matched_words=list(iv.matched_words),
                )
            )

    return merged


def merge_nearby(intervals: list[TimeInterval], max_gap_sec: float) -> list[TimeInterval]:
    """Merge intervals separated by at most *max_gap_sec*.

    This bridges nearby detections into continuous scenes, avoiding
    flicker when a detector misses intermediate frames.
    """
    if not intervals or max_gap_sec <= 0:
        return intervals

    sorted_ivs = sorted(intervals, key=lambda iv: iv.start)
    merged: list[TimeInterval] = [
        TimeInterval(
            start=sorted_ivs[0].start,
            end=sorted_ivs[0].end,
            matched_text=sorted_ivs[0].matched_text,
            matched_words=list(sorted_ivs[0].matched_words),
        )
    ]

    for iv in sorted_ivs[1:]:
        current = merged[-1]
        if iv.start <= current.end + max_gap_sec:
            current.end = max(current.end, iv.end)
            current.matched_words = list(
                dict.fromkeys(current.matched_words + iv.matched_words)
            )
        else:
            merged.append(
                TimeInterval(
                    start=iv.start,
                    end=iv.end,
                    matched_text=iv.matched_text,
                    matched_words=list(iv.matched_words),
                )
            )

    return merged


def finalize(
    intervals: list[TimeInterval],
    padding_sec: float,
    duration: float,
    min_gap_sec: float = 0.05,
    scene_merge_gap_sec: float = 0.0,
) -> list[TimeInterval]:
    """Apply padding, merge overlaps, optionally bridge nearby scenes, and drop sub-50ms windows."""
    padded = add_padding(intervals, padding_sec, duration)
    merged = merge_overlapping(padded)
    if scene_merge_gap_sec > 0:
        merged = merge_nearby(merged, scene_merge_gap_sec)
    # Remove intervals too short to be audible
    return [iv for iv in merged if (iv.end - iv.start) >= min_gap_sec]
