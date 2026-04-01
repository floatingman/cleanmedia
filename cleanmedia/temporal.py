"""Temporal consistency filter for frame-level detection results."""
from __future__ import annotations

from .ensemble import EnsembleDecision


def apply_temporal_consistency(
    frame_decisions: list[tuple[float, EnsembleDecision]],
    window_size: int = 5,
    min_flagged: int = 3,
) -> list[tuple[float, EnsembleDecision]]:
    """Suppress isolated flagged frames using a sliding window.

    For each flagged frame, count how many of the surrounding *window_size*
    frames (centered on the current frame) are also flagged.  If fewer than
    *min_flagged* are flagged, flip the frame to not-flagged.

    Works by frame index (not time), so it handles both uniform and
    keyframe-based extraction.
    """
    n = len(frame_decisions)
    if n == 0:
        return frame_decisions

    half = window_size // 2
    flagged_flags = [d.flagged for _, d in frame_decisions]

    result: list[tuple[float, EnsembleDecision]] = []
    for i, (ts, decision) in enumerate(frame_decisions):
        if not decision.flagged:
            result.append((ts, decision))
            continue

        # Count flagged frames in window centered on i
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        count = sum(flagged_flags[lo:hi])

        if count >= min_flagged:
            result.append((ts, decision))
        else:
            # Flip to not-flagged
            suppressed = EnsembleDecision(
                flagged=False,
                combined_score=decision.combined_score,
                labels=[],
                per_detector=decision.per_detector,
            )
            result.append((ts, suppressed))

    return result
