"""Per-frame ensemble voting across multiple detectors."""
from __future__ import annotations

from dataclasses import dataclass, field

from .detectors.base import BaseDetector, FrameResult


@dataclass
class EnsembleDecision:
    """Result of ensemble voting for a single frame."""

    flagged: bool
    combined_score: float
    labels: list[str] = field(default_factory=list)
    per_detector: dict[str, float] = field(default_factory=dict)


def _score_for_detector(
    detector: BaseDetector,
    result: FrameResult,
    enabled_categories: set[str],
) -> float:
    """Extract a single score from a detector's result.

    Localization models (NudeNet): max score among detections matching enabled categories.
    Classification models (ViT): nsfw_score directly.
    """
    if result.detections:
        # Localization model — use max score among enabled categories
        scores = [
            d.score
            for d in result.detections
            if d.label in enabled_categories
        ]
        return max(scores) if scores else 0.0
    else:
        # Classification model — use frame-level nsfw_score
        return result.nsfw_score


def _collect_labels(
    result: FrameResult,
    enabled_categories: set[str],
) -> list[str]:
    """Collect unique labels from detections that match enabled categories."""
    return list(dict.fromkeys(
        d.label for d in result.detections if d.label in enabled_categories
    ))


def evaluate_frame(
    detector_results: list[tuple[BaseDetector, FrameResult]],
    enabled_categories: set[str],
    confidence_threshold: float,
    strategy: str = "weighted_average",
) -> EnsembleDecision:
    """Vote on a single frame across all detectors.

    Strategies:
      - "weighted_average": weighted mean of scores vs threshold
      - "unanimous": every detector must independently exceed threshold
      - "any": at least one detector exceeds threshold
    """
    if not detector_results:
        return EnsembleDecision(flagged=False, combined_score=0.0)

    per_detector: dict[str, float] = {}
    all_labels: list[str] = []

    for detector, result in detector_results:
        score = _score_for_detector(detector, result, enabled_categories)
        per_detector[detector.name] = score
        all_labels.extend(_collect_labels(result, enabled_categories))

    # Deduplicate labels preserving order
    unique_labels = list(dict.fromkeys(all_labels))

    if strategy == "weighted_average":
        total_weight = sum(det.weight for det, _ in detector_results)
        if total_weight == 0:
            combined = 0.0
        else:
            combined = sum(
                det.weight * per_detector[det.name]
                for det, _ in detector_results
            ) / total_weight
        flagged = combined >= confidence_threshold

    elif strategy == "unanimous":
        combined = min(per_detector.values()) if per_detector else 0.0
        flagged = all(
            score >= confidence_threshold for score in per_detector.values()
        )

    elif strategy == "any":
        combined = max(per_detector.values()) if per_detector else 0.0
        flagged = any(
            score >= confidence_threshold for score in per_detector.values()
        )

    else:
        raise ValueError(f"Unknown ensemble strategy: {strategy!r}")

    return EnsembleDecision(
        flagged=flagged,
        combined_score=combined,
        labels=unique_labels if flagged else [],
        per_detector=per_detector,
    )
