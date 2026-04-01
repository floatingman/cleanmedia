"""Multi-model nudity detection pipeline with ensemble voting."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from .config import NudityConfig
from .detectors import create_detector, get_available
from .detectors.base import BaseDetector
from .ensemble import EnsembleDecision, evaluate_frame
from .frame_extractor import extract_frames, extract_keyframes
from .intervals import finalize
from .models import TimeInterval
from .temporal import apply_temporal_consistency


class NudityDetectError(RuntimeError):
    pass


def detect_nudity(
    video_path: Path,
    config: NudityConfig,
    duration: float,
    progress: bool = True,
    preextracted_frames: list[tuple[Path, float]] | None = None,
) -> tuple[list[TimeInterval], str]:
    """Run multi-model nudity detection on *video_path*.

    Returns (finalised intervals, source_string) where source_string
    describes which detectors were actually used (e.g. "nudenet+vit_nsfw").
    """
    # ── 1. Resolve detectors ──────────────────────────────────────────
    available = set(get_available())
    active_detectors: list[BaseDetector] = []
    skipped: list[str] = []

    for name in config.detectors:
        if name not in available:
            skipped.append(name)
            continue
        try:
            det = create_detector(name, device=config.device)
            if name in config.detector_weights:
                det.weight = config.detector_weights[name]
            det.load()
            active_detectors.append(det)
        except Exception as exc:
            if progress:
                print(f"  WARNING: Failed to load detector {name!r}: {exc}", file=sys.stderr)
            skipped.append(name)

    if not active_detectors:
        raise NudityDetectError(
            "No detectors available. Requested: "
            + ", ".join(config.detectors)
            + (f" (skipped: {', '.join(skipped)})" if skipped else "")
        )

    if skipped and progress:
        print(
            f"  WARNING: Skipped unavailable detectors: {', '.join(skipped)}. "
            f"Using: {', '.join(d.name for d in active_detectors)}"
        )

    source_string = "+".join(d.name for d in active_detectors)
    enabled = set(config.enabled_categories)

    try:
        # ── 2. Extract frames ─────────────────────────────────────────
        with tempfile.TemporaryDirectory(prefix="cleanmedia_nudity_") as tmpdir:
            tmp = Path(tmpdir)

            if preextracted_frames is not None:
                frames = preextracted_frames
                if progress:
                    print(f"  Reusing {len(frames)} pre-extracted frames")
            else:
                use_keyframes = (
                    config.extraction_mode == "keyframe"
                    or (config.extraction_mode == "auto" and duration > 600)
                )

                if use_keyframes:
                    if progress:
                        print(
                            f"  Extracting keyframes (scene_threshold={config.keyframe_scene_threshold}, "
                            f"max_interval={config.keyframe_max_interval_sec}s) ..."
                        )
                    frames = extract_keyframes(
                        video_path,
                        output_dir=tmp,
                        max_width=config.frame_width,
                        min_interval_sec=config.keyframe_min_interval_sec,
                        max_interval_sec=config.keyframe_max_interval_sec,
                        scene_threshold=config.keyframe_scene_threshold,
                        duration=duration,
                    )
                else:
                    if progress:
                        print(
                            f"  Extracting frames at {config.sample_fps} fps "
                            f"(width <= {config.frame_width}px) ..."
                        )
                    frames = extract_frames(
                        video_path,
                        fps=config.sample_fps,
                        output_dir=tmp,
                        max_width=config.frame_width,
                        duration=duration,
                    )

            if progress:
                det_names = ", ".join(d.name for d in active_detectors)
                print(f"  Analysing {len(frames)} frames with [{det_names}] ...")

            # ── 3. Per-frame analysis ─────────────────────────────────
            total_frames = len(frames)
            frame_decisions: list[tuple[float, EnsembleDecision]] = []

            for frame_idx, (frame_path, ts) in enumerate(frames):
                detector_results = []
                for det in active_detectors:
                    result = det.detect(frame_path)
                    detector_results.append((det, result))

                decision = evaluate_frame(
                    detector_results,
                    enabled_categories=enabled,
                    confidence_threshold=config.confidence_threshold,
                    strategy=config.ensemble_strategy,
                )
                frame_decisions.append((ts, decision))

                if (frame_idx + 1) % 5 == 0 or (frame_idx + 1) == total_frames:
                    print(f"PROGRESS:nudity:{frame_idx + 1}/{total_frames}", flush=True)

            # ── 4. Temporal filter ────────────────────────────────────
            if config.temporal_enabled:
                before = sum(1 for _, d in frame_decisions if d.flagged)
                frame_decisions = apply_temporal_consistency(
                    frame_decisions,
                    window_size=config.temporal_window,
                    min_flagged=config.temporal_min_flagged,
                )
                after = sum(1 for _, d in frame_decisions if d.flagged)
                if progress:
                    print(f"  Temporal filter: {before} -> {after} flagged frames")

            # ── 5. Build intervals ────────────────────────────────────
            raw: list[TimeInterval] = []
            for i, (ts, decision) in enumerate(frame_decisions):
                if not decision.flagged:
                    continue

                # Estimate frame duration: gap to next frame, or 1/fps for last frame
                if i + 1 < len(frame_decisions):
                    frame_dur = frame_decisions[i + 1][0] - ts
                elif use_keyframes:
                    frame_dur = config.keyframe_max_interval_sec
                else:
                    frame_dur = 1.0 / config.sample_fps

                raw.append(
                    TimeInterval(
                        start=ts,
                        end=ts + frame_dur,
                        matched_text="Nudity detected..",
                        matched_words=list(dict.fromkeys(decision.labels)),
                    )
                )

        if progress:
            print(f"  Raw flagged frames: {len(raw)}")

        # ── 6. Finalize ──────────────────────────────────────────────
        intervals = finalize(
            raw, config.padding_sec, duration,
            scene_merge_gap_sec=config.scene_merge_gap_sec,
        )

        if progress:
            print(f"  Final blackout intervals after padding + merge: {len(intervals)}")
            for iv in intervals:
                print(
                    f"    [{iv.start:.3f}s - {iv.end:.3f}s]  "
                    + ", ".join(iv.matched_words)
                )

        return intervals, source_string

    finally:
        # ── 7. Unload detectors ──────────────────────────────────────
        for det in active_detectors:
            try:
                det.unload()
            except Exception:
                pass
