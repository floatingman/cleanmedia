"""Extract video frames to a directory for per-frame analysis."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path


class ExtractionError(RuntimeError):
    pass


_TIME_RE = re.compile(r"time=(\d{2}):(\d{2}):(\d{2})\.(\d+)")


def extract_keyframes(
    video_path: Path,
    output_dir: Path,
    max_width: int = 640,
    min_interval_sec: float = 0.5,
    max_interval_sec: float = 2.0,
    scene_threshold: float = 30.0,
    duration: float = 0,
) -> list[tuple[Path, float]]:
    """Extract keyframes from *video_path* based on scene changes.

    Uses OpenCV to read frames sequentially and emits a frame when:
    - The mean pixel difference from the previous frame exceeds *scene_threshold*, OR
    - More than *max_interval_sec* has elapsed since the last emitted frame.

    Enforces a minimum gap of *min_interval_sec* between emitted frames.
    Frames are scaled to at most *max_width* pixels wide and saved as JPEG.

    Returns a sorted list of (frame_path, timestamp_seconds) pairs.
    """
    try:
        import cv2  # type: ignore[import-untyped]
        import numpy as np  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ExtractionError(
            "opencv-python is not installed. Run: pip install opencv-python-headless"
        ) from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ExtractionError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    native_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)

    results: list[tuple[Path, float]] = []
    prev_gray = None
    last_emit_ts = -999.0
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            ts = frame_idx / fps
            frame_idx += 1

            # Resize for analysis if needed
            if native_width > max_width and native_width > 0:
                scale = max_width / native_width
                new_h = int(frame.shape[0] * scale)
                frame = cv2.resize(frame, (max_width, new_h))

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            emit = False
            if prev_gray is None:
                # Always emit the first frame
                emit = True
            else:
                time_since = ts - last_emit_ts
                if time_since < min_interval_sec:
                    prev_gray = gray
                    continue

                diff = cv2.absdiff(prev_gray, gray)
                mean_diff = float(np.mean(diff))

                if mean_diff > scene_threshold:
                    emit = True
                elif time_since >= max_interval_sec:
                    emit = True

            if emit:
                out_path = output_dir / f"keyframe_{len(results):06d}.jpg"
                cv2.imwrite(str(out_path), frame)
                results.append((out_path, ts))
                last_emit_ts = ts

                # Report progress
                if duration > 0:
                    pct = min(int(ts / duration * 100), 99)
                    print(f"PROGRESS:nudity_extract:{pct}/100", flush=True)

            prev_gray = gray
    finally:
        cap.release()

    if not results:
        raise ExtractionError("Keyframe extraction produced no frames.")

    return results


def extract_frames(
    video_path: Path,
    fps: float,
    output_dir: Path,
    max_width: int = 640,
    duration: float = 0,
) -> list[tuple[Path, float]]:
    """Extract frames from *video_path* at *fps* frames per second.

    Frames are written as JPEG files inside *output_dir* (which must exist).
    Frames are scaled to at most *max_width* pixels wide — enough for detection,
    much faster than working at native resolution.

    Returns a sorted list of (frame_path, timestamp_seconds) pairs.
    """
    pattern = output_dir / "frame_%06d.jpg"
    vf = f"fps={fps},scale={max_width}:-2"

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vf", vf,
        "-q:v", "3",       # JPEG quality 3: good fidelity, small files
        "-an",             # no audio
        str(pattern),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    stderr_lines: list[str] = []
    for line in proc.stderr:  # type: ignore[union-attr]
        stderr_lines.append(line)
        if duration > 0:
            m = _TIME_RE.search(line)
            if m:
                t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 100
                pct = min(int(t / duration * 100), 99)
                print(f"PROGRESS:nudity_extract:{pct}/100", flush=True)

    proc.wait()
    if proc.returncode != 0:
        raise ExtractionError(
            f"Frame extraction failed:\n{''.join(stderr_lines[-50:])}"
        )

    frames = sorted(output_dir.glob("frame_*.jpg"))
    if not frames:
        raise ExtractionError("ffmpeg produced no frames.")

    # ffmpeg names frames starting at 1; frame N (1-indexed) is at t=(N-1)/fps
    return [(frame, i / fps) for i, frame in enumerate(frames)]
