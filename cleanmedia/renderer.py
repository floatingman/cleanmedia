"""Render a cleaned output video via ffmpeg.

Supports:
  - Audio muting over time intervals (profanity)
  - Video blackout with "Nudity detected.." overlay and countdown timer
  - Both combined in a single pass
  - Segment-based rendering: only re-encodes blackout regions, stream-copies the rest
"""
from __future__ import annotations

import logging
import re as _re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .models import TimeInterval

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Font discovery
# ---------------------------------------------------------------------------

_FONT_CANDIDATES = [
    "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
]


def _find_font() -> str | None:
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            return p
    return None


class RenderError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Encoder selection
# ---------------------------------------------------------------------------

_encoder_cache: str | None = None


def _pick_h264_encoder() -> list[str]:
    """Return ffmpeg args for the best available H.264 encoder.

    Prefers NVENC (GPU) when available, falls back to libx264 (CPU).
    """
    global _encoder_cache
    if _encoder_cache is None:
        try:
            result = subprocess.run(
                ["ffmpeg", "-hide_banner", "-encoders"],
                capture_output=True, text=True, timeout=5,
            )
            _encoder_cache = "h264_nvenc" if "h264_nvenc" in result.stdout else "libx264"
        except Exception:
            _encoder_cache = "libx264"
        log.info("Selected H.264 encoder: %s", _encoder_cache)

    if _encoder_cache == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-cq", "20", "-preset", "p4"]
    return ["-c:v", "libx264", "-crf", "18", "-preset", "fast"]


# ---------------------------------------------------------------------------
# Filter builders
# ---------------------------------------------------------------------------

def _audio_filter(intervals: list[TimeInterval]) -> str:
    """Volume filter that mutes the given intervals."""
    if not intervals:
        return "volume=1.0"
    conditions = "+".join(
        f"between(t,{iv.start:.3f},{iv.end:.3f})" for iv in intervals
    )
    return f"volume=enable='{conditions}':volume=0"


def _video_blackout_filter(
    intervals: list[TimeInterval],
    font_path: str | None,
    time_offset: float = 0.0,
) -> str:
    """Drawbox + drawtext filters that black out intervals with an overlay.

    *time_offset* shifts all interval timestamps by the given amount (used when
    rendering a segment that doesn't start at t=0).

    Overlay shows:
      Line 1: per-interval message   (large, centred)
      Line 2: "Xs remaining"         (smaller, live countdown)
    """
    if not intervals:
        return "null"

    parts: list[str] = []

    for iv in intervals:
        s = f"{iv.start - time_offset:.3f}"
        e = f"{iv.end - time_offset:.3f}"
        enable = f"between(t,{s},{e})"

        overlay_text = iv.matched_text or "Content filtered.."

        # Full-frame black box
        parts.append(
            f"drawbox=x=0:y=0:w=iw:h=ih:color=black@1.0:t=fill:enable='{enable}'"
        )

        # Overlay message — centred, upper half
        font_opt = f"fontfile={font_path}:" if font_path else ""
        parts.append(
            f"drawtext={font_opt}"
            f"text='{overlay_text}':fontsize=54:fontcolor=white:"
            f"x=(w-text_w)/2:y=h/2-60:"
            f"enable='{enable}'"
        )

        # Countdown: "Xs remaining" — centred, below title
        # %{eif\:(E-t)\:d} evaluates (E-t) as an integer in FFmpeg's drawtext
        parts.append(
            f"drawtext={font_opt}"
            f"text='%{{eif\\:({e}-t)\\:d}}s remaining':fontsize=36:fontcolor=white:"
            f"x=(w-text_w)/2:y=h/2+20:"
            f"enable='{enable}'"
        )

    return ",".join(parts)


# ---------------------------------------------------------------------------
# Bleep tone helpers
# ---------------------------------------------------------------------------

def _conditions(intervals: list[TimeInterval]) -> str:
    """Build a shared between() condition string for a set of intervals."""
    return "+".join(
        f"between(t,{iv.start:.3f},{iv.end:.3f})" for iv in intervals
    )


def _bleep_filter_complex(
    audio_intervals: list[TimeInterval],
    video_intervals: list[TimeInterval],
    font: str | None,
    bleep_freq: int,
    bleep_volume: float,
) -> tuple[list[str], list[str]]:
    """Build a -filter_complex command fragment for bleep + optional blackout.

    Returns (filter_complex_args, map_args) to be appended to the ffmpeg cmd.
    The caller must have already added:
      -i <input>
      -f lavfi -i "sine=frequency=FREQ:sample_rate=48000"
    as inputs [0] and [1].
    """
    parts: list[str] = []
    maps: list[str] = []

    # --- Video ---
    if video_intervals:
        vf = _video_blackout_filter(video_intervals, font)
        parts.append(f"[0:v]{vf}[vout]")
        maps += ["-map", "[vout]"]
    else:
        maps += ["-map", "0:v"]

    # --- Audio ---
    cond = _conditions(audio_intervals)
    # Use expression-based volume so the sine is truly silent outside intervals.
    # volume=enable= bypasses the filter when false (audio passes at 1.0),
    # so we use volume='if(cond,target,default)' instead.
    parts.append(f"[0:a]volume='if({cond},0,1)':eval=frame[orig]")
    parts.append(f"[1:a]volume='if({cond},{bleep_volume:.2f},0)':eval=frame[bleep]")
    # Mix with normalize=0 to prevent amix from halving the volume
    parts.append("[orig][bleep]amix=inputs=2:duration=first:normalize=0[aout]")
    maps += ["-map", "[aout]"]

    return ["-filter_complex", ";".join(parts)], maps


# ---------------------------------------------------------------------------
# Segment-based rendering
# ---------------------------------------------------------------------------

@dataclass
class _Segment:
    start: float
    end: float
    needs_reencode: bool
    blackout_intervals: list[TimeInterval]

    @property
    def duration(self) -> float:
        return self.end - self.start


def _probe_video_codec(input_path: Path) -> tuple[str | None, str | None]:
    """Return (codec_name, pix_fmt) of the first video stream, or (None, None)."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,pix_fmt",
             "-of", "csv=p=0", str(input_path)],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if result.returncode != 0:
            return None, None
        fields = result.stdout.strip().split(",")
        if len(fields) >= 2:
            return fields[0], fields[1]
    except (subprocess.SubprocessError, OSError, ValueError):
        pass
    return None, None


def _probe_start_time(input_path: Path, stream: str = "v:0") -> float:
    """Return the first packet timestamp of *stream*, or 0.0 when unavailable.

    Uses the first packet instead of the stream's start_time metadata, which
    matroska can report differently from where packets actually sit (a
    phantom offset here becomes a constant A/V shift after the concat pass).
    """
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", stream,
             "-show_entries", "packet=pts_time",
             "-of", "csv=p=0", "-read_intervals", "%+#1",
             str(input_path)],
            capture_output=True, text=True, timeout=10, check=False,
        )
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            return float(line)
    except (subprocess.SubprocessError, OSError, ValueError):
        pass
    return 0.0


def _parse_segment_list(list_path: Path) -> list[tuple[str, float, float]]:
    """Parse a segment muxer CSV list into (filename, start, end) tuples."""
    entries: list[tuple[str, float, float]] = []
    for line in list_path.read_text().splitlines():
        fields = line.strip().split(",")
        if len(fields) != 3:
            continue
        try:
            entries.append((fields[0], float(fields[1]), float(fields[2])))
        except ValueError:
            continue
    return entries


def _probe_last_video_pts(input_path: Path) -> float | None:
    """Return the last video packet's pts_time, or None when unavailable."""
    try:
        duration = _probe_duration(input_path)
        if duration is None:
            return None
        start = max(0.0, duration - 1.5)
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "packet=pts_time", "-of", "csv=p=0",
             "-read_intervals", f"{start:.3f}%",
             str(input_path)],
            capture_output=True, text=True, timeout=10, check=False,
        )
        last = None
        for line in result.stdout.splitlines():
            line = line.strip()
            if line:
                last = float(line)
        return last
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


def _probe_duration(input_path: Path) -> float | None:
    """Return the container duration in seconds, or None when unavailable."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(input_path)],
            capture_output=True, text=True, timeout=10, check=False,
        )
        return float(result.stdout.strip())
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


def _probe_keyframes(input_path: Path) -> list[float]:
    """Return sorted keyframe timestamps (seconds) for the video stream.

    Reads packet flags instead of decoding frames with -skip_frame nokey:
    that frame listing produced no parseable timestamps on ffprobe 4.4,
    leaving the probe empty and forcing the full re-encode fallback.
    Packet flags are version-stable and avoid decoding entirely.
    """
    cmd = [
        "ffprobe",
        "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,flags",
        "-of", "csv=p=0",
        "-v", "error",
        str(input_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if result.returncode != 0:
        raise RenderError(f"Keyframe probe failed: {result.stderr.strip()}")

    keyframes: list[float] = []
    for line in result.stdout.strip().splitlines():
        fields = line.strip().split(",")
        if len(fields) != 2 or "K" not in fields[1]:
            continue
        try:
            keyframes.append(float(fields[0]))
        except ValueError:
            continue
    keyframes.sort()
    return keyframes


def _compute_segments(
    video_intervals: list[TimeInterval],
    keyframes: list[float],
    duration: float,
) -> list[_Segment] | None:
    """Build a segment plan. Returns None if full re-encode is preferable."""
    import bisect

    if not keyframes or not video_intervals:
        return None

    # Step 1: Expand each blackout interval to keyframe boundaries
    reencode_regions: list[tuple[float, float, list[TimeInterval]]] = []
    for iv in video_intervals:
        # Nearest keyframe at or before iv.start
        idx = bisect.bisect_right(keyframes, iv.start) - 1
        kf_start = keyframes[max(0, idx)]

        # Nearest keyframe at or after iv.end
        idx = bisect.bisect_left(keyframes, iv.end)
        kf_end = keyframes[idx] if idx < len(keyframes) else duration

        reencode_regions.append((kf_start, kf_end, [iv]))

    # Step 2: Merge regions that overlap or are within 2s of each other
    reencode_regions.sort(key=lambda r: r[0])
    merged: list[tuple[float, float, list[TimeInterval]]] = [reencode_regions[0]]
    for start, end, ivs in reencode_regions[1:]:
        prev_start, prev_end, prev_ivs = merged[-1]
        if start <= prev_end + 2.0:
            merged[-1] = (prev_start, max(prev_end, end), prev_ivs + ivs)
        else:
            merged.append((start, end, ivs))

    # Step 3: Bail out if re-encode regions cover >70% of duration
    reencode_total = sum(end - start for start, end, _ in merged)
    if duration > 0 and reencode_total / duration > 0.70:
        log.info(
            "Re-encode regions cover %.0f%% of duration, falling back to full re-encode",
            reencode_total / duration * 100,
        )
        return None

    # Step 4: Build segment list with stream-copy gaps
    segments: list[_Segment] = []
    pos = 0.0
    for region_start, region_end, ivs in merged:
        if region_start > pos + 0.01:
            segments.append(_Segment(pos, region_start, False, []))
        segments.append(_Segment(region_start, region_end, True, ivs))
        pos = region_end
    if pos < duration - 0.01:
        segments.append(_Segment(pos, duration, False, []))

    return segments


def _run_with_progress(
    cmd: list[str],
    seg_duration: float,
    pct_base: int,
    pct_range: int,
    last_pct: list[int],
) -> None:
    """Run an ffmpeg command, mapping its time= progress to a sub-range of 0-100.

    *last_pct* is a one-element list used as mutable state for monotonic reporting.
    """
    stderr_buf: list[str] = []
    proc = subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    for line in proc.stderr:
        stderr_buf.append(line)
        if seg_duration > 0 and "time=" in line:
            m = _re.search(r"time=(\d+):(\d+):(\d+)\.(\d+)", line)
            if m:
                current = (
                    int(m.group(1)) * 3600
                    + int(m.group(2)) * 60
                    + int(m.group(3))
                    + int(m.group(4)) / 100
                )
                frac = min(1.0, current / seg_duration)
                pct = min(99, int(pct_base + frac * pct_range))
                if pct > last_pct[0]:
                    print(f"PROGRESS:render:{pct}/100", flush=True)
                    last_pct[0] = pct
    proc.wait()
    if proc.returncode != 0:
        raise RenderError(f"ffmpeg failed:\n{''.join(stderr_buf)[-3000:]}")


def _render_segmented(
    input_path: Path,
    audio_intervals: list[TimeInterval],
    output_path: Path,
    video_intervals: list[TimeInterval],
    bleep: bool,
    bleep_freq: int,
    bleep_volume: float,
) -> None:
    """Segment-based pipeline: only re-encodes blackout regions."""
    # Probe duration
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(input_path)],
        capture_output=True, text=True, timeout=10,
    )
    duration = float(probe.stdout.strip())

    # Step 1: Probe keyframes
    keyframes = _probe_keyframes(input_path)
    if not keyframes:
        raise RenderError("No keyframes found")

    # Step 2: Compute segment plan
    segments = _compute_segments(video_intervals, keyframes, duration)
    if segments is None:
        raise RenderError("Segment plan not viable")

    font = _find_font()
    temp_dir = output_path.parent
    temp_files: list[Path] = []
    last_pct: list[int] = [-1]

    # Progress: split pass 40%, region re-encodes 50%, concat 2%, audio 8%
    split_pct = 40
    enc_pct_total = 50
    concat_pct = 2
    audio_pct = 8
    enc_total_dur = sum(
        seg.duration for seg in segments if seg.needs_reencode
    )

    try:
        # Step 3: Split the video stream into keyframe-aligned, video-only
        # segment files in one streaming pass. No input seeking: matroska
        # seeking is unreliable across ffmpeg versions (wrong cut points and
        # shifted filter timelines). Audio and subtitles are remuxed from the
        # source in the final pass.
        cut_points = [f"{seg.start:.3f}" for seg in segments[1:]]
        seg_pattern = temp_dir / ".cleanmedia_seg_%04d.mkv"
        seg_list = temp_dir / ".cleanmedia_seglist.csv"
        cmd = [
            "ffmpeg", "-y",
            "-i", str(input_path),
            "-f", "segment",
            "-segment_time_delta", "0.02",
            "-segment_list", str(seg_list),
            "-segment_list_type", "csv",
            "-reset_timestamps", "1",
            "-map", "0:v:0", "-c:v", "copy", "-an",
        ]
        if cut_points:
            cmd += ["-segment_times", ",".join(cut_points)]
        cmd += [str(seg_pattern)]
        _run_with_progress(cmd, duration, 0, split_pct, last_pct)

        # Drive re-encoding from the muxer's actual segment boundaries: the
        # plan's cut points are keyframe timestamps, but rounding can shift
        # the real split, and every later offset depends on it.
        actual = _parse_segment_list(seg_list)
        if len(actual) != len(segments):
            raise RenderError(
                f"Segment muxer produced {len(actual)} segment(s), expected {len(segments)}"
            )
        for i, seg in enumerate(segments):
            _name, start, end = actual[i]
            if abs(start - seg.start) > 0.5 or abs(end - seg.end) > 0.5:
                raise RenderError(
                    f"Segment {i} boundaries {start:.3f}-{end:.3f} deviate from plan "
                    f"{seg.start:.3f}-{seg.end:.3f}"
                )
            temp_files.append(temp_dir / actual[i][0])

        # Re-encode the blackout regions in place.
        pct_used = split_pct
        for i, seg in enumerate(segments):
            if not seg.needs_reencode:
                continue
            seg_file = temp_dir / actual[i][0]
            seg_pct_range = (
                max(1, int(seg.duration / enc_total_dur * enc_pct_total))
                if enc_total_dur > 0 else 1
            )
            reenc_file = temp_dir / f".cleanmedia_reenc_{i:04d}.mkv"
            temp_files.append(reenc_file)
            vf = _video_blackout_filter(seg.blackout_intervals, font, time_offset=actual[i][1])
            enc = _pick_h264_encoder()
            cmd = [
                "ffmpeg", "-y",
                "-i", str(seg_file),
                "-vf", vf,
                *enc,
                "-bf", "0",
                "-an",
                str(reenc_file),
            ]
            _run_with_progress(cmd, seg.duration, pct_used, seg_pct_range, last_pct)
            reenc_file.replace(seg_file)
            temp_files.remove(reenc_file)
            pct_used += seg_pct_range

        # Ensure we report reaching the end of segment phase
        if last_pct[0] < split_pct + enc_pct_total:
            pct = min(split_pct + enc_pct_total, 90)
            if pct > last_pct[0]:
                print(f"PROGRESS:render:{pct}/100", flush=True)
                last_pct[0] = pct

        # Step 4: Concatenate
        concat_list = temp_dir / ".cleanmedia_concat.txt"
        temp_files.append(concat_list)
        # duration lines pin each boundary to the muxer's actual span, so a
        # re-encode whose container timestamps drift (B-frame delay, mkv
        # non-negative shift) cannot push every following segment later.
        concat_list.write_text(
            "".join(f"file '{name}'\nduration {end - start:.6f}\n"
                    for name, start, end in actual)
        )

        has_audio = bool(audio_intervals)
        concat_temp = temp_dir / ".cleanmedia_concat_temp.mkv"
        temp_files.append(concat_temp)

        cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            str(concat_temp),
        ]
        _run_with_progress(cmd, duration, split_pct + enc_pct_total, concat_pct, last_pct)

        # Step 5: Final pass — remux the assembled video with the source's
        # audio and subtitle streams, applying the audio treatment. Subtitle
        # cues come from the source with their original absolute timestamps.
        # The segment muxer resets timestamps to zero, so restore the source
        # video's start offset to keep video/audio sync identical to the
        # source (TS-derived remuxes can start well past zero).
        audio_base_pct = split_pct + enc_pct_total + concat_pct
        ts_delta = _probe_start_time(input_path) - _probe_start_time(concat_temp)
        ts_prefix = ["-itsoffset", f"{ts_delta:.3f}"] if abs(ts_delta) > 0.001 else []
        if has_audio and bleep:
            cond = _conditions(audio_intervals)
            cmd = [
                "ffmpeg", "-y",
                *ts_prefix,
                "-i", str(concat_temp),
                "-i", str(input_path),
                "-f", "lavfi", "-i", f"sine=frequency={bleep_freq}:sample_rate=48000",
                "-filter_complex",
                (
                    f"[1:a]volume='if({cond},0,1)':eval=frame[orig];"
                    f"[2:a]volume='if({cond},{bleep_volume:.2f},0)':eval=frame[bleep];"
                    f"[orig][bleep]amix=inputs=2:duration=first:normalize=0[aout]"
                ),
                "-map", "0:v", "-map", "[aout]", "-map", "1:s?",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-c:s", "copy",
                str(output_path),
            ]
        elif has_audio:
            cmd = [
                "ffmpeg", "-y",
                *ts_prefix,
                "-i", str(concat_temp),
                "-i", str(input_path),
                "-map", "0:v", "-map", "1:a", "-map", "1:s?",
                "-c:v", "copy",
                "-af", _audio_filter(audio_intervals),
                "-c:a", "aac", "-b:a", "192k", "-c:s", "copy",
                str(output_path),
            ]
        else:
            cmd = [
                "ffmpeg", "-y",
                *ts_prefix,
                "-i", str(concat_temp),
                "-i", str(input_path),
                "-map", "0:v", "-map", "1:a?", "-map", "1:s?",
                "-c:v", "copy", "-c:a", "copy", "-c:s", "copy",
                str(output_path),
            ]
        _run_with_progress(cmd, duration, audio_base_pct, audio_pct, last_pct)

        # Guard against silent splice damage on untested inputs: compare the
        # last video packet's timestamp against the source's. Container
        # duration is unsuitable for this: the segment list's declared
        # durations and the restored start offset legitimately stretch it by
        # a few hundred milliseconds.
        out_last = _probe_last_video_pts(output_path)
        src_last = _probe_last_video_pts(input_path)
        if out_last is None or src_last is None or abs(out_last - src_last) > 0.15:
            raise RenderError(
                f"Segmented output ends at {out_last}, source video ends at {src_last}"
            )

        print("PROGRESS:render:100/100", flush=True)

    finally:
        # Step 6: Cleanup
        for f in temp_files:
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Full (legacy) render — used as fallback
# ---------------------------------------------------------------------------

def _render_full(
    input_path: Path,
    audio_intervals: list[TimeInterval],
    output_path: Path,
    video_intervals: list[TimeInterval],
    bleep: bool,
    bleep_freq: int,
    bleep_volume: float,
) -> None:
    """Full single-pass re-encode (original approach)."""
    vids = video_intervals
    has_audio = bool(audio_intervals)
    has_video = bool(vids)

    font = _find_font()

    if has_audio and bleep:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(input_path),
            "-f", "lavfi", "-i", f"sine=frequency={bleep_freq}:sample_rate=48000",
        ]
        fc_args, map_args = _bleep_filter_complex(
            audio_intervals, vids, font, bleep_freq, bleep_volume
        )
        cmd += fc_args
        cmd += map_args
        if has_video:
            cmd += _pick_h264_encoder()
        else:
            cmd += ["-c:v", "copy"]
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    else:
        cmd = ["ffmpeg", "-y", "-i", str(input_path)]
        if has_video:
            vf = _video_blackout_filter(vids, font)
            cmd += ["-vf", vf] + _pick_h264_encoder()
        else:
            cmd += ["-c:v", "copy"]
        if has_audio:
            cmd += ["-af", _audio_filter(audio_intervals), "-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-c:a", "copy"]

    cmd += ["-c:s", "copy", str(output_path)]
    _run(cmd)


# ---------------------------------------------------------------------------
# Render entry point
# ---------------------------------------------------------------------------

def render(
    input_path: Path,
    audio_intervals: list[TimeInterval],
    output_path: Path,
    video_intervals: list[TimeInterval] | None = None,
    bleep: bool = False,
    bleep_freq: int = 1000,
    bleep_volume: float = 0.8,
) -> None:
    """Write *output_path* with audio treated and/or video blacked out.

    - *audio_intervals*: segments where audio is silenced or bleeped (profanity).
    - *video_intervals*: segments replaced with a black screen + overlay.
    - *bleep*: when True, replace flagged audio with a sine tone instead of silence.
    - *bleep_freq*: frequency of the bleep tone in Hz (default 1000).
    - *bleep_volume*: relative volume of the bleep (0.0–1.0, default 0.8).

    When *video_intervals* is non-empty, tries segment-based rendering first
    (only re-encodes blackout regions). Falls back to full re-encode on failure.
    """
    vids = video_intervals or []
    has_audio = bool(audio_intervals)
    has_video = bool(vids)

    if not has_audio and not has_video:
        cmd = ["ffmpeg", "-y", "-i", str(input_path), "-c", "copy", str(output_path)]
        _run(cmd)
        return

    if has_video:
        # Segment-based rendering re-encodes only the blackout regions
        # (expanded to keyframe boundaries) and stream-copies the rest. It
        # splices newly encoded H.264 into copied source packets, so it is
        # only valid for 8-bit H.264 sources in YUV420P; any other codec or
        # bit depth falls back to a full re-encode. Any failure (probe
        # timeouts, unreadable input, plan problems) also falls back rather
        # than crashing a render that would otherwise succeed.
        codec, pix_fmt = _probe_video_codec(input_path)
        start_delta = (
            abs(_probe_start_time(input_path, "v:0") - _probe_start_time(input_path, "a:0"))
        )
        if codec == "h264" and pix_fmt == "yuv420p" and start_delta <= 0.5:
            try:
                _render_segmented(
                    input_path, audio_intervals, output_path,
                    vids, bleep, bleep_freq, bleep_volume,
                )
                return
            except Exception:
                log.warning(
                    "Segmented render failed; falling back to full re-encode",
                    exc_info=True,
                )
        else:
            log.info(
                "Source video is %s/%s with v/a start delta %.3fs; using full re-encode",
                codec, pix_fmt, start_delta,
            )

    _render_full(
        input_path, audio_intervals, output_path,
        vids, bleep, bleep_freq, bleep_volume,
    )


def _run(cmd: list[str]) -> None:
    # Probe input duration for progress reporting
    duration: float | None = None
    try:
        i_idx = cmd.index("-i")
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", cmd[i_idx + 1]],
            capture_output=True, text=True, timeout=10,
        )
        duration = float(probe.stdout.strip())
    except Exception:
        pass

    stderr_buf: list[str] = []
    last_pct = -1
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    for line in proc.stderr:
        stderr_buf.append(line)
        if duration and "time=" in line:
            m = _re.search(r"time=(\d+):(\d+):(\d+)\.(\d+)", line)
            if m:
                current = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                pct = min(99, int(current / duration * 100))
                if pct > last_pct:
                    print(f"PROGRESS:render:{pct}/100", flush=True)
                    last_pct = pct
    proc.wait()
    if proc.returncode == 0:
        print("PROGRESS:render:100/100", flush=True)
    else:
        raise RenderError(f"ffmpeg failed:\n{''.join(stderr_buf)[-3000:]}")


def default_output_path(input_path: Path) -> Path:
    """Return a sibling path like 'Movie Name (Clean).mkv'."""
    return input_path.with_name(f"{input_path.stem} (Clean){input_path.suffix}")
