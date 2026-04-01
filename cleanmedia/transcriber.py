"""Whisper-based audio transcription fallback."""
from __future__ import annotations

import subprocess
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="FP16 is not supported on CPU")

from .models import TranscriptSegment, TranscriptWord


class TranscribeError(RuntimeError):
    pass


def _extract_audio_segment(
    video_path: Path,
    out_path: Path,
    start_sec: float,
    end_sec: float,
    audio_stream_index: int | None = None,
) -> None:
    """Extract a time-windowed audio segment as 16kHz mono WAV."""
    cmd = ["ffmpeg", "-y", "-ss", str(start_sec), "-i", str(video_path)]
    if audio_stream_index is not None:
        cmd += ["-map", f"0:{audio_stream_index}"]
    else:
        cmd += ["-vn"]
    cmd += [
        "-t", str(end_sec - start_sec),
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise TranscribeError(f"Audio segment extraction failed:\n{result.stderr.strip()}")


def _extract_audio(video_path: Path, out_path: Path, audio_stream_index: int | None = None) -> None:
    """Extract an audio stream as 16kHz mono WAV (Whisper's preferred format).

    *audio_stream_index* is the global ffprobe stream index of the desired
    audio track.  When None the default/first audio stream is used.
    """
    cmd = ["ffmpeg", "-y", "-i", str(video_path)]
    if audio_stream_index is not None:
        cmd += ["-map", f"0:{audio_stream_index}"]
    else:
        cmd += ["-vn"]       # no video, default audio
    cmd += [
        "-ac", "1",          # mono
        "-ar", "16000",      # 16 kHz
        "-c:a", "pcm_s16le", # 16-bit PCM
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise TranscribeError(f"Audio extraction failed:\n{result.stderr.strip()}")


def transcribe(video_path: Path, model_name: str = "base", audio_stream_index: int | None = None) -> list[TranscriptSegment]:
    """Transcribe *video_path* using Whisper.

    Returns a list of TranscriptSegment objects.  Word-level timestamps are
    included when the model supports them; otherwise segment timestamps are used.
    """
    try:
        import whisper  # type: ignore
    except ImportError as exc:
        raise TranscribeError(
            "openai-whisper is not installed. "
            "Run: pip install openai-whisper"
        ) from exc

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = Path(tmpdir) / "audio.wav"
        _extract_audio(video_path, audio_path, audio_stream_index=audio_stream_index)

        model = whisper.load_model(model_name)
        result = model.transcribe(
            str(audio_path),
            word_timestamps=True,
            language="en",   # always transcribe as English
            verbose=False,   # show tqdm progress (not segments)
        )

    segments: list[TranscriptSegment] = []
    for seg in result.get("segments", []):
        words: list[TranscriptWord] = []
        for w in seg.get("words", []):
            words.append(
                TranscriptWord(
                    word=w["word"].strip(),
                    start=float(w["start"]),
                    end=float(w["end"]),
                )
            )
        segments.append(
            TranscriptSegment(
                start=float(seg["start"]),
                end=float(seg["end"]),
                text=seg["text"].strip(),
                words=words,
            )
        )
    return segments


def transcribe_windows(
    video_path: Path,
    windows: list[tuple[float, float]],
    model_name: str = "base",
    audio_stream_index: int | None = None,
) -> list[TranscriptSegment]:
    """Transcribe only specific time windows of *video_path* using Whisper.

    *windows* is a list of ``(start_sec, end_sec)`` tuples that should already
    be merged and non-overlapping.  The Whisper model is loaded once and reused
    across all windows.  Timestamps in the returned segments are offset back to
    the original video timeline.
    """
    if not windows:
        return []

    try:
        import whisper  # type: ignore
    except ImportError as exc:
        raise TranscribeError(
            "openai-whisper is not installed. "
            "Run: pip install openai-whisper"
        ) from exc

    model = whisper.load_model(model_name)
    all_segments: list[TranscriptSegment] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, (win_start, win_end) in enumerate(windows):
            audio_path = Path(tmpdir) / f"window_{idx}.wav"
            _extract_audio_segment(
                video_path, audio_path, win_start, win_end,
                audio_stream_index=audio_stream_index,
            )

            result = model.transcribe(
                str(audio_path),
                word_timestamps=True,
                language="en",
                verbose=False,
            )

            for seg in result.get("segments", []):
                words: list[TranscriptWord] = []
                for w in seg.get("words", []):
                    words.append(
                        TranscriptWord(
                            word=w["word"].strip(),
                            start=float(w["start"]) + win_start,
                            end=float(w["end"]) + win_start,
                        )
                    )
                all_segments.append(
                    TranscriptSegment(
                        start=float(seg["start"]) + win_start,
                        end=float(seg["end"]) + win_start,
                        text=seg["text"].strip(),
                        words=words,
                    )
                )

    return all_segments
