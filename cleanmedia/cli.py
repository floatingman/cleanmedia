"""cleanmedia CLI – scan, render, or process local video files."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from .config import Config, NudityConfig, ViolenceConfig
from .intervals import finalize
from .media_probe import ProbeError, compute_hash, get_audio_tracks, get_duration, get_subtitle_tracks, is_text_subtitle, pick_english_stream, probe
from .models import ScanResult
from .profanity_detector import compute_whisper_windows, detect_from_subtitles, detect_from_transcript
from .renderer import RenderError, default_output_path, render
from .subtitle_loader import extract_embedded, load_sidecar
from .transcriber import TranscribeError, transcribe, transcribe_windows

app = typer.Typer(
    name="cleanmedia",
    help="Detect and mute profanity / nudity in local video files.",
    add_completion=False,
)


def _sidecar_path(video_path: Path) -> Path:
    return video_path.with_suffix(".cleanmedia.json")


# ---------------------------------------------------------------------------
# Core scan logic
# ---------------------------------------------------------------------------

def _scan_profanity(
    video_path: Path,
    config: Config,
    probe_data: dict,
    duration: float,
    force_whisper: bool = False,
    audio_stream_index: int | None = None,
) -> tuple[list, str]:
    """Return (intervals, source_label). Shared by scan + process."""
    subtitle_entries = None
    source_label = ""

    if not force_whisper:
        typer.echo("  Looking for sidecar subtitle file …")
        subtitle_entries = load_sidecar(video_path)
        if subtitle_entries:
            source_label = "subtitle_sidecar"
            typer.echo(f"  Found sidecar subtitles ({len(subtitle_entries)} cues).")

        if not subtitle_entries:
            tracks = get_subtitle_tracks(probe_data)
            text_tracks = [t for t in tracks if is_text_subtitle(t)]
            if text_tracks:
                # If a specific audio track was requested, prefer subtitles
                # in the same language; otherwise default to English.
                if audio_stream_index is not None:
                    a_tracks = get_audio_tracks(probe_data)
                    a_match = next((t for t in a_tracks if t.get("index") == audio_stream_index), None)
                    a_lang = a_match.get("tags", {}).get("language", "").lower() if a_match else ""
                    lang_subs = [t for t in text_tracks if t.get("tags", {}).get("language", "").lower() == a_lang]
                    chosen = lang_subs[0] if lang_subs else pick_english_stream(text_tracks)
                else:
                    chosen = pick_english_stream(text_tracks)
                lang_tag = chosen.get("tags", {}).get("language", "unknown") if chosen else "?"
                typer.echo(
                    f"  Found {len(text_tracks)} embedded text subtitle track(s). "
                    f"Extracting track (lang={lang_tag}) …"
                )
                subtitle_entries = extract_embedded(video_path, chosen["index"])
                if subtitle_entries:
                    source_label = "subtitle_embedded"
                    typer.echo(f"  Extracted {len(subtitle_entries)} subtitle cues.")
            elif tracks:
                typer.echo(
                    f"  {len(tracks)} embedded subtitle track(s) found but all are "
                    "image-based – falling back to Whisper."
                )

    if not subtitle_entries:
        if audio_stream_index is not None:
            audio_index = audio_stream_index
            # Look up language tag for display
            audio_tracks = get_audio_tracks(probe_data)
            chosen = next((t for t in audio_tracks if t.get("index") == audio_index), None)
            lang_tag = chosen.get("tags", {}).get("language", "unknown") if chosen else "?"
        else:
            audio_tracks = get_audio_tracks(probe_data)
            eng_audio = pick_english_stream(audio_tracks)
            audio_index = eng_audio["index"] if eng_audio else None
            lang_tag = eng_audio.get("tags", {}).get("language", "unknown") if eng_audio else "none"
        typer.echo("  No usable subtitles found. Running Whisper transcription …")
        typer.echo(f"  (model: {config.whisper_model}, audio stream index={audio_index}, lang={lang_tag} – this may take a while)")
        try:
            segments = transcribe(video_path, model_name=config.whisper_model, audio_stream_index=audio_index)
        except TranscribeError as exc:
            typer.echo(f"ERROR: {exc}", err=True)
            raise typer.Exit(1)
        source_label = "whisper"
        typer.echo(f"  Transcription complete ({len(segments)} segments).")
        raw = detect_from_transcript(segments, config)
    else:
        # Phase 1: fast subtitle scan to locate profanity cues
        subtitle_hits = detect_from_subtitles(subtitle_entries, config)
        typer.echo(f"  Subtitle scan: {len(subtitle_hits)} cue(s) with profanity.")

        if subtitle_hits:
            # Phase 2: narrow Whisper transcription for word-level precision
            windows = compute_whisper_windows(subtitle_hits, config.hybrid_window_padding_sec, duration)
            total_window_sec = sum(end - start for start, end in windows)
            typer.echo(
                f"  Refining {len(windows)} window(s) ({total_window_sec:.1f}s total) with Whisper …"
            )
            typer.echo(f"  (model: {config.whisper_model})")

            # Resolve audio stream index
            if audio_stream_index is not None:
                audio_index = audio_stream_index
            else:
                audio_tracks = get_audio_tracks(probe_data)
                eng_audio = pick_english_stream(audio_tracks)
                audio_index = eng_audio["index"] if eng_audio else None

            try:
                segments = transcribe_windows(
                    video_path, windows,
                    model_name=config.whisper_model,
                    audio_stream_index=audio_index,
                )
            except TranscribeError as exc:
                typer.echo(f"ERROR: {exc}", err=True)
                raise typer.Exit(1)

            raw = detect_from_transcript(segments, config)
            typer.echo(f"  Whisper refinement complete ({len(segments)} segments, {len(raw)} word-level hits).")
            if raw:
                source_label = "subtitle_whisper_hybrid"
                # A global all-or-nothing fallback would still drop subtitle
                # cues Whisper failed to hear (music, crosstalk, mishearing).
                # Keep every cue with no overlapping word-level hit.
                rescued = [
                    hit for hit in subtitle_hits
                    if not any(w.start < hit.end and w.end > hit.start for w in raw)
                ]
                if rescued:
                    typer.echo(
                        f"  {len(rescued)} subtitle cue(s) had no matching Whisper "
                        "speech; keeping subtitle-derived intervals."
                    )
                    raw = raw + rescued
            else:
                # Whisper heard no matching speech in the refinement windows
                # (dubs, music-only audio, silence). Keep the subtitle-derived
                # intervals instead of dropping them.
                raw = subtitle_hits
                typer.echo("  No word-level hits; keeping subtitle-derived intervals.")
        else:
            raw = []

    typer.echo(f"  Raw profanity intervals: {len(raw)}")
    intervals = finalize(raw, config.padding_sec, duration)
    typer.echo(f"  Final profanity intervals (padded + merged): {len(intervals)}")
    for iv in intervals:
        typer.echo(f"    [{iv.start:.3f}s – {iv.end:.3f}s]  " + ", ".join(iv.matched_words))

    return intervals, source_label


def _scan_nudity(
    video_path: Path,
    nudity_config: NudityConfig,
    duration: float,
    preextracted_frames: list[tuple[Path, float]] | None = None,
) -> tuple[list, str]:
    """Return (nudity_intervals, source_string). Lazy-imports nudity_detector."""
    from .nudity_detector import NudityDetectError, detect_nudity
    det_names = ", ".join(nudity_config.detectors)
    typer.echo(f"  Starting nudity scan (detectors: [{det_names}]) …")
    try:
        intervals, source = detect_nudity(
            video_path, nudity_config, duration, progress=True,
            preextracted_frames=preextracted_frames,
        )
    except NudityDetectError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1)
    return intervals, source


def _scan_violence(
    video_path: Path,
    violence_config: ViolenceConfig,
    duration: float,
    preextracted_frames: list[tuple[Path, float]] | None = None,
) -> tuple[list, str]:
    """Return (violence_intervals, source_string). Lazy-imports violence_detector."""
    from .violence_detector import ViolenceDetectError, detect_violence
    det_names = ", ".join(violence_config.detectors)
    typer.echo(f"  Starting violence scan (detectors: [{det_names}]) …")
    try:
        intervals, source = detect_violence(
            video_path, violence_config, duration, progress=True,
            preextracted_frames=preextracted_frames,
        )
    except ViolenceDetectError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1)
    return intervals, source


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

@app.command()
def scan(
    video: Path = typer.Argument(..., help="Input video file to scan."),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c", help="Profanity config JSON."),
    nudity: bool = typer.Option(False, "--nudity", help="Also run nudity detection."),
    nudity_config_file: Optional[Path] = typer.Option(None, "--nudity-config", help="Nudity config JSON."),
    violence: bool = typer.Option(False, "--violence", help="Also run violence/gore detection."),
    violence_config_file: Optional[Path] = typer.Option(None, "--violence-config", help="Violence config JSON."),
    whisper: bool = typer.Option(False, "--whisper", help="Force Whisper even if subtitles exist."),
    no_profanity: bool = typer.Option(False, "--no-profanity", help="Skip profanity detection entirely."),
    audio_track: Optional[int] = typer.Option(None, "--audio-track", help="ffprobe stream index of the audio track to scan."),
) -> None:
    """Scan a video for profanity (and optionally nudity). Saves a sidecar JSON."""
    if not video.exists():
        typer.echo(f"ERROR: File not found: {video}", err=True)
        raise typer.Exit(1)

    config = Config.load(config_file)

    typer.echo(f"Probing {video.name} …")
    try:
        probe_data = probe(video)
    except ProbeError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1)

    duration = get_duration(probe_data)
    file_hash = compute_hash(video)

    intervals: list = []
    source_label = ""
    if no_profanity:
        typer.echo("--- Profanity scan skipped (--no-profanity) ---")
    else:
        typer.echo("--- Profanity scan ---")
        intervals, source_label = _scan_profanity(video, config, probe_data, duration, whisper, audio_stream_index=audio_track)

    nudity_intervals: list = []
    nudity_source = ""
    if nudity:
        typer.echo("--- Nudity scan ---")
        ncfg = NudityConfig.load(nudity_config_file)
        nudity_intervals, nudity_source = _scan_nudity(video, ncfg, duration)

    violence_intervals: list = []
    violence_source = ""
    if violence:
        typer.echo("--- Violence scan ---")
        vcfg = ViolenceConfig.load(violence_config_file)
        violence_intervals, violence_source = _scan_violence(video, vcfg, duration)

    result = ScanResult(
        input_file=str(video.resolve()),
        input_hash=file_hash,
        duration_seconds=duration,
        analysis_source=source_label,
        intervals=intervals,
        nudity_intervals=nudity_intervals,
        nudity_source=nudity_source,
        violence_intervals=violence_intervals,
        violence_source=violence_source,
    )
    sidecar = _sidecar_path(video)
    result.save(sidecar)
    typer.echo(f"\nScan complete → {sidecar}")
    typer.echo(f"  Profanity intervals : {len(intervals)}")
    typer.echo(f"  Nudity intervals    : {len(nudity_intervals)}")
    typer.echo(f"  Violence intervals  : {len(violence_intervals)}")


@app.command(name="render")
def render_cmd(
    video: Path = typer.Argument(..., help="Input video file."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output file path."),
    bleep: bool = typer.Option(False, "--bleep", help="Replace flagged audio with a bleep tone instead of silence."),
    bleep_freq: int = typer.Option(1000, "--bleep-freq", help="Bleep tone frequency in Hz (default 1000)."),
) -> None:
    """Render a cleaned video from a previously saved sidecar scan."""
    if not video.exists():
        typer.echo(f"ERROR: File not found: {video}", err=True)
        raise typer.Exit(1)

    sidecar = _sidecar_path(video)
    if not sidecar.exists():
        typer.echo(
            f"ERROR: No sidecar found at {sidecar}.\nRun `cleanmedia scan <video>` first.",
            err=True,
        )
        raise typer.Exit(1)

    result = ScanResult.load(sidecar)
    out_path = output or default_output_path(video)

    total = len(result.intervals) + len(result.nudity_intervals) + len(result.violence_intervals)
    if not total:
        typer.echo("No intervals found in sidecar – output will be identical to input.")

    all_video_intervals = result.nudity_intervals + result.violence_intervals
    audio_label = f"bleep ({bleep_freq}Hz)" if bleep else "mute"
    typer.echo(
        f"Rendering {len(result.intervals)} audio {audio_label}(s) + "
        f"{len(all_video_intervals)} video blackout(s) → {out_path.name} …"
    )
    if all_video_intervals:
        typer.echo("  (video re-encode required for blackout – this will take a while)")

    try:
        render(
            video, result.intervals, out_path,
            video_intervals=all_video_intervals,
            bleep=bleep,
            bleep_freq=bleep_freq,
        )
    except RenderError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1)

    result.output_file = str(out_path.resolve())
    result.save(sidecar)
    typer.echo(f"Done. Output: {out_path}")


@app.command()
def process(
    video: Path = typer.Argument(..., help="Input video file."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output file path."),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c", help="Profanity config JSON."),
    nudity: bool = typer.Option(False, "--nudity", help="Also run nudity detection."),
    nudity_config_file: Optional[Path] = typer.Option(None, "--nudity-config", help="Nudity config JSON."),
    violence: bool = typer.Option(False, "--violence", help="Also run violence/gore detection."),
    violence_config_file: Optional[Path] = typer.Option(None, "--violence-config", help="Violence config JSON."),
    whisper: bool = typer.Option(False, "--whisper", help="Force Whisper transcription."),
    no_profanity: bool = typer.Option(False, "--no-profanity", help="Skip profanity detection entirely."),
    bleep: bool = typer.Option(False, "--bleep", help="Replace flagged audio with a bleep tone instead of silence."),
    bleep_freq: int = typer.Option(1000, "--bleep-freq", help="Bleep tone frequency in Hz (default 1000)."),
    audio_track: Optional[int] = typer.Option(None, "--audio-track", help="ffprobe stream index of the audio track to scan."),
    resume: bool = typer.Option(False, "--resume", help="Resume from a previous partial run (skip completed phases)."),
) -> None:
    """Scan and render in one step."""
    if not video.exists():
        typer.echo(f"ERROR: File not found: {video}", err=True)
        raise typer.Exit(1)

    config = Config.load(config_file)
    sidecar = _sidecar_path(video)

    # Check for resumable sidecar from a previous partial run
    prev_result: ScanResult | None = None
    if resume and sidecar.exists():
        try:
            prev_result = ScanResult.load(sidecar)
            typer.echo(f"Found existing sidecar with {len(prev_result.intervals)} profanity, {len(prev_result.nudity_intervals)} nudity, and {len(prev_result.violence_intervals)} violence intervals.")
        except Exception:
            prev_result = None

    typer.echo(f"Probing {video.name} …")
    try:
        probe_data = probe(video)
    except ProbeError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1)

    duration = get_duration(probe_data)
    file_hash = compute_hash(video)

    # ── Profanity ──────────────────────────────────────────────────────
    intervals: list = []
    source_label = ""
    if no_profanity:
        typer.echo("--- Profanity scan skipped (--no-profanity) ---")
    elif prev_result and (prev_result.intervals or prev_result.analysis_source):
        # A completed zero-hit run still stores a non-empty analysis_source
        # ("whisper", "subtitle_*"), so it must not be re-run either.
        intervals = prev_result.intervals
        source_label = prev_result.analysis_source
        typer.echo(f"--- Profanity scan skipped (resumed {len(intervals)} interval(s) from sidecar) ---")
    else:
        typer.echo("--- Profanity scan ---")
        intervals, source_label = _scan_profanity(video, config, probe_data, duration, whisper, audio_stream_index=audio_track)

    # Save sidecar after profanity so nudity can resume from here
    result = ScanResult(
        input_file=str(video.resolve()),
        input_hash=file_hash,
        duration_seconds=duration,
        analysis_source=source_label,
        intervals=intervals,
        nudity_intervals=[],
        nudity_source="",
    )
    result.save(sidecar)

    # ── Shared frame extraction ─────────────────────────────────────
    # When both nudity and violence need fresh scans, extract frames once
    # at the higher fps rate and share them to avoid a redundant ffmpeg pass.
    # nudity_source/violence_source are non-empty whenever the detector phase
    # ran (set before detection), even with zero hits; only an empty source
    # means "never scanned".
    need_nudity_scan = nudity and not (prev_result and prev_result.nudity_source)
    need_violence_scan = violence and not (prev_result and prev_result.violence_source)

    shared_frames: list[tuple[Path, float]] | None = None
    _shared_tmpdir = None
    if need_nudity_scan and need_violence_scan:
        import tempfile
        ncfg = NudityConfig.load(nudity_config_file)
        vcfg = ViolenceConfig.load(violence_config_file)

        # Use the higher fps so both detectors get sufficient temporal resolution
        shared_fps = max(ncfg.sample_fps, vcfg.sample_fps)
        shared_width = max(ncfg.frame_width, vcfg.frame_width)

        use_keyframes = (
            ncfg.extraction_mode == "keyframe"
            or (ncfg.extraction_mode == "auto" and duration > 600)
        )

        _shared_tmpdir = tempfile.mkdtemp(prefix="cleanmedia_shared_")
        shared_tmp = Path(_shared_tmpdir)

        if use_keyframes:
            from .frame_extractor import extract_keyframes
            typer.echo(f"--- Extracting shared keyframes for nudity + violence ---")
            shared_frames = extract_keyframes(
                video,
                output_dir=shared_tmp,
                max_width=shared_width,
                min_interval_sec=ncfg.keyframe_min_interval_sec,
                max_interval_sec=ncfg.keyframe_max_interval_sec,
                scene_threshold=ncfg.keyframe_scene_threshold,
                duration=duration,
            )
        else:
            from .frame_extractor import extract_frames
            typer.echo(f"--- Extracting shared frames at {shared_fps} fps for nudity + violence ---")
            shared_frames = extract_frames(
                video,
                fps=shared_fps,
                output_dir=shared_tmp,
                max_width=shared_width,
                duration=duration,
            )
        typer.echo(f"  Extracted {len(shared_frames)} frames (shared)")

    # ── Nudity ─────────────────────────────────────────────────────────
    nudity_intervals: list = []
    nudity_source = ""
    if nudity:
        if not need_nudity_scan:
            nudity_intervals = prev_result.nudity_intervals
            nudity_source = prev_result.nudity_source
            typer.echo(f"--- Nudity scan skipped (resumed {len(nudity_intervals)} intervals from sidecar) ---")
        else:
            typer.echo("--- Nudity scan ---")
            if shared_frames is None:
                ncfg = NudityConfig.load(nudity_config_file)
            nudity_intervals, nudity_source = _scan_nudity(
                video, ncfg, duration, preextracted_frames=shared_frames,
            )

    # ── Violence ──────────────────────────────────────────────────────
    violence_intervals: list = []
    violence_source = ""
    if violence:
        if not need_violence_scan:
            violence_intervals = prev_result.violence_intervals
            violence_source = prev_result.violence_source
            typer.echo(f"--- Violence scan skipped (resumed {len(violence_intervals)} intervals from sidecar) ---")
        else:
            typer.echo("--- Violence scan ---")
            if shared_frames is None:
                vcfg = ViolenceConfig.load(violence_config_file)
            violence_intervals, violence_source = _scan_violence(
                video, vcfg, duration, preextracted_frames=shared_frames,
            )

    # Clean up shared frame directory
    if _shared_tmpdir is not None:
        import shutil
        shutil.rmtree(_shared_tmpdir, ignore_errors=True)

    # Save complete sidecar
    result.nudity_intervals = nudity_intervals
    result.nudity_source = nudity_source
    result.violence_intervals = violence_intervals
    result.violence_source = violence_source
    result.save(sidecar)
    typer.echo(f"Sidecar saved: {sidecar}")

    out_path = output or default_output_path(video)
    all_video_intervals = nudity_intervals + violence_intervals
    audio_label = f"bleep ({bleep_freq}Hz)" if bleep else "mute"
    typer.echo(
        f"Rendering {len(intervals)} audio {audio_label}(s) + "
        f"{len(all_video_intervals)} video blackout(s) → {out_path.name} …"
    )
    if all_video_intervals:
        typer.echo("  (video re-encode required for blackout – this will take a while)")

    try:
        render(
            video, intervals, out_path,
            video_intervals=all_video_intervals,
            bleep=bleep,
            bleep_freq=bleep_freq,
        )
    except RenderError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1)

    result.output_file = str(out_path.resolve())
    result.save(sidecar)
    typer.echo(f"\nDone.")
    typer.echo(f"  Output : {out_path}")
    typer.echo(f"  Sidecar: {sidecar}")
    typer.echo(f"  Audio mutes  : {len(intervals)}")
    typer.echo(f"  Video blackouts: {len(all_video_intervals)}")


@app.command(name="inspect")
def inspect_cmd(
    video: Path = typer.Argument(..., help="Video whose sidecar to inspect."),
) -> None:
    """Print the sidecar JSON for a previously scanned video."""
    sidecar = _sidecar_path(video)
    if not sidecar.exists():
        typer.echo(f"No sidecar found at {sidecar}", err=True)
        raise typer.Exit(1)
    typer.echo(sidecar.read_text())


if __name__ == "__main__":
    app()
