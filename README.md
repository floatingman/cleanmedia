# cleanmedia

Detect and filter profanity, nudity, and violence from video files using AI models.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

## Features

- **Profanity detection** via embedded subtitles or [OpenAI Whisper](https://github.com/openai/whisper) audio transcription
- **Nudity detection** using [NudeNet](https://github.com/notAI-tech/NudeNet) and/or ViT-based classifiers
- **Violence/gore detection** using SigLIP and/or ViT-based classifiers
- **Multi-model ensemble** voting with configurable strategies (weighted average, unanimous, any)
- **Temporal consistency filtering** to suppress isolated false-positive frames
- **Configurable word/phrase lists** for profanity filtering
- **Resumable processing** — partial scans can be continued
- Outputs cleaned video with audio muting (profanity) and video blackout (nudity/violence)

## Requirements

- Python 3.11+
- [ffmpeg](https://ffmpeg.org/) and ffprobe (must be on `PATH`)

## Installation

```bash
git clone https://github.com/MikeBlom/cleanmedia.git
cd cleanmedia
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

With all detection backends:

```bash
pip install -e ".[all-detectors]"
```

> [!NOTE]
> `pip install` must run inside the virtual environment. Python from Homebrew or a system package manager is externally managed ([PEP 668](https://peps.python.org/pep-0668/)) and refuses installs outside a venv with `externally-managed-environment`.

## Quick Start

Scan a video file for profanity, nudity, and violence:

```bash
cleanmedia scan movie.mkv
```

This creates a sidecar file `movie.cleanmedia.json` with detected intervals.

Render a cleaned copy:

```bash
cleanmedia render movie.mkv -o movie_clean.mkv
```

Or do both in one step:

```bash
cleanmedia process movie.mkv -o movie_clean.mkv
```

Inspect the analysis results:

```bash
cleanmedia inspect movie.cleanmedia.json
```

## CLI Reference

| Command | Description |
|---------|-------------|
| `cleanmedia scan <file>` | Analyze video and save results to sidecar JSON |
| `cleanmedia render <file>` | Apply saved analysis to render a cleaned video |
| `cleanmedia process <file>` | Scan + render in one step |
| `cleanmedia inspect <file>` | View sidecar JSON results |

Use `cleanmedia <command> --help` for full option details.

## Configuration

Shipped defaults live in `cleanmedia/defaults/` inside the package:

- **`cleanmedia/defaults/profanity.json`** — word/phrase blocklist, Whisper model, padding
- **`cleanmedia/defaults/nudity.json`** — detector backends, confidence thresholds, sampling rate
- **`cleanmedia/defaults/violence.json`** — detector backends, confidence thresholds, sampling rate

Override the default config path with CLI flags:

```bash
cleanmedia scan movie.mkv --config custom_profanity.json --nudity-config custom_nudity.json
```

## How It Works

1. **Probe** — ffprobe extracts media metadata (duration, streams, subtitles)
2. **Detect profanity** — searches subtitles (embedded or sidecar) for blocked words/phrases; falls back to Whisper transcription if no subtitles are available
3. **Detect nudity/violence** — extracts frames at a configurable FPS and runs them through an ensemble of ML classifiers with temporal smoothing
4. **Render** — ffmpeg produces a cleaned copy: profanity intervals are muted (or bleeped), nudity/violence intervals get a video blackout overlay

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and guidelines.

## License

This project is licensed under the GPL-3.0 License. See [LICENSE](LICENSE) for details.
