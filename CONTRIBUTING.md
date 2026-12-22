# Contributing to cleanmedia

Thanks for your interest in contributing!

## Development Setup

```bash
git clone https://github.com/MikeBlom/cleanmedia.git
cd cleanmedia
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,all-detectors]"
```

You also need `ffmpeg` and `ffprobe` installed on your system.

## Running Tests

```bash
pytest -v
```

## Code Style

This project uses [Ruff](https://github.com/astral-sh/ruff) for linting and formatting:

```bash
ruff check .
ruff format .
```

## Submitting Changes

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Make your changes
4. Run tests and linting
5. Commit with a clear message
6. Open a pull request against `main`

## Reporting Issues

Please use [GitHub Issues](https://github.com/MikeBlom/cleanmedia/issues) to report bugs or request features.
