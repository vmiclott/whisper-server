# Whisper Server

FastAPI-based speech-to-text transcription server using Faster Whisper.

## Setup

```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Compile Requirements

If you modify `requirements.in`, recompile with:

```bash
pip-compile requirements.in
```

## Run

```bash
python server.py
```

The server runs on `http://localhost:8080`.

## Configuration

The server accepts command-line options:

| Option           | Default | Description                                                  |
| ---------------- | ------- | ------------------------------------------------------------ |
| `--port`         | `8080`  | Port for the server                                          |
| `--model-size`   | `tiny`  | Whisper model size (tiny, base, small, medium, large, turbo) |
| `--device`       | `cpu`   | Device to use (cpu, cuda)                                    |
| `--compute-type` | `int8`  | Compute type (int8, int8_float16, float16, float32)          |
| `--log-level`    | `INFO`  | Logging level (DEBUG, INFO, WARNING, ERROR)                  |

## Endpoints

- `GET /health` - Health check
- `POST /transcribe` - Transcribe audio (raw PCM, 16-bit mono, 16kHz)
