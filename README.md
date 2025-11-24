# Audio Transcriber

This workspace now includes a small CLI (`transcribe.py`) for batch transcription of the audio/video recordings using the state-of-the-art local [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) engine.

## Setup

1. Create/refresh the virtual environment (already created as `.venv`):
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install --upgrade pip
   .venv/bin/pip install faster-whisper
   ```
   The repo already includes `.venv` with the dependencies installed, so you typically only need the last command when adding packages.
2. Ensure `ffmpeg` is installed (`sudo apt-get install ffmpeg`) so every supported media container can be decoded.

## Usage

Dry run (lists what would be processed without downloading a model):
```bash
.venv/bin/python transcribe.py --dry-run
```

Actual transcription with automatic GPU/CPU selection and the Large-V3 Whisper checkpoint:
```bash
.venv/bin/python transcribe.py
```

Key options:
- `root`: optional path to scan; defaults to the current directory. Directories are traversed recursively, but you can also point directly at a single file.
- `--model-size`: any Whisper checkpoint name (e.g., `medium`, `large-v3`).
- `--device`: force `cpu` or `cuda` (GPU auto-detect is the default).
- `--compute-type`: override precision (e.g., `int8_float16`).
- `--beam-size`: override the auto-tuned decoding width; higher numbers increase GPU work per segment.
- `--workers`: override the auto-selected `num_workers` (parallel decoding threads feeding the GPU).
- `--high-util`: tell the auto-tuner to pick larger beam/batch defaults when GPU memory allows.
- `--language`: enforce a specific language code (otherwise auto-detected).
- `--suffix`: customize the transcript filename suffix (defaults to `_transcript.txt`).
- `--no-vad`: disable voice activity detection filtering if it trims too aggressively.
- `--max-files`: stop after N media files (handy for quick smoke tests or sanity checks).

Each supported media file gets a sibling `<name>_transcript.txt`; existing `.txt` files remain untouched. Rerunning the script automatically skips files that already have transcripts.

### Supported formats

Out of the box the script scans for these extensions (case-insensitive): `.mp3`, `.wav`, `.flac`, `.m4a`, `.aac`, `.ogg`, `.opus`, `.wma`, `.aiff`, `.alac`, `.mp4`, `.m4v`, `.mov`, `.mkv`, `.webm`, `.avi`, `.ts`. Anything else is ignored; if you pass a single file with an unsupported extension, the CLI prints a helpful error so you know to convert it or rename the container.

## GPU Notes

If a CUDA-capable GPU is available, the script automatically loads the model with `device=cuda` and `compute_type=float16`. It reads VRAM via `nvidia-smi` and auto-selects beam/worker settings to better saturate the GPU; pass `--high-util` to favor more aggressive values, or override them manually. On CPU it falls back to quantized inference for memory savings. Override these choices via `--device`, `--compute-type`, `--beam-size`, and `--workers` when needed.

> **CUDA note**: The CUDA backend needs cuDNN 9 and cuBLAS 12 libraries. Installing the wheels we already added to the venv (`.venv/bin/pip install nvidia-cudnn-cu12==9.1.0.70 nvidia-cublas-cu12==12.9.1.4`) drops the shared objects under `site-packages/nvidia/{cudnn,cublas}/lib`, and `transcribe.py` preloads them automatically so you don't have to modify `LD_LIBRARY_PATH`. If you prefer system packages, installing NVIDIA's official `libcudnn9`/`libcublas12` packages works as well.

## Summaries with Llama 3.1 (Ollama)

The repo now includes `summarize.py`, which scans for `*_transcript.txt` files and produces sibling summaries using the local Ollama runtime with **Llama-3.1-8B-Instruct (Q4_K_M)**. Setup:

1. Install Ollama on the host (outside WSL): `curl -fsSL https://ollama.com/install.sh | sh`. Start the daemon (`ollama serve`) and pull the model once: `ollama pull llama3.1:8b-instruct-q4_K_M`.
2. Inside the venv, add the lone dependency used by `summarize.py`:
   ```bash
   .venv/bin/pip install requests
   ```
3. Run the summarizer (defaults to writing files under `summary/` and skips existing summaries unless `--overwrite` is passed):
   ```bash
   .venv/bin/python summarize.py
   ```

Useful flags:
- `root`: optional directory to scan; defaults to the repo root.
- `--summary-dir`: change where summaries are written (defaults to `summary/`).
- `--chunk-size`: override the character budget per chunk sent to the model (default 4000).
- `--model`: point to a different Ollama tag if you pull another quantization.
- `--dry-run`: list the transcripts that would be summarized without calling Ollama.
