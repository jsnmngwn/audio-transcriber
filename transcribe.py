#!/usr/bin/env python3
"""Batch transcribe conference recordings with faster-whisper.

The script walks every subdirectory under the provided root, finds supported
audio **and** video files, and writes a sibling ``*_transcript.txt`` file for
each recording that does not already have one. Existing ``.txt`` files are
left untouched.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional, Tuple

from faster_whisper import WhisperModel

try:  # Optional GPU auto-detection.
    import ctranslate2  # type: ignore
except ImportError:  # pragma: no cover - venv should include this.
    ctranslate2 = None  # type: ignore

SUPPORTED_MEDIA_EXTENSIONS: Tuple[str, ...] = (
    # Audio
    ".mp3",
    ".wav",
    ".flac",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".wma",
    ".aiff",
    ".alac",
    # Video (audio extracted via ffmpeg)
    ".mp4",
    ".m4v",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
    ".ts",
)


def _default_device() -> str:
    if ctranslate2 is None:
        return "cpu"
    try:
        get_cuda_device_count = getattr(ctranslate2, "get_cuda_device_count", None)
        if callable(get_cuda_device_count) and get_cuda_device_count() > 0:
            return "cuda"
    except Exception:  # pragma: no cover - fall back to CPU on probe issues.
        pass
    return "cpu"


def _default_compute_type(device: str) -> str:
    return "float16" if device == "cuda" else "int8"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        nargs="?",
        default=Path.cwd(),
        type=Path,
        help="Root folder (or single file) to scan for audio/video media",
    )
    parser.add_argument(
        "--model-size",
        default="large-v3",
        help="Whisper checkpoint size to download (default: large-v3)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=_default_device(),
        help="Computation device. Auto-detected when possible.",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        help="Override faster-whisper compute type (float16, int8, int8_float16, ...).",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="Beam size for decoding (default auto-tuned for GPU memory)",
    )
    parser.add_argument(
        "--language",
        help="ISO language code to force (defaults to model autodetect)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Override WhisperModel num_workers (default auto-tuned).",
    )
    parser.add_argument(
        "--high-util",
        action="store_true",
        help="Bias auto-tuning toward heavier GPU utilization (higher beam/batch).",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable voice activity detection filtering.",
    )
    parser.add_argument(
        "--suffix",
        default="_transcript.txt",
        help="Suffix appended to each media stem for the transcript filename.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        help="Process at most N media files (useful for smoke tests).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print what would be processed without transcribing.",
    )
    return parser.parse_args()


def _collect_media_files(root: Path) -> Tuple[list[Path], list[Path]]:
    supported: list[Path] = []
    unsupported: list[Path] = []

    if root.is_file():
        iterable: Iterable[Path] = [root]
    else:
        iterable = root.rglob("*")

    for path in iterable:
        if path.is_dir():
            continue
        suffix = path.suffix.lower()
        if suffix in SUPPORTED_MEDIA_EXTENSIONS:
            supported.append(path)
        elif path == root and root.is_file():
            unsupported.append(path)

    return sorted(supported), unsupported


def format_segment(start: float, end: float, text: str) -> str:
    return f"[{start:7.2f}s -> {end:7.2f}s] {text.strip()}"


def _package_lib_dir(pkg: object) -> Optional[Path]:
    file_attr = getattr(pkg, "__file__", None)
    if file_attr:
        return Path(file_attr).resolve().parent / "lib"
    pkg_paths = getattr(pkg, "__path__", None)
    if pkg_paths:
        try:
            first = next(iter(pkg_paths))
        except StopIteration:
            return None
        return Path(first).resolve() / "lib"
    return None


def _preload_cuda_libs() -> None:
    def _load_from_package(pkg_name: str, libraries: Iterable[str]) -> None:
        try:
            pkg = importlib.import_module(pkg_name)
        except Exception:
            return

        lib_dir = _package_lib_dir(pkg)
        if lib_dir is None or not lib_dir.exists():
            return

        for lib_name in libraries:
            lib_path = lib_dir / lib_name
            if lib_path.exists():
                try:
                    ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass

    _load_from_package(
        "nvidia.cudnn",
        (
            "libcudnn.so.9",
            "libcudnn_ops.so.9",
            "libcudnn_cnn.so.9",
            "libcudnn_adv.so.9",
            "libcudnn_graph.so.9",
            "libcudnn_heuristic.so.9",
            "libcudnn_engines_precompiled.so.9",
            "libcudnn_engines_runtime_compiled.so.9",
        ),
    )
    _load_from_package(
        "nvidia.cublas",
        (
            "libcublas.so.12",
            "libcublasLt.so.12",
            "libnvblas.so.12",
        ),
    )


def _ensure_cuda_library_path() -> None:
    if os.name == "nt" or os.environ.get("TRANSCRIBE_LD_PATCHED") == "1":
        return

    search_dirs: list[str] = []
    for pkg_name in ("nvidia.cudnn", "nvidia.cublas"):
        try:
            pkg = importlib.import_module(pkg_name)
        except Exception:
            continue
        lib_dir = _package_lib_dir(pkg)
        if lib_dir and lib_dir.exists():
            search_dirs.append(str(lib_dir))

    if not search_dirs:
        return

    existing = os.environ.get("LD_LIBRARY_PATH", "")
    ld_parts = [p for p in existing.split(":") if p]
    missing = [p for p in search_dirs if p not in ld_parts]
    if not missing:
        return

    new_ld = ":".join(missing + ld_parts)
    print(
        "Extending LD_LIBRARY_PATH with CUDA libs and restarting...",
        file=sys.stderr,
    )
    os.environ["LD_LIBRARY_PATH"] = new_ld
    os.environ["TRANSCRIBE_LD_PATCHED"] = "1"
    os.execv(sys.executable, [sys.executable, *sys.argv])


def _gpu_memory_gb() -> Optional[float]:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    try:
        first_line = result.stdout.strip().splitlines()[0]
        return float(first_line) / 1024.0  # convert MiB -> GiB
    except (IndexError, ValueError):
        return None


def _auto_beam_size(mem_gb: Optional[float], high_util: bool) -> int:
    if mem_gb is None:
        return 5
    if mem_gb >= 20:
        return 10 if high_util else 8
    if mem_gb >= 12:
        return 8 if high_util else 6
    if mem_gb >= 7.5:
        return 7 if high_util else 5
    return 5


def _auto_workers(mem_gb: Optional[float], high_util: bool) -> int:
    if mem_gb is None:
        return 1
    if mem_gb >= 20:
        return 4 if high_util else 3
    if mem_gb >= 12:
        return 3 if high_util else 2
    if mem_gb >= 7.5:
        return 2 if high_util else 1
    return 1


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    if not root.exists():
        print(f"Root path {root} does not exist", file=sys.stderr)
        return 1

    if args.device == "cuda":
        _ensure_cuda_library_path()
        ld_library_path = os.environ.get("LD_LIBRARY_PATH", "")
        if ld_library_path:
            print(
                f"Using CUDA libs via LD_LIBRARY_PATH={ld_library_path}",
                file=sys.stderr,
            )

    media_files, unsupported = _collect_media_files(root)
    if unsupported:
        bad = ", ".join(f"'{p.name}'" for p in unsupported)
        supported_list = ", ".join(SUPPORTED_MEDIA_EXTENSIONS)
        print(
            f"Unsupported media extension for {bad}. Supported extensions: {supported_list}",
            file=sys.stderr,
        )
        return 1

    if args.max_files is not None:
        media_files = media_files[: args.max_files]
    if not media_files:
        supported_list = ", ".join(SUPPORTED_MEDIA_EXTENSIONS)
        print(f"No supported media files found under {root} (extensions: {supported_list})")
        return 0

    if args.dry_run:
        for media in media_files:
            transcript_path = media.with_name(media.stem + args.suffix)
            status = "exists" if transcript_path.exists() else "pending"
            print(f"{media} -> {transcript_path} ({status})")
        return 0

    gpu_mem_gb = _gpu_memory_gb() if args.device == "cuda" else None
    if gpu_mem_gb is not None:
        print(f"Detected GPU VRAM: {gpu_mem_gb:.1f} GiB", flush=True)

    compute_type = args.compute_type or _default_compute_type(args.device)
    beam_size = args.beam_size or _auto_beam_size(gpu_mem_gb, args.high_util)
    num_workers = args.workers or _auto_workers(gpu_mem_gb, args.high_util)
    print(
        f"Loading Whisper model '{args.model_size}' on {args.device} ({compute_type}), "
        f"beam={beam_size}, workers={num_workers}...",
        flush=True,
    )
    if args.device == "cuda":
        _preload_cuda_libs()
    model = WhisperModel(
        args.model_size,
        device=args.device,
        compute_type=compute_type,
        num_workers=num_workers,
    )

    processed = 0
    skipped = 0

    for media in media_files:
        transcript_path = media.with_name(media.stem + args.suffix)
        if transcript_path.exists():
            print(f"Skipping {media} (transcript already exists)")
            skipped += 1
            continue

        print(f"Transcribing {media} -> {transcript_path}")
        segments, info = model.transcribe(
            str(media),
            beam_size=beam_size,
            vad_filter=not args.no_vad,
            language=args.language,
        )

        lines = [
            f"Source: {media.name}",
            f"Duration (s): {info.duration:.2f}",
            f"Language: {info.language} ({info.language_probability:.1%})",
            "",
        ]
        for segment in segments:
            lines.append(format_segment(segment.start, segment.end, segment.text))

        transcript_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        processed += 1

    print(f"Done. Created {processed} transcript(s), skipped {skipped} existing file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
