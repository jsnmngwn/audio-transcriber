#!/usr/bin/env python3
"""Summarize transcript files with Ollama's Llama 3.1 8B Instruct model."""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path
from typing import Iterable, List, Sequence

import requests

DEFAULT_MODEL = "llama3.1:8b-instruct-q4_K_M"
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
GENERATE_ENDPOINT = f"{OLLAMA_URL.rstrip('/')}/api/generate"

SYSTEM_PROMPT = (
    "You are an expert technical note-taker for network automation conference sessions. "
    "Write concise, factual summaries that capture goals, key arguments, decisions, and "
    "next steps without marketing fluff."
)

CHUNK_PROMPT = textwrap.dedent(
    """
    Summarize the following transcript excerpt. Focus on concrete technical or strategic
    points, process insights, and any decisions or open questions. Respond with 3-4
    bullet points.

    Transcript chunk:
    {chunk}
    """
)

MERGE_PROMPT = textwrap.dedent(
    """
    Merge the chunk-level notes below into a single cohesive summary (4-6 bullet points).
    Group related ideas, remove redundancy, and keep the focus on actionable insights.

    Chunk notes:
    {notes}
    """
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".", help="Directory to scan recursively.")
    parser.add_argument(
        "--summary-dir",
        default="summary",
        help="Relative directory to store summaries (created if missing).",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag to use.")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=4000,
        help="Maximum characters per chunk before an excerpt is split.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate summaries even if the output file already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List transcripts that would be summarized without calling the model.",
    )
    return parser.parse_args()


def chunk_text(text: str, limit: int) -> List[str]:
    if len(text) <= limit:
        return [text]
    chunks: List[str] = []
    current: List[str] = []
    total = 0
    for paragraph in text.split("\n\n"):
        par = paragraph.strip()
        if not par:
            continue
        par_len = len(par)
        if total + par_len + 2 > limit and current:
            chunks.append("\n\n".join(current))
            current = [par]
            total = par_len
        else:
            current.append(par)
            total += par_len + 2
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def call_ollama(prompt: str, model: str) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
    }
    try:
        resp = requests.post(GENERATE_ENDPOINT, json=payload, timeout=600)
    except requests.RequestException as exc:  # pragma: no cover - network errors.
        raise RuntimeError(f"Failed to reach Ollama at {GENERATE_ENDPOINT}: {exc}") from exc
    if resp.status_code != 200:
        raise RuntimeError(f"Ollama error {resp.status_code}: {resp.text}")
    data = resp.json()
    return data.get("response", "").strip()


def summarize_text(text: str, model: str, chunk_size: int) -> str:
    chunks = chunk_text(text, chunk_size)
    if not chunks:
        return "(empty transcript)"
    if len(chunks) == 1:
        return call_ollama(CHUNK_PROMPT.format(chunk=chunks[0]), model)
    notes: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        print(f"  Summarizing chunk {idx}/{len(chunks)} ({len(chunk)} chars)...", flush=True)
        notes.append(call_ollama(CHUNK_PROMPT.format(chunk=chunk), model))
    merged_input = "\n\n".join(f"Chunk {i+1}: {note}" for i, note in enumerate(notes))
    return call_ollama(MERGE_PROMPT.format(notes=merged_input), model)


def find_transcripts(root: Path) -> Iterable[Path]:
    for path in root.rglob("*_transcript.txt"):
        if path.is_file():
            yield path


def main() -> int:
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    summary_dir = (root / args.summary_dir) if not Path(args.summary_dir).is_absolute() else Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)

    transcripts = sorted(find_transcripts(root))
    if not transcripts:
        print(f"No transcripts found under {root}")
        return 0

    print(f"Found {len(transcripts)} transcript(s) under {root}")
    for transcript in transcripts:
        rel_base = transcript.relative_to(root)
        summary_name = transcript.stem.replace("_transcript", "_summary") + ".txt"
        summary_path = summary_dir / summary_name
        if summary_path.exists() and not args.overwrite:
            print(f"Skipping existing summary: {summary_name}")
            continue
        print(f"Summarizing {rel_base} -> {summary_name}")
        if args.dry_run:
            continue
        text = transcript.read_text(encoding="utf-8")
        summary = summarize_text(text, args.model, args.chunk_size)
        summary_path.write_text(summary.strip() + "\n", encoding="utf-8")
        print(f"  Wrote {summary_path.relative_to(root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
