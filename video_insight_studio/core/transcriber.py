"""Faster-Whisper transcription (adapted from universal_video_analyzer/make_transcript.py)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

WHISPER_MODELS = {
    "Tiny": "tiny",
    "Base": "base",
    "Small": "small",
    "Medium": "medium",
    "Large (large-v3)": "large-v3",
    "Large Turbo (large-v3-turbo)": "large-v3-turbo",
}

ProgressFn = Callable[[float, str], None]


def transcribe(video: Path, out_json: Path, *, model_size: str = "large-v3", device: str = "auto",
               compute_type: str = "default", language: Optional[str] = None,
               progress: Optional[ProgressFn] = None) -> Dict[str, Any]:
    """Transcribe ``video`` and write ``{"language", "duration", "segments": [{start, end, text}]}``.

    The JSON layout is the one universal_video_analyzer's transcript reader expects.
    """
    from faster_whisper import WhisperModel

    if progress:
        progress(0.0, f"Loading Whisper model '{model_size}' ({device}, {compute_type})...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments_iter, info = model.transcribe(
        str(video),
        language=language or None,
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=True,
    )
    duration = float(info.duration or 0.0)
    chapters: list[dict] = []
    for seg in segments_iter:
        chapters.append({
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": seg.text.strip(),
        })
        if progress and duration:
            progress(min(1.0, seg.end / duration), f"Transcribed {len(chapters)} segments")

    payload = {
        "language": info.language,
        "duration": duration,
        "model": model_size,
        "segments": chapters,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if progress:
        progress(1.0, f"Transcription done: {len(chapters)} segments (language: {info.language})")
    return payload
