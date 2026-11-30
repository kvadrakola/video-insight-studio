"""Orchestrates: transcription -> keyframes -> vision -> speech/frame correlation -> custom-prompt synthesis -> report."""
from __future__ import annotations

import json
import logging
import shutil
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .core import analyzer as uva
from .core.redact import redact_secrets
from .core.transcriber import transcribe

ProgressFn = Callable[[str, float, str], None]

STAGES = ("transcribe", "frames", "vision", "synthesis", "report")


@dataclass
class PipelineOptions:
    custom_prompt: str
    whisper_model: str = "large-v3"
    whisper_device: str = "auto"
    whisper_compute_type: str = "default"
    language: Optional[str] = None
    vision: Optional[uva.LLMConfig] = None
    text: Optional[uva.LLMConfig] = None
    use_vision: bool = True
    sample_interval: float = 2.0
    scene_threshold: float = 0.35
    ssim_threshold: float = 0.90
    min_gap: float = 2.0
    max_frames: int = 60
    workers: int = 2
    vision_rpm: float = 15.0
    chunk_chars: int = 60000


@dataclass
class PipelineResult:
    run_dir: Path
    report_md: Path
    report_json: Path
    transcript_json: Path
    bundle_zip: Path
    notes: List[str] = field(default_factory=list)


class _ProgressLogHandler(logging.Handler):
    """Forwards analyzer log lines to the UI with API keys redacted."""

    def __init__(self, emit: Callable[[str], None], secrets: tuple[str, ...]):
        super().__init__(logging.INFO)
        self._emit = emit
        self._secrets = secrets

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._emit(redact_secrets(record.getMessage(), extra_secrets=self._secrets))
        except Exception:  # noqa: BLE001
            pass


def _secrets(opts: PipelineOptions) -> tuple[str, ...]:
    keys = [c.api_key for c in (opts.vision, opts.text) if c and c.api_key and len(c.api_key) >= 8]
    return tuple(dict.fromkeys(keys))


def _public_config(cfg: Optional[uva.LLMConfig]) -> Optional[Dict[str, Any]]:
    if cfg is None:
        return None
    data = asdict(cfg)
    data.pop("api_key", None)
    return data


def _write_bundle(run_dir: Path, report_md: Path, report_json: Path, transcript: Path, frames_dir: Path) -> Path:
    bundle = run_dir / f"{report_md.stem}_bundle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in (report_md, report_json, transcript):
            zf.write(path, path.name)
        for frame in sorted(frames_dir.glob("frame_*.jpg")):
            zf.write(frame, f"{frames_dir.name}/{frame.name}")
    return bundle


def run_pipeline(video_path: Path, run_dir: Path, opts: PipelineOptions,
                 progress: Optional[ProgressFn] = None) -> PipelineResult:
    def report(stage: str, fraction: float, message: str) -> None:
        if progress:
            progress(stage, max(0.0, min(1.0, fraction)), message)

    if not opts.custom_prompt.strip():
        raise uva.AnalyzerError("The analysis prompt is empty.")
    if opts.text is None:
        raise uva.AnalyzerError("A text analysis model is required.")

    run_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = run_dir / "frames"
    stem = video_path.stem
    transcript_path = run_dir / f"{stem}_transcript.json"
    report_md = run_dir / f"{stem}_report.md"
    report_json = run_dir / f"{stem}_report.json"

    secrets = _secrets(opts)
    handler = _ProgressLogHandler(lambda msg: report("log", 0.0, msg), secrets)
    uva.log.addHandler(handler)
    uva.log.setLevel(logging.INFO)
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        # Clients are built first so a missing key fails before minutes of transcription.
        vision_client = uva.make_client(opts.vision) if (opts.use_vision and opts.vision) else None
        text_client = uva.make_client(opts.text)

        video = uva.probe_video(video_path)
        report("transcribe", 0.0, f"Video: {uva.fmt_ts(video.duration)}, {video.width}x{video.height}")

        transcript = transcribe(
            video_path, transcript_path, model_size=opts.whisper_model, device=opts.whisper_device,
            compute_type=opts.whisper_compute_type, language=opts.language,
            progress=lambda f, m: report("transcribe", f, m))

        notes: List[str] = []
        if transcript["segments"]:
            segments = uva.normalize_segments(uva.read_transcript(transcript_path), video.duration or None)
        else:
            notes.append("No speech was detected; the analysis is based on the visuals only.")
            segments = [uva.Segment(0.0, video.duration or 1.0, "(no speech detected)")]

        report("frames", 0.0, "Extracting unique keyframes...")
        frames = uva.extract_keyframes(video, segments, uva.ExtractionConfig(
            frames_dir=frames_dir, sample_interval=opts.sample_interval, scene_threshold=opts.scene_threshold,
            ssim_threshold=opts.ssim_threshold, min_gap=opts.min_gap, max_frames=opts.max_frames))
        if not frames:
            raise uva.AnalyzerError("No frames could be decoded from the video.")
        uva.assign_segments(frames, segments, video.duration)
        report("frames", 1.0, f"{len(frames)} keyframes extracted and aligned with the transcript")

        vision_failures = 0
        if vision_client:
            report("vision", 0.0, f"Analyzing {len(frames)} frames with {opts.vision.model}...")
            cache = uva.AnalysisCache(frames_dir / "analysis_cache.json")
            vision_failures = uva.analyze_frames(frames, vision_client, cache, opts.workers, opts.vision_rpm)
            if vision_failures:
                notes.append(f"Vision analysis failed for {vision_failures} of {len(frames)} frames.")
            report("vision", 1.0, f"Vision analysis done ({len(frames) - vision_failures}/{len(frames)} frames)")
            if vision_failures == len(frames):
                notes.append("Every vision request failed, so the analysis is based on the transcript only.")
        else:
            notes.append("Vision analysis was disabled; the analysis is based on the transcript only.")
            report("vision", 1.0, "Vision analysis skipped")

        report("synthesis", 0.0, f"Applying your prompt with {opts.text.model}...")
        include_visual = bool(vision_client) and vision_failures < len(frames)
        synthesis = uva.synthesize(frames, segments, text_client, include_visual=include_visual,
                                   chunk_chars=opts.chunk_chars, custom_prompt=opts.custom_prompt)
        if include_visual:
            fallback = uva.fallback_synthesis(frames)
            synthesis.setdefault("artifacts", fallback["artifacts"])
            synthesis.setdefault("action_items", fallback["action_items"])
        report("synthesis", 1.0, "Analysis complete")

        report("report", 0.0, "Writing report...")
        md = uva.build_report(
            video=video, transcript_path=transcript_path, report_path=report_md, frames=frames,
            segments=segments, synthesis=synthesis,
            vision_model=opts.vision.model if vision_client else None, text_model=opts.text.model, notes=notes)
        report_md.write_text(md, encoding="utf-8")

        payload = {
            "generated": datetime.now().isoformat(timespec="seconds"),
            "video": {"name": video_path.name, "duration": video.duration, "width": video.width,
                      "height": video.height, "fps": video.fps},
            "prompt": opts.custom_prompt,
            "whisper": {"model": opts.whisper_model, "device": opts.whisper_device,
                        "compute_type": opts.whisper_compute_type, "language": transcript.get("language")},
            "vision_model": _public_config(opts.vision) if vision_client else None,
            "text_model": _public_config(opts.text),
            "notes": notes,
            "analysis": synthesis.get("custom_analysis", ""),
            "artifacts": synthesis.get("artifacts", []),
            "action_items": synthesis.get("action_items", []),
            "timeline": [{
                "start": round(f.timestamp, 3), "end": round(f.window_end, 3), "frame": f.path.name,
                "speech": [{"start": s.start, "end": s.end, "text": s.text} for s in f.segments],
                "visual": f.analysis,
            } for f in frames],
        }
        report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        bundle = _write_bundle(run_dir, report_md, report_json, transcript_path, frames_dir)
        report("report", 1.0, "Report ready")
        return PipelineResult(run_dir, report_md, report_json, transcript_path, bundle, notes)
    finally:
        uva.log.removeHandler(handler)


def new_run_dir(base: Path, video_name: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(video_name).stem)[:60] or "video"
    path = base / f"{datetime.now():%Y%m%d_%H%M%S}_{safe}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def clear_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
