"""Command-line entry point for the same pipeline the web UI uses.

    python -m video_insight_studio.cli talk.mp4 --prompt "List every tool shown and how it is used"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import analyzer as uva
from .hardware import detect_hardware, recommend_whisper
from .pipeline import PipelineOptions, new_run_dir, run_pipeline
from .providers import PROVIDERS, build_config

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analyze a video with your own prompt.")
    p.add_argument("video", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt")
    g.add_argument("--prompt-file", type=Path)
    p.add_argument("--whisper-model", help="tiny, base, small, medium, large-v3, large-v3-turbo (default: auto)")
    p.add_argument("--device", help="cuda, cpu or auto (default: auto-detected)")
    p.add_argument("--compute-type", help="float16, int8_float16, int8, ... (default: auto-detected)")
    p.add_argument("--language")
    p.add_argument("--vision-provider", default="Gemini (Google AI Studio)", choices=list(PROVIDERS))
    p.add_argument("--vision-model", default="gemini-3.1-flash-lite")
    p.add_argument("--vision-base-url")
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--text-provider", default="DeepSeek", choices=list(PROVIDERS))
    p.add_argument("--text-model", default="deepseek-flash")
    p.add_argument("--text-base-url")
    p.add_argument("--max-frames", type=int, default=60)
    p.add_argument("--vision-rpm", type=float, default=15.0)
    p.add_argument("--output-dir", type=Path, default=ROOT / "workspace")
    args = p.parse_args(argv)

    uva.load_dotenv(ROOT / ".env")
    if not args.video.is_file():
        print(f"Video not found: {args.video}", file=sys.stderr)
        return 2
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8-sig")
    rec = recommend_whisper(detect_hardware())
    opts = PipelineOptions(
        custom_prompt=prompt,
        whisper_model=args.whisper_model or rec.model,
        whisper_device=args.device or rec.device,
        whisper_compute_type=args.compute_type or rec.compute_type,
        language=args.language,
        vision=None if args.no_vision else build_config("vision", args.vision_provider, args.vision_model,
                                                        base_url=args.vision_base_url),
        text=build_config("text", args.text_provider, args.text_model, base_url=args.text_base_url,
                          max_tokens=16384, timeout=600.0),
        use_vision=not args.no_vision,
        max_frames=args.max_frames,
        vision_rpm=args.vision_rpm,
    )

    def progress(stage: str, fraction: float, message: str) -> None:
        tag = "      " if stage == "log" else f"{stage:>10} {fraction:4.0%}"
        print(f"{tag} {message}", flush=True)

    try:
        res = run_pipeline(args.video, new_run_dir(args.output_dir, args.video.name), opts, progress)
    except uva.AnalyzerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(f"\nReport:   {res.report_md}\nJSON:     {res.report_json}\nBundle:   {res.bundle_zip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
