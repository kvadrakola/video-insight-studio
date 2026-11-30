#!/usr/bin/env python3
"""
universal_video_analyzer.py (vendored into Video Insight Studio)

Synchronize any video recording with its pre-existing timestamped transcript,
extract unique keyframes, analyze them with a vision LLM, synthesize the
results with a text LLM, and write an in-depth Markdown report.

The tool is content-agnostic: nothing in the prompts or the logic assumes a
particular domain, so it works for meetings, lectures, presentations,
tutorials, reviews, or any other recorded material.

Example:
    python universal_video_analyzer.py --video talk.mp4 --transcript talk.json --output report.md
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    sys.stderr.write("Missing dependencies. Install with: pip install opencv-python numpy\n")
    raise

log = logging.getLogger("uva")


class AnalyzerError(Exception):
    """Fatal, user-facing error."""


# =============================================================================
# Time helpers
# =============================================================================

_TS_RE = re.compile(r"^\s*(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:[.,]\d+)?)\s*$")


def parse_timestamp(value: Any) -> Optional[float]:
    """Parse seconds from numbers or strings like HH:MM:SS(.mmm), MM:SS, or '12.5'."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    m = _TS_RE.match(text)
    if m:
        hours = int(m.group(1) or 0)
        minutes = int(m.group(2))
        seconds = float(m.group(3).replace(",", "."))
        return hours * 3600 + minutes * 60 + seconds
    try:
        return float(text.rstrip("s"))
    except ValueError:
        return None


def fmt_ts(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def ts_anchor(seconds: float) -> str:
    return "t-" + fmt_ts(seconds).replace(":", "")


# =============================================================================
# 1. Transcript reader
# =============================================================================

@dataclass
class Segment:
    start: float
    end: Optional[float]
    text: str
    speaker: Optional[str] = None

    def render(self) -> str:
        who = f"{self.speaker}: " if self.speaker else ""
        return f"[{fmt_ts(self.start)}] {who}{self.text}"


_JSON_LIST_KEYS = ("segments", "utterances", "results", "transcript", "transcription",
                   "items", "captions", "cues", "entries", "chunks", "data", "lines")
_START_KEYS = ("start", "start_time", "startTime", "start_ts", "from", "begin", "offset", "timestamp", "time", "ts")
_START_MS_KEYS = ("start_ms", "startMs", "startTimeMs", "offset_ms", "offsetMs", "begin_ms")
_END_KEYS = ("end", "end_time", "endTime", "end_ts", "to", "stop")
_END_MS_KEYS = ("end_ms", "endMs", "endTimeMs", "stop_ms")
_TEXT_KEYS = ("text", "content", "transcript", "sentence", "utterance", "caption", "line", "value")
_SPEAKER_KEYS = ("speaker", "speaker_label", "speakerLabel", "speaker_name", "speakerName", "name", "author", "role")


def _first(d: Dict[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _json_item_to_segment(item: Dict[str, Any]) -> Optional[Segment]:
    start = parse_timestamp(_first(item, _START_KEYS))
    if start is None:
        ms = parse_timestamp(_first(item, _START_MS_KEYS))
        start = ms / 1000.0 if ms is not None else None
    if start is None and isinstance(item.get("timestamp"), (list, tuple)) and item["timestamp"]:
        start = parse_timestamp(item["timestamp"][0])
    if start is None:
        return None

    end = parse_timestamp(_first(item, _END_KEYS))
    if end is None:
        ms = parse_timestamp(_first(item, _END_MS_KEYS))
        end = ms / 1000.0 if ms is not None else None
    if end is None and isinstance(item.get("timestamp"), (list, tuple)) and len(item["timestamp"]) > 1:
        end = parse_timestamp(item["timestamp"][1])
    if end is None and parse_timestamp(item.get("duration")) is not None:
        end = start + parse_timestamp(item["duration"])

    text = _first(item, _TEXT_KEYS)
    if text is None and isinstance(item.get("words"), list):
        text = " ".join(str(w.get("word") or w.get("text") or "").strip()
                        for w in item["words"] if isinstance(w, dict))
    if isinstance(text, list):
        text = " ".join(map(str, text))
    if not isinstance(text, str):
        return None

    speaker = _first(item, _SPEAKER_KEYS)
    return Segment(start, end, text.strip(), str(speaker).strip() if speaker is not None else None)


def _find_segment_list(data: Any) -> List[Any]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in _JSON_LIST_KEYS:
            if isinstance(data.get(key), list):
                return data[key]
        for value in data.values():
            if isinstance(value, dict):
                found = _find_segment_list(value)
                if found:
                    return found
        for value in data.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value
    return []


def parse_json_transcript(content: str) -> List[Segment]:
    data = json.loads(content)
    items = _find_segment_list(data)
    segments = [s for s in (_json_item_to_segment(i) for i in items if isinstance(i, dict)) if s]
    if not segments:
        raise AnalyzerError("JSON transcript contains no recognizable timestamped segments "
                            "(expected objects with start/end/text fields).")
    return segments


_CUE_TIME_RE = re.compile(
    r"(?P<start>(?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*(?P<end>(?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})")
_VOICE_RE = re.compile(r"<v(?:\.[^\s>]+)*\s+([^>]+)>")
_TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]*\}")


def parse_subtitle_transcript(content: str) -> List[Segment]:
    """Parse SRT and WebVTT cues."""
    blocks = re.split(r"\r?\n\s*\r?\n", content.replace("\ufeff", ""))
    segments: List[Segment] = []
    prev_lines: List[str] = []
    for block in blocks:
        lines = [ln.rstrip() for ln in block.strip().splitlines()]
        if not lines:
            continue
        head = lines[0].strip()
        if head.startswith(("WEBVTT", "NOTE", "STYLE", "REGION")) and not _CUE_TIME_RE.search(block):
            continue
        idx = next((i for i, ln in enumerate(lines) if _CUE_TIME_RE.search(ln)), None)
        if idx is None:
            continue
        m = _CUE_TIME_RE.search(lines[idx])
        speaker = None
        text_lines: List[str] = []
        for raw in lines[idx + 1:]:
            vm = _VOICE_RE.search(raw)
            if vm and not speaker:
                speaker = vm.group(1).strip()
            clean = _TAG_RE.sub("", raw).strip()
            if clean:
                text_lines.append(clean)
        # Rolling captions (common in auto-generated VTT) repeat the previous cue's lines.
        new_lines = [ln for ln in text_lines if ln not in prev_lines]
        prev_lines = text_lines
        text = " ".join(new_lines).strip()
        if not text:
            continue
        if not speaker:
            sm = _SPEAKER_PREFIX_RE.match(text)
            if sm and len(sm.group("speaker").split()) <= 4:
                speaker, text = sm.group("speaker").strip(), sm.group("text").strip()
        segments.append(Segment(parse_timestamp(m.group("start")), parse_timestamp(m.group("end")), text, speaker))
    if not segments:
        raise AnalyzerError("Subtitle transcript contains no cues.")
    return segments


_TXT_TS = r"(?:\d+:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?"
_TXT_LINE_RE = re.compile(
    rf"^\s*[\[(]?(?P<start>{_TXT_TS})[\])]?"
    rf"(?:\s*(?:-->|-|–|to)\s*[\[(]?(?P<end>{_TXT_TS})[\])]?)?"
    rf"\s*[-–:|]?\s*(?P<rest>.*)$")
_TXT_SPEAKER_FIRST_RE = re.compile(
    rf"^\s*(?P<speaker>[^\[\]()\d][^\[\]()]{{0,50}}?)\s*[\[(](?P<start>{_TXT_TS})[\])]\s*:?\s*(?P<rest>.*)$")
_SPEAKER_PREFIX_RE = re.compile(r"^(?P<speaker>[^\W\d_][\w.'\- ]{0,40}?):\s+(?P<text>.+)$")


def parse_text_transcript(content: str) -> List[Segment]:
    """Parse plain text with [HH:MM:SS] / [MM:SS] timestamps (optionally 'Speaker:' prefixes)."""
    segments: List[Segment] = []
    for raw in content.replace("\ufeff", "").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _TXT_LINE_RE.match(line)
        speaker = None
        if m:
            start, end, rest = m.group("start"), m.group("end"), m.group("rest").strip()
        else:
            m = _TXT_SPEAKER_FIRST_RE.match(line)
            if m:
                start, end, rest = m.group("start"), None, m.group("rest").strip()
                speaker = m.group("speaker").strip(" -:")
        if m:
            if not speaker:
                sm = _SPEAKER_PREFIX_RE.match(rest)
                if sm:
                    speaker, rest = sm.group("speaker").strip(), sm.group("text").strip()
            segments.append(Segment(parse_timestamp(start), parse_timestamp(end), rest, speaker))
        elif segments:
            segments[-1].text = (segments[-1].text + " " + line).strip()
    if not segments:
        raise AnalyzerError("Text transcript contains no [HH:MM:SS] or [MM:SS] timestamps.")
    return segments


def normalize_segments(segments: List[Segment], duration: Optional[float], offset: float = 0.0) -> List[Segment]:
    segs = [s for s in segments if s.text and s.text.strip()]
    if not segs:
        raise AnalyzerError("Transcript contains no non-empty segments.")

    # Some exporters write milliseconds into plain "start"/"end" fields.
    if duration and duration > 0:
        max_start = max(s.start for s in segs)
        if max_start > duration * 20 and max_start / 1000.0 <= duration * 1.5:
            log.info("Transcript timestamps look like milliseconds; converting to seconds.")
            for s in segs:
                s.start /= 1000.0
                s.end = s.end / 1000.0 if s.end is not None else None

    for s in segs:
        s.start = max(0.0, s.start + offset)
        if s.end is not None:
            s.end = max(0.0, s.end + offset)
        s.text = re.sub(r"\s+", " ", s.text).strip()

    segs.sort(key=lambda s: s.start)
    for i, s in enumerate(segs):
        nxt = segs[i + 1].start if i + 1 < len(segs) else None
        if s.end is None or s.end <= s.start:
            if nxt is not None and nxt > s.start:
                s.end = nxt
            else:
                s.end = max(s.start + 5.0, duration or 0.0) if nxt is None else s.start + 1.0
        if nxt is not None and s.end > nxt and nxt > s.start:
            s.end = nxt
        if duration and s.end > duration:
            s.end = max(s.start, duration)
    return segs


def read_transcript(path: Path) -> List[Segment]:
    try:
        content = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        content = path.read_text(encoding="latin-1")
    ext = path.suffix.lower()
    if ext == ".json":
        return parse_json_transcript(content)
    if ext in (".srt", ".vtt"):
        return parse_subtitle_transcript(content)
    if ext == ".txt":
        return parse_text_transcript(content)

    stripped = content.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            return parse_json_transcript(content)
        except (json.JSONDecodeError, AnalyzerError):
            pass
    if "-->" in content:
        return parse_subtitle_transcript(content)
    return parse_text_transcript(content)


# =============================================================================
# 2. Keyframe extraction
# =============================================================================

@dataclass
class KeyFrame:
    timestamp: float
    path: Path
    reason: str
    change_score: float
    window_end: float = 0.0
    segments: List[Segment] = field(default_factory=list)
    analysis: Dict[str, Any] = field(default_factory=dict)

    @property
    def transcript_snippet(self) -> str:
        return "\n".join(s.render() for s in self.segments)


@dataclass
class VideoInfo:
    path: Path
    fps: float
    frame_count: int
    duration: float
    width: int
    height: int


def probe_video(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise AnalyzerError(f"OpenCV could not open the video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if fps <= 0 or fps > 1000:
        fps = 0.0
    duration = count / fps if fps and count > 0 else 0.0
    return VideoInfo(path, fps, count, duration, width, height)


def _small_gray(frame: np.ndarray, width: int = 480) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if w > width:
        gray = cv2.resize(gray, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA)
    return gray


def dhash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)  # noqa: E731
    mu_a, mu_b = blur(a), blur(b)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    sigma_a = blur(a * a) - mu_a2
    sigma_b = blur(b * b) - mu_b2
    sigma_ab = blur(a * b) - mu_ab
    return ((2 * mu_ab + c1) * (2 * sigma_ab + c2)) / ((mu_a2 + mu_b2 + c1) * (sigma_a + sigma_b + c2))


def similarity(a: np.ndarray, b: np.ndarray, grid: int = 6) -> Tuple[float, float]:
    """Return (global SSIM, worst SSIM over a grid of regions).

    The regional minimum catches small but meaningful local changes, such as
    one new line of text, that barely move the global average.
    """
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    smap = ssim_map(a, b)
    h, w = smap.shape
    blocks = [smap[r * h // grid:(r + 1) * h // grid, c * w // grid:(c + 1) * w // grid].mean()
              for r in range(grid) for c in range(grid)]
    return float(smap.mean()), float(min(blocks))


def scene_change_score(prev: np.ndarray, cur: np.ndarray) -> float:
    """0..1 change score from histogram distance and mean absolute pixel difference."""
    h1 = cv2.calcHist([prev], [0], None, [64], [0, 256])
    h2 = cv2.calcHist([cur], [0], None, [64], [0, 256])
    cv2.normalize(h1, h1)
    cv2.normalize(h2, h2)
    hist_dist = float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))
    mad = float(np.mean(cv2.absdiff(prev, cur))) / 255.0
    return max(hist_dist, min(1.0, mad * 3.0))


def frame_filename(ts: float, used: set) -> str:
    base = f"frame_{fmt_ts(ts).replace(':', '')}"
    name = f"{base}.jpg"
    if name in used:
        name = f"{base}_{int(round((ts % 1) * 1000)):03d}.jpg"
        n = 1
        while name in used:
            name = f"{base}_{int(round((ts % 1) * 1000)):03d}_{n}.jpg"
            n += 1
    used.add(name)
    return name


@dataclass
class ExtractionConfig:
    frames_dir: Path
    sample_interval: float = 2.0
    scene_threshold: float = 0.35
    ssim_threshold: float = 0.90
    min_gap: float = 2.0
    max_frames: int = 150
    jpeg_quality: int = 90


def build_transcript_candidates(segments: List[Segment]) -> List[float]:
    times: List[float] = []
    for s in segments:
        length = max(0.0, (s.end or s.start) - s.start)
        times.append(s.start + min(1.0, length * 0.25))
        if length >= 20.0:
            times.append(s.start + length / 2.0)
    return times


def extract_keyframes(video: VideoInfo, segments: List[Segment], cfg: ExtractionConfig) -> List[KeyFrame]:
    cfg.frames_dir.mkdir(parents=True, exist_ok=True)
    for old in cfg.frames_dir.glob("frame_*.jpg"):
        try:
            old.unlink()
        except OSError:
            pass

    horizon = video.duration or max((s.end or s.start) for s in segments)
    transcript_times = sorted(t for t in build_transcript_candidates(segments) if t <= horizon)
    sample_times = [i * cfg.sample_interval for i in range(int(horizon / cfg.sample_interval) + 1)]
    sample_times[0] = min(0.5, horizon / 2)
    sample_set = {round(t, 3) for t in sample_times}
    transcript_set = {round(t, 3) for t in transcript_times}
    targets = sorted(sample_set | transcript_set)

    cap = cv2.VideoCapture(str(video.path))
    if not cap.isOpened():
        raise AnalyzerError(f"OpenCV could not open the video: {video.path}")

    kept: List[KeyFrame] = []
    used_names: set = set()
    last_kept_gray: Optional[np.ndarray] = None
    last_kept_hash: Optional[int] = None
    last_kept_t = -1e9
    prev_sample_gray: Optional[np.ndarray] = None
    ti = 0
    idx = 0
    next_log = 0.0
    started = time.time()

    while ti < len(targets):
        if not cap.grab():
            break
        if video.fps:
            t = idx / video.fps
        else:
            t = (cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
        idx += 1
        if t + 1e-6 < targets[ti]:
            continue

        hit = []
        while ti < len(targets) and targets[ti] <= t + 1e-6:
            hit.append(targets[ti])
            ti += 1
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            continue
        gray = _small_gray(frame)

        is_sample = any(h in sample_set for h in hit)
        is_transcript = any(h in transcript_set for h in hit)
        scene_score = 0.0
        is_scene = False
        if is_sample:
            if prev_sample_gray is not None:
                scene_score = scene_change_score(prev_sample_gray, gray)
                is_scene = scene_score >= cfg.scene_threshold
            prev_sample_gray = gray

        if horizon and t >= next_log:
            log.info("  scanning %s / %s (%d keyframes so far)", fmt_ts(t), fmt_ts(horizon), len(kept))
            next_log = t + max(30.0, horizon / 20.0)

        first = last_kept_gray is None
        if not (first or is_scene or is_transcript):
            continue

        if first:
            change = 1.0
            reason = "start"
        else:
            if t - last_kept_t < cfg.min_gap and not is_scene:
                continue
            h = dhash(gray)
            hamming = (h ^ last_kept_hash).bit_count() if last_kept_hash is not None else 64
            if hamming >= 12:
                change = 1.0
            else:
                global_ssim, worst_region = similarity(last_kept_gray, gray)
                if min(global_ssim, worst_region) >= cfg.ssim_threshold:
                    continue
                change = 1.0 - min(global_ssim, worst_region)
            change = max(change, scene_score)
            reason = "scene" if is_scene else "transcript"

        name = frame_filename(t, used_names)
        path = cfg.frames_dir / name
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality]):
            log.warning("Could not write %s", path)
            continue
        kept.append(KeyFrame(timestamp=t, path=path, reason=reason, change_score=change))
        last_kept_gray, last_kept_hash, last_kept_t = gray, dhash(gray), t

    cap.release()
    log.info("Frame scan finished in %.1fs: %d unique keyframes.", time.time() - started, len(kept))

    if cfg.max_frames and len(kept) > cfg.max_frames:
        head, rest = kept[0], kept[1:]
        rest.sort(key=lambda k: k.change_score, reverse=True)
        keep, drop = rest[:cfg.max_frames - 1], rest[cfg.max_frames - 1:]
        for k in drop:
            try:
                k.path.unlink()
            except OSError:
                pass
        kept = sorted([head] + keep, key=lambda k: k.timestamp)
        log.info("Capped to --max-frames=%d (kept the frames with the largest visual change).", cfg.max_frames)

    return kept


def assign_segments(frames: List[KeyFrame], segments: List[Segment], duration: float) -> None:
    """Attach every segment to exactly one frame: the one on screen for most of it.

    A frame is on screen from its timestamp until the next kept frame; the first
    frame also covers everything before it. Overlap (rather than the segment's
    start) is used because a change is only detected at the next sample, slightly
    after the speaker has already moved on.
    """
    if not frames:
        return
    end_of_video = max(duration, max((s.end or s.start) for s in segments) if segments else 0.0)
    windows = []
    for i, f in enumerate(frames):
        f.window_end = frames[i + 1].timestamp if i + 1 < len(frames) else end_of_video
        f.segments = []
        windows.append((0.0 if i == 0 else f.timestamp, f.window_end))
    for s in segments:
        s_end = max(s.end or s.start, s.start)
        best, best_overlap = None, -1.0
        for i, (w_start, w_end) in enumerate(windows):
            if w_start > s_end:
                break
            overlap = min(s_end, w_end) - max(s.start, w_start)
            if overlap > best_overlap:
                best, best_overlap = i, overlap
        frames[best if best is not None else 0].segments.append(s)


# =============================================================================
# 4. Configurable LLM clients
# =============================================================================

NON_RETRYABLE_STATUS = {400, 401, 403, 404, 422}
GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
# gemini-3.8-flash often returns 429 on AI Studio keys; 3.1-flash-lite is stable for vision.
DEFAULT_VISION_MODEL = "gemini-3.1-flash-lite"


def _status_code(exc: Exception) -> Optional[int]:
    for attr in ("status_code", "status", "http_status"):
        code = getattr(exc, attr, None)
        if isinstance(code, int):
            return code
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None)
    return code if isinstance(code, int) else None


_RETRY_DELAY_RE = re.compile(r"retry[_ ]?delay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE)


def _server_retry_after(exc: Exception) -> Optional[float]:
    """Delay requested by the server via a Retry-After header or Gemini's retryDelay field."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers:
        try:
            return float(headers.get("retry-after"))
        except (TypeError, ValueError):
            pass
    m = _RETRY_DELAY_RE.search(str(exc))
    return float(m.group(1)) if m else None


class RateLimiter:
    """Spaces request starts across all threads to stay under a requests-per-minute budget."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_at)
            self.next_at = start + self.interval
        if start > now:
            time.sleep(start - now)

    def pause(self, seconds: float) -> None:
        """Hold back every worker after a 429, not just the one that received it."""
        with self.lock:
            self.next_at = max(self.next_at, time.monotonic() + seconds)


def with_retries(fn: Callable[[], str], attempts: int = 4, base_delay: float = 2.0, label: str = "",
                 rate_limit_attempts: int = 7, rate_limit_base_delay: float = 8.0, max_delay: float = 120.0,
                 limiter: Optional[RateLimiter] = None) -> str:
    """Retry transient failures; HTTP 429 gets its own, longer exponential backoff budget."""
    errors = rate_limited = 0
    while True:
        try:
            if limiter:
                limiter.wait()
            return fn()
        except Exception as exc:  # noqa: BLE001
            code = _status_code(exc)
            if code in NON_RETRYABLE_STATUS:
                raise
            if code == 429:
                rate_limited += 1
                if rate_limited >= rate_limit_attempts or "PerDay" in str(exc):
                    raise
                delay = min(max_delay, rate_limit_base_delay * (2 ** (rate_limited - 1)))
                delay = max(delay, _server_retry_after(exc) or 0.0) + random.uniform(0, 1.5)
                if limiter:
                    limiter.pause(delay)
                log.warning("%s rate limited (HTTP 429); backing off %.0fs (attempt %d/%d)",
                            label or "LLM", delay, rate_limited, rate_limit_attempts)
            else:
                errors += 1
                if errors >= attempts:
                    raise
                delay = base_delay * (2 ** (errors - 1))
                log.warning("%s request failed (%s: %s); retrying in %.0fs (attempt %d/%d)",
                            label or "LLM", type(exc).__name__, str(exc)[:200], delay, errors, attempts)
            time.sleep(delay)


@dataclass
class LLMConfig:
    role: str
    model: str
    api_base: Optional[str]
    api_key: Optional[str]
    provider: str
    max_tokens: int = 2048
    temperature: float = 0.2
    timeout: float = 180.0


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    def complete(self, system: str, user: str, image_b64: Optional[str] = None, json_mode: bool = False) -> str:
        raise NotImplementedError


class OpenAICompatClient(LLMClient):
    """Gemini, OpenAI, DeepSeek, OpenRouter, Ollama, vLLM, LM Studio, and other OpenAI-compatible APIs."""

    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise AnalyzerError("The 'openai' package is required: pip install openai") from exc
        kwargs: Dict[str, Any] = {"api_key": cfg.api_key or "not-needed", "timeout": cfg.timeout, "max_retries": 0}
        if cfg.api_base:
            kwargs["base_url"] = cfg.api_base
        self.client = OpenAI(**kwargs)
        self._json_supported = True
        self._is_gemini = "generativelanguage.googleapis.com" in (cfg.api_base or "")

    def complete(self, system: str, user: str, image_b64: Optional[str] = None, json_mode: bool = False) -> str:
        if image_b64:
            image_url: Dict[str, Any] = {"url": f"data:image/jpeg;base64,{image_b64}"}
            if not self._is_gemini:
                image_url["detail"] = "high"
            content: Any = [
                {"type": "text", "text": user},
                {"type": "image_url", "image_url": image_url},
            ]
        else:
            content = user
        params: Dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
        }
        if json_mode and self._json_supported:
            params["response_format"] = {"type": "json_object"}
        try:
            resp = self.client.chat.completions.create(**params)
        except Exception as exc:  # noqa: BLE001
            if "response_format" in params and _status_code(exc) in (400, 422):
                log.info("%s endpoint rejected JSON mode; continuing without it.", self.cfg.role)
                self._json_supported = False
                params.pop("response_format")
                resp = self.client.chat.completions.create(**params)
            else:
                raise
        return (resp.choices[0].message.content or "").strip()


class AnthropicClient(LLMClient):
    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        try:
            import anthropic
        except ImportError as exc:
            raise AnalyzerError("The 'anthropic' package is required for claude-* models: pip install anthropic") from exc
        kwargs: Dict[str, Any] = {"api_key": cfg.api_key, "timeout": cfg.timeout, "max_retries": 0}
        if cfg.api_base:
            kwargs["base_url"] = cfg.api_base
        self.client = anthropic.Anthropic(**kwargs)

    def complete(self, system: str, user: str, image_b64: Optional[str] = None, json_mode: bool = False) -> str:
        content: List[Dict[str, Any]] = []
        if image_b64:
            content.append({"type": "image",
                            "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}})
        content.append({"type": "text", "text": user})
        resp = self.client.messages.create(
            model=self.cfg.model,
            system=system,
            max_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            messages=[{"role": "user", "content": content}],
        )
        return "".join(getattr(b, "text", "") for b in resp.content).strip()


def _env(*names: str) -> Optional[str]:
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return None


def _provider_for(model: str) -> str:
    return "anthropic" if model.lower().startswith("claude") else "openai"


def _default_key_vars(model: str, provider: str) -> Tuple[str, ...]:
    if provider == "anthropic":
        return ("ANTHROPIC_API_KEY",)
    if "gemini" in model.lower():
        return ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    if "deepseek" in model.lower():
        return ("DEEPSEEK_API_KEY", "OPENAI_API_KEY")
    return ("OPENAI_API_KEY",)


def resolve_llm_configs(args: argparse.Namespace) -> Tuple[LLMConfig, LLMConfig]:
    v_model = args.vision_model or _env("VISION_MODEL") or DEFAULT_VISION_MODEL
    v_provider = _provider_for(v_model)
    v_base = args.api_base or _env("VISION_API_BASE")
    if not v_base and "gemini" in v_model.lower():
        v_base = GEMINI_OPENAI_BASE
    v_key = args.vision_api_key or _env("VISION_API_KEY", *_default_key_vars(v_model, v_provider))

    t_model = args.text_model or _env("TEXT_MODEL") or "deepseek-chat"
    t_provider = _provider_for(t_model)
    t_base = args.text_api_base or _env("TEXT_API_BASE")
    if not t_base and "deepseek" in t_model.lower():
        t_base = "https://api.deepseek.com"
    t_key = args.text_api_key or _env("TEXT_API_KEY", *_default_key_vars(t_model, t_provider))

    vision = LLMConfig("vision", v_model, v_base, v_key, v_provider,
                       max_tokens=args.vision_max_tokens, timeout=args.timeout)
    text = LLMConfig("text", t_model, t_base, t_key, t_provider,
                     max_tokens=args.text_max_tokens, timeout=args.timeout)
    return vision, text


def make_client(cfg: LLMConfig) -> LLMClient:
    if not cfg.api_key and not cfg.api_base:
        hint = "GEMINI_API_KEY / VISION_API_KEY" if cfg.role == "vision" \
            else "TEXT_API_KEY / DEEPSEEK_API_KEY"
        raise AnalyzerError(
            f"No API key for the {cfg.role} model '{cfg.model}'. Set {hint}, pass "
            f"--{cfg.role}-api-key, or point --{'api-base' if cfg.role == 'vision' else 'text-api-base'} "
            f"at a local OpenAI-compatible server.")
    if cfg.provider == "anthropic" and not cfg.api_key:
        raise AnalyzerError(f"The {cfg.role} model '{cfg.model}' needs an Anthropic API key (ANTHROPIC_API_KEY).")
    if not cfg.api_key and GEMINI_OPENAI_BASE.rstrip("/") in (cfg.api_base or ""):
        raise AnalyzerError(f"The {cfg.role} model '{cfg.model}' needs a Google AI Studio key: set GEMINI_API_KEY "
                            f"in the environment or .env, or pass --{cfg.role}-api-key.")
    return AnthropicClient(cfg) if cfg.provider == "anthropic" else OpenAICompatClient(cfg)


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader; existing environment variables take precedence."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        os.environ.setdefault(key, value.strip().strip('"').strip("'"))
    if not os.environ.get("DEEPSEEK_API_KEY"):
        for alt in ("deepseek_api_key", "DEEPSEEK_API_KEY", "DeepSeek_API_Key"):
            v = os.environ.get(alt)
            if v:
                os.environ.setdefault("DEEPSEEK_API_KEY", v)
                break


def parse_json_response(text: str) -> Optional[Any]:
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE).strip()
    for candidate in (cleaned, text):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


def _as_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        out = []
        for v in value:
            if isinstance(v, dict):
                v = v.get("item") or v.get("text") or v.get("description") or json.dumps(v, ensure_ascii=False)
            if str(v).strip():
                out.append(str(v).strip())
        return out
    return [str(value)]


def _as_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "\n".join(_as_str_list(value))
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


# =============================================================================
# 3. Vision analysis
# =============================================================================

VISION_SYSTEM_PROMPT = (
    "You are an expert visual and contextual analyzer. Analyze the provided image frame alongside "
    "the spoken transcript snippet at this timestamp.\n"
    "1. **Visual Elements:** Describe whatever is visible on screen (e.g., slides, documents, diagrams, "
    "software interfaces, charts, tables, physical objects, or text). Perform OCR on key text elements if present.\n"
    "2. **Contextual Alignment:** Explain how the visual information directly relates to or illustrates "
    "what the speaker is saying at this moment.\n"
    "3. **Key Insights:** Extract any critical data points, key takeaways, formulas, action items, or "
    "structural concepts shown."
)

ARTIFACT_TYPES = ("slide", "chart", "table", "document", "ui", "diagram", "physical", "other", "none")

VISION_RESPONSE_FORMAT = (
    "Respond ONLY with a single JSON object using exactly these keys:\n"
    '{\n'
    '  "visual_elements": "detailed description of everything visible",\n'
    '  "ocr_text": "verbatim key on-screen text, preserving line breaks; empty string if none",\n'
    '  "contextual_alignment": "how the visual relates to what is being said",\n'
    '  "key_insights": ["critical data points, takeaways, formulas, or structural concepts"],\n'
    f'  "artifact_type": "one of: {", ".join(ARTIFACT_TYPES)}",\n'
    '  "artifact_title": "short title of the main artifact shown, or empty string",\n'
    '  "action_items": ["explicit instructions, tasks, decisions, or recommendations; empty list if none"]\n'
    '}\n'
    "Base every statement on the image and transcript. Do not invent content that is not shown or said."
)


def encode_image_for_api(path: Path, max_side: int = 1568, quality: int = 85) -> str:
    img = cv2.imread(str(path))
    if img is None:
        raise AnalyzerError(f"Could not read frame {path}")
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise AnalyzerError(f"Could not encode frame {path}")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_vision_user_prompt(frame: KeyFrame, max_chars: int = 6000) -> str:
    snippet = frame.transcript_snippet or "(no speech during this interval)"
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars] + "\n[... transcript truncated ...]"
    return (
        f"Timestamp of this frame: {fmt_ts(frame.timestamp)}\n"
        f"This frame stays representative from {fmt_ts(frame.timestamp)} to {fmt_ts(frame.window_end)}.\n\n"
        f"Spoken transcript during this interval:\n\"\"\"\n{snippet}\n\"\"\"\n\n"
        f"{VISION_RESPONSE_FORMAT}"
    )


def normalize_vision_result(raw: str) -> Dict[str, Any]:
    data = parse_json_response(raw)
    if not isinstance(data, dict):
        return {"visual_elements": raw.strip(), "ocr_text": "", "contextual_alignment": "",
                "key_insights": [], "artifact_type": "other", "artifact_title": "", "action_items": [],
                "parse_error": True}
    artifact = _as_str(data.get("artifact_type")).lower().strip()
    if artifact not in ARTIFACT_TYPES:
        artifact = "other" if artifact else "none"
    return {
        "visual_elements": _as_str(data.get("visual_elements")),
        "ocr_text": _as_str(data.get("ocr_text")),
        "contextual_alignment": _as_str(data.get("contextual_alignment")),
        "key_insights": _as_str_list(data.get("key_insights")),
        "artifact_type": artifact,
        "artifact_title": _as_str(data.get("artifact_title")),
        "action_items": _as_str_list(data.get("action_items")),
    }


class AnalysisCache:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.data: Dict[str, Any] = {}
        if path.is_file():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                log.warning("Ignoring unreadable cache %s", path)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            entry = self.data.get(key)
            return dict(entry["analysis"]) if entry else None

    def put(self, key: str, frame: KeyFrame, analysis: Dict[str, Any]) -> None:
        with self.lock:
            self.data[key] = {"frame": frame.path.name, "timestamp": round(frame.timestamp, 3), "analysis": analysis}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)


def cache_key(frame: KeyFrame, model: str, prompt: str) -> str:
    h = hashlib.sha1()
    h.update(frame.path.read_bytes())
    h.update(model.encode("utf-8"))
    h.update(VISION_SYSTEM_PROMPT.encode("utf-8"))
    h.update(prompt.encode("utf-8"))
    return h.hexdigest()


def analyze_frames(frames: List[KeyFrame], client: LLMClient, cache: AnalysisCache, workers: int,
                   rpm: float) -> int:
    """Run vision analysis on all frames. Returns the number of failed frames."""
    todo: List[Tuple[KeyFrame, str, str]] = []
    for f in frames:
        prompt = build_vision_user_prompt(f)
        key = cache_key(f, client.cfg.model, prompt)
        cached = cache.get(key)
        if cached is not None:
            f.analysis = cached
        else:
            todo.append((f, prompt, key))
    if len(frames) - len(todo):
        log.info("Vision: %d frames loaded from cache.", len(frames) - len(todo))
    if not todo:
        return 0

    failures = 0
    fatal = threading.Event()
    limiter = RateLimiter(rpm)

    def work(item: Tuple[KeyFrame, str, str]) -> Tuple[KeyFrame, Optional[Dict[str, Any]], Optional[str]]:
        frame, prompt, key = item
        if fatal.is_set():
            return frame, None, "skipped after an authentication/permission or daily-quota error"
        try:
            image = encode_image_for_api(frame.path)
            raw = with_retries(lambda: client.complete(VISION_SYSTEM_PROMPT, prompt, image, json_mode=True),
                               label=f"Vision {fmt_ts(frame.timestamp)}", limiter=limiter)
            result = normalize_vision_result(raw)
            cache.put(key, frame, result)
            return frame, result, None
        except Exception as exc:  # noqa: BLE001
            code = _status_code(exc)
            if code in (401, 403) or (code == 429 and "PerDay" in str(exc)):
                fatal.set()
            return frame, None, f"{type(exc).__name__}: {str(exc)[:300]}"

    pacing = f", <= {rpm:g} requests/min, {limiter.interval:.1f}s apart" if limiter.interval else ""
    log.info("Vision: analyzing %d frames with %s (%d workers%s)...", len(todo), client.cfg.model, workers, pacing)
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fut in as_completed([pool.submit(work, item) for item in todo]):
            frame, result, error = fut.result()
            done += 1
            if result is not None:
                frame.analysis = result
            else:
                failures += 1
                frame.analysis = {"error": error}
                log.warning("Vision failed for %s: %s", fmt_ts(frame.timestamp), error)
            if done % 5 == 0 or done == len(todo):
                log.info("  vision progress: %d/%d", done, len(todo))
    return failures


# =============================================================================
# 5a. Synthesis (map-reduce with the text model)
# =============================================================================

SYNTH_SYSTEM_PROMPT = (
    "You are an expert analyst who turns recorded audio-visual content of any kind into accurate, "
    "well-structured documentation. You receive a chronological record of a video: timestamps, what was "
    "said, and descriptions of what was visible on screen. Work strictly from the provided material, "
    "keep the terminology used in the source, preserve concrete facts (names, numbers, dates, formulas, "
    "definitions), and cite timestamps in HH:MM:SS format. Never invent information."
)

MAP_INSTRUCTIONS = (
    "Summarize this portion of the video. Respond ONLY with a JSON object:\n"
    '{\n'
    '  "time_range": "HH:MM:SS - HH:MM:SS",\n'
    '  "summary": "dense paragraph covering what happened, what was said, and what was shown",\n'
    '  "key_points": ["important facts, arguments, explanations, or data points, each with its timestamp"],\n'
    '  "artifacts": [{"type": "slide|chart|table|document|ui|diagram|physical|other", "timestamp": "HH:MM:SS", '
    '"title": "short title", "description": "what it contains, including key data"}],\n'
    '  "action_items": [{"item": "conclusion, instruction, task, decision, or recommendation", '
    '"timestamp": "HH:MM:SS", "context": "who/why, if stated"}]\n'
    '}'
)

REDUCE_INSTRUCTIONS = (
    "Combine the material above into a final analysis of the whole video. Respond ONLY with a JSON object:\n"
    '{\n'
    '  "topic": "the core topic in one sentence",\n'
    '  "purpose": "why this recording exists / what it was meant to achieve",\n'
    '  "executive_summary": "2-4 paragraphs giving a high-level overview of content, flow, and outcomes",\n'
    '  "outcomes": ["concrete results, decisions, conclusions, or conclusions reached"],\n'
    '  "artifacts": [{"type": "slide|chart|table|document|ui|diagram|physical|other", "timestamp": "HH:MM:SS", '
    '"title": "short title", "description": "what it contains, including key data"}],\n'
    '  "action_items": [{"item": "instruction, task, next step, or recommendation", "timestamp": "HH:MM:SS", '
    '"context": "who/why, if stated"}],\n'
    '  "takeaways": ["the most important lessons or insights a viewer should remember"]\n'
    '}\n'
    "Deduplicate repeated artifacts and items, keep the earliest timestamp for each, and order lists chronologically."
)


def frame_record(frame: KeyFrame, include_visual: bool) -> str:
    parts = [f"=== [{fmt_ts(frame.timestamp)} - {fmt_ts(frame.window_end)}] ==="]
    a = frame.analysis or {}
    if include_visual and a and "error" not in a:
        if a.get("artifact_type") and a["artifact_type"] != "none":
            title = f" - {a['artifact_title']}" if a.get("artifact_title") else ""
            parts.append(f"ON SCREEN ({a['artifact_type']}{title}): {a.get('visual_elements', '')}")
        else:
            parts.append(f"ON SCREEN: {a.get('visual_elements', '')}")
        if a.get("ocr_text"):
            parts.append(f"SCREEN TEXT: {a['ocr_text']}")
        if a.get("key_insights"):
            parts.append("VISUAL INSIGHTS: " + " | ".join(a["key_insights"]))
        if a.get("action_items"):
            parts.append("VISUAL ACTION ITEMS: " + " | ".join(a["action_items"]))
    parts.append("SPEECH:\n" + (frame.transcript_snippet or "(no speech)"))
    return "\n".join(parts)


def chunk_texts(records: List[str], max_chars: int) -> List[str]:
    chunks: List[str] = []
    current: List[str] = []
    size = 0
    for rec in records:
        if len(rec) > max_chars:
            rec = rec[:max_chars] + "\n[... truncated ...]"
        if current and size + len(rec) > max_chars:
            chunks.append("\n\n".join(current))
            current, size = [], 0
        current.append(rec)
        size += len(rec) + 2
    if current:
        chunks.append("\n\n".join(current))
    return chunks


CUSTOM_SYNTH_SYSTEM_PROMPT = (
    SYNTH_SYSTEM_PROMPT + " The user's analysis instructions define the task, focus, structure, and output "
    "language of your answer; follow them exactly. Use both the speech and the on-screen information."
)


def map_instructions(custom_prompt: Optional[str] = None) -> str:
    if not custom_prompt:
        return MAP_INSTRUCTIONS
    return (f"{MAP_INSTRUCTIONS}\n\nThese summaries feed a final analysis that must answer the user's instructions "
            f"below, so keep every detail relevant to them (quotes, numbers, visuals, timestamps):\n"
            f'"""\n{custom_prompt}\n"""')


def custom_reduce_message(material: str, custom_prompt: str) -> str:
    return (
        "Below is the record of a video. Each time window combines what was SAID (timestamped transcript) "
        "with what was SHOWN on screen (vision analysis of the keyframe for that window).\n\n"
        f"{material}\n\n"
        "=== USER ANALYSIS INSTRUCTIONS ===\n"
        f"{custom_prompt}\n"
        "=== END OF INSTRUCTIONS ===\n\n"
        "Carry out the instructions above using the video record. Respond in Markdown, cite timestamps "
        "(HH:MM:SS) for concrete claims, and say so explicitly when the record does not contain the "
        "requested information."
    )


def synthesize(frames: List[KeyFrame], segments: List[Segment], client: LLMClient,
               include_visual: bool, chunk_chars: int, custom_prompt: Optional[str] = None) -> Dict[str, Any]:
    """Map-reduce synthesis. With ``custom_prompt`` the final step answers the user's prompt in Markdown
    (returned as ``custom_analysis``) instead of filling the fixed summary schema."""
    custom_prompt = (custom_prompt or "").strip() or None
    if frames:
        records = [frame_record(f, include_visual) for f in frames]
    else:
        records = [s.render() for s in segments]
    chunks = chunk_texts(records, chunk_chars)
    map_text = map_instructions(custom_prompt)

    def call(user: str, label: str) -> Any:
        raw = with_retries(lambda: client.complete(SYNTH_SYSTEM_PROMPT, user, json_mode=True), label=label)
        return parse_json_response(raw)

    if len(chunks) == 1:
        material = chunks[0]
    else:
        log.info("Synthesis: map step over %d chunks with %s...", len(chunks), client.cfg.model)
        partials: List[str] = []
        for i, chunk in enumerate(chunks, 1):
            result = call(f"Video portion {i} of {len(chunks)}:\n\n{chunk}\n\n{map_text}", f"Map {i}")
            partials.append(json.dumps(result, ensure_ascii=False) if result else chunk[:2000])
            log.info("  map %d/%d done", i, len(chunks))
        # Collapse further if the partial summaries themselves are too long.
        while sum(len(p) for p in partials) > chunk_chars * 2 and len(partials) > 1:
            grouped = chunk_texts(partials, chunk_chars)
            if len(grouped) >= len(partials):
                break
            partials = []
            for i, g in enumerate(grouped, 1):
                result = call(f"Partial summaries of consecutive video portions:\n\n{g}\n\n{map_text}",
                              f"Collapse {i}")
                partials.append(json.dumps(result, ensure_ascii=False) if result else g[:2000])
        material = "Partial summaries of consecutive portions of the video, in order:\n\n" + "\n\n".join(partials)

    if custom_prompt:
        log.info("Synthesis: applying the custom prompt with %s...", client.cfg.model)
        answer = with_retries(lambda: client.complete(CUSTOM_SYNTH_SYSTEM_PROMPT,
                                                      custom_reduce_message(material, custom_prompt)),
                              label="Custom analysis")
        if not answer.strip():
            raise AnalyzerError("The text model returned an empty answer to the custom prompt.")
        return {"custom_analysis": answer.strip(), "custom_prompt": custom_prompt}

    log.info("Synthesis: final reduce step with %s...", client.cfg.model)
    final = call(f"{material}\n\n{REDUCE_INSTRUCTIONS}", "Reduce")
    if not isinstance(final, dict):
        raise AnalyzerError("The text model did not return valid JSON for the final synthesis.")
    return final


def fallback_synthesis(frames: List[KeyFrame]) -> Dict[str, Any]:
    """Derive artifacts and action items straight from frame analyses when synthesis is unavailable."""
    artifacts, actions, seen = [], [], set()
    for f in frames:
        a = f.analysis or {}
        if a.get("artifact_type") and a["artifact_type"] != "none" and "error" not in a:
            artifacts.append({"type": a["artifact_type"], "timestamp": fmt_ts(f.timestamp),
                              "title": a.get("artifact_title", ""),
                              "description": (a.get("visual_elements") or "")[:400]})
        for item in a.get("action_items", []) or []:
            if item.lower() not in seen:
                seen.add(item.lower())
                actions.append({"item": item, "timestamp": fmt_ts(f.timestamp), "context": ""})
    return {"artifacts": artifacts, "action_items": actions}


# =============================================================================
# 5b. Markdown report
# =============================================================================

ARTIFACT_HEADINGS = {
    "slide": "Slides", "chart": "Charts", "table": "Tables", "document": "Documents",
    "ui": "Software Interfaces", "diagram": "Diagrams", "physical": "Physical Objects", "other": "Other",
}


def _md_escape_inline(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").strip()


def _rel_link(target: Path, report_path: Path) -> str:
    try:
        rel = os.path.relpath(target.resolve(), report_path.resolve().parent)
    except ValueError:  # different drives on Windows
        rel = str(target.resolve())
    rel = rel.replace("\\", "/")
    return f"<{rel}>" if " " in rel else rel


def _ts_link(ts_value: Any, frames: List[KeyFrame]) -> str:
    t = parse_timestamp(ts_value)
    if t is None:
        return _as_str(ts_value)
    anchor_frame = None
    for f in frames:
        if f.timestamp <= t + 0.5:
            anchor_frame = f
        else:
            break
    label = fmt_ts(t)
    return f"[{label}](#{ts_anchor(anchor_frame.timestamp)})" if anchor_frame else label


def _items(value: Any) -> List[Dict[str, Any]]:
    out = []
    for v in value or []:
        if isinstance(v, dict):
            out.append(v)
        elif str(v).strip():
            out.append({"item": str(v).strip(), "description": str(v).strip()})
    return out


def build_report(*, video: VideoInfo, transcript_path: Path, report_path: Path, frames: List[KeyFrame],
                 segments: List[Segment], synthesis: Dict[str, Any], vision_model: Optional[str],
                 text_model: Optional[str], notes: List[str]) -> str:
    L: List[str] = []
    L.append(f"# Video Analysis Report: {video.path.stem}")
    L.append("")
    L.append("| Field | Value |")
    L.append("| --- | --- |")
    L.append(f"| Video | `{video.path.name}` |")
    L.append(f"| Transcript | `{transcript_path.name}` ({len(segments)} segments) |")
    duration = video.duration or (segments[-1].end if segments else 0) or 0
    L.append(f"| Duration | {fmt_ts(duration)} |")
    if video.width and video.height:
        L.append(f"| Resolution | {video.width}x{video.height} @ {video.fps:.2f} fps |")
    L.append(f"| Unique keyframes | {len(frames)} |")
    L.append(f"| Vision model | {vision_model or 'not used'} |")
    L.append(f"| Synthesis model | {text_model or 'not used'} |")
    L.append(f"| Generated | {datetime.now().strftime('%Y-%m-%d %H:%M')} |")
    L.append("")
    for note in notes:
        L.append(f"> **Note:** {note}")
        L.append("")

    if synthesis.get("custom_analysis"):
        L.append("## Analysis")
        L.append("")
        L.append("<details><summary><b>Analysis prompt</b></summary>")
        L.append("")
        L.append("```text")
        L.append(_as_str(synthesis.get("custom_prompt")).replace("```", "'''"))
        L.append("```")
        L.append("")
        L.append("</details>")
        L.append("")
        L.append(_as_str(synthesis["custom_analysis"]))
        L.append("")

    # Executive summary
    if not synthesis.get("custom_analysis"):
        L.append("## Executive Summary")
        L.append("")
    if synthesis.get("topic"):
        L.append(f"**Topic:** {_md_escape_inline(_as_str(synthesis['topic']))}")
        L.append("")
    if synthesis.get("purpose"):
        L.append(f"**Purpose:** {_md_escape_inline(_as_str(synthesis['purpose']))}")
        L.append("")
    summary = _as_str(synthesis.get("executive_summary"))
    if summary or not synthesis.get("custom_analysis"):
        L.append(summary if summary else "_No executive summary available (synthesis was skipped or failed)._")
        L.append("")
    outcomes = _as_str_list(synthesis.get("outcomes"))
    if outcomes:
        L.append("**Outcomes:**")
        L.append("")
        L.extend(f"- {_md_escape_inline(o)}" for o in outcomes)
        L.append("")

    # Chronological breakdown
    L.append("## Chronological Breakdown")
    L.append("")
    if not frames:
        L.append("_No keyframes were extracted._")
        L.append("")
    for f in frames:
        a = f.analysis or {}
        title = a.get("artifact_title") if a and "error" not in a else ""
        heading = f"{fmt_ts(f.timestamp)} - {fmt_ts(f.window_end)}"
        L.append(f'<a id="{ts_anchor(f.timestamp)}"></a>')
        L.append("")
        L.append(f"### {heading}" + (f": {_md_escape_inline(title)}" if title else ""))
        L.append("")
        L.append(f"![Frame at {fmt_ts(f.timestamp)}]({_rel_link(f.path, report_path)})")
        L.append("")

        if f.segments:
            quotes = [f"> **[{fmt_ts(s.start)}]**" + (f" **{s.speaker}:**" if s.speaker else "") +
                      f" {_md_escape_inline(s.text)}" for s in f.segments]
            if len(quotes) > 8:
                L.append(f"<details><summary><b>Speech</b> ({len(quotes)} segments)</summary>")
                L.append("")
                L.append("\n>\n".join(quotes))
                L.append("")
                L.append("</details>")
            else:
                L.append("**Speech:**")
                L.append("")
                L.append("\n>\n".join(quotes))
        else:
            L.append("**Speech:** _(no speech during this interval)_")
        L.append("")

        if "error" in a:
            L.append(f"_Vision analysis failed: {_md_escape_inline(a['error'])}_")
            L.append("")
        elif a:
            if a.get("visual_elements"):
                L.append(f"**Visual elements:** {a['visual_elements']}")
                L.append("")
            if a.get("ocr_text"):
                L.append("**On-screen text (OCR):**")
                L.append("")
                L.append("```text")
                L.append(a["ocr_text"].replace("```", "'''"))
                L.append("```")
                L.append("")
            if a.get("contextual_alignment"):
                L.append(f"**Contextual alignment:** {a['contextual_alignment']}")
                L.append("")
            if a.get("key_insights"):
                L.append("**Key insights:**")
                L.append("")
                L.extend(f"- {_md_escape_inline(i)}" for i in a["key_insights"])
                L.append("")
        L.append("---")
        L.append("")

    # Key artifacts
    L.append("## Key Artifacts & Data")
    L.append("")
    artifacts = _items(synthesis.get("artifacts"))
    if not artifacts:
        L.append("_No distinct artifacts were identified._")
        L.append("")
    else:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for art in artifacts:
            kind = _as_str(art.get("type")).lower() or "other"
            kind = kind if kind in ARTIFACT_HEADINGS else "other"
            grouped.setdefault(kind, []).append(art)
        for kind in ARTIFACT_HEADINGS:
            if kind not in grouped:
                continue
            L.append(f"### {ARTIFACT_HEADINGS[kind]} ({len(grouped[kind])})")
            L.append("")
            for art in sorted(grouped[kind], key=lambda x: parse_timestamp(x.get("timestamp")) or 0):
                ts = _ts_link(art.get("timestamp"), frames)
                title = _md_escape_inline(_as_str(art.get("title")))
                desc = _md_escape_inline(_as_str(art.get("description")))
                head = f"**{title}**" if title else ""
                L.append(f"- {ts + ' ' if ts else ''}{head}{' - ' if head and desc else ''}{desc}")
            L.append("")

    # Action items / takeaways
    L.append("## Action Items / Takeaways")
    L.append("")
    actions = _items(synthesis.get("action_items"))
    takeaways = _as_str_list(synthesis.get("takeaways"))
    if not actions and not takeaways:
        L.append("_No action items or takeaways were identified._")
        L.append("")
    if actions:
        L.append("### Action Items")
        L.append("")
        for act in actions:
            item = _md_escape_inline(_as_str(act.get("item") or act.get("description")))
            ts = _ts_link(act.get("timestamp"), frames)
            ctx = _md_escape_inline(_as_str(act.get("context")))
            L.append(f"- [ ] {item}" + (f" ({ts})" if ts else "") + (f" - {ctx}" if ctx else ""))
        L.append("")
    if takeaways:
        L.append("### Key Takeaways")
        L.append("")
        L.extend(f"- {_md_escape_inline(t)}" for t in takeaways)
        L.append("")

    return "\n".join(L).rstrip() + "\n"


# =============================================================================
# 6. CLI
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Synchronize a video with its timestamped transcript, analyze keyframes with a vision LLM, "
                    "and generate an in-depth Markdown report.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Environment variables: GEMINI_API_KEY, VISION_MODEL, VISION_API_BASE, VISION_API_KEY, TEXT_MODEL, "
               "TEXT_API_BASE, TEXT_API_KEY, DEEPSEEK_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY. A .env file in "
               "the current directory or next to this script is loaded automatically.")
    io = p.add_argument_group("input/output")
    io.add_argument("--video", required=True, type=Path, help="Video file (.mp4, .mkv, .mov, .webm, ...)")
    io.add_argument("--transcript", required=True, type=Path, help="Transcript (.json, .vtt, .srt, .txt)")
    io.add_argument("--output", type=Path, default=Path("analysis_report.md"), help="Markdown report path")
    io.add_argument("--frames-dir", type=Path, default=Path("./extracted_frames"), help="Where keyframes are saved")
    io.add_argument("--offset", type=float, default=0.0,
                    help="Seconds added to every transcript timestamp to fix audio/video drift")

    fr = p.add_argument_group("keyframe extraction")
    fr.add_argument("--sample-interval", type=float, default=2.0, help="Seconds between scene-detection samples")
    fr.add_argument("--scene-threshold", type=float, default=0.35, help="0-1 change score that counts as a new scene")
    fr.add_argument("--ssim-threshold", type=float, default=0.90,
                    help="Frames whose SSIM to the last kept frame is at least this value, both globally and in "
                         "every region of a 6x6 grid, are dropped as duplicates")
    fr.add_argument("--min-gap", type=float, default=2.0,
                    help="Minimum seconds between kept frames unless a hard scene change occurs")
    fr.add_argument("--max-frames", type=int, default=150, help="Hard cap on keyframes (0 = unlimited)")

    llm = p.add_argument_group("models")
    llm.add_argument("--vision-model",
                     help=f"Vision model (default: $VISION_MODEL or {DEFAULT_VISION_MODEL}; gemini-* uses Google's "
                          "OpenAI-compatible API with $GEMINI_API_KEY, claude-* uses Anthropic)")
    llm.add_argument("--text-model", help="Synthesis model (default: $TEXT_MODEL or deepseek-chat)")
    llm.add_argument("--api-base",
                     help=f"Base URL for the vision API (default: $VISION_API_BASE, or {GEMINI_OPENAI_BASE} "
                          "for gemini-*)")
    llm.add_argument("--text-api-base",
                     help="Base URL for the text API (default: $TEXT_API_BASE, or https://api.deepseek.com for deepseek-*)")
    llm.add_argument("--vision-api-key", help="API key for the vision model (prefer environment variables)")
    llm.add_argument("--text-api-key", help="API key for the text model (prefer environment variables)")
    llm.add_argument("--workers", type=int, default=2, help="Concurrent vision requests")
    llm.add_argument("--vision-rpm", type=float, default=15.0,
                     help="Max vision requests per minute across all workers (15 = 4s between requests, "
                          "the Gemini free tier limit; 0 = no pacing)")
    llm.add_argument("--vision-max-tokens", type=int, default=4096,
                     help="Output token cap per frame; Gemini thinking tokens count against it")
    llm.add_argument("--text-max-tokens", type=int, default=4096)
    llm.add_argument("--chunk-chars", type=int, default=12000, help="Characters per synthesis chunk")
    llm.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout in seconds")

    mode = p.add_argument_group("modes")
    mode.add_argument("--no-vision", action="store_true", help="Skip vision analysis (transcript-only synthesis)")
    mode.add_argument("--dry-run", action="store_true", help="Extract frames and write a report skeleton; no API calls")
    mode.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    return p


def run(args: argparse.Namespace) -> int:
    video_path: Path = args.video
    transcript_path: Path = args.transcript
    if not video_path.is_file():
        raise AnalyzerError(f"Video not found: {video_path}")
    if not transcript_path.is_file():
        raise AnalyzerError(f"Transcript not found: {transcript_path}")
    if args.sample_interval <= 0:
        raise AnalyzerError("--sample-interval must be positive.")
    if not 0 < args.ssim_threshold <= 1:
        raise AnalyzerError("--ssim-threshold must be in (0, 1].")

    use_vision = not args.no_vision and not args.dry_run
    use_text = not args.dry_run
    vision_cfg, text_cfg = resolve_llm_configs(args)
    vision_client = make_client(vision_cfg) if use_vision else None
    text_client = make_client(text_cfg) if use_text else None

    log.info("Probing video %s", video_path)
    video = probe_video(video_path)
    log.info("  %s, %dx%d, %.2f fps", fmt_ts(video.duration), video.width, video.height, video.fps)

    log.info("Reading transcript %s", transcript_path)
    segments = normalize_segments(read_transcript(transcript_path), video.duration or None, args.offset)
    log.info("  %d segments, %s - %s", len(segments), fmt_ts(segments[0].start), fmt_ts(segments[-1].end or 0))
    if video.duration and segments[0].start > video.duration:
        raise AnalyzerError("Transcript starts after the end of the video; check --offset or the files.")

    log.info("Extracting keyframes into %s", args.frames_dir)
    frames = extract_keyframes(video, segments, ExtractionConfig(
        frames_dir=args.frames_dir, sample_interval=args.sample_interval, scene_threshold=args.scene_threshold,
        ssim_threshold=args.ssim_threshold, min_gap=args.min_gap, max_frames=args.max_frames))
    if not frames:
        raise AnalyzerError("No frames could be decoded from the video.")
    assign_segments(frames, segments, video.duration)

    notes: List[str] = []
    vision_failures = 0
    if vision_client:
        cache = AnalysisCache(args.frames_dir / "analysis_cache.json")
        vision_failures = analyze_frames(frames, vision_client, cache, args.workers, args.vision_rpm)
        if vision_failures:
            notes.append(f"Vision analysis failed for {vision_failures} of {len(frames)} frames.")
    elif args.no_vision:
        notes.append("Vision analysis was disabled (--no-vision); the report is based on the transcript only.")

    synthesis: Dict[str, Any] = {}
    if text_client:
        try:
            synthesis = synthesize(frames, segments, text_client, include_visual=bool(vision_client),
                                   chunk_chars=args.chunk_chars)
        except Exception as exc:  # noqa: BLE001
            log.error("Synthesis failed: %s", exc)
            notes.append(f"Synthesis with {text_cfg.model} failed ({type(exc).__name__}); "
                         "artifacts and action items were derived from the frame analyses.")
            synthesis = fallback_synthesis(frames)
    else:
        notes.append("Dry run: no API calls were made. This is a report skeleton with frames and transcript.")
    if not synthesis.get("artifacts") and vision_client:
        synthesis["artifacts"] = fallback_synthesis(frames)["artifacts"]

    report = build_report(
        video=video, transcript_path=transcript_path, report_path=args.output, frames=frames, segments=segments,
        synthesis=synthesis, vision_model=vision_cfg.model if vision_client else None,
        text_model=text_cfg.model if text_client else None, notes=notes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    log.info("Report written to %s", args.output.resolve())

    if vision_client and vision_failures == len(frames):
        log.error("Every vision request failed; check the vision model configuration.")
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    load_dotenv()
    load_dotenv(Path(__file__).resolve().with_name(".env"))
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "openai", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        return run(args)
    except AnalyzerError as exc:
        log.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        log.error("Interrupted.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
