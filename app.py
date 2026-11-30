"""Video Insight Studio - Streamlit interface.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path

import streamlit as st

from video_insight_studio import __version__
from video_insight_studio.core import analyzer as uva
from video_insight_studio.core.redact import redact_secrets
from video_insight_studio.core.transcriber import WHISPER_MODELS
from video_insight_studio.hardware import detect_hardware, recommend_whisper
from video_insight_studio.pipeline import STAGES, PipelineOptions, new_run_dir, run_pipeline
from video_insight_studio.providers import PROVIDERS, TEXT_PROVIDERS, VISION_PROVIDERS, build_config, env_key

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT / "workspace"
VIDEO_TYPES = ["mp4", "mkv", "mov", "webm", "avi", "m4v", "flv", "wmv", "mpeg", "mpg"]

STAGE_LABELS = {
    "transcribe": "1. Transcription (Faster-Whisper)",
    "frames": "2. Keyframe extraction",
    "vision": "3. Visual analysis",
    "synthesis": "4. AI analysis with your prompt",
    "report": "5. Report",
}

PROMPT_TEMPLATES = {
    "Custom (write your own)": "",
    "Executive summary": (
        "Write an executive summary of this video: the main topic, the key arguments and evidence, "
        "the conclusions, and the 5 most important takeaways. Refer to what is shown on screen where it matters."),
    "Meeting minutes & action items": (
        "Produce meeting minutes: participants (if identifiable), agenda topics, decisions made, open questions, "
        "and a table of action items with owner, deadline and timestamp."),
    "Step-by-step tutorial": (
        "Turn this video into a detailed step-by-step tutorial. For each step give the timestamp, what to do, "
        "the exact commands/settings/values shown on screen, and common pitfalls mentioned by the speaker."),
    "YouTube content critique": (
        "Act as a YouTube content strategist. Evaluate the hook in the first 30 seconds, pacing, visual variety, "
        "clarity of the message and call to action. List concrete improvements with timestamps, and suggest "
        "3 titles and 5 moments that could become Shorts."),
    "Fact & claim extraction": (
        "List every factual claim, number, statistic, name and date mentioned or shown, with timestamps, and "
        "flag claims that are stated without supporting evidence in the video."),
}

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.vis-hero h1 {font-size: 2.2rem; margin-bottom: 0;}
.vis-hero p {color: #8a8f98; margin-top: .25rem;}
.vis-card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: .9rem 1.1rem; margin-bottom: .8rem;}
.vis-muted {color: #8a8f98; font-size: .85rem;}
</style>
"""


@st.cache_resource(show_spinner=False)
def _hardware():
    hw = detect_hardware()
    return hw, recommend_whisper(hw)


def _key_input(label: str, provider_name: str, key: str) -> str:
    provider = PROVIDERS[provider_name]
    if not provider.needs_key:
        st.caption("No API key needed.")
        return ""
    from_env = env_key(provider)
    help_text = f"Get a key: {provider.key_url}" if provider.key_url else None
    value = st.text_input(label, type="password", key=key, help=help_text,
                          placeholder="Using key from .env" if from_env else "Paste your API key")
    if not value and from_env:
        var = next(n for n in provider.key_env if os.environ.get(n, "").strip())
        st.caption(f"Using `{var}` from environment/.env")
    elif not value:
        st.caption("Key is kept in memory for this session only and never written to disk.")
    return value


def _model_picker(label: str, provider_name: str, models: list[str], key: str) -> tuple[str, str]:
    provider = PROVIDERS[provider_name]
    base_url = ""
    if provider.base_url is None:
        base_url = st.text_input("Base URL", key=f"{key}_base", placeholder="https://api.openai.com/v1")
        model = st.text_input(label, key=f"{key}_custom", placeholder="model-name")
    else:
        options = models + ["Other (type a model ID)"]
        choice = st.selectbox(label, options, key=f"{key}_select")
        model = st.text_input("Model ID", key=f"{key}_other") if choice == options[-1] else choice
        if provider_name == "Ollama (local)":
            base_url = st.text_input("Ollama URL", value=provider.base_url, key=f"{key}_base")
    st.caption(provider.cost_note)
    return model, base_url


def sidebar() -> dict:
    hw, rec = _hardware()
    cfg: dict = {}
    with st.sidebar:
        st.markdown("### Hardware")
        gpu = f"{hw.gpu_name} ({hw.vram_gb:g} GB)" if hw.gpu_name else "No NVIDIA GPU detected"
        st.markdown(f"<div class='vis-muted'>CPU: {hw.cpu_cores} threads &nbsp;|&nbsp; RAM: {hw.ram_gb:g} GB<br>"
                    f"GPU: {gpu} &nbsp;|&nbsp; CUDA: {'yes' if hw.cuda_usable else 'no'}</div>",
                    unsafe_allow_html=True)
        for note in hw.notes:
            st.warning(note)
        st.info(f"Recommended: **{rec.model}** on **{rec.device}** ({rec.compute_type}). {rec.reason}")

        st.markdown("### Transcription")
        labels = list(WHISPER_MODELS)
        default_label = next((k for k, v in WHISPER_MODELS.items() if v == rec.model), labels[0])
        cfg["whisper_model"] = WHISPER_MODELS[st.selectbox("Whisper model", labels,
                                                           index=labels.index(default_label))]
        with st.expander("Whisper device & precision"):
            devices = ["cuda", "cpu", "auto"]
            cfg["whisper_device"] = st.selectbox("Device", devices, index=devices.index(rec.device))
            ctypes = ["float16", "int8_float16", "int8", "float32", "default"]
            cfg["whisper_compute_type"] = st.selectbox("Compute type", ctypes,
                                                       index=ctypes.index(rec.compute_type))
            cfg["language"] = st.text_input("Language code (blank = auto-detect)", placeholder="en, es, ru...")

        st.markdown("### Visual analysis")
        cfg["use_vision"] = st.toggle("Analyze video frames", value=True)
        if cfg["use_vision"]:
            vp = st.selectbox("Vision provider", VISION_PROVIDERS, key="vp")
            cfg["vision_provider"] = vp
            cfg["vision_model"], cfg["vision_base"] = _model_picker(
                "Vision model", vp, PROVIDERS[vp].vision_models, "vm")
            cfg["vision_key"] = _key_input("Vision API key", vp, "vision_key")

        st.markdown("### Text analysis")
        tp = st.selectbox("Text provider", TEXT_PROVIDERS, index=TEXT_PROVIDERS.index("DeepSeek"), key="tp")
        cfg["text_provider"] = tp
        cfg["text_model"], cfg["text_base"] = _model_picker("Text model", tp, PROVIDERS[tp].text_models, "tm")
        cfg["text_key"] = _key_input("Text API key", tp, "text_key")

        with st.expander("Advanced"):
            cfg["max_frames"] = st.slider("Max keyframes", 5, 300, 60, 5,
                                          help="Each keyframe is one vision request.")
            cfg["sample_interval"] = st.slider("Scene sampling interval (s)", 0.5, 10.0, 2.0, 0.5)
            cfg["ssim_threshold"] = st.slider("Duplicate threshold (SSIM)", 0.70, 0.99, 0.90, 0.01,
                                              help="Higher keeps more similar-looking frames.")
            cfg["vision_rpm"] = st.number_input("Vision requests per minute (0 = unlimited)", 0.0, 1000.0, 15.0,
                                                help="15 matches typical Gemini free-tier limits.")
            cfg["workers"] = st.number_input("Parallel vision requests", 1, 16, 2)
            cfg["text_max_tokens"] = st.number_input("Max output tokens (text model)", 1024, 65536, 16384, 1024)
            cfg["chunk_chars"] = st.number_input(
                "Characters per synthesis chunk", 8000, 400000, 60000, 4000,
                help="Larger chunks keep the whole video in one request (better answers). "
                     "Lower it for small-context local models.")
        st.caption(f"Video Insight Studio v{__version__}")
    return cfg


def _options(cfg: dict, prompt: str) -> PipelineOptions:
    vision = None
    if cfg["use_vision"]:
        if not cfg.get("vision_model"):
            raise uva.AnalyzerError("Choose a vision model or turn off frame analysis.")
        vision = build_config("vision", cfg["vision_provider"], cfg["vision_model"], api_key=cfg["vision_key"],
                              base_url=cfg["vision_base"], max_tokens=4096)
    if not cfg.get("text_model"):
        raise uva.AnalyzerError("Choose a text model.")
    text = build_config("text", cfg["text_provider"], cfg["text_model"], api_key=cfg["text_key"],
                        base_url=cfg["text_base"], max_tokens=int(cfg["text_max_tokens"]), timeout=600.0)
    return PipelineOptions(
        custom_prompt=prompt, whisper_model=cfg["whisper_model"], whisper_device=cfg["whisper_device"],
        whisper_compute_type=cfg["whisper_compute_type"], language=(cfg["language"] or "").strip() or None,
        vision=vision, text=text, use_vision=cfg["use_vision"], sample_interval=cfg["sample_interval"],
        ssim_threshold=cfg["ssim_threshold"], max_frames=int(cfg["max_frames"]), workers=int(cfg["workers"]),
        vision_rpm=float(cfg["vision_rpm"]), chunk_chars=int(cfg["chunk_chars"]))


class Job:
    """A pipeline run in a background thread. Lives in session_state so Streamlit reruns re-attach to it."""

    def __init__(self, video_path: Path, run_dir: Path, opts: PipelineOptions):
        self.events: "queue.Queue[tuple]" = queue.Queue()
        self.outcome: dict = {}
        self.secrets = tuple(c.api_key for c in (opts.vision, opts.text) if c and c.api_key and len(c.api_key) >= 8)
        self.started = time.time()
        self.current = "transcribe"
        self.bars = {s: (0.0, STAGE_LABELS[s]) for s in STAGES}
        self.log: list[str] = []
        self.thread = threading.Thread(target=self._target, args=(video_path, run_dir, opts), daemon=True)
        self.thread.start()

    def _target(self, video_path: Path, run_dir: Path, opts: PipelineOptions) -> None:
        try:
            self.outcome["result"] = run_pipeline(video_path, run_dir, opts,
                                                  progress=lambda s, f, m: self.events.put((s, f, m)))
        except Exception as exc:  # noqa: BLE001
            self.outcome["error"] = exc

    @property
    def running(self) -> bool:
        return self.thread.is_alive() or not self.events.empty()

    def apply(self, stage: str, frac: float, msg: str) -> None:
        msg = redact_secrets(msg, extra_secrets=self.secrets)
        if stage == "log":
            if "vision progress:" in msg:
                done, _, total = msg.split(":")[-1].strip().partition("/")
                if done.strip().isdigit() and total.strip().isdigit() and int(total) > 0:
                    self.bars["vision"] = (int(done) / int(total),
                                           f"{STAGE_LABELS['vision']} - {done.strip()}/{total.strip()} frames")
        else:
            for s in STAGES[:STAGES.index(stage)]:
                self.bars[s] = (1.0, f"{STAGE_LABELS[s]} - done")
            self.bars[stage] = (frac, f"{STAGE_LABELS[stage]} - {msg}")
            self.current = stage
        self.log.append(f"[{time.time() - self.started:6.0f}s] {msg}")


def _watch_job(job: Job):
    """Render live progress until the job ends. Returns the PipelineResult, or None on failure."""
    with st.status("Analyzing video...", expanded=True) as status:
        bars = {s: st.progress(*job.bars[s]) for s in STAGES}
        log_box = st.empty()
        while job.running:
            try:
                job.apply(*job.events.get(timeout=0.3))
            except queue.Empty:
                continue
            for s in STAGES:
                bars[s].progress(*job.bars[s])
            log_box.code("\n".join(job.log[-12:]), language=None)
        job.thread.join()
        if "error" in job.outcome:
            status.update(label=f"Failed during {STAGE_LABELS[job.current]}", state="error", expanded=True)
            err = job.outcome["error"]
            st.session_state["error"] = (f"Failed during {STAGE_LABELS[job.current]}: " +
                                         redact_secrets(f"{type(err).__name__}: {err}", extra_secrets=job.secrets))
            return None
        status.update(label=f"Done in {(time.time() - job.started) / 60:.1f} min", state="complete",
                      expanded=False)
    return job.outcome["result"]


def results(res) -> None:
    analysis_md = res.report_md.read_text(encoding="utf-8")
    st.success(f"Report saved to `{res.run_dir}`")
    for note in res.notes:
        st.warning(note)
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("Report (.md)", analysis_md, file_name=res.report_md.name, mime="text/markdown",
                       use_container_width=True, type="primary")
    c2.download_button("Data (.json)", res.report_json.read_bytes(), file_name=res.report_json.name,
                       mime="application/json", use_container_width=True)
    c3.download_button("Transcript (.json)", res.transcript_json.read_bytes(), file_name=res.transcript_json.name,
                       mime="application/json", use_container_width=True)
    c4.download_button("Report + frames (.zip)", res.bundle_zip.read_bytes(), file_name=res.bundle_zip.name,
                       mime="application/zip", use_container_width=True)

    data = json.loads(res.report_json.read_text(encoding="utf-8"))
    tab_a, tab_t, tab_r = st.tabs(["Analysis", "Timeline", "Full report (Markdown)"])
    with tab_a:
        st.markdown(data.get("analysis") or "_No analysis text._")
    with tab_t:
        for item in data["timeline"]:
            frame = res.run_dir / "frames" / item["frame"]
            cols = st.columns([1, 2])
            if frame.is_file():
                cols[0].image(str(frame), caption=f"{uva.fmt_ts(item['start'])} - {uva.fmt_ts(item['end'])}")
            visual = item.get("visual") or {}
            speech = " ".join(s["text"] for s in item["speech"])
            cols[1].markdown(f"**Shown:** {visual.get('visual_elements') or visual.get('error') or '-'}")
            cols[1].markdown(f"**Said:** {speech or '_(no speech)_'}")
    with tab_r:
        st.code(analysis_md, language="markdown")


def main() -> None:
    st.set_page_config(page_title="Video Insight Studio", page_icon="🎬", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    uva.load_dotenv(ROOT / ".env")
    cfg = sidebar()

    st.markdown("<div class='vis-hero'><h1>Video Insight Studio</h1>"
                "<p>Transcribe, look at and reason about any video, guided by your own prompt.</p></div>",
                unsafe_allow_html=True)

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("#### 1. Video")
        source = st.radio("Source", ["Upload a file", "Local file path"], horizontal=True,
                          label_visibility="collapsed")
        upload, local_path = None, ""
        if source == "Upload a file":
            upload = st.file_uploader("Video file", type=VIDEO_TYPES, label_visibility="collapsed")
        else:
            local_path = st.text_input("Path to a video on this computer",
                                       placeholder=r"D:\Videos\lecture.mp4",
                                       help="Avoids copying large files through the browser.")
    with right:
        st.markdown("#### 2. What do you want to know?")
        template = st.selectbox("Start from a template", list(PROMPT_TEMPLATES), key="template")
        if st.session_state.get("_template") != template:
            st.session_state["_template"] = template
            if PROMPT_TEMPLATES[template]:
                st.session_state["prompt"] = PROMPT_TEMPLATES[template]
        prompt = st.text_area("Analysis prompt", key="prompt", height=170,
                              placeholder="e.g. Which tools does the presenter demo, and what are the exact "
                                          "steps and settings shown on screen?")

    job = st.session_state.get("job")
    if job is not None:
        # The progress panel takes the button's place so no stale button lingers during the run.
        res = _watch_job(job)
        st.session_state.pop("job", None)
        if res:
            st.session_state["result"] = res
        st.rerun()

    if st.button("Analyze video", type="primary", use_container_width=True):
        video_path = None
        if upload is not None:
            run_dir = new_run_dir(WORKSPACE, upload.name)
            video_path = run_dir / Path(upload.name).name
            with open(video_path, "wb") as fh:
                fh.write(upload.getbuffer())
        elif local_path.strip():
            candidate = Path(local_path.strip().strip('"'))
            if not candidate.is_file():
                st.error(f"File not found: {candidate}")
                return
            run_dir = new_run_dir(WORKSPACE, candidate.name)
            video_path = candidate
        if video_path is None:
            st.error("Add a video first.")
            return
        if not prompt.strip():
            st.error("Write an analysis prompt (or pick a template).")
            return
        try:
            opts = _options(cfg, prompt)
        except uva.AnalyzerError as exc:
            st.error(str(exc))
            return
        st.session_state.pop("result", None)
        st.session_state.pop("error", None)
        st.session_state["job"] = Job(video_path, run_dir, opts)
        st.rerun()

    if st.session_state.get("error"):
        st.error(st.session_state["error"])

    if st.session_state.get("result"):
        st.divider()
        results(st.session_state["result"])


main()
