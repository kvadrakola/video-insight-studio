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
from video_insight_studio.i18n import (
    DEFAULT_LOCALE,
    PROMPT_TEMPLATE_IDS,
    PROMPT_TEMPLATES,
    PROVIDER_COST_KEYS,
    locale_display_options,
    progress_bar_label,
    resolve_locale,
    stage_key,
    template_id_from_label,
    template_options,
    translate,
    translate_analyzer_message,
    translate_hardware_note,
    translate_pipeline_note,
    whisper_reason,
)
from video_insight_studio.pipeline import STAGES, PipelineOptions, new_run_dir, run_pipeline
from video_insight_studio.providers import PROVIDERS, TEXT_PROVIDERS, VISION_PROVIDERS, build_config, env_key

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT / "workspace"
VIDEO_TYPES = ["mp4", "mkv", "mov", "webm", "avi", "m4v", "flv", "wmv", "mpeg", "mpg"]

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.vis-hero h1 {font-size: 2.2rem; margin-bottom: 0;}
.vis-hero p {color: #8a8f98; margin-top: .25rem;}
.vis-card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: .9rem 1.1rem; margin-bottom: .8rem;}
.vis-muted {color: #8a8f98; font-size: .85rem;}
.vis-lang {display: flex; gap: .5rem; align-items: center; margin-bottom: .5rem;}
</style>
"""


def _locale() -> str:
    return resolve_locale(st.session_state.get("ui_locale"))


def _t(key: str, **kwargs) -> str:
    return translate(_locale(), key, **kwargs)


def _show_error(err) -> None:
    if not err:
        return
    if isinstance(err, tuple) and len(err) == 2:
        key, params = err
        if key == "error.job_failed":
            params = dict(params)
            params["stage"] = _t(stage_key(params["stage"]))
        st.error(_t(key, **params))
    elif isinstance(err, str):
        st.error(translate_analyzer_message(_locale(), err))
    else:
        st.error(str(err))


@st.cache_resource(show_spinner=False)
def _hardware():
    hw = detect_hardware()
    return hw, recommend_whisper(hw)


def _language_selector() -> None:
    labels, codes = locale_display_options(_locale())

    # Runs before the script reruns, so the whole page (including this label) renders in the new language.
    def _apply() -> None:
        st.session_state["ui_locale"] = codes[labels.index(st.session_state["ui_lang_radio"])]

    st.radio(_t("lang.label"), labels, index=codes.index(_locale()), horizontal=True, key="ui_lang_radio",
             on_change=_apply)


def _key_input(label: str, provider_name: str, key: str) -> str:
    provider = PROVIDERS[provider_name]
    if not provider.needs_key:
        st.caption(_t("key.no_api_key"))
        return ""
    from_env = env_key(provider)
    help_text = _t("key.help_url", url=provider.key_url) if provider.key_url else None
    value = st.text_input(label, type="password", key=key, help=help_text,
                          placeholder=_t("key.placeholder_env") if from_env else _t("key.placeholder_paste"))
    if not value and from_env:
        var = next(n for n in provider.key_env if os.environ.get(n, "").strip())
        st.caption(_t("key.using_env", var=var))
    elif not value:
        st.caption(_t("key.session_only"))
    return value


def _model_picker(label: str, provider_name: str, models: list[str], key: str) -> tuple[str, str]:
    provider = PROVIDERS[provider_name]
    base_url = ""
    cost_key = PROVIDER_COST_KEYS.get(provider_name, "")
    cost_note = _t(cost_key) if cost_key else provider.cost_note
    if provider.base_url is None:
        base_url = st.text_input(_t("model.base_url"), key=f"{key}_base", placeholder=_t("model.base_placeholder"))
        model = st.text_input(label, key=f"{key}_custom", placeholder="model-name")
    else:
        other = _t("model.other_option")
        options = models + [other]
        choice = st.selectbox(label, options, key=f"{key}_select")
        model = st.text_input(_t("model.model_id"), key=f"{key}_other") if choice == other else choice
        if provider_name == "Ollama (local)":
            base_url = st.text_input(_t("model.ollama_url"), value=provider.base_url, key=f"{key}_base")
    st.caption(cost_note)
    return model, base_url


def sidebar() -> dict:
    hw, rec = _hardware()
    cfg: dict = {}
    with st.sidebar:
        _language_selector()
        st.markdown("### " + _t("sidebar.hardware"))
        gpu = _t("sidebar.gpu_none")
        if hw.gpu_name:
            gpu = _t("sidebar.gpu_yes", name=hw.gpu_name, vram=hw.vram_gb,
                     cuda=_t("sidebar.cuda_yes") if hw.cuda_usable else _t("sidebar.cuda_no"))
        st.markdown(
            f"<div class='vis-muted'>{_t('sidebar.hw_line', cpu=hw.cpu_cores, ram=hw.ram_gb)}<br>"
            f"{gpu}</div>",
            unsafe_allow_html=True,
        )
        for note in hw.notes:
            st.warning(translate_hardware_note(_locale(), note))
        reason = whisper_reason(_locale(), rec, hw)
        st.info(_t("sidebar.recommended", model=rec.model, device=rec.device, compute_type=rec.compute_type,
                   reason=reason))

        st.markdown("### " + _t("sidebar.transcription"))
        labels = list(WHISPER_MODELS)
        default_label = next((k for k, v in WHISPER_MODELS.items() if v == rec.model), labels[0])
        cfg["whisper_model"] = WHISPER_MODELS[st.selectbox(_t("sidebar.whisper_model"), labels,
                                                           index=labels.index(default_label), key="whisper_model")]
        with st.expander(_t("sidebar.whisper_device_precision")):
            devices = ["cuda", "cpu", "auto"]
            cfg["whisper_device"] = st.selectbox(_t("sidebar.device"), devices, index=devices.index(rec.device),
                                                  key="whisper_device")
            ctypes = ["float16", "int8_float16", "int8", "float32", "default"]
            cfg["whisper_compute_type"] = st.selectbox(_t("sidebar.compute_type"), ctypes,
                                                       index=ctypes.index(rec.compute_type), key="whisper_compute_type")
            cfg["language"] = st.text_input(_t("sidebar.language_code"), placeholder=_t("sidebar.language_placeholder"),
                                            key="whisper_language")

        st.markdown("### " + _t("sidebar.visual_analysis"))
        cfg["use_vision"] = st.toggle(_t("sidebar.analyze_frames"), value=True, key="use_vision")
        if cfg["use_vision"]:
            vp = st.selectbox(_t("sidebar.vision_provider"), VISION_PROVIDERS, key="vp")
            cfg["vision_provider"] = vp
            cfg["vision_model"], cfg["vision_base"] = _model_picker(
                _t("vision.vision_model"), vp, PROVIDERS[vp].vision_models, "vm")
            cfg["vision_key"] = _key_input(_t("vision.api_key"), vp, "vision_key")

        st.markdown("### " + _t("sidebar.text_analysis"))
        tp = st.selectbox(_t("sidebar.text_provider"), TEXT_PROVIDERS, index=TEXT_PROVIDERS.index("DeepSeek"), key="tp")
        cfg["text_provider"] = tp
        cfg["text_model"], cfg["text_base"] = _model_picker(_t("text.text_model"), tp, PROVIDERS[tp].text_models, "tm")
        cfg["text_key"] = _key_input(_t("text.api_key"), tp, "text_key")

        with st.expander(_t("sidebar.advanced")):
            cfg["max_frames"] = st.slider(_t("sidebar.max_keyframes"), 5, 300, 60, 5,
                                          help=_t("sidebar.max_keyframes_help"), key="max_frames")
            cfg["sample_interval"] = st.slider(_t("sidebar.sample_interval"), 0.5, 10.0, 2.0, 0.5, key="sample_interval")
            cfg["ssim_threshold"] = st.slider(_t("sidebar.ssim_threshold"), 0.70, 0.99, 0.90, 0.01,
                                              help=_t("sidebar.ssim_help"), key="ssim_threshold")
            cfg["vision_rpm"] = st.number_input(_t("sidebar.vision_rpm"), 0.0, 1000.0, 15.0,
                                                help=_t("sidebar.vision_rpm_help"), key="vision_rpm")
            cfg["workers"] = st.number_input(_t("sidebar.workers"), 1, 16, 2, key="workers")
            cfg["text_max_tokens"] = st.number_input(_t("sidebar.text_max_tokens"), 1024, 65536, 16384, 1024, key="text_max_tokens")
            cfg["chunk_chars"] = st.number_input(
                _t("sidebar.chunk_chars"), 8000, 400000, 60000, 4000, help=_t("sidebar.chunk_chars_help"),
                key="chunk_chars")
        st.caption(_t("sidebar.version", version=__version__))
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
        self.bars = {s: (0.0, "") for s in STAGES}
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
                    unit = translate(_locale(), "stage.frames_unit", done=done.strip(), total=total.strip())
                    self.bars["vision"] = (int(done) / int(total), unit)
        else:
            for s in STAGES[:STAGES.index(stage)]:
                self.bars[s] = (1.0, "")
            self.bars[stage] = (frac, msg)
            self.current = stage
        self.log.append(f"[{time.time() - self.started:6.0f}s] {msg}")


def _watch_job(job: Job):
    """Render live progress until the job ends. Returns the PipelineResult, or None on failure."""
    with st.status(_t("status.analyzing"), expanded=True) as status:
        bars = {s: st.progress(job.bars[s][0], text=progress_bar_label(_locale(), s, *job.bars[s])) for s in STAGES}
        log_box = st.empty()
        while job.running:
            try:
                job.apply(*job.events.get(timeout=0.3))
            except queue.Empty:
                continue
            for s in STAGES:
                frac, detail = job.bars[s]
                bars[s].progress(frac, text=progress_bar_label(_locale(), s, frac, detail))
            log_box.code("\n".join(job.log[-12:]), language=None)
        job.thread.join()
        if "error" in job.outcome:
            status.update(label=_t("status.failed_stage", stage=_t(stage_key(job.current))), state="error",
                          expanded=True)
            err = job.outcome["error"]
            detail = redact_secrets(f"{type(err).__name__}: {err}", extra_secrets=job.secrets)
            st.session_state["error"] = ("error.job_failed", {"stage": job.current, "detail": detail})
            return None
        status.update(label=_t("status.done_min", minutes=(time.time() - job.started) / 60), state="complete",
                      expanded=False)
    return job.outcome["result"]


def results(res) -> None:
    analysis_md = res.report_md.read_text(encoding="utf-8")
    st.success(_t("results.saved", path=res.run_dir))
    for note in res.notes:
        st.warning(translate_pipeline_note(_locale(), note))
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button(_t("btn.report_md"), analysis_md, file_name=res.report_md.name, mime="text/markdown",
                       use_container_width=True, type="primary")
    c2.download_button(_t("btn.report_json"), res.report_json.read_bytes(), file_name=res.report_json.name,
                       mime="application/json", use_container_width=True)
    c3.download_button(_t("btn.transcript_json"), res.transcript_json.read_bytes(), file_name=res.transcript_json.name,
                       mime="application/json", use_container_width=True)
    c4.download_button(_t("btn.bundle_zip"), res.bundle_zip.read_bytes(), file_name=res.bundle_zip.name,
                       mime="application/zip", use_container_width=True)

    data = json.loads(res.report_json.read_text(encoding="utf-8"))
    tab_a, tab_t, tab_r = st.tabs([_t("tab.analysis"), _t("tab.timeline"), _t("tab.full_report")])
    with tab_a:
        st.markdown(data.get("analysis") or _t("tab.no_analysis"))
    with tab_t:
        for item in data["timeline"]:
            frame = res.run_dir / "frames" / item["frame"]
            cols = st.columns([1, 2])
            if frame.is_file():
                cols[0].image(str(frame), caption=f"{uva.fmt_ts(item['start'])} - {uva.fmt_ts(item['end'])}")
            visual = item.get("visual") or {}
            speech = " ".join(s["text"] for s in item["speech"])
            cols[1].markdown(f"{_t('timeline.shown')} {visual.get('visual_elements') or visual.get('error') or '-'}")
            cols[1].markdown(f"{_t('timeline.said')} {speech or _t('timeline.no_speech')}")
    with tab_r:
        st.code(analysis_md, language="markdown")


def main() -> None:
    if "ui_locale" not in st.session_state:
        st.session_state["ui_locale"] = DEFAULT_LOCALE

    st.set_page_config(page_title=_t("app.page_title"), page_icon="🎬", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    uva.load_dotenv(ROOT / ".env")
    cfg = sidebar()

    st.markdown(
        f"<div class='vis-hero'><h1>{_t('app.title')}</h1><p>{_t('app.tagline')}</p></div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("#### " + _t("main.video_section"))
        source_labels = {"upload": _t("main.source_upload"), "local": _t("main.source_local")}

        # Radio state is stored as the translated label, so a language switch needs a fresh widget
        # seeded from a stable ID; otherwise the browser shows no option selected.
        sources = ["upload", "local"]
        source = st.radio(
            "Source",
            sources,
            index=sources.index(st.session_state.get("video_source_id", "upload")),
            format_func=source_labels.get,
            horizontal=True,
            label_visibility="collapsed",
            key=f"video_source_{_locale()}",
        )
        st.session_state["video_source_id"] = source
        upload, local_path = None, ""
        if source == "upload":
            upload = st.file_uploader(_t("main.video_file"), type=VIDEO_TYPES, label_visibility="collapsed",
                                      key="upload")
        else:
            local_path = st.text_input(
                _t("main.local_path"),
                placeholder=_t("main.local_path_placeholder"),
                help=_t("main.local_path_help"),
                key="local_path",
            )
    with right:
        st.markdown("#### " + _t("main.prompt_section"))
        if "template_id" not in st.session_state:
            st.session_state["template_id"] = "custom"
        t_labels = template_options(_locale())
        try:
            t_index = PROMPT_TEMPLATE_IDS.index(st.session_state["template_id"])
        except ValueError:
            t_index = 0
        picked_label = st.selectbox(_t("main.template_label"), t_labels, index=t_index, key="template")
        picked_id = template_id_from_label(picked_label)
        if st.session_state.get("template_id") != picked_id:
            st.session_state["template_id"] = picked_id
            if PROMPT_TEMPLATES[picked_id]:
                st.session_state["prompt"] = PROMPT_TEMPLATES[picked_id]
        prompt = st.text_area(_t("main.prompt_label"), key="prompt", height=170, placeholder=_t("main.prompt_placeholder"))

    job = st.session_state.get("job")
    if job is not None:
        res = _watch_job(job)
        st.session_state.pop("job", None)
        if res:
            st.session_state["result"] = res
        st.rerun()

    if st.button(_t("btn.analyze"), type="primary", use_container_width=True):
        video_path = None
        if upload is not None:
            run_dir = new_run_dir(WORKSPACE, upload.name)
            video_path = run_dir / Path(upload.name).name
            with open(video_path, "wb") as fh:
                fh.write(upload.getbuffer())
        elif local_path.strip():
            candidate = Path(local_path.strip().strip('"'))
            if not candidate.is_file():
                st.error(_t("error.file_not_found", path=candidate))
                return
            run_dir = new_run_dir(WORKSPACE, candidate.name)
            video_path = candidate
        if video_path is None:
            st.error(_t("error.no_video"))
            return
        if not prompt.strip():
            st.error(_t("error.no_prompt"))
            return
        try:
            opts = _options(cfg, prompt)
        except uva.AnalyzerError as exc:
            st.error(translate_analyzer_message(_locale(), str(exc)))
            return
        st.session_state.pop("result", None)
        st.session_state.pop("error", None)
        st.session_state["job"] = Job(video_path, run_dir, opts)
        st.rerun()

    _show_error(st.session_state.get("error"))

    if st.session_state.get("result"):
        st.divider()
        results(st.session_state["result"])


main()
