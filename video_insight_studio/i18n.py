"""UI strings for Video Insight Studio (default: English)."""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

DEFAULT_LOCALE = "en"
LOCALES = ("en", "es-ES")

MESSAGES: Dict[str, Dict[str, str]] = {
    "en": {
        "app.page_title": "Video Insight Studio",
        "app.title": "Video Insight Studio",
        "app.tagline": "Transcribe, look at and reason about any video, guided by your own prompt.",
        "lang.label": "Language",
        "lang.en": "EN",
        "lang.es": "ES",
        "sidebar.hardware": "Hardware",
        "sidebar.hw_line": "CPU: {cpu} threads | RAM: {ram:g} GB",
        "sidebar.gpu_none": "No NVIDIA GPU detected",
        "sidebar.gpu_yes": "GPU: {name} ({vram:g} GB) | CUDA: {cuda}",
        "sidebar.cuda_yes": "yes",
        "sidebar.cuda_no": "no",
        "sidebar.recommended": "Recommended: **{model}** on **{device}** ({compute_type}). {reason}",
        "hw.note.cuda_libs": (
            "An NVIDIA GPU was found, but CTranslate2 cannot use CUDA. Install the CUDA 12 cuBLAS "
            "and cuDNN 9 libraries (see README) to enable GPU transcription."
        ),
        "whisper.reason.large_vram": "{vram:g} GB VRAM: large-v3 in float16 gives the best accuracy.",
        "whisper.reason.large_int8": "{vram:g} GB VRAM: large-v3 with int8_float16 fits and stays accurate.",
        "whisper.reason.medium": "{vram:g} GB VRAM: medium with int8_float16.",
        "whisper.reason.small_gpu": "Low-VRAM GPU: small in int8.",
        "whisper.reason.cpu_small": (
            "CPU only ({cores} cores, {ram:g} GB RAM): small in int8 balances speed and accuracy. "
            "Medium works but is several times slower."
        ),
        "whisper.reason.cpu_base": "CPU only ({cores} cores, {ram:g} GB RAM): base in int8.",
        "whisper.reason.tiny": "Limited CPU/RAM: tiny in int8.",
        "sidebar.transcription": "Transcription",
        "sidebar.whisper_model": "Whisper model",
        "sidebar.whisper_device_precision": "Whisper device & precision",
        "sidebar.device": "Device",
        "sidebar.compute_type": "Compute type",
        "sidebar.language_code": "Language code (blank = auto-detect)",
        "sidebar.language_placeholder": "en, es, ru...",
        "sidebar.visual_analysis": "Visual analysis",
        "sidebar.analyze_frames": "Analyze video frames",
        "sidebar.vision_provider": "Vision provider",
        "sidebar.text_analysis": "Text analysis",
        "sidebar.text_provider": "Text provider",
        "sidebar.advanced": "Advanced",
        "sidebar.max_keyframes": "Max keyframes",
        "sidebar.max_keyframes_help": "Each keyframe is one vision request.",
        "sidebar.sample_interval": "Scene sampling interval (s)",
        "sidebar.ssim_threshold": "Duplicate threshold (SSIM)",
        "sidebar.ssim_help": "Higher keeps more similar-looking frames.",
        "sidebar.vision_rpm": "Vision requests per minute (0 = unlimited)",
        "sidebar.vision_rpm_help": "15 matches typical Gemini free-tier limits.",
        "sidebar.workers": "Parallel vision requests",
        "sidebar.text_max_tokens": "Max output tokens (text model)",
        "sidebar.chunk_chars": "Characters per synthesis chunk",
        "sidebar.chunk_chars_help": (
            "Larger chunks keep the whole video in one request (better answers). "
            "Lower it for small-context local models."
        ),
        "sidebar.version": "Video Insight Studio v{version}",
        "key.no_api_key": "No API key needed.",
        "key.help_url": "Get a key: {url}",
        "key.placeholder_env": "Using key from .env",
        "key.placeholder_paste": "Paste your API key",
        "key.using_env": "Using `{var}` from environment/.env",
        "key.session_only": "Key is kept in memory for this session only and never written to disk.",
        "model.base_url": "Base URL",
        "model.base_placeholder": "https://api.openai.com/v1",
        "model.other_option": "Other (type a model ID)",
        "model.model_id": "Model ID",
        "model.ollama_url": "Ollama URL",
        "provider.gemini.cost": (
            "Free tier with rate limits for the Flash-Lite models; free-tier content may be used by Google "
            "to improve its products. Paid tier is billed per token."
        ),
        "provider.deepseek.cost": (
            "Paid, prepaid balance; billed per token (off-peak hours are half price). No free tier."
        ),
        "provider.openrouter.cost": (
            "Pay-per-token for paid models. Model IDs ending in ':free' cost nothing but are limited to "
            "20 requests/min and 50 requests/day (1000/day after buying at least 10 credits)."
        ),
        "provider.ollama.cost": (
            "Runs on your own hardware: no API cost, no data leaves your machine. Needs enough RAM/VRAM "
            "for the chosen model."
        ),
        "provider.custom.cost": (
            "Any OpenAI-compatible endpoint (OpenAI, LM Studio, vLLM, Groq, Together, ...). Costs depend "
            "on that provider."
        ),
        "stage.transcribe": "1. Transcription (Faster-Whisper)",
        "stage.frames": "2. Keyframe extraction",
        "stage.vision": "3. Visual analysis",
        "stage.synthesis": "4. AI analysis with your prompt",
        "stage.report": "5. Report",
        "stage.done": "done",
        "stage.frames_unit": "{done}/{total} frames",
        "main.video_section": "1. Video",
        "main.source_upload": "Upload a file",
        "main.source_local": "Local file path",
        "main.video_file": "Video file",
        "main.local_path": "Path to a video on this computer",
        "main.local_path_placeholder": r"D:\Videos\lecture.mp4",
        "main.local_path_help": "Avoids copying large files through the browser.",
        "main.prompt_section": "2. What do you want to know?",
        "main.template_label": "Start from a template",
        "main.prompt_label": "Analysis prompt",
        "main.prompt_placeholder": (
            "e.g. Which tools does the presenter demo, and what are the exact steps and settings shown on screen?"
        ),
        "template.custom": "Custom (write your own)",
        "template.executive": "Executive summary",
        "template.meeting": "Meeting minutes & action items",
        "template.tutorial": "Step-by-step tutorial",
        "template.youtube": "YouTube content critique",
        "template.facts": "Fact & claim extraction",
        "btn.analyze": "Analyze video",
        "btn.report_md": "Report (.md)",
        "btn.report_json": "Data (.json)",
        "btn.transcript_json": "Transcript (.json)",
        "btn.bundle_zip": "Report + frames (.zip)",
        "error.file_not_found": "File not found: {path}",
        "error.no_video": "Add a video first.",
        "error.no_prompt": "Write an analysis prompt (or pick a template).",
        "error.vision_model": "Choose a vision model or turn off frame analysis.",
        "error.text_model": "Choose a text model.",
        "error.job_failed": "Failed during {stage}: {detail}",
        "status.analyzing": "Analyzing video...",
        "status.failed_stage": "Failed during {stage}",
        "status.done_min": "Done in {minutes:.1f} min",
        "results.saved": "Report saved to `{path}`",
        "note.no_speech": "No speech was detected; the analysis is based on the visuals only.",
        "note.vision_partial": "Vision analysis failed for {failed} of {total} frames.",
        "note.vision_all_failed": "Every vision request failed, so the analysis is based on the transcript only.",
        "note.vision_disabled": "Vision analysis was disabled; the analysis is based on the transcript only.",
        "tab.analysis": "Analysis",
        "tab.timeline": "Timeline",
        "tab.full_report": "Full report (Markdown)",
        "tab.no_analysis": "_No analysis text._",
        "timeline.shown": "**Shown:**",
        "timeline.said": "**Said:**",
        "timeline.no_speech": "_(no speech)_",
        "vision.vision_model": "Vision model",
        "vision.api_key": "Vision API key",
        "text.text_model": "Text model",
        "text.api_key": "Text API key",
    },
    "es-ES": {
        "app.page_title": "Video Insight Studio",
        "app.title": "Video Insight Studio",
        "app.tagline": "Transcribe, observa y razona sobre cualquier vídeo, guiado por tu propio prompt.",
        "lang.label": "Idioma",
        "lang.en": "EN",
        "lang.es": "ES",
        "sidebar.hardware": "Hardware",
        "sidebar.hw_line": "CPU: {cpu} hilos | RAM: {ram:g} GB",
        "sidebar.gpu_none": "No se detectó GPU NVIDIA",
        "sidebar.gpu_yes": "GPU: {name} ({vram:g} GB) | CUDA: {cuda}",
        "sidebar.cuda_yes": "sí",
        "sidebar.cuda_no": "no",
        "sidebar.recommended": "Recomendado: **{model}** en **{device}** ({compute_type}). {reason}",
        "hw.note.cuda_libs": (
            "Se encontró una GPU NVIDIA, pero CTranslate2 no puede usar CUDA. Instala las bibliotecas cuBLAS de "
            "CUDA 12 y cuDNN 9 (consulta el README) para activar la transcripción por GPU."
        ),
        "whisper.reason.large_vram": "{vram:g} GB de VRAM: large-v3 en float16 ofrece la mejor precisión.",
        "whisper.reason.large_int8": (
            "{vram:g} GB de VRAM: large-v3 con int8_float16 cabe y mantiene buena precisión."
        ),
        "whisper.reason.medium": "{vram:g} GB de VRAM: medium con int8_float16.",
        "whisper.reason.small_gpu": "GPU con poca VRAM: small en int8.",
        "whisper.reason.cpu_small": (
            "Solo CPU ({cores} núcleos, {ram:g} GB RAM): small en int8 equilibra velocidad y precisión. "
            "Medium funciona pero es varias veces más lento."
        ),
        "whisper.reason.cpu_base": "Solo CPU ({cores} núcleos, {ram:g} GB RAM): base en int8.",
        "whisper.reason.tiny": "CPU/RAM limitados: tiny en int8.",
        "sidebar.transcription": "Transcripción",
        "sidebar.whisper_model": "Modelo Whisper",
        "sidebar.whisper_device_precision": "Dispositivo y precisión de Whisper",
        "sidebar.device": "Dispositivo",
        "sidebar.compute_type": "Tipo de cálculo",
        "sidebar.language_code": "Código de idioma (vacío = detección automática)",
        "sidebar.language_placeholder": "en, es, ru...",
        "sidebar.visual_analysis": "Análisis visual",
        "sidebar.analyze_frames": "Analizar fotogramas del vídeo",
        "sidebar.vision_provider": "Proveedor de visión",
        "sidebar.text_analysis": "Análisis de texto",
        "sidebar.text_provider": "Proveedor de texto",
        "sidebar.advanced": "Avanzado",
        "sidebar.max_keyframes": "Máx. fotogramas clave",
        "sidebar.max_keyframes_help": "Cada fotograma clave es una petición de visión.",
        "sidebar.sample_interval": "Intervalo de muestreo de escena (s)",
        "sidebar.ssim_threshold": "Umbral de duplicados (SSIM)",
        "sidebar.ssim_help": "Un valor más alto conserva fotogramas más parecidos.",
        "sidebar.vision_rpm": "Peticiones de visión por minuto (0 = sin límite)",
        "sidebar.vision_rpm_help": "15 coincide con los límites habituales del nivel gratuito de Gemini.",
        "sidebar.workers": "Peticiones de visión en paralelo",
        "sidebar.text_max_tokens": "Máx. tokens de salida (modelo de texto)",
        "sidebar.chunk_chars": "Caracteres por fragmento de síntesis",
        "sidebar.chunk_chars_help": (
            "Fragmentos más grandes mantienen todo el vídeo en una petición (mejores respuestas). "
            "Redúcelo para modelos locales con contexto pequeño."
        ),
        "sidebar.version": "Video Insight Studio v{version}",
        "key.no_api_key": "No hace falta clave API.",
        "key.help_url": "Obtener clave: {url}",
        "key.placeholder_env": "Usando clave de .env",
        "key.placeholder_paste": "Pega tu clave API",
        "key.using_env": "Usando `{var}` del entorno/.env",
        "key.session_only": "La clave solo se guarda en memoria en esta sesión y nunca se escribe en disco.",
        "model.base_url": "URL base",
        "model.base_placeholder": "https://api.openai.com/v1",
        "model.other_option": "Otro (escribe un ID de modelo)",
        "model.model_id": "ID del modelo",
        "model.ollama_url": "URL de Ollama",
        "provider.gemini.cost": (
            "Nivel gratuito con límites de velocidad en los modelos Flash-Lite; Google puede usar el contenido "
            "del nivel gratuito para mejorar sus productos. El nivel de pago se factura por token."
        ),
        "provider.deepseek.cost": (
            "De pago, saldo prepago; facturación por token (horas valle a mitad de precio). Sin nivel gratuito."
        ),
        "provider.openrouter.cost": (
            "Pago por token en modelos de pago. Los ID que terminan en ':free' no cuestan pero están limitados a "
            "20 peticiones/min y 50 peticiones/día (1000/día tras comprar al menos 10 créditos)."
        ),
        "provider.ollama.cost": (
            "Se ejecuta en tu hardware: sin coste de API ni envío de datos fuera del equipo. Requiere RAM/VRAM "
            "suficiente para el modelo elegido."
        ),
        "provider.custom.cost": (
            "Cualquier endpoint compatible con OpenAI (OpenAI, LM Studio, vLLM, Groq, Together, ...). "
            "El coste depende del proveedor."
        ),
        "stage.transcribe": "1. Transcripción (Faster-Whisper)",
        "stage.frames": "2. Extracción de fotogramas clave",
        "stage.vision": "3. Análisis visual",
        "stage.synthesis": "4. Análisis con IA según tu prompt",
        "stage.report": "5. Informe",
        "stage.done": "completado",
        "stage.frames_unit": "{done}/{total} fotogramas",
        "main.video_section": "1. Vídeo",
        "main.source_upload": "Subir un archivo",
        "main.source_local": "Ruta de archivo local",
        "main.video_file": "Archivo de vídeo",
        "main.local_path": "Ruta de un vídeo en este equipo",
        "main.local_path_placeholder": r"D:\Videos\lecture.mp4",
        "main.local_path_help": "Evita copiar archivos grandes a través del navegador.",
        "main.prompt_section": "2. ¿Qué quieres saber?",
        "main.template_label": "Empezar desde una plantilla",
        "main.prompt_label": "Prompt de análisis",
        "main.prompt_placeholder": (
            "p. ej. ¿Qué herramientas muestra el presentador y cuáles son los pasos y ajustes exactos en pantalla?"
        ),
        "template.custom": "Personalizado (escribe el tuyo)",
        "template.executive": "Resumen ejecutivo",
        "template.meeting": "Acta y tareas pendientes",
        "template.tutorial": "Tutorial paso a paso",
        "template.youtube": "Crítica de contenido para YouTube",
        "template.facts": "Extracción de hechos y afirmaciones",
        "btn.analyze": "Analizar vídeo",
        "btn.report_md": "Informe (.md)",
        "btn.report_json": "Datos (.json)",
        "btn.transcript_json": "Transcripción (.json)",
        "btn.bundle_zip": "Informe + fotogramas (.zip)",
        "error.file_not_found": "Archivo no encontrado: {path}",
        "error.no_video": "Añade un vídeo primero.",
        "error.no_prompt": "Escribe un prompt de análisis (o elige una plantilla).",
        "error.vision_model": "Elige un modelo de visión o desactiva el análisis de fotogramas.",
        "error.text_model": "Elige un modelo de texto.",
        "error.job_failed": "Error en {stage}: {detail}",
        "status.analyzing": "Analizando vídeo...",
        "status.failed_stage": "Error en {stage}",
        "status.done_min": "Terminado en {minutes:.1f} min",
        "results.saved": "Informe guardado en `{path}`",
        "note.no_speech": "No se detectó habla; el análisis se basa solo en lo visual.",
        "note.vision_partial": "El análisis visual falló en {failed} de {total} fotogramas.",
        "note.vision_all_failed": (
            "Todas las peticiones de visión fallaron; el análisis se basa solo en la transcripción."
        ),
        "note.vision_disabled": "El análisis visual estaba desactivado; el análisis se basa solo en la transcripción.",
        "tab.analysis": "Análisis",
        "tab.timeline": "Línea temporal",
        "tab.full_report": "Informe completo (Markdown)",
        "tab.no_analysis": "_Sin texto de análisis._",
        "timeline.shown": "**Mostrado:**",
        "timeline.said": "**Dicho:**",
        "timeline.no_speech": "_(sin habla)_",
        "vision.vision_model": "Modelo de visión",
        "vision.api_key": "Clave API de visión",
        "text.text_model": "Modelo de texto",
        "text.api_key": "Clave API de texto",
    },
}

PROVIDER_COST_KEYS = {
    "Gemini (Google AI Studio)": "provider.gemini.cost",
    "DeepSeek": "provider.deepseek.cost",
    "OpenRouter": "provider.openrouter.cost",
    "Ollama (local)": "provider.ollama.cost",
    "Custom OpenAI-compatible": "provider.custom.cost",
}

PROMPT_TEMPLATE_IDS = ("custom", "executive", "meeting", "tutorial", "youtube", "facts")

PROMPT_TEMPLATES: Dict[str, str] = {
    "custom": "",
    "executive": (
        "Write an executive summary of this video: the main topic, the key arguments and evidence, "
        "the conclusions, and the 5 most important takeaways. Refer to what is shown on screen where it matters."
    ),
    "meeting": (
        "Produce meeting minutes: participants (if identifiable), agenda topics, decisions made, open questions, "
        "and a table of action items with owner, deadline and timestamp."
    ),
    "tutorial": (
        "Turn this video into a detailed step-by-step tutorial. For each step give the timestamp, what to do, "
        "the exact commands/settings/values shown on screen, and common pitfalls mentioned by the speaker."
    ),
    "youtube": (
        "Act as a YouTube content strategist. Evaluate the hook in the first 30 seconds, pacing, visual variety, "
        "clarity of the message and call to action. List concrete improvements with timestamps, and suggest "
        "3 titles and 5 moments that could become Shorts."
    ),
    "facts": (
        "List every factual claim, number, statistic, name and date mentioned or shown, with timestamps, and "
        "flag claims that are stated without supporting evidence in the video."
    ),
}

# Legacy English labels used as internal selectbox values (stable across locales).
PROMPT_TEMPLATE_VALUE_EN = {
    "custom": "Custom (write your own)",
    "executive": "Executive summary",
    "meeting": "Meeting minutes & action items",
    "tutorial": "Step-by-step tutorial",
    "youtube": "YouTube content critique",
    "facts": "Fact & claim extraction",
}

_TEMPLATE_ID_BY_EN_LABEL = {v: k for k, v in PROMPT_TEMPLATE_VALUE_EN.items()}

_ANALYZER_ERRORS = {
    "Choose a vision model or turn off frame analysis.": "error.vision_model",
    "Choose a text model.": "error.text_model",
}

_CUDA_NOTE_EN = (
    "An NVIDIA GPU was found, but CTranslate2 cannot use CUDA. Install the CUDA 12 cuBLAS "
    "and cuDNN 9 libraries (see README) to enable GPU transcription."
)

_VISION_PARTIAL_RE = re.compile(
    r"Vision analysis failed for (\d+) of (\d+) frames\."
)


def get_messages(locale: str) -> Dict[str, str]:
    return MESSAGES.get(locale, MESSAGES[DEFAULT_LOCALE])


def translate(locale: str, key: str, **kwargs: Any) -> str:
    table = get_messages(locale)
    text = table.get(key, MESSAGES[DEFAULT_LOCALE].get(key, key))
    if kwargs:
        return text.format(**kwargs)
    return text


def stage_key(stage: str) -> str:
    return f"stage.{stage}"


def template_label(locale: str, template_id: str) -> str:
    return translate(locale, f"template.{template_id}")


def template_options(locale: str) -> list[str]:
    """Selectbox option labels in display order."""
    return [template_label(locale, tid) for tid in PROMPT_TEMPLATE_IDS]


def template_id_from_label(label: str) -> str:
    for tid in PROMPT_TEMPLATE_IDS:
        if label == PROMPT_TEMPLATE_VALUE_EN[tid]:
            return tid
    for tid in PROMPT_TEMPLATE_IDS:
        for loc in LOCALES:
            if label == template_label(loc, tid):
                return tid
    return "custom"


def whisper_reason(locale: str, rec, hw) -> str:
    """Map a WhisperRecommendation to a translated reason (mirrors hardware.recommend_whisper)."""
    if hw.cuda_usable and hw.vram_gb >= 10:
        return translate(locale, "whisper.reason.large_vram", vram=hw.vram_gb)
    if hw.cuda_usable and hw.vram_gb >= 6:
        return translate(locale, "whisper.reason.large_int8", vram=hw.vram_gb)
    if hw.cuda_usable and hw.vram_gb >= 3:
        return translate(locale, "whisper.reason.medium", vram=hw.vram_gb)
    if hw.cuda_usable:
        return translate(locale, "whisper.reason.small_gpu")
    if hw.ram_gb >= 16 and hw.cpu_cores >= 8:
        return translate(locale, "whisper.reason.cpu_small", cores=hw.cpu_cores, ram=hw.ram_gb)
    if hw.ram_gb >= 8:
        return translate(locale, "whisper.reason.cpu_base", cores=hw.cpu_cores, ram=hw.ram_gb)
    return translate(locale, "whisper.reason.tiny")


def translate_hardware_note(locale: str, note: str) -> str:
    if note.strip() == _CUDA_NOTE_EN.strip():
        return translate(locale, "hw.note.cuda_libs")
    return note


def translate_pipeline_note(locale: str, note: str) -> str:
    if note == "No speech was detected; the analysis is based on the visuals only.":
        return translate(locale, "note.no_speech")
    if note == "Every vision request failed, so the analysis is based on the transcript only.":
        return translate(locale, "note.vision_all_failed")
    if note == "Vision analysis was disabled; the analysis is based on the transcript only.":
        return translate(locale, "note.vision_disabled")
    m = _VISION_PARTIAL_RE.fullmatch(note)
    if m:
        return translate(locale, "note.vision_partial", failed=m.group(1), total=m.group(2))
    return note


def translate_analyzer_message(locale: str, message: str) -> str:
    key = _ANALYZER_ERRORS.get(message.strip())
    if key:
        return translate(locale, key)
    return message


def progress_bar_label(locale: str, stage: str, frac: float, detail: str) -> str:
    title = translate(locale, stage_key(stage))
    done = translate(locale, "stage.done")
    if frac >= 1.0 and not detail:
        return f"{title} - {done}"
    if detail:
        return f"{title} - {detail}"
    return title


def locale_display_options(locale: str) -> tuple[list[str], list[str]]:
    """Return (display labels, locale codes) for the language selector."""
    labels = [translate(locale, "lang.en"), translate(locale, "lang.es")]
    codes = ["en", "es-ES"]
    return labels, codes


def resolve_locale(session_value: Optional[str]) -> str:
    if session_value in LOCALES:
        return session_value
    return DEFAULT_LOCALE