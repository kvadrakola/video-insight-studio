# Video Insight Studio

**Ask any question about any video.** Video Insight Studio transcribes a video locally with Faster-Whisper, picks out the visually distinct keyframes, has a vision model describe and OCR each one, lines up what was *said* with what was *shown*, and then answers **your own prompt** with a text model. You get a Markdown report (plus JSON, transcript and a ZIP with frames).

Runs locally in your browser via Streamlit. Works with Gemini, DeepSeek, OpenRouter, Ollama (fully local) and any OpenAI-compatible API.

![Main screen](docs/screenshots/main.png)

| Live progress | Answer to your prompt | Speech + frame timeline |
| --- | --- | --- |
| ![Progress](docs/screenshots/progress.png) | ![Results](docs/screenshots/results.png) | ![Timeline](docs/screenshots/timeline.png) |

## Features

- **Your prompt drives the analysis.** The final model call receives your instructions verbatim together with the full time-aligned record of speech and visuals. Nothing is replaced by a canned "summarize this" prompt. Templates (executive summary, meeting minutes, tutorial, YouTube critique, fact extraction) are only starting points you can edit.
- **Local transcription** with Faster-Whisper: Tiny, Base, Small, Medium, Large-v3, Large-v3 Turbo; CUDA or CPU; automatic language detection.
- **Hardware detection**: CPU threads, RAM, NVIDIA GPU/VRAM and CUDA availability, with a recommended Whisper model/device/precision that you can override.
- **Smart keyframes**: scene-change detection plus transcript-driven sampling, with perceptual hash + regional SSIM de-duplication (a 5-slide video yields 5 frames, not 500).
- **Vision analysis** of each keyframe: description, OCR of on-screen text, how the visual relates to the speech, key insights. Results are cached per frame.
- **Speech/frame correlation**: every transcript segment is attached to the frame that was on screen while it was spoken.
- **Long videos** are handled with map-reduce; your prompt is carried into every stage so relevant details survive summarization.
- **Modular providers**: Gemini, DeepSeek, OpenRouter, Ollama, or any custom OpenAI-compatible endpoint, independently for vision and text.
- **Downloads**: Markdown report, structured JSON, transcript JSON, and a ZIP bundle with frames.
- **Secrets stay secret**: keys typed in the UI live only in memory; keys from `.env` are never written anywhere; log lines and error messages are redacted.
- **CLI** for batch use: same pipeline, no browser.

## Quick start (Windows)

Requirements: Windows 10/11, [Python 3.10-3.12](https://www.python.org/downloads/) ("Add python.exe to PATH" checked), ~3 GB free disk for the Large Whisper model. FFmpeg is **not** required.

```powershell
git clone https://github.com/<your-account>/video-insight-studio.git
cd video-insight-studio
install.bat
run.bat
```

`install.bat` creates `.venv`, installs dependencies and copies `.env.example` to `.env`. `run.bat` opens the app at <http://localhost:8501>.

### Manual installation (any OS)

```powershell
python -m venv .venv
.\.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env
streamlit run app.py
```

### Launch command

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Using the app

1. **Video**: upload a file (up to 4 GB) or paste a local path (faster for big files, nothing is copied).
2. **Prompt**: write what you want to know, or start from a template and edit it.
3. **Sidebar**: check the hardware recommendation, pick the Whisper model, the vision provider/model and the text provider/model, and paste API keys (or rely on `.env`).
4. Click **Analyze video** and watch the five stages: transcription, keyframes, visual analysis, AI analysis, report.
5. Read the answer in the **Analysis** tab, browse the **Timeline**, and download the report.

Outputs are stored in `workspace/<timestamp>_<video>/` (git-ignored).

### Command line

```powershell
.\.venv\Scripts\python.exe -m video_insight_studio.cli "D:\Videos\talk.mp4" --prompt "List every tool demonstrated, with timestamps and exact settings"
.\.venv\Scripts\python.exe -m video_insight_studio.cli talk.mp4 --prompt-file prompt.txt --whisper-model small --device cpu --no-vision
```

Run `python -m video_insight_studio.cli -h` for all options (providers, models, base URLs, frame cap, rate limit).

### Try it with a demo video

`scripts/make_demo_video.py` builds a 47-second narrated slide video using the Windows speech synthesizer:

```powershell
.\.venv\Scripts\python.exe scripts\make_demo_video.py workspace\demo.mp4
```

## Hardware and Whisper model recommendations

The sidebar detects your hardware and preselects the best fit. Approximate figures for Faster-Whisper (CTranslate2):

| Model | Parameters | Accuracy | GPU (float16) VRAM | CPU (int8) RAM | Typical speed |
| --- | --- | --- | --- | --- | --- |
| Tiny | 39 M | Rough, OK for clear English | ~1 GB | ~1 GB | Very fast even on CPU |
| Base | 74 M | Fair | ~1 GB | ~1 GB | Fast on CPU |
| Small | 244 M | Good | ~2 GB | ~2 GB | Real-time-ish on a modern 8-core CPU |
| Medium | 769 M | Very good | ~3-5 GB | ~4 GB | Slow on CPU |
| Large-v3 | 1550 M | Best, strongest for non-English | ~4.5-6 GB (int8_float16: ~3 GB) | ~5-6 GB | GPU recommended |
| Large-v3 Turbo | 809 M | Close to Large-v3, much faster | ~3 GB | ~3 GB | Good GPU/CPU compromise |

What the app recommends:

| Detected hardware | Recommendation |
| --- | --- |
| NVIDIA GPU with CUDA, >= 10 GB VRAM | `large-v3`, `cuda`, `float16` |
| NVIDIA GPU, 6-10 GB VRAM | `large-v3`, `cuda`, `int8_float16` |
| NVIDIA GPU, 3-6 GB VRAM | `medium`, `cuda`, `int8_float16` |
| CPU only, >= 16 GB RAM and >= 8 threads | `small`, `cpu`, `int8` |
| CPU only, >= 8 GB RAM | `base`, `cpu`, `int8` |
| Anything smaller | `tiny`, `cpu`, `int8` |

Models are downloaded from Hugging Face on first use and cached in your user profile.

**GPU transcription** needs an NVIDIA GPU, a recent driver and the CUDA 12 cuBLAS + cuDNN 9 libraries that CTranslate2 loads at runtime. If the app reports "GPU found but CUDA not usable", the simplest fix inside the venv is:

```powershell
.\.venv\Scripts\pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

and add `.venv\Lib\site-packages\nvidia\cublas\bin` and `...\nvidia\cudnn\bin` to `PATH`, or install the CUDA 12 toolkit and cuDNN 9 system-wide. Otherwise choose `cpu` / `int8`.

## API keys

Put keys in `.env` (git-ignored) or paste them into the sidebar for the current session only. A key typed in the UI overrides `.env`.

| Variable | Used for | Get it |
| --- | --- | --- |
| `GEMINI_API_KEY` | Gemini vision (default) | <https://aistudio.google.com/apikey> |
| `DEEPSEEK_API_KEY` | DeepSeek text analysis (default) | <https://platform.deepseek.com/api_keys> |
| `OPENROUTER_API_KEY` | Any model on OpenRouter | <https://openrouter.ai/settings/keys> |
| `OPENAI_API_KEY` | "Custom OpenAI-compatible" endpoints | your provider |

Ollama needs no key: install [Ollama](https://ollama.com/download), pull a vision model (for example `ollama pull qwen2.5vl:7b`) and select **Ollama (local)**.

## Provider comparison

Prices and terms were checked on the providers' official pages on **30 November 2026**. They change often, so re-check the linked pages before relying on them.

| Provider | Role in this app | Free option | Paid pricing (per 1M tokens) | Privacy |
| --- | --- | --- | --- | --- |
| **Gemini** (Google AI Studio) | Vision (default), text | Yes: free tier for `gemini-3.1-flash-lite` and `gemini-3.5-flash-lite`, with rate limits | 3.1 Flash-Lite: $0.25 input (text/image/video), $1.50 output. 3.5 Flash-Lite: $0.30 input, $2.50 output | Google states free-tier content is used to improve its products; paid-tier content is not |
| **DeepSeek** | Text (default) | No free tier (prepaid balance) | `deepseek-flash`: input $0.15 off-peak / $0.30 peak (cache miss), output $0.60 / $1.20. `deepseek-v4-pro`: input $0.66 / $1.32, output $1.98 / $3.96 | Cloud API |
| **OpenRouter** | Vision and text, hundreds of models | Yes: model IDs ending in `:free`, limited to 20 requests/min and 50 requests/day (1000/day after buying at least 10 credits) | Per model, shown on [openrouter.ai/models](https://openrouter.ai/models) | Depends on the routed provider |
| **Ollama** | Vision and text, fully local | Software is free and open source; you pay only for your hardware and electricity | n/a | Nothing leaves your machine |
| **Custom OpenAI-compatible** | Vision and text | Depends | Depends | Depends |

DeepSeek peak hours are 01:00-04:00 and 06:00-10:00 UTC on weekdays; all other hours are billed at the off-peak (half) rate. Sources: [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing), [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits), [DeepSeek pricing](https://api-docs.deepseek.com/quick_start/pricing), [OpenRouter limits](https://openrouter.ai/docs/api/reference/limits).

**How much does a run cost?** One vision request per keyframe (capped by *Max keyframes*, default 60) plus usually one text request. With the default Gemini free tier for vision, the only paid part is DeepSeek, typically a fraction of a cent for a short video. On the Gemini free tier, keep *Vision requests per minute* at or below your quota (default 15); the app backs off automatically on HTTP 429.

**Recommended combinations**

| Goal | Vision | Text |
| --- | --- | --- |
| Best value (default) | Gemini `gemini-3.1-flash-lite` (free tier) | DeepSeek `deepseek-flash` |
| No cost at all | Gemini free tier or OpenRouter `google/gemma-4-31b-it:free` | Gemini `gemini-3.1-flash-lite` free tier or an OpenRouter `:free` model |
| Fully offline / private | Ollama `qwen2.5vl:7b` | Ollama `qwen3:14b` (lower *Characters per synthesis chunk* to fit the model's context) |
| Highest quality | Gemini paid tier | DeepSeek `deepseek-v4-pro` |

## How it works

```text
video ──► Faster-Whisper ──► timestamped transcript
   │
   └────► keyframe extraction (scene change + transcript cues, dHash/SSIM de-dup)
                │
                ▼
          vision model per frame (description, OCR, alignment with speech)
                │
                ▼
          correlation: each transcript segment ↔ the frame on screen
                │
                ▼
          text model + YOUR PROMPT (map-reduce for long videos)
                │
                ▼
          Markdown report · JSON · transcript · ZIP with frames
```

## Project structure

```text
video-insight-studio/
├── app.py                         Streamlit UI
├── video_insight_studio/
│   ├── pipeline.py                Orchestration, progress events, outputs
│   ├── providers.py               Provider presets → OpenAI-compatible clients
│   ├── hardware.py                Hardware detection, Whisper recommendations
│   ├── cli.py                     Command-line entry point
│   └── core/
│       ├── analyzer.py            Keyframes, vision, synthesis, report (from universal_video_analyzer)
│       ├── transcriber.py         Faster-Whisper transcription
│       └── redact.py              Secret redaction for logs and errors
├── scripts/make_demo_video.py     Narrated demo video generator
├── tests/                         Pytest suite (no network or GPU needed)
├── docs/screenshots/
├── install.bat / run.bat          Windows installer and launcher
├── requirements.txt / requirements-dev.txt
└── .env.example
```

## Development

```powershell
.\.venv\Scripts\pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest
```

The tests use a synthetic video plus fake transcription and fake LLM clients. They check that your prompt, the transcript and the visual analysis all reach the final model call, that API keys never end up in output files, and that the UI renders.

## Privacy and security

- `.env`, `workspace/` (uploaded videos, frames, reports) and all common video/audio formats are git-ignored.
- Keys entered in the UI are kept in the Streamlit session only. They are never logged or written to reports (the JSON report records provider and model, not keys).
- Video frames and transcript text are sent to the vision and text providers you select. Use Ollama if the content must stay on your machine.

## Limitations

- No speaker diarization yet (who said what); segments are unlabeled.
- Audio-only events (music, sound effects) are not described; only speech is transcribed.
- Uploading through the browser copies the video into `workspace/`; for very large files use the local-path option.
- A run cannot be cancelled from the UI; stop the server (Ctrl+C) instead.
- Gemini free-tier quotas vary by model and account; long videos with many keyframes may hit daily limits.
- Analysis quality depends on the selected models; small local models may ignore complex formatting instructions.

## Credits

Keyframe extraction, vision analysis, synthesis and report generation are adapted from the author's *universal_video_analyzer*; secret redaction comes from the *youtubeShorts* pipeline. Built on [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper), [OpenCV](https://opencv.org/), [Streamlit](https://streamlit.io/) and the [OpenAI Python SDK](https://github.com/openai/openai-python).

## License

[MIT](LICENSE)
