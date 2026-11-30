from video_insight_studio.hardware import Hardware, recommend_whisper
from video_insight_studio.providers import PROVIDERS, build_config


def test_ui_key_overrides_environment(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key-123456")
    cfg = build_config("text", "DeepSeek", "deepseek-flash", api_key="ui-key-abcdef")
    assert cfg.api_key == "ui-key-abcdef"
    assert cfg.api_base == "https://api.deepseek.com"


def test_environment_key_is_used_when_ui_is_blank(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gem-env-key-123")
    cfg = build_config("vision", "Gemini (Google AI Studio)", "gemini-3.1-flash-lite", api_key="")
    assert cfg.api_key == "gem-env-key-123"
    assert "generativelanguage.googleapis.com" in cfg.api_base


def test_ollama_needs_no_key_and_allows_custom_url(monkeypatch):
    cfg = build_config("vision", "Ollama (local)", "qwen2.5vl:7b", base_url="http://gpu-box:11434/v1")
    assert cfg.api_key
    assert cfg.api_base == "http://gpu-box:11434/v1"


def test_every_preset_has_a_cost_note():
    assert all(p.cost_note for p in PROVIDERS.values())


def test_whisper_recommendations_scale_with_hardware():
    big_gpu = recommend_whisper(Hardware(cpu_cores=16, ram_gb=64, gpu_name="RTX", vram_gb=24, cuda_usable=True))
    assert (big_gpu.model, big_gpu.device, big_gpu.compute_type) == ("large-v3", "cuda", "float16")
    laptop = recommend_whisper(Hardware(cpu_cores=8, ram_gb=16))
    assert laptop.device == "cpu" and laptop.compute_type == "int8"
    weak = recommend_whisper(Hardware(cpu_cores=2, ram_gb=4))
    assert weak.model == "tiny"
