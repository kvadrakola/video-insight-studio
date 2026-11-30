"""Pipeline tests with fake transcription and fake LLMs (no network, no GPU)."""
import json

import pytest

from video_insight_studio import pipeline
from video_insight_studio.core import analyzer as uva
from video_insight_studio.core.redact import redact_secrets

SECRET = "sk-test-secret-key-0123456789"


class FakeClient(uva.LLMClient):
    calls: list = []

    def complete(self, system, user, image_b64=None, json_mode=False):
        FakeClient.calls.append({"role": self.cfg.role, "system": system, "user": user,
                                 "image": bool(image_b64), "json_mode": json_mode})
        if self.cfg.role == "vision":
            return json.dumps({"visual_elements": "A slide with large white text", "ocr_text": "Slide",
                               "contextual_alignment": "matches speech", "key_insights": ["slides"],
                               "artifact_type": "slide", "artifact_title": "Slide", "action_items": []})
        return "- Respuesta en español\n- Basada en la diapositiva [00:00:04]"


def fake_transcribe(video, out_json, **kwargs):
    payload = {"language": "en", "duration": 12.0, "segments": [
        {"start": 0.5, "end": 3.5, "text": "Welcome to the first slide."},
        {"start": 4.2, "end": 7.5, "text": "Now the second slide shows revenue."},
        {"start": 8.3, "end": 11.5, "text": "Finally the conclusion."},
    ]}
    out_json.write_text(json.dumps(payload), encoding="utf-8")
    return payload


@pytest.fixture
def patched(monkeypatch):
    FakeClient.calls = []
    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
    monkeypatch.setattr(uva, "make_client", lambda cfg: FakeClient(cfg))


def _opts(**kw):
    base = dict(
        custom_prompt="Answer in Spanish: which slides are shown?",
        vision=uva.LLMConfig("vision", "fake-vision", "http://x", SECRET, "openai"),
        text=uva.LLMConfig("text", "fake-text", "http://x", SECRET, "openai"),
        sample_interval=1.0, vision_rpm=0, min_gap=1.0,
    )
    base.update(kw)
    return pipeline.PipelineOptions(**base)


def test_custom_prompt_and_both_modalities_reach_the_text_model(patched, slide_video, tmp_path):
    res = pipeline.run_pipeline(slide_video, tmp_path / "run", _opts())

    vision_calls = [c for c in FakeClient.calls if c["role"] == "vision"]
    text_calls = [c for c in FakeClient.calls if c["role"] == "text"]
    assert vision_calls and all(c["image"] for c in vision_calls)
    assert len(text_calls) == 1
    final = text_calls[0]
    assert "Answer in Spanish: which slides are shown?" in final["user"]
    assert "Now the second slide shows revenue." in final["user"]
    assert "A slide with large white text" in final["user"]
    assert final["json_mode"] is False

    md = res.report_md.read_text(encoding="utf-8")
    assert "## Analysis" in md and "Respuesta en español" in md
    data = json.loads(res.report_json.read_text(encoding="utf-8"))
    assert data["prompt"] == "Answer in Spanish: which slides are shown?"
    assert data["analysis"].startswith("- Respuesta")
    assert len(data["timeline"]) >= 2
    assert res.bundle_zip.is_file()


def test_api_keys_never_reach_output_files(patched, slide_video, tmp_path):
    res = pipeline.run_pipeline(slide_video, tmp_path / "run", _opts())
    for path in (res.report_md, res.report_json, res.transcript_json):
        assert SECRET not in path.read_text(encoding="utf-8")


def test_transcript_only_mode(patched, slide_video, tmp_path):
    res = pipeline.run_pipeline(slide_video, tmp_path / "run", _opts(use_vision=False, vision=None))
    assert not [c for c in FakeClient.calls if c["role"] == "vision"]
    assert "transcript only" in " ".join(res.notes)


def test_empty_prompt_is_rejected(patched, slide_video, tmp_path):
    with pytest.raises(uva.AnalyzerError):
        pipeline.run_pipeline(slide_video, tmp_path / "run", _opts(custom_prompt="   "))


def test_map_reduce_keeps_custom_prompt_in_every_stage(patched, slide_video, tmp_path):
    pipeline.run_pipeline(slide_video, tmp_path / "run", _opts(chunk_chars=200))
    text_calls = [c for c in FakeClient.calls if c["role"] == "text"]
    assert len(text_calls) > 1
    assert all("which slides are shown" in c["user"] for c in text_calls)


def test_redaction_masks_explicit_secrets():
    assert SECRET not in redact_secrets(f"failed with key {SECRET}", extra_secrets=(SECRET,))
    assert "abc.def-123" not in redact_secrets("Authorization: Bearer abc.def-123")
