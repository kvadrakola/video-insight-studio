from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_renders_without_errors():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any(b.label == "Analyze video" for b in at.button)
    assert at.text_area(key="prompt") is not None


def test_template_fills_prompt():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox(key="template").select("Executive summary").run()
    assert "executive summary" in at.text_area(key="prompt").value.lower()


def test_start_without_video_shows_error():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.button[0].click().run()
    assert any("Add a video first" in e.value for e in at.error)
