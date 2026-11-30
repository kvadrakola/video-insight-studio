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


def test_spanish_locale_renders():
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["ui_locale"] = "es-ES"
    at.run()
    assert not at.exception
    assert any("Analizar vídeo" in b.label for b in at.button)


def test_language_switch_keeps_user_input():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio(key="video_source_en").set_value("local").run()
    at.text_input(key="local_path").input("missing.mp4").run()
    at.selectbox(key="template").select("Step-by-step tutorial").run()
    at.text_area(key="prompt").input("My edited prompt").run()
    at.slider(key="max_frames").set_value(20).run()

    at.radio(key="ui_lang_radio").set_value("ES").run()

    assert not at.exception
    assert at.radio(key="ui_lang_radio").label == "Idioma"
    assert at.radio(key="video_source_es-ES").value == "local"
    assert at.text_input(key="local_path").value == "missing.mp4"
    assert at.selectbox(key="template").value == "Tutorial paso a paso"
    assert at.text_area(key="prompt").value == "My edited prompt"
    assert at.slider(key="max_frames").value == 20
    at.button[0].click().run()
    assert any("Archivo no encontrado" in e.value for e in at.error)
