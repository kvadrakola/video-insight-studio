from video_insight_studio.i18n import (
    template_id_from_label,
    template_label,
    translate,
    translate_pipeline_note,
)


def test_spanish_ui_strings():
    assert translate("es-ES", "btn.analyze") == "Analizar vídeo"
    assert translate("en", "btn.analyze") == "Analyze video"


def test_template_id_across_locales():
    en = template_label("en", "executive")
    es = template_label("es-ES", "executive")
    assert template_id_from_label(en) == "executive"
    assert template_id_from_label(es) == "executive"


def test_pipeline_note_translation():
    en_note = "Vision analysis was disabled; the analysis is based on the transcript only."
    assert "transcript only" in translate_pipeline_note("en", en_note)
    es = translate_pipeline_note("es-ES", en_note)
    assert "transcripción" in es