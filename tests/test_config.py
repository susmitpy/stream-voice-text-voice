from stream_text.config import Settings


def test_default_whisper_language_is_english(monkeypatch) -> None:
    monkeypatch.delenv("WHISPER_LANGUAGE", raising=False)

    settings = Settings.from_env()

    assert settings.whisper_language == "en"


def test_auto_whisper_language_keeps_detection_enabled(monkeypatch) -> None:
    monkeypatch.setenv("WHISPER_LANGUAGE", "auto")

    settings = Settings.from_env()

    assert settings.whisper_language is None
