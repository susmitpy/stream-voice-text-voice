from stream_text.tts import sanitize_text_for_speech


def test_sanitize_text_for_speech_strips_markdown_formatting() -> None:
    text = """
    # Summary

    - [x] **Fast** response with `Piper`.
    - See [docs](https://example.com) and ![chart](chart.png).

    | Name | Value |
    | ---- | ----- |
    | speed | high |

    > Final _note_.
    """

    assert sanitize_text_for_speech(text) == (
        "Summary Fast response with Piper. "
        "See docs and chart. Name Value speed high Final note."
    )
