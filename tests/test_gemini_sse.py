from stream_text.gemini import (
    DEFAULT_SYSTEM_INSTRUCTION,
    build_stream_generate_content_payload,
    extract_text_delta,
    extract_text_deltas_from_sse,
    iter_sse_data,
)


def test_iter_sse_data_handles_split_events_and_empty_chunks() -> None:
    lines = [
        ": keep-alive",
        "",
        'data: {"one":',
        'data: 1}',
        "",
        "",
        "data: [DONE]",
    ]

    assert list(iter_sse_data(lines)) == ['{"one":\n1}', "[DONE]"]


def test_extract_text_delta_reads_all_candidate_parts() -> None:
    payload = """
    {
      "candidates": [
        {"content": {"parts": [{"text": "Hello"}, {"text": " world"}]}},
        {"content": {"parts": [{"text": "!"}]}}
      ]
    }
    """

    assert extract_text_delta(payload) == "Hello world!"


def test_extract_text_delta_ignores_malformed_payloads() -> None:
    assert extract_text_delta("{not json") == ""


def test_extract_text_deltas_from_sse_ignores_finish_only_events() -> None:
    lines = [
        'data: {"candidates":[{"content":{"parts":[{"text":"A"}]}}]}',
        "",
        'data: {"candidates":[{"finishReason":"STOP"}]}',
        "",
        "data: {bad",
        "",
        'data: {"candidates":[{"content":{"parts":[{"text":"B"}]}}]}',
        "",
    ]

    assert list(extract_text_deltas_from_sse(lines)) == ["A", "B"]


def test_gemini_payload_instructs_plain_text_for_speech() -> None:
    payload = build_stream_generate_content_payload("Tell me about Piper.")

    assert payload["contents"] == [
        {
            "role": "user",
            "parts": [{"text": "Tell me about Piper."}],
        }
    ]
    assert payload["systemInstruction"] == {
        "parts": [{"text": DEFAULT_SYSTEM_INSTRUCTION}],
    }
    assert "Do not use Markdown" in DEFAULT_SYSTEM_INSTRUCTION
