from stream_text.terminator import strip_done_terminator


def test_removes_final_standalone_done() -> None:
    prompt, done = strip_done_terminator("Summarize the notes. Done.")

    assert done is True
    assert prompt == "Summarize the notes."


def test_done_detection_is_case_insensitive_with_punctuation() -> None:
    prompt, done = strip_done_terminator("write a haiku dOnE!")

    assert done is True
    assert prompt == "write a haiku"


def test_embedded_done_does_not_match() -> None:
    prompt, done = strip_done_terminator("This is undone.")

    assert done is False
    assert prompt == "This is undone."


def test_hyphenated_done_does_not_match() -> None:
    prompt, done = strip_done_terminator("This is well-done.")

    assert done is False
    assert prompt == "This is well-done."


def test_non_final_done_does_not_match() -> None:
    prompt, done = strip_done_terminator("Done with the setup now")

    assert done is False
    assert prompt == "Done with the setup now"


def test_final_done_only_leaves_empty_prompt() -> None:
    prompt, done = strip_done_terminator(" Done ")

    assert done is True
    assert prompt == ""
