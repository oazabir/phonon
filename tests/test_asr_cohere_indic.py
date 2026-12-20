"""The result shim of sidecar/asr_cohere.py and the Indic word and file handling of asr_indic.py
(no models: the recognizers themselves are exercised by driving the sidecar)."""

import hashlib

import pytest

from sidecar import asr_indic, asr_server
from sidecar.asr_cohere import aligned
from sidecar.asr_router import ModelMissing


def test_cohere_segments_read_as_a_parakeet_result():
    segments = [
        {
            "text": "Hello there.",
            "start": 0.2,
            "end": 0.9,
            "words": [
                {"word": "Hello", "start": 0.2, "end": 0.5},
                {"word": "there.", "start": 0.55, "end": 0.9},
            ],
        },
        {"text": "", "words": []},
    ]
    result = aligned(segments)
    assert result.text == "Hello there."
    assert len(result.sentences) == 1
    # asr_server's own readers take it unchanged
    assert asr_server.sentences_of(result) == [
        {
            "start": 0.2,
            "end": 0.9,
            "text": "Hello there.",
            "words": [
                {"start": 0.2, "end": 0.5, "text": "Hello"},
                {"start": 0.55, "end": 0.9, "text": "there."},
            ],
        }
    ]
    from sidecar.stream_asr import words_of

    assert words_of(result, 10.0) == [("Hello", 10.2), ("there.", 10.55)]


def test_indic_tokens_group_into_words_by_their_leading_space():
    tokens = [" আ", "মি", " ", " য", "দি"]
    times = [0.5, 0.58, 0.66, 0.8, 0.88]
    words = asr_indic.words_from_tokens(tokens, times, "আমি যদি", 2.0)
    assert [w.text for w in words] == ["আমি", "যদি"]
    assert words[0].start == 0.5 and words[1].start == 0.8
    assert words[0].end == pytest.approx(0.58 + asr_indic.FRAME_S, abs=1e-3)
    # no usable times: spread over the audio
    spread = asr_indic.words_from_tokens([], [], "ab cd", 2.0)
    assert [w.text for w in spread] == ["ab", "cd"] and spread[-1].end == pytest.approx(
        2.0
    )


def _pins(tmp_path, body=b"model-bytes"):
    return {
        asr_indic.REPO: {
            "revision": "a" * 40,
            "files": {
                "indicconformer-bn.int8.onnx": {
                    "size": len(body),
                    "sha256": hashlib.sha256(body).hexdigest(),
                },
                asr_indic.TOKENS: {
                    "size": 3,
                    "sha256": hashlib.sha256(b"tok").hexdigest(),
                },
            },
        }
    }


def test_a_language_whose_file_is_not_on_disk_is_missing_and_others_are_unknown(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(asr_indic.model_pins, "default_marker_dir", lambda: None)
    store = asr_indic.IndicStore(root=str(tmp_path), pins=_pins(tmp_path))
    assert store.available_languages() == ["bn"]
    with pytest.raises(ModelMissing):
        store.locate("bn", log=lambda _m: None)
    with pytest.raises(ModelMissing):
        store.locate("ta", log=lambda _m: None)  # not in the pins


def test_a_file_that_matches_its_pin_is_located_and_a_changed_one_is_not(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(asr_indic.model_pins, "default_marker_dir", lambda: None)
    store = asr_indic.IndicStore(root=str(tmp_path), pins=_pins(tmp_path))
    folder = tmp_path / ("a" * 40)
    folder.mkdir()
    (folder / "indicconformer-bn.int8.onnx").write_bytes(b"model-bytes")
    (folder / asr_indic.TOKENS).write_bytes(b"tok")
    model, tokens = store.locate("bn", log=lambda _m: None)
    assert model.endswith("indicconformer-bn.int8.onnx") and tokens.endswith(
        asr_indic.TOKENS
    )
    (folder / "indicconformer-bn.int8.onnx").write_bytes(
        b"model-bytez"
    )  # same size, other bytes
    with pytest.raises(ModelMissing):
        store.locate("bn", log=lambda _m: None)
