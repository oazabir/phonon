"""scripts/gemma_gate.py: the span planner matches MeetingSpanPlanner, and the error rate and
script share are the ones its report documents."""

import importlib.util
import json
import os

_spec = importlib.util.spec_from_file_location(
    "gemma_gate", os.path.join(os.path.dirname(__file__), "..", "scripts", "gemma_gate.py")
)
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

RATE = 48000


def _chunks(n, seconds=5):
    return [{"file": f"{i:04d}.wav", "start_sample": i * seconds * RATE, "sample_count": seconds * RATE} for i in range(n)]


def test_spans_are_60_s_until_the_rest_fits_in_75():
    chunks = _chunks(30)  # 150 s
    start, end, covering, reaches = gate.next_span(chunks, 0, RATE)
    assert (start, end, reaches) == (0, 60 * RATE, False)
    assert len(covering) == 12
    start, end, _, reaches = gate.next_span(chunks, 90 * RATE, RATE)
    assert (start, end, reaches) == (90 * RATE, 150 * RATE, True)
    assert gate.next_span(chunks, 150 * RATE, RATE) is None


def test_a_last_sentence_at_the_cut_is_given_back():
    sentences = [{"start": 1.0, "end": 20.0, "text": "a"}, {"start": 50.0, "end": 59.5, "text": "b"}]
    kept, cursor, gave = gate.advance(0, 60 * RATE, False, sentences, RATE)
    assert gave and [s["text"] for s in kept] == ["a"]
    assert cursor == gate.swift_round(49.85 * RATE)
    kept, cursor, gave = gate.advance(0, 60 * RATE, False, sentences, RATE, give_back=False)
    assert not gave and len(kept) == 2 and cursor == 60 * RATE
    # the last span of a run, and a last sentence ending early, are kept whole
    assert gate.advance(0, 60 * RATE, True, sentences, RATE)[2] is False
    early = [{"start": 50.0, "end": 55.0, "text": "b"}]
    assert gate.advance(0, 60 * RATE, False, early, RATE)[2] is False


def test_word_error_rate_ignores_case_punctuation_and_normalisation():
    edits, units = gate.error_rate(["Hola, ¿qué tal?"], ["hola que tal"], characters=False)
    assert (edits, units) == (1, 3)  # "qué" against "que"
    edits, units = gate.error_rate(["Hola, ¿qué tal?"], ["HOLA qué tal."], characters=False)
    assert (edits, units) == (0, 3)
    edits, units = gate.error_rate(["今天很热。"], ["今天很冷"], characters=True)
    assert (edits, units) == (1, 4)


def test_script_share_counts_vowel_signs_as_letters():
    assert gate.script_share("কাজ ok", "bn") == 3 / 5
    assert gate.script_share("12, 34.", "bn") is None


def test_mute_ranges_match_the_bars_dictation_sample_ranges():
    path = os.path.join(os.path.dirname(__file__), "..", "fixtures", "meeting_dictation_ranges.json")
    with open(path, encoding="utf-8") as handle:
        fixture = json.load(handle)
    meta = fixture["metadata"]
    got = [[r["start_sample"], r["end_sample"]] for r in gate.mute_ranges(meta, "mic")]
    assert got == fixture["expected_mic_ranges"]
    assert all(isinstance(v, int) for pair in got for v in pair)
    assert gate.mute_ranges(meta, "system") == []
    # the re-anchor: host 10 s is mic second 7.5 (7000 + 0.5 s), host 9 s is 8.0 (5000 + 3 s)
    assert gate.mic_seconds(meta, 10_000_000_000) == 7.5
    assert gate.mic_seconds(meta, 9_000_000_000) == 8.0
    # before every anchor: the first one, so a negative second (clamped to sample 0 above)
    assert gate.mic_seconds(meta, 500_000_000) == -0.5
