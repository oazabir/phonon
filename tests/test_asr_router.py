"""The language gate and the warm policy of sidecar/asr_router.py, with fake recognizers."""

import numpy as np
import pytest

from sidecar.asr_router import (
    LanguageGate,
    ModelMissing,
    Router,
    Word,
    load_table,
    normalize_name,
    split_words,
)

RNG = np.random.default_rng(7)


def clip(total: float, *spans: tuple[float, float]):
    """`total` seconds of quiet room noise with loud noise (speech) over each (start, end)."""
    audio = (RNG.standard_normal(int(16000 * total)) * 0.0005).astype(np.float32)
    for start, end in spans:
        a, b = int(16000 * start), int(16000 * end)
        audio[a:b] = (RNG.standard_normal(b - a) * 0.1).astype(np.float32)
    return audio


def same(got, want):
    assert [w for w, _ in got] == [w for w, _ in want]
    assert [t for _, t in got] == pytest.approx([t for _, t in want], abs=1e-3)


class Fake:
    """A recognizer that answers from a script: {language: words}, and records its calls."""

    def __init__(self, script):
        self.script = script
        self.calls = []

    def words(self, samples, language):
        self.calls.append((language, len(samples)))
        return list(self.script.get(language, []))


def router(cohere_words, indic_words=None, missing=()):
    cohere = Fake(cohere_words)
    loaded = []

    def loader(code):
        if code in missing:
            raise ModelMissing(code)
        loaded.append(code)
        return Fake({code: (indic_words or {}).get(code, [])})

    events = []
    r = Router(cohere, loader, notify=events.append)
    return r, cohere, loaded, events


NAME = Word("Bangla.", 0.2, 0.7)
# the name, a 0.4 s pause, then speech from 1.1 s: what a spoken "Bangla, ..." looks like
PAUSED = clip(2.0, (0.2, 0.7), (1.1, 1.9))
# the name and the speech with no pause: "Spanish is a great language"
RUN_ON = clip(2.0, (0.2, 1.9))
LONE = clip(1.2, (0.2, 0.7))


def test_names_are_matched_by_letters_only():
    table = load_table()
    assert normalize_name("Bangla.") == "bangla"
    assert table["bangla"] == ("indic", "bn")
    assert table["bengali"] == ("indic", "bn")
    assert table["spanish"] == ("cohere", "es")
    assert table["español"] == ("cohere", "es")
    assert "swahili" not in table


def test_gate_needs_the_pause_measured_on_the_audio():
    gate = LanguageGate()
    switched = gate.decide([NAME], PAUSED)
    assert (switched.kind, switched.engine, switched.code) == ("switch", "indic", "bn")
    assert abs(switched.cut_s - 0.8) < 1e-9  # name end + 0.1, inside the pause
    # no pause: an ordinary sentence that starts with a language name
    assert gate.decide([Word("Spanish", 0.2, 0.7)], RUN_ON).kind == "plain"
    # a pause shorter than the rule
    short = clip(2.0, (0.2, 0.7), (0.85, 1.9))
    assert gate.decide([Word("Hindi", 0.2, 0.7)], short).kind == "plain"


def test_gate_does_not_wait_for_a_second_word_from_the_recognizer():
    # Cohere told "English" may hear nothing of speech in another language
    assert LanguageGate().decide([NAME], PAUSED).kind == "switch"


def test_a_lone_name_is_text_and_other_first_words_decide_at_once():
    gate = LanguageGate()
    assert gate.decide([NAME], LONE).kind == "undecided"  # nothing after it yet
    assert gate.decide([NAME], LONE, final=True).kind == "plain"
    assert (
        gate.decide([NAME], clip(0.8, (0.2, 0.7))).kind == "undecided"
    )  # too little audio
    assert gate.decide([Word("Hello", 0.2, 0.5)], LONE).kind == "plain"
    assert gate.decide([], LONE).kind == "undecided"
    assert gate.decide([], LONE, final=True).kind == "plain"


def test_plain_dictation_never_drops_a_word_and_keeps_indic_warm():
    r, _, loaded, _ = router({"en": [Word("hello", 0.1, 0.4), Word("world", 0.5, 0.9)]})
    r.indic["bn"] = Fake({})  # warm from an earlier dictation
    s = r.session()
    assert s.words(clip(1.0, (0.1, 0.9)), 0.0) == [("hello", 0.1), ("world", 0.5)]
    assert s.words(clip(2.0, (0.1, 0.9)), 0.0) == [("hello", 0.1), ("world", 0.5)]
    assert "bn" in r.indic  # plain English does not unload it
    assert loaded == []


def test_an_indic_name_switches_loads_once_and_hears_only_audio_after_the_cut():
    r, _, loaded, _ = router(
        {"en": [NAME]}, {"bn": [Word("আমি", 0.05, 0.3), Word("ভালো", 0.4, 0.8)]}
    )
    s = r.session()
    out = s.words(PAUSED, 0.0)
    assert loaded == ["bn"]
    # the Indic model got the audio after the cut (0.8 s): its times are shifted by it
    same(out, [("আমি", 0.8 + 0.05), ("ভালো", 0.8 + 0.4)])
    assert r.indic["bn"].calls == [("bn", 16000 * 2 - round(0.8 * 16000))]
    # a later round on a longer window: same language, no reload, same cut
    r.indic["bn"].script["bn"] = [Word("আমি", 0.05, 0.3)]
    same(s.words(clip(3.0, (0.2, 0.7), (1.1, 2.9)), 0.0), [("আমি", 0.85)])
    assert loaded == ["bn"]
    assert s.language == "bn"
    # a window that starts after the cut loses nothing
    same(s.words(clip(1.0, (0.0, 1.0)), 5.0), [("আমি", 5.05)])


def test_a_cohere_name_switches_language_and_unloads_indic():
    r, cohere, _, _ = router(
        {"en": [Word("Spanish,", 0.2, 0.7)], "es": [Word("hola", 0.3, 0.6)]}
    )
    r.indic["bn"] = Fake({})
    s = r.session()
    same(s.words(PAUSED, 0.0), [("hola", 0.8 + 0.3)])
    assert r.indic == {}
    assert cohere.calls[-1][0] == "es"  # Cohere heard it with the language code
    assert s.language == "es"


def test_a_name_in_neither_model_is_plain_dictation():
    heard = [Word("Swahili", 0.2, 0.7), Word("habari", 1.2, 1.5)]
    r, _, loaded, _ = router({"en": heard})
    out = r.session().words(PAUSED, 0.0)
    assert [w for w, _ in out] == ["Swahili", "habari"]
    assert loaded == []


def test_a_missing_indic_file_falls_back_to_plain_and_says_so():
    heard = [Word("Hindi", 0.2, 0.7), Word("namaste", 1.2, 1.6)]
    r, _, _, events = router({"en": heard}, missing=("hi",))
    out = r.session().words(PAUSED, 0.0)
    assert [w for w, _ in out] == ["Hindi", "namaste"]
    assert {"type": "asr_language_missing", "language": "hi"} in events


def test_undecided_returns_nothing_until_speech_follows_then_decides():
    r, _, _, _ = router({"en": [NAME]}, {"bn": [Word("ami", 0.1, 0.3)]})
    s = r.session()
    assert s.words(LONE, 0.0) == []
    assert s.words(PAUSED, 0.0)[0][0] == "ami"
    # release with only the name heard: it is text
    r2, _, _, _ = router({"en": [NAME]})
    s2 = r2.session()
    s2.mark_final()
    assert s2.words(LONE, 0.0) == [("Bangla.", 0.2)]


def test_split_words_spreads_times_by_length():
    words = split_words("ab cdef", 1.0, 2.2)
    assert [w.text for w in words] == ["ab", "cdef"]
    assert words[0].start == 1.0 and abs(words[1].end - 2.2) < 1e-6
    assert words[0].end <= words[1].start + 1e-9


def test_a_word_cut_off_by_the_end_of_the_audio_is_not_believed_yet():
    gate = LanguageGate()
    early = clip(0.8, (0.2, 0.8))
    assert gate.decide([Word("Bungle", 0.24, 0.64)], early).kind == "provisional"
    assert (
        gate.decide([Word("Bungle", 0.24, 0.64)], clip(1.2, (0.2, 1.2))).kind == "plain"
    )
    assert gate.decide([Word("Bungle", 0.24, 0.64)], early, final=True).kind == "plain"


def test_a_name_heard_late_still_switches_after_a_misheard_start():
    r, _, loaded, _ = router(
        {"en": [Word("Bangla.", 0.2, 0.7)]}, {"bn": [Word("ami", 0.1, 0.3)]}
    )
    s = r.session()
    r.cohere.script["en"] = [Word("Bungle", 0.24, 0.64)]
    first = s.words(clip(0.8, (0.2, 0.8)), 0.0)  # words show while the gate waits
    assert first == [("Bungle", 0.24)]
    assert loaded == []
    r.cohere.script["en"] = [Word("Bangla.", 0.2, 0.7)]
    out = s.words(PAUSED, 0.0)
    assert loaded == ["bn"]
    same(out, [("ami", 0.8 + 0.1)])


def test_a_switch_tells_the_bar_which_engine_hears_the_dictation():
    r, _, _, events = router({"en": [NAME]}, {"bn": [Word("ami", 0.1, 0.3)]})
    r.session().words(PAUSED, 0.0)
    assert events[-1] == {"type": "asr_language", "engine": "indic", "language": "bn"}
    r2, _, _, events2 = router(
        {"en": [Word("Spanish,", 0.2, 0.7)], "es": [Word("hola", 0.3, 0.6)]}
    )
    r2.session().words(PAUSED, 0.0)
    assert events2 == [{"type": "asr_language", "engine": "cohere", "language": "es"}]
    r3, _, _, events3 = router({"en": [Word("Hindi", 0.2, 0.7)]}, missing=("hi",))
    r3.session().words(PAUSED, 0.0)
    assert "asr_language" not in [
        e["type"] for e in events3
    ]  # no tint when nothing switched


def test_a_cold_model_reports_loading_before_the_switch_and_a_warm_one_does_not():
    r, _, _, events = router({"en": [NAME]}, {"bn": [Word("ami", 0.1, 0.3)]})
    r.session().words(PAUSED, 0.0)
    assert [e["type"] for e in events] == ["asr_language_progress", "asr_language"]
    assert events[0]["phase"] == "loading" and events[0]["name"] == "Bangla"
    events.clear()
    r.session().words(PAUSED, 0.0)  # warm now
    assert [e["type"] for e in events] == ["asr_language"]


def test_a_missing_model_starts_its_download_and_the_dictation_stays_plain():
    r, _, _, events = router({"en": [NAME, Word("ami", 1.2, 1.4)]}, missing=("bn",))
    started = []
    r.fetcher = lambda code, name: started.append((code, name))
    out = r.session().words(PAUSED, 0.0)
    assert started == [("bn", "Bangla")]
    assert [w for w, _ in out] == ["Bangla.", "ami"]
    assert "asr_language" not in [e["type"] for e in events]
