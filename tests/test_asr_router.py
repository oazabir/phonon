"""The language gate and the warm policy of sidecar/asr_router.py, with fake recognizers."""

import numpy as np
import pytest

from sidecar.asr_router import (
    Language,
    LanguageGate,
    ModelMissing,
    Router,
    Word,
    load_language,
    load_table,
    normalize_name,
    save_language,
    split_words,
)
from sidecar.stream_asr import SCHEME_COHERE, StreamTranscriber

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
RUN_ON = clip(2.4, (0.2, 2.3))
LONE = clip(1.2, (0.2, 0.7))


def test_names_are_matched_by_letters_only():
    table = load_table()
    assert normalize_name("Bangla.") == "bangla"
    assert table["bangla"] == ("indic", "bn")
    assert table["bengali"] == ("indic", "bn")
    assert table["spanish"] == ("cohere", "es")
    assert table["español"] == ("cohere", "es")
    assert "swahili" not in table


def decide(words, audio, final=False):
    return LanguageGate().decide(audio, lambda _clip: list(words), final)


def test_a_name_followed_by_a_pause_switches():
    switched = decide([NAME], PAUSED)
    assert (switched.kind, switched.engine, switched.code) == ("switch", "indic", "bn")
    assert switched.cut_s == pytest.approx(
        0.8, abs=0.03
    )  # utterance end + 0.1, in the pause


def test_the_switch_does_not_wait_for_anything_to_be_said_after_the_name():
    assert decide([NAME], LONE).kind == "switch"
    # released with only the name said: the name is typed, and the language changes
    assert decide([NAME], LONE, final=True).kind == "lone"


def test_speech_that_runs_on_is_a_sentence():
    assert decide([Word("Spanish", 0.2, 0.7)], RUN_ON).kind == "plain"
    # a gap shorter than the rule does not end the utterance
    short = clip(2.4, (0.2, 0.7), (0.85, 2.3))
    assert decide([Word("Hindi", 0.2, 0.7)], short).kind == "plain"


def test_while_the_first_utterance_goes_on_words_show_and_nothing_is_decided():
    assert (
        decide([Word("Bungle", 0.2, 0.7)], clip(0.8, (0.2, 0.8))).kind == "provisional"
    )


def test_silence_and_the_click_of_the_key_decide_nothing():
    def hear(_clip):
        raise AssertionError("nothing to transcribe")

    gate = LanguageGate()
    assert gate.decide(clip(0.9), hear).kind == "undecided"
    assert gate.decide(clip(1.5, (0.05, 0.11)), hear).kind == "undecided"
    assert gate.decide(clip(1.0), hear, final=True).kind == "plain"
    assert (
        gate.decide(clip(9.0), hear).kind == "plain"
    )  # a voice too quiet to find: give up


def test_an_utterance_that_is_not_only_a_language_name_is_text():
    assert decide([Word("Hello", 0.2, 0.7)], PAUSED).kind == "plain"
    sentence = [Word("Hindi", 0.2, 0.3), Word("is", 0.3, 0.4), Word("great", 0.4, 0.7)]
    assert decide(sentence, PAUSED).kind == "plain"
    assert (
        decide([Word("Bangla,", 0.2, 0.4), Word("Bengali.", 0.4, 0.7)], PAUSED).kind
        == "switch"
    )


def test_a_breath_with_no_words_is_skipped_for_the_next_utterance():
    audio = clip(3.0, (0.1, 0.45), (1.0, 1.5))
    heard = [[], [NAME]]
    decision = LanguageGate().decide(audio, lambda _clip: heard.pop(0))
    assert (decision.kind, decision.code) == ("switch", "bn")
    assert decision.cut_s == pytest.approx(1.6, abs=0.03)


def test_a_word_invented_over_the_silence_before_speech_does_not_close_the_gate():
    # live.jsonl 2026-12-10 10:17:49: "Thank you." on near-silence, then the spoken "Bangla"
    r, cohere, loaded, _ = router(
        {"en": [Word("Thank", 0.0, 0.2), Word("you.", 0.2, 0.35)]},
        {"bn": [Word("ami", 0.1, 0.3)]},
    )
    s = r.session()
    assert s.words(clip(0.9), 0.0) == []  # the key is down, nothing has been said
    cohere.script["en"] = [Word("Bangla.", 0.9, 1.3)]
    s.words(clip(3.0, (0.9, 1.3), (2.2, 2.9)), 0.0)
    assert loaded == ["bn"]
    assert s.language == "bn"


def test_plain_dictation_never_drops_a_word_and_keeps_indic_warm():
    r, _, loaded, _ = router({"en": [Word("hello", 0.1, 0.4), Word("world", 0.5, 0.9)]})
    r.indic["bn"] = Fake({})  # warm from an earlier dictation
    s = r.session()
    assert s.words(clip(1.5, (0.1, 0.9)), 0.0) == [("hello", 0.1), ("world", 0.5)]
    assert s.words(clip(2.5, (0.1, 0.9)), 0.0) == [("hello", 0.1), ("world", 0.5)]
    assert not s.pending
    assert "bn" in r.indic  # plain English does not unload it
    assert loaded == []


def test_an_indic_name_switches_loads_once_and_hears_only_audio_after_the_cut():
    r, _, loaded, _ = router(
        {"en": [NAME]}, {"bn": [Word("আমি", 0.05, 0.3), Word("ভালো", 0.4, 0.8)]}
    )
    s = r.session()
    out = s.words(PAUSED, 0.0)
    assert loaded == ["bn"]
    cut = s.cut_abs
    # the Indic model got the audio after the cut: its times are shifted by it
    same(out, [("আমি", cut + 0.05), ("ভালো", cut + 0.4)])
    assert r.indic["bn"].calls == [("bn", 16000 * 2 - round(cut * 16000))]
    # a later round on a longer window: same language, no reload, same cut
    r.indic["bn"].script["bn"] = [Word("আমি", 0.05, 0.3)]
    same(s.words(clip(3.0, (0.2, 0.7), (1.1, 2.9)), 0.0), [("আমি", cut + 0.05)])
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
    out = s.words(PAUSED, 0.0)
    same(out, [("hola", s.cut_abs + 0.3)])
    assert r.indic == {}
    assert cohere.calls[-1][0] == "es"  # Cohere heard it with the language code
    assert s.language == "es"


def test_a_name_in_neither_model_is_plain_dictation():
    r, _, loaded, _ = router({"en": [Word("Swahili", 0.2, 0.7)]})
    out = r.session().words(PAUSED, 0.0)
    assert [w for w, _ in out] == ["Swahili"]
    assert loaded == []


def test_a_missing_indic_file_falls_back_to_plain_and_says_so():
    r, _, _, events = router({"en": [Word("Hindi", 0.2, 0.7)]}, missing=("hi",))
    s = r.session()
    assert [w for w, _ in s.words(PAUSED, 0.0)] == ["Hindi"]
    assert not s.pending
    assert {"type": "asr_language_missing", "language": "hi"} in events


def test_a_lone_name_shows_nothing_until_speech_follows_and_is_text_if_none_does():
    r, _, loaded, _ = router({"en": [NAME]}, {"bn": [Word("ami", 0.1, 0.3)]})
    s = r.session()
    assert s.words(LONE, 0.0) == []
    assert loaded == ["bn"]  # already loading while the speaker pauses
    assert s.pending
    assert s.words(PAUSED, 0.0)[0][0] == "ami"
    assert not s.pending
    r2, _, _, _ = router({"en": [NAME]})
    s2 = r2.session()
    assert s2.words(LONE, 0.0) == []
    s2.mark_final()
    assert s2.words(LONE, 0.0) == [("Bangla.", 0.2)]


def stream(session, audio, chunk=1600):
    transcriber = StreamTranscriber(session.words, **SCHEME_COHERE)
    transcriber.hold = lambda: session.pending
    for i in range(0, len(audio), chunk):
        transcriber.feed(audio[i : i + chunk])
    return transcriber


def test_through_the_stream_the_switch_happens_during_the_pause_after_the_name():
    r, _, loaded, _ = router({"en": [NAME]}, {"bn": [Word("ami", 0.1, 0.3)]})
    s = r.session()
    stream(s, clip(2.5, (0.2, 0.7)))  # the name, then the speaker waits
    assert loaded == ["bn"]


def test_through_the_stream_a_lone_name_released_is_typed():
    r, _, _, _ = router({"en": [NAME]}, {})
    s = r.session()
    transcriber = stream(s, clip(2.0, (0.2, 0.7)))
    s.mark_final()
    assert transcriber.finish() == "Bangla."


def test_split_words_spreads_times_by_length():
    words = split_words("ab cdef", 1.0, 2.2)
    assert [w.text for w in words] == ["ab", "cdef"]
    assert words[0].start == 1.0 and abs(words[1].end - 2.2) < 1e-6
    assert words[0].end <= words[1].start + 1e-9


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
    assert events3[-1]["engine"] == "cohere"  # no tint when nothing switched


def test_a_cold_model_reports_loading_before_the_switch_and_a_warm_one_does_not():
    r, _, _, events = router({"en": [NAME]}, {"bn": [Word("ami", 0.1, 0.3)]})
    r.session().words(PAUSED, 0.0)
    assert [e["type"] for e in events] == ["asr_language_progress", "asr_language"]
    assert events[0]["phase"] == "loading" and events[0]["name"] == "Bangla"
    events.clear()
    r.session().words(PAUSED, 0.0)  # warm now
    assert [e["type"] for e in events] == ["asr_language"]


def test_a_missing_model_starts_its_download_and_the_dictation_stays_plain():
    r, _, _, events = router({"en": [NAME]}, missing=("bn",))
    started = []
    r.fetcher = lambda code, name: started.append((code, name))
    out = r.session().words(PAUSED, 0.0)
    assert started == [("bn", "Bangla")]
    assert [w for w, _ in out] == ["Bangla."]
    assert events[-1]["engine"] == "cohere"  # the bar goes back to the usual colour


# ---------------------------------------------------------------- the chosen language stays

HELLO = [Word("hello", 0.2, 0.7)]


def test_the_language_stays_for_the_next_dictation():
    r, cohere, loaded, _ = router({"en": [NAME]}, {"bn": [Word("ami", 0.1, 0.3)]})
    r.session().words(PAUSED, 0.0)  # "Bangla, ..."
    cohere.script["en"] = HELLO  # the next one does not start with a language name
    s = r.session()
    same(s.words(PAUSED, 0.0), [("ami", 0.1)])  # Bangla hears all of it, nothing cut
    assert s.language == "bn"
    assert loaded == ["bn"]  # still warm


def test_naming_another_language_switches_again_and_english_goes_back():
    r, cohere, _, _ = router(
        {"en": [NAME], "es": [Word("hola", 0.3, 0.6)]},
        {"bn": [Word("ami", 0.1, 0.3)]},
    )
    r.session().words(PAUSED, 0.0)
    cohere.script["en"] = [Word("Spanish,", 0.2, 0.7)]
    r.session().words(PAUSED, 0.0)
    assert r.indic == {}
    cohere.script["en"] = HELLO
    s = r.session()
    same(s.words(PAUSED, 0.0), [("hola", 0.3)])  # still Spanish
    cohere.script["en"] = [Word("English.", 0.2, 0.7)]
    r.session().words(PAUSED, 0.0)
    assert r.current is None
    cohere.script["en"] = HELLO
    same(r.session().words(PAUSED, 0.0), [("hello", 0.2)])


def test_a_name_released_on_its_own_changes_the_language_and_is_typed():
    r, cohere, _, events = router({"en": [NAME]}, {"bn": [Word("ami", 0.1, 0.3)]})
    s = r.session()
    s.mark_final()  # the key came up right after the name
    assert s.words(LONE, 0.0) == [("Bangla.", 0.2)]
    assert r.current.code == "bn"
    assert events[-1] == {"type": "asr_language", "engine": "indic", "language": "bn"}
    cohere.script["en"] = HELLO
    same(r.session().words(PAUSED, 0.0), [("ami", 0.1)])


def test_a_missing_model_does_not_change_the_language():
    r, _, _, events = router({"en": [Word("Hindi", 0.2, 0.7)]}, missing=("hi",))
    r.session().words(PAUSED, 0.0)
    assert r.current is None
    assert events[-1] == {"type": "asr_language", "engine": "cohere", "language": "en"}


def test_a_remembered_language_whose_model_is_gone_falls_back_to_english():
    r, _, _, events = router({"en": HELLO}, missing=("hi",))
    r.current = Language("indic", "hi", "Hindi")
    same(r.session().words(PAUSED, 0.0), [("hello", 0.2)])
    assert r.current is None
    assert events[-1] == {"type": "asr_language", "engine": "cohere", "language": "en"}


def test_a_session_asked_for_a_language_ignores_the_remembered_one():
    # the engine's own warm-up streams must not be heard in the user's language
    r, _, loaded, _ = router({"en": HELLO})
    r.current = Language("indic", "bn", "Bangla")
    same(r.session("en").words(PAUSED, 0.0), [("hello", 0.2)])
    assert loaded == []


def test_the_chosen_language_survives_a_restart(tmp_path):
    path = str(tmp_path / "asr_language.json")
    assert load_language(path) is None
    r, _, _, _ = router({"en": [NAME]}, {})
    r.save = lambda language: save_language(path, language)
    r.session().words(PAUSED, 0.0)
    assert load_language(path) == Language("indic", "bn", "Bangla")
    r.choose("cohere", "en", "English")
    assert load_language(path) is None
    (tmp_path / "asr_language.json").write_text("not json")
    assert load_language(path) is None


def test_the_bar_is_told_the_language_at_startup():
    r, _, _, events = router({})
    r.announce()
    r.current = Language("indic", "bn", "Bangla")
    r.announce()
    assert events == [
        {"type": "asr_language", "engine": "cohere", "language": "en"},
        {"type": "asr_language", "engine": "indic", "language": "bn"},
    ]
