"""Which recognizer hears a dictation: Cohere Transcribe 2 Nano, or IndicConformer for one language.

A dictation that starts with a language name ("Bangla ... ", "Spanish ... ") is heard in that
language and the name is not typed (docs/superpowers/specs/2026-12-09-cohere-indic-live-asr-design.md).
`LanguageGate` works on the audio first: it finds the first utterance (sound set off by quiet),
waits for the pause of at least `gap_s` after it, and has Cohere (language = the default, English)
transcribe that utterance alone:

  * it is a language name: the dictation switches, at once, before anything more is said. A Cohere
    language is heard by Cohere with that language code, and an IndicConformer one by that
    language's file. Everything before the cut (the name and part of the pause) is left out
    of the audio the recognizer gets;
  * it is anything else, or it runs on past `MAX_NAME_S` without a pause ("Spanish is a great
    language"): plain dictation in the default language, nothing dropped;
  * the key is released with only the name said: the name is typed.

Words the recognizer makes up over silence ("Thank you.", "Bye.") decide nothing: silence is not
an utterance.

Warm policy: an IndicConformer model stays loaded after its dictation (the next one is instant)
and is dropped when a dictation switches to a Cohere language, on `Router.release_indic()`
(memory pressure, quit). Cohere stays resident.

Both recognizers return `Word`s with times in seconds from the start of the audio they were given.
`RouterSession.words(samples, offset_s)` is the `transcribe_words` callable of
stream_asr.StreamTranscriber: [(word, absolute start s)].
"""

from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

RATE = 16000
DEFAULT_LANGUAGE = "en"
GAP_S = 0.25  # the pause after a language name that makes it a choice and not a word of the text
CUT_AFTER_NAME_S = (
    0.1  # audio before name end + this is left out (always inside the gap)
)
LANGUAGES_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "asr_languages.json"
)


class Word(NamedTuple):
    text: str
    start: float
    end: float


class ModelMissing(Exception):
    """The recognizer for a language is not installed (an IndicConformer file not downloaded)."""

    def __init__(self, language: str):
        super().__init__(f"no speech model installed for {language}")
        self.language = language


def normalize_name(text: str) -> str:
    """A word as the table spells it: lowercase letters only."""
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in text if ch.isalpha())


def load_table(path: str = LANGUAGES_FILE) -> dict[str, tuple[str, str]]:
    """{normalized name: (engine, code)}; a Cohere language wins a name both lists carry."""
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    table: dict[str, tuple[str, str]] = {}
    for engine in ("indic", "cohere"):
        for code, names in raw[engine].items():
            for name in names:
                table[normalize_name(name)] = (engine, code)
    return table


@dataclass(frozen=True)
class Decision:
    kind: str  # "undecided" | "provisional" | "plain" | "switch"
    engine: str = ""
    code: str = ""
    name: str = ""
    cut_s: float = 0.0  # seconds from the start of the audio the gate heard


UNDECIDED = Decision(
    "undecided"
)  # nothing said yet, or only a name: no words are shown
PROVISIONAL = Decision(
    "provisional"
)  # the first utterance goes on: words show, the gate waits
PLAIN = Decision("plain")


FRAME_S = 0.02
SPEECH_FLOOR = 0.003  # frame RMS never counted as speech below this (full scale = 1.0)
SPEECH_CEILING = (
    0.02  # ... and always counted above this, however loud the whole window is
)
MIN_UTTERANCE_S = 0.2  # shorter sounds are clicks (the dictation key), not words
MAX_NAME_S = 1.5  # an utterance longer than this is a sentence, not a language name
PAD_S = 0.2  # quiet kept around the utterance when it is transcribed alone
GIVE_UP_S = 8.0  # no utterance found by then (a very quiet voice): plain dictation


def speech_frames(samples) -> list[bool]:
    """Per 20 ms frame: is there speech? A frame is speech when its RMS is well above the
    quietest tenth of the audio (the room), within [SPEECH_FLOOR, SPEECH_CEILING]."""
    import numpy as np

    n = max(1, int(RATE * FRAME_S))
    count = len(samples) // n
    if count == 0:
        return []
    frames = np.asarray(samples[: count * n], dtype=np.float32).reshape(count, n)
    rms = np.sqrt((frames**2).mean(axis=1))
    threshold = min(
        max(float(np.percentile(rms, 10)) * 4.0, SPEECH_FLOOR), SPEECH_CEILING
    )
    return [bool(v) for v in rms > threshold]


def utterances(speech: list[bool], gap_s: float, min_s: float = MIN_UTTERANCE_S):
    """[(first frame, end frame, closed)]: runs of speech with pauses under `gap_s` joined, at
    least `min_s` long. `closed`: a full pause follows it in the audio."""
    gap = round(gap_s / FRAME_S)
    runs: list[list[int]] = []
    for i, is_speech in enumerate(speech):
        if not is_speech:
            continue
        if runs and i - runs[-1][1] < gap:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    return [
        (a, b, len(speech) - b >= gap)
        for a, b in runs
        if (b - a) * FRAME_S >= min_s - 1e-9
    ]


class LanguageGate:
    """Decides from the first utterance of the audio. The pause and the utterance are measured on
    the audio itself: the recognizer's word times, and what it hears in silence, are not
    trusted."""

    def __init__(
        self, table: dict[str, tuple[str, str]] | None = None, gap_s: float = GAP_S
    ):
        self.table = load_table() if table is None else table
        self.gap_s = gap_s

    def decide(
        self, samples, hear: Callable[[object], list[Word]], final: bool = False
    ) -> Decision:
        """`hear` transcribes a clip in the default language."""
        speech = speech_frames(samples)
        found = utterances(speech, self.gap_s)
        for index, (start, end, closed) in enumerate(found):
            if (end - start) * FRAME_S > MAX_NAME_S:
                return PLAIN
            if not closed and not final:
                return PROVISIONAL
            pad = int(PAD_S * RATE)
            first = max(0, int(start * FRAME_S * RATE) - pad)
            words = hear(samples[first : int(end * FRAME_S * RATE) + pad])
            if not words:
                continue  # a breath or a knock: the next utterance is the first
            entries = {self.table.get(normalize_name(w.text)) for w in words}
            if len(entries) != 1 or None in entries:
                return PLAIN  # not (only) a language name
            if final and index == len(found) - 1:
                return PLAIN  # released with only the name said: it is the text
            engine, code = entries.pop()
            cut = end * FRAME_S + min(CUT_AFTER_NAME_S, self.gap_s / 2)
            return Decision("switch", engine, code, words[0].text, cut)
        if final or len(samples) / RATE > GIVE_UP_S:
            return PLAIN
        return UNDECIDED


class Recognizer:
    """What Router needs of a recognizer; asr_cohere.CohereModel and asr_indic.IndicModel."""

    def words(
        self, samples, language: str
    ) -> list[Word]:  # pragma: no cover - interface
        raise NotImplementedError


class Router:
    def __init__(
        self,
        cohere: Recognizer,
        indic_loader: Callable[[str], Recognizer],
        default_language: str = DEFAULT_LANGUAGE,
        gate: LanguageGate | None = None,
        notify: Callable[[dict], None] | None = None,
    ):
        self.cohere = cohere
        self.indic_loader = indic_loader
        self.default_language = default_language
        self.gate = gate or LanguageGate()
        self.notify = notify or (lambda event: None)
        self.indic: dict[str, Recognizer] = {}
        # starts a background download of a missing language's files: fn(code, name)
        self.fetcher: Callable[[str, str], None] | None = None

    def session(self, default_language: str | None = None) -> RouterSession:
        return RouterSession(self, default_language or self.default_language)

    def indic_model(self, code: str) -> Recognizer:
        model = self.indic.get(code)
        if model is None:
            model = self.indic_loader(code)  # may raise ModelMissing
            self.indic[code] = model
        return model

    def release_indic(self) -> list[str]:
        """Drop every loaded IndicConformer model; the languages that were loaded."""
        gone = sorted(self.indic)
        self.indic.clear()
        return gone


class RouterSession:
    """One dictation. Not thread-safe (the sidecar's command loop is one thread)."""

    def __init__(self, router: Router, default_language: str):
        self.router = router
        self.default = default_language
        self.decision: Decision = UNDECIDED
        self.final = False
        self.cut_abs = 0.0  # where the language cut is in dictation time, once switched
        self.awaiting_speech = False  # switched, and nothing said after the name yet

    def mark_final(self) -> None:
        """The release transcription is next: a lone language name is text, not a choice."""
        self.final = True

    @property
    def pending(self) -> bool:
        """The dictation's language is still open: every round must run, even over silence (the
        pause after a name is what decides), and the release must hear the whole recording
        again rather than reuse the last round."""
        return (
            self.decision.kind in ("undecided", "provisional") or self.awaiting_speech
        )

    @property
    def language(self) -> str:
        return self.decision.code if self.decision.kind == "switch" else self.default

    def words(self, samples, offset_s: float) -> list[tuple[str, float]]:
        router = self.router
        if self.decision.kind in ("undecided", "provisional"):
            self.decision = router.gate.decide(
                samples,
                lambda clip: router.cohere.words(clip, self.default),
                self.final,
            )
            if self.decision.kind in ("plain", "switch"):
                # no transcript words: this line lands in the app's engine.log
                print(
                    f"asr_router: language gate -> {self.decision.kind} {self.decision.code}".rstrip()
                    + f" at {offset_s + len(samples) / RATE:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
            if self.decision.kind == "undecided":
                return []
            if self.decision.kind == "switch":
                self.cut_abs = offset_s + self.decision.cut_s
                self.awaiting_speech = True
                self._enter_language()
        if self.decision.kind in ("plain", "provisional"):
            return self._default_words(samples, offset_s)
        return self._switched_words(samples, offset_s)

    def _default_words(self, samples, offset_s: float) -> list[tuple[str, float]]:
        heard = self.router.cohere.words(samples, self.default)
        return [(w.text, w.start + offset_s) for w in heard]

    def _enter_language(self) -> None:
        """Called once when the gate switches: load or drop models by the warm policy, and tell
        the bar (progress while a cold model loads, then which engine hears the dictation)."""
        d = self.decision
        name = d.name.strip(" .,;:!?\"'") or d.code
        if d.engine == "cohere":
            self.router.release_indic()
        else:
            if d.code not in self.router.indic:
                self.router.notify(
                    {
                        "type": "asr_language_progress",
                        "engine": "indic",
                        "language": d.code,
                        "name": name,
                        "phase": "loading",
                    }
                )
            try:
                self.router.indic_model(d.code)
            except ModelMissing:
                self.router.notify({"type": "asr_language_missing", "language": d.code})
                if self.router.fetcher:
                    self.router.fetcher(d.code, name)
                self.decision = PLAIN
                self.awaiting_speech = False
                return
        # the bar tints the capsule and the live text card green while an Indic model hears it
        self.router.notify(
            {"type": "asr_language", "engine": d.engine, "language": d.code}
        )

    def _switched_words(self, samples, offset_s: float) -> list[tuple[str, float]]:
        d = self.decision
        # the cut is in dictation time; offset_s is where `samples` start in it
        skip = round(max(0.0, self.cut_abs - offset_s) * RATE)
        rest = samples[skip:]
        if self.awaiting_speech:
            if utterances(speech_frames(rest), GAP_S, min_s=0.1):
                self.awaiting_speech = False
            elif self.final:  # released with only the name said: it is the text
                self.awaiting_speech = False
                self.decision = PLAIN
                return self._default_words(samples, offset_s)
            else:
                return []
        if not len(rest):
            return []
        samples = rest
        base = offset_s + skip / RATE
        recognizer = (
            self.router.cohere
            if d.engine == "cohere"
            else self.router.indic_model(d.code)
        )
        return [(w.text, w.start + base) for w in recognizer.words(samples, d.code)]


_WORD_RE = re.compile(r"\S+")


def split_words(text: str, start: float, end: float) -> list[Word]:
    """Words of `text` with times spread over [start, end] by length (a recognizer with no
    word times)."""
    found = _WORD_RE.findall(text)
    total = sum(len(w) for w in found) or 1
    span = max(end - start, 0.0)
    out, at = [], start
    for w in found:
        step = span * len(w) / total
        out.append(Word(w, round(at, 3), round(at + step, 3)))
        at += step
    return out
