"""Which recognizer hears a dictation: Cohere Transcribe 2 Nano, or IndicConformer for one language.

A dictation that starts with a language name ("Bangla ... ", "Spanish ... ") is heard in that
language and the name is not typed (docs/superpowers/specs/2026-12-09-cohere-indic-live-asr-design.md).
`LanguageGate` reads the first words Cohere hears (language = the default, English) and decides:

  * the first word is not a language name: plain dictation in the default language, nothing dropped;
  * it is a name and a pause of at least `gap_s` follows it: the dictation switches. A Cohere
    language is heard by Cohere with that language code, and an IndicConformer one by that
    language's file. Everything before the cut (the name and part of the pause) is left out
    of the audio the recognizer gets;
  * it is a name with no pause after it ("Spanish is a great language"): plain dictation;
  * it is a name and nothing else has been heard yet: undecided; the session returns no words
    until the next word arrives, or, at release, types the name as plain text.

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


UNDECIDED = Decision("undecided")  # a name was heard: its words are held back
PROVISIONAL = Decision(
    "provisional"
)  # not yet known to be plain: words show, the gate looks again
SETTLE_S = (
    0.5  # a first word that is not a name is believed once this much audio follows it
)
PLAIN = Decision("plain")


FRAME_S = 0.02
SPEECH_FLOOR = 0.003  # frame RMS never counted as speech below this (full scale = 1.0)


def speech_frames(samples) -> list[bool]:
    """Per 20 ms frame: is there speech? A frame is speech when its RMS is well above the
    quietest tenth of the audio (the room), and above SPEECH_FLOOR."""
    import numpy as np

    n = max(1, int(RATE * FRAME_S))
    count = len(samples) // n
    if count == 0:
        return []
    frames = np.asarray(samples[: count * n], dtype=np.float32).reshape(count, n)
    rms = np.sqrt((frames**2).mean(axis=1))
    threshold = max(float(np.percentile(rms, 10)) * 3.0, SPEECH_FLOOR)
    return [bool(v) for v in rms > threshold]


class LanguageGate:
    """Decides from the first word Cohere heard and the audio after it. The pause is measured on
    the audio (a recognizer told "English" may hear nothing of speech in another language, so a
    second word cannot be waited for)."""

    def __init__(
        self, table: dict[str, tuple[str, str]] | None = None, gap_s: float = GAP_S
    ):
        self.table = load_table() if table is None else table
        self.gap_s = gap_s

    def decide(self, words: list[Word], samples, final: bool = False) -> Decision:
        if not words:
            return PLAIN if final else UNDECIDED
        first = words[0]
        entry = self.table.get(normalize_name(first.text))
        if entry is None:
            # a word cut off by the end of the audio so far ("Bungle" for the start of "Bangla")
            # is not yet the first word: wait for audio after it before believing it
            if final or len(samples) / RATE >= first.end + SETTLE_S:
                return PLAIN
            return PROVISIONAL
        speech = speech_frames(samples)
        # the pause: quiet from the name's end (a frame of slack for its timing) to name end + gap
        pause_from = int((first.end + FRAME_S) / FRAME_S)
        pause_to = int((first.end + self.gap_s) / FRAME_S)
        if len(speech) < pause_to:
            return PLAIN if final else UNDECIDED  # not enough audio after the name yet
        if any(speech[pause_from:pause_to]):
            return PLAIN  # speech goes straight on: "Spanish is a great language"
        if not any(speech[pause_to:]):
            return (
                PLAIN if final else UNDECIDED
            )  # nothing after the pause yet: a lone name
        engine, code = entry
        return Decision(
            "switch",
            engine,
            code,
            first.text,
            first.end + min(CUT_AFTER_NAME_S, self.gap_s / 2),
        )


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

    def mark_final(self) -> None:
        """The release transcription is next: a lone language name is text, not a choice."""
        self.final = True

    @property
    def language(self) -> str:
        return self.decision.code if self.decision.kind == "switch" else self.default

    def words(self, samples, offset_s: float) -> list[tuple[str, float]]:
        router = self.router
        if self.decision.kind in ("undecided", "provisional"):
            heard = router.cohere.words(samples, self.default)
            self.decision = router.gate.decide(heard, samples, self.final)
            if os.environ.get("PHONON_ASR_DEBUG"):
                print(
                    f"asr_router: offset={offset_s:.2f} n={len(samples) / RATE:.2f}s final={self.final} "
                    f"heard={[(w.text, round(w.start, 2), round(w.end, 2)) for w in heard[:3]]} "
                    f"-> {self.decision.kind}",
                    file=sys.stderr,
                    flush=True,
                )
            self.cut_abs = offset_s + self.decision.cut_s
            if self.decision.kind == "undecided":
                return []
            if self.decision.kind in ("plain", "provisional"):
                return [(w.text, w.start + offset_s) for w in heard]
            self._enter_language()
        if self.decision.kind == "plain":
            return [
                (w.text, w.start + offset_s)
                for w in router.cohere.words(samples, self.default)
            ]
        return self._switched_words(samples, offset_s)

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
                return
        # the bar tints the capsule and the live text card green while an Indic model hears it
        self.router.notify({"type": "asr_language", "engine": d.engine, "language": d.code})

    def _switched_words(self, samples, offset_s: float) -> list[tuple[str, float]]:
        d = self.decision
        # the cut is in dictation time; offset_s is where `samples` start in it
        skip = round(max(0.0, self.cut_abs - offset_s) * RATE)
        if skip >= len(samples):
            return []
        samples = samples[skip:]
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
