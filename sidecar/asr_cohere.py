"""Cohere Transcribe 2 Nano on MLX (mlx-audio's `cohere_asr_v2`), the sidecar's recognizer.

`CohereModel.words(samples, language)` is what asr_router.Router calls; `transcribe_samples`
answers the same question in the parakeet-mlx AlignedResult shape (`.text`, `.sentences[]` with
`.tokens[]`), so asr_server's transcribe, span and sentence code reads it unchanged.
Word times come from the model's own word-boundary heads. The model has no custom vocabulary,
so the dictionary's in-decode boosting does not apply here (the correction stage still has it).
"""

from __future__ import annotations

import types
from dataclasses import dataclass, field

import numpy as np

try:
    from .asr_router import RATE, Word
except ImportError:
    from asr_router import RATE, Word

MIN_SAMPLES = (
    1600  # the audio frontend needs a few frames; a tiny tail is padded with silence
)


@dataclass
class Token:
    text: str
    start: float
    end: float


@dataclass
class Sentence:
    text: str
    start: float
    end: float
    tokens: list[Token] = field(default_factory=list)


@dataclass
class Result:
    text: str
    sentences: list[Sentence]


def aligned(segments: list[dict]) -> Result:
    """mlx-audio segments ({"text","start","end","words":[{"word","start","end"}]}) as an
    AlignedResult. A token is a word with its leading space, which is how the sidecar finds
    word starts."""
    sentences = []
    for seg in segments:
        words = seg.get("words") or []
        tokens = [
            Token(" " + str(w["word"]).strip(), float(w["start"]), float(w["end"]))
            for w in words
            if str(w.get("word", "")).strip()
        ]
        text = str(seg.get("text", "")).strip()
        if not text and not tokens:
            continue
        start = float(seg.get("start", tokens[0].start if tokens else 0.0))
        end = float(seg.get("end", tokens[-1].end if tokens else start))
        sentences.append(Sentence(text, start, end, tokens))
    return Result(" ".join(s.text for s in sentences).strip(), sentences)


class CohereModel:
    preprocessor_config = types.SimpleNamespace(sample_rate=RATE)

    def __init__(self, source: str, mode: str = "verbatim"):
        from mlx_audio.stt import load

        self.model = load(source)
        self.mode = mode  # "verbatim" keeps fillers and repetitions, as the correction model expects

    def _generate(self, samples, language: str | None):
        samples = np.asarray(samples, dtype=np.float32)
        if len(samples) < MIN_SAMPLES:
            samples = np.concatenate(
                [samples, np.zeros(MIN_SAMPLES - len(samples), np.float32)]
            )
        return self.model.generate(
            samples,
            sample_rate=RATE,
            language=language,
            transcript_mode=self.mode,
            word_timestamps=True,
        )

    def words(self, samples, language: str) -> list[Word]:
        result = self._generate(samples, language)
        return [
            Word(str(w["word"]).strip(), float(w["start"]), float(w["end"]))
            for seg in result.segments
            for w in seg.get("words") or []
            if str(w.get("word", "")).strip()
        ]

    def transcribe_samples(self, samples, language: str = "en") -> Result:
        return aligned(self._generate(samples, language).segments)
