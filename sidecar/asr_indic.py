"""AI4Bharat IndicConformer 600M (sherpa-onnx int8, one file per language) for the Indic languages.

Each language is its own ~659 MB file that masks every other language's tokens out of the CTC
head, so the output never wanders into another script. The files are pinned in model_pins.json
(revision, size, sha256) and fetched on request (`IndicStore.fetch`), never in the middle of a
dictation: a language whose file is not on disk raises ModelMissing and the dictation goes on in
the default language (asr_router).

sherpa-onnx gives token times at 80 ms; words are the tokens grouped at a leading space.
"""

from __future__ import annotations

import os
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable

try:
    from . import model_pins
    from .asr_router import ModelMissing, Word, split_words
except ImportError:
    import model_pins
    from asr_router import ModelMissing, Word, split_words

REPO = "Docglasses-AI/indic-conformer-600m-sherpa-onnx-int8"
TOKENS = "indicconformer-tokens.txt"
FRAME_S = 0.08  # 8x subsampling of 10 ms frames


def model_file(code: str) -> str:
    return f"indicconformer-{code}.int8.onnx"


def words_from_tokens(
    tokens: list[str], times: list[float], text: str, end_s: float
) -> list[Word]:
    """Words from sherpa's tokens and their start times: a token with a leading space starts a
    word. Without usable times, the text is spread over the audio by word length."""
    if not tokens or len(tokens) != len(times):
        return split_words(text, 0.0, end_s)
    words: list[list] = []  # [text, start, end]
    for token, at in zip(tokens, times):
        piece = token.replace("▁", " ")
        if piece.strip() == "":
            words.append([])  # a bare space only separates
            continue
        if not words or not words[-1] or piece.startswith(" "):
            if words and not words[-1]:
                words.pop()
            words.append([piece.strip(), float(at), float(at) + FRAME_S])
        else:
            words[-1][0] += piece
            words[-1][2] = float(at) + FRAME_S
    return [Word(w[0], round(w[1], 3), round(w[2], 3)) for w in words if w]


class IndicModel:
    def __init__(self, model_path: str, tokens_path: str, threads: int = 4):
        import sherpa_onnx

        self.recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=model_path,
            tokens=tokens_path,
            num_threads=threads,
            decoding_method="greedy_search",
        )

    def words(self, samples, language: str) -> list[Word]:
        stream = self.recognizer.create_stream()
        stream.accept_waveform(16000, samples)
        self.recognizer.decode_stream(stream)
        result = stream.result
        text = (result.text or "").strip()
        if not text:
            return []
        return words_from_tokens(
            list(result.tokens), list(result.timestamps), text, len(samples) / 16000
        )


class IndicStore:
    """Where the pinned files live and how they arrive."""

    def __init__(self, root: str | None = None, pins: dict | None = None):
        self.pins = pins
        self.root = root

    def _entry(self) -> dict:
        pins = model_pins.load_pins() if self.pins is None else self.pins
        entry = pins.get(REPO)
        if not entry:
            raise ValueError(f"{REPO} is not in model_pins.json")
        return entry

    def folder(self) -> str:
        entry = self._entry()
        root = self.root
        if root is None:
            try:
                from cache_gc import phonon_data_dir
            except ImportError:
                from sidecar.cache_gc import phonon_data_dir
            data = phonon_data_dir()
            if data is None:
                raise ModelMissing("indic")
            root = os.path.join(data, "models", "indic-conformer")
        return os.path.join(root, entry["revision"])

    def available_languages(self) -> list[str]:
        entry = self._entry()
        return sorted(
            name[len("indicconformer-") : -len(".int8.onnx")]
            for name in entry["files"]
            if name.startswith("indicconformer-") and name.endswith(".int8.onnx")
        )

    def locate(
        self, code: str, log: Callable[[str], None] | None = None
    ) -> tuple[str, str]:
        """(model path, tokens path) when both files are on disk and match their pins; raises
        ModelMissing otherwise (nothing is downloaded here)."""
        entry = self._entry()
        wanted = [model_file(code), TOKENS]
        if wanted[0] not in entry["files"]:
            raise ModelMissing(code)
        folder = self.folder()
        expected = {name: entry["files"][name] for name in wanted}
        say = log or (
            lambda m: print(f"speech model: {m}", file=sys.stderr, flush=True)
        )
        marker_dir = model_pins.default_marker_dir()
        marker = model_pins._marker_path(marker_dir, REPO) if marker_dir else None
        if not os.path.isdir(folder) or model_pins.check_snapshot(
            folder, entry["revision"], expected, marker, say
        ):
            raise ModelMissing(code)
        return os.path.join(folder, wanted[0]), os.path.join(folder, wanted[1])

    def load(self, code: str) -> IndicModel:
        model, tokens = self.locate(code)
        return IndicModel(model, tokens)

    def fetch(self, code: str, progress: Callable[[float], None] | None = None) -> None:
        """Download one language's file and the token table, each checked against its pin.
        Run on request (the app asks), never from a dictation."""
        entry = self._entry()
        folder = self.folder()
        os.makedirs(folder, exist_ok=True)
        names = [model_file(code), TOKENS]
        total = sum(entry["files"][n]["size"] for n in names)
        done = 0
        for name in names:
            want = entry["files"][name]
            target = os.path.join(folder, name)
            if (
                os.path.isfile(target)
                and os.path.getsize(target) == want["size"]
                and model_pins.sha256_of(target) == want["sha256"]
            ):
                done += want["size"]
                continue
            url = f"https://huggingface.co/{REPO}/resolve/{entry['revision']}/{urllib.parse.quote(name)}"
            part = target + ".part"
            with urllib.request.urlopen(url) as reply, open(part, "wb") as out:
                while chunk := reply.read(1 << 20):
                    out.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(min(done / total, 1.0))
            if (
                os.path.getsize(part) != want["size"]
                or model_pins.sha256_of(part) != want["sha256"]
            ):
                os.remove(part)
                raise ValueError(f"{name} does not match its pinned hash")
            os.replace(part, target)
        if progress:
            progress(1.0)


if __name__ == "__main__":
    # `uv run --frozen --script asr_server.py`'s environment is not needed to fetch: this only
    # downloads. Usage: python3 asr_indic.py fetch bn [hi ...]
    import sys

    args = sys.argv[1:]
    if len(args) < 2 or args[0] != "fetch":
        sys.exit("usage: asr_indic.py fetch <language code> [...]")
    store = IndicStore()
    for code in args[1:]:
        last = [-1]

        def show(pct, code=code, last=last):
            step = int(pct * 20)
            if step != last[0]:
                last[0] = step
                print(f"{code}: {pct:.0%}", file=sys.stderr)

        store.fetch(code, show)
        print(f"{code}: ready in {store.folder()}")
