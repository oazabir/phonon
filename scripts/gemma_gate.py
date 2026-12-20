# ruff: noqa  (dev tool kept as-is; upstream CI lints scripts/ but never saw it)
"""Drive the real Phonon engine's Gemma path and print counts and timings only.

Run through scripts/gemma_gate_report.sh (meeting report) or scripts/gemma_latency_check.sh
(dictation latency); standard library only, `python3 -I`. Nothing here prints what was said:
the transcript goes to a file only with --write-transcript (never inside the repository).

The engine is `phonon engine` (target/release/phonon by default) with PHONON_DATA_DIR set to a
scratch data root whose runtime/ and models/ already hold the pinned llama.cpp and Gemma files
(no `gemma_fetch` is ever sent), so nothing is written into the user's Application Support.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
import unicodedata
import wave

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# MeetingSpanPlanner (macos/Sources/MeetingTranscript.swift), the same numbers.
TARGET_SECONDS = 60.0
MAX_SECONDS = 75.0
CUT_TOUCH_SECONDS = 1.0
MIN_ADVANCE_SECONDS = 5.0
RESTART_PAD_SECONDS = 0.15

# Letters counted as "the language's script" for the share (the script guard's view).
SCRIPTS = {
    "bn": [(0x0980, 0x09FF)],
    "hi": [(0x0900, 0x097F)],
    "ar": [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "zh": [(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF)],
    "ja": [(0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x31F0, 0x31FF)],
    "es": [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)],
    "en": [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)],
}
CHARACTER_LANGUAGES = {"zh", "ja", "th"}


def swift_round(x: float) -> int:
    """Swift's `.rounded()`: half away from zero."""
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))


# ---------------------------------------------------------------- meeting metadata and planner


def load_meeting(folder: str) -> dict:
    with open(os.path.join(folder, "metadata.json"), encoding="utf-8") as handle:
        return json.load(handle)


def track_chunks(meta: dict, track: str) -> list[dict]:
    rows = meta.get("mic_chunks" if track == "mic" else "system_chunks") or []
    return sorted((c for c in rows if c.get("sample_count", 0) > 0), key=lambda c: c["start_sample"])


# DictationFilter.leadSeconds / trailSeconds (macos/Sources/MeetingTranscript.swift)
DICTATION_LEAD_SECONDS = 0.1
DICTATION_TRAIL_SECONDS = 0.1


def mic_seconds(meta: dict, host_ns: int) -> float | None:
    """MeetingMetadata.micSeconds(hostNs:): host time as mic-track seconds, by the last anchor
    (a chunk's first sample or a clock re-anchor) at or before it; the first anchor for a time
    before all of them; from the first sample's host time when no chunk is timed."""
    rate = float(max(1, int(meta.get("sample_rate", 48000))))
    chunks = meta.get("mic_chunks") or []
    anchors = [(c["start_sample"], c["start_host_ns"]) for c in chunks if c.get("start_host_ns") is not None]
    jumps = list(meta.get("mic_discontinuities") or [])
    for c in chunks:
        jumps += c.get("discontinuities") or []
    anchors += [(j["sample"], j["host_ns"]) for j in jumps]
    anchors.sort(key=lambda a: a[0])
    before = [a for a in anchors if a[1] <= host_ns]
    anchor = before[-1] if before else (anchors[0] if anchors else None)
    if anchor is None:
        first = meta.get("mic_first_sample_host_ns")
        if first is None:
            return None
        return (float(host_ns) - float(first)) / 1e9
    return anchor[0] / rate + (float(host_ns) - float(anchor[1])) / 1e9


def dictation_windows(meta: dict) -> list[tuple[float, float]]:
    """MeetingMetadata.dictationWindows(): the dictations as mic-track seconds."""
    out = []
    for d in meta.get("dictations") or []:
        start_ns, end_ns = d.get("start_host_ns"), d.get("end_host_ns")
        if start_ns is None or end_ns is None or end_ns < start_ns:
            continue
        start, end = mic_seconds(meta, start_ns), mic_seconds(meta, end_ns)
        if start is None or end is None:
            continue
        out.append((start, max(start, end)))
    return out


def mute_ranges(meta: dict, track: str) -> list[dict]:
    """MeetingMetadata.dictationSampleRanges() for the mic track (the call track has none):
    each dictation widened by the word filter's lead and trail, clamped at 0, merged where they
    touch, exact integers (fixtures/meeting_dictation_ranges.json checks both)."""
    if track != "mic":
        return []
    rate = float(max(1, int(meta.get("sample_rate", 48000))))
    ranges = []
    for low, high in dictation_windows(meta):
        start = max(0, swift_round((low - DICTATION_LEAD_SECONDS) * rate))
        end = swift_round((high + DICTATION_TRAIL_SECONDS) * rate)
        if end > start:
            ranges.append((start, end))
    merged: list[list[int]] = []
    for start, end in sorted(ranges, key=lambda r: r[0]):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [{"start_sample": start, "end_sample": end} for start, end in merged]


def next_span(chunks: list[dict], cursor: int, rate: int):
    """MeetingSpanPlanner.next: (start, end, covering chunks, reaches_run_end) or None."""
    first = next((i for i, c in enumerate(chunks) if c["start_sample"] + c["sample_count"] > cursor), None)
    if first is None:
        return None
    start = max(cursor, chunks[first]["start_sample"])
    run_end = chunks[first]["start_sample"] + chunks[first]["sample_count"]
    last = first
    max_samples = int(MAX_SECONDS * max(1, rate))
    while last + 1 < len(chunks) and chunks[last + 1]["start_sample"] == run_end and run_end - start <= max_samples:
        last += 1
        run_end = chunks[last]["start_sample"] + chunks[last]["sample_count"]
    reaches = run_end - start <= max_samples
    end = run_end if reaches else start + swift_round(TARGET_SECONDS * max(1, rate))
    covering = [c for c in chunks[first : last + 1] if c["start_sample"] < end and c["start_sample"] + c["sample_count"] > start]
    return start, end, covering, reaches


def advance(start: int, end: int, reaches: bool, sentences: list[dict], rate: int, give_back: bool = True):
    """MeetingSpanPlanner.advance: (kept sentences in track seconds, next cursor, gave_back)."""
    span_start = start / rate
    duration = (end - start) / rate
    ordered = sorted(sentences, key=lambda s: s["start"])
    shifted = lambda rows: [dict(s, start=s["start"] + span_start, end=s["end"] + span_start) for s in rows]
    if give_back and not reaches and ordered:
        last = ordered[-1]
        if last["end"] >= duration - CUT_TOUCH_SECONDS and last["start"] >= MIN_ADVANCE_SECONDS:
            restart = max(0.0, last["start"] - RESTART_PAD_SECONDS)
            return shifted(ordered[:-1]), start + swift_round(restart * rate), True
    return shifted(ordered), end, False


# ---------------------------------------------------------------- text measures


def letters(text: str) -> list[str]:
    """Letters and the marks written on them (Unicode L* and M*): a Bengali vowel sign counts, as
    in the engine's script guard, which counts every character of a script block."""
    return [c for c in text if unicodedata.category(c)[0] in "LM"]


def script_share(text: str, language: str) -> float | None:
    ranges = SCRIPTS.get(language)
    found = letters(text)
    if not ranges or not found:
        return None
    inside = sum(1 for c in found if any(lo <= ord(c) <= hi for lo, hi in ranges))
    return inside / len(found)


def normalise_for_wer(text: str) -> str:
    """NFC, punctuation (Unicode P*) and symbols (S*) to spaces, casefold."""
    text = unicodedata.normalize("NFC", text)
    out = []
    for ch in text:
        category = unicodedata.category(ch)
        out.append(" " if category[0] in "PS" else ch)
    return "".join(out).casefold()


def levenshtein(a: list[str], b: list[str]) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def error_units(text: str, characters: bool) -> list[str]:
    norm = normalise_for_wer(text)
    if characters:
        return [c for c in norm if not c.isspace()]
    return norm.split()


def error_rate(references: list[str], hypotheses: list[str], characters: bool) -> tuple[int, int]:
    """(edits, reference units) summed over pairs: word (or character) error rate = edits / units."""
    edits = units = 0
    for ref, hyp in zip(references, hypotheses):
        r = error_units(ref, characters)
        h = error_units(hyp, characters)
        edits += levenshtein(r, h)
        units += len(r)
    return edits, units


# ---------------------------------------------------------------- the engine


class Engine:
    """`phonon engine` as a child: JSON lines in, events (with arrival times) out, its process
    tree sampled with `ps` once a second for resident memory."""

    def __init__(self, binary: str, data_root: str, log_path: str, memory_gate: bool = True):
        env = dict(os.environ)
        env["PHONON_DATA_DIR"] = data_root
        env["HF_HUB_OFFLINE"] = "1"
        if not memory_gate:
            env["PHONON_GEMMA_MEMORY_GATE"] = "off"
        self.log_path = log_path
        self.log = open(log_path, "wb")
        self.started = time.monotonic()
        self.proc = subprocess.Popen(
            [binary, "engine"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env, cwd=REPO
        )
        self.events: queue.Queue = queue.Queue()
        self.peaks: dict[str, int] = {}
        self.server_pids: set[int] = set()
        self.samples = 0
        self._stop = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._sample, daemon=True).start()

    def _read(self):
        for raw in self.proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            self.events.put((time.monotonic(), event))
        self.events.put((time.monotonic(), {"type": "__eof__"}))

    def tree(self) -> list[tuple[int, int, int, str]]:
        """(pid, ppid, rss KB, command) of the engine and its descendants."""
        out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss=,command="], capture_output=True, text=True).stdout
        rows = []
        for line in out.splitlines():
            parts = line.split(None, 3)
            if len(parts) == 4:
                rows.append((int(parts[0]), int(parts[1]), int(parts[2]), parts[3]))
        mine = {self.proc.pid}
        changed = True
        while changed:
            changed = False
            for pid, ppid, _, _ in rows:
                if ppid in mine and pid not in mine:
                    mine.add(pid)
                    changed = True
        return [row for row in rows if row[0] in mine]

    def server_rows(self):
        return [row for row in self.tree() if "llama-server" in row[3]]

    def _sample(self):
        while not self._stop.is_set():
            try:
                rows = self.tree()
            except Exception:
                rows = []
            totals = {"engine": 0, "llama-server": 0, "sidecars": 0}
            for pid, _, rss, command in rows:
                if pid == self.proc.pid:
                    totals["engine"] += rss
                elif "llama-server" in command:
                    totals["llama-server"] += rss
                    self.server_pids.add(pid)
                else:
                    totals["sidecars"] += rss
            for key, value in totals.items():
                self.peaks[key] = max(self.peaks.get(key, 0), value)
            self.samples += 1
            self._stop.wait(1.0)

    def send(self, command: dict):
        self.proc.stdin.write((json.dumps(command, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def wait(self, predicate, timeout: float, on_event=None):
        """The first event `predicate` accepts (with its time), or None at the timeout."""
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            try:
                at, event = self.events.get(timeout=min(left, 0.5))
            except queue.Empty:
                continue
            if on_event:
                on_event(at, event)
            if event.get("type") == "__eof__":
                return None
            if predicate(event):
                return at, event

    def close(self):
        try:
            self.send({"cmd": "shutdown"})
        except Exception:
            pass
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self._stop.set()
        self.log.close()


def gemma_lines(log_path: str) -> list[str]:
    """The engine's own Gemma log lines (ids, counts and timings only)."""
    try:
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            return [line.rstrip("\n") for line in handle if "gemma:" in line]
    except OSError:
        return []


def text_leaks(path: str, words: set[str]) -> dict:
    """Lines of a log with Bengali letters, with the ASR prompt, or with a transcript word."""
    counts = {"lines": 0, "bengali_letter_lines": 0, "prompt_lines": 0, "transcript_word_lines": 0}
    try:
        handle = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return counts
    with handle:
        for line in handle:
            counts["lines"] += 1
            if any(0x0980 <= ord(c) <= 0x09FF for c in line):
                counts["bengali_letter_lines"] += 1
            if "Transcribe the following" in line or "Output only the transcript" in line:
                counts["prompt_lines"] += 1
            if words and any(word in line for word in words):
                counts["transcript_word_lines"] += 1
    return counts


def leak_words(texts: list[str]) -> set[str]:
    """Distinctive transcript words to look for in logs: non-ASCII words of 4 or more letters."""
    words = set()
    for text in texts:
        for word in normalise_for_wer(text).split():
            if len(word) >= 4 and not word.isascii():
                words.add(word)
    return words


# ---------------------------------------------------------------- the meeting report


def run_spans(engine: Engine, folder: str, meta: dict, track: str, language: str, give_back: bool, stats: dict,
              timeout: float, windows: list[tuple[int, int]] | None = None):
    """Transcribe one track as the bar does (or the given sample windows, one span each)."""
    rate = int(meta.get("sample_rate", 48000))
    chunks = track_chunks(meta, track)
    mute = mute_ranges(meta, track)
    kept_all: list[dict] = []
    cursor = 0
    index = 0
    per_window = []

    def plan():
        nonlocal index
        if windows is not None:
            if index >= len(windows):
                return None
            start, end = windows[index]
            covering = [c for c in chunks if c["start_sample"] < end and c["start_sample"] + c["sample_count"] > start]
            return start, end, covering, True
        return next_span(chunks, cursor, rate)

    while True:
        planned = plan()
        if planned is None:
            break
        start, end, covering, reaches = planned
        if windows is None and not covering:
            break
        span_id = f"gate:{track}:{start}:{index}"
        command = {
            "cmd": "meeting_span",
            "id": span_id,
            "chunks": [{"path": os.path.join(folder, track, c["file"]), "start_sample": c["start_sample"]} for c in covering],
            "start_sample": start,
            "end_sample": end,
            "engine": "gemma",
            "language": language,
            "mute": mute,
        }
        sent = time.monotonic()
        stats.setdefault("first_send", sent)
        engine.send(command)
        got = engine.wait(lambda e: e.get("type") == "meeting_span" and e.get("id") == span_id, timeout,
                          on_event=stats["on_event"])
        if got is None:
            stats["timeouts"] += 1
            stats["errors"].append(f"span {index} of {track}: no answer in {timeout:.0f} s")
            break
        at, body = got
        stats["last_answer"] = at
        stats["spans"] += 1
        if stats["spans"] == 1:
            stats["first_answer_s"] = at - sent
        if "error" in body:
            stats["errors"].append(f"span {index} of {track}: {body['error']}")
            index += 1
            if windows is None:
                cursor = end
            continue
        sentences = body.get("sentences") or []
        stats["audio_seconds"] += float(body.get("audio_seconds") or 0)
        stats["model_seconds"] += float(body.get("seconds") or 0)
        stats["clips"] += int(body.get("clips") or 0)
        stats["retried"] += int(body.get("retried") or 0)
        for reason, n in (body.get("retry_reasons") or {}).items():
            stats["retry_reasons"][reason] = stats["retry_reasons"].get(reason, 0) + int(n)
        if body.get("quiet"):
            stats["quiet_spans"] += 1
        if not sentences:
            stats["empty_spans"] += 1
        if windows is not None:
            per_window.append(" ".join(s.get("text", "") for s in sentences))
            kept, cursor_next, gave = [dict(s, start=s["start"] + start / rate, end=s["end"] + start / rate) for s in sentences], end, False
        else:
            kept, cursor_next, gave = advance(start, end, reaches, sentences, rate, give_back)
        if gave:
            stats["give_backs"] += 1
            stats["given_back_seconds"] += (end - cursor_next) / rate
        stats["sentences_returned"] += len(sentences)
        kept_all.extend(dict(s, track=track) for s in kept)
        index += 1
        cursor = cursor_next
        if windows is None and cursor >= (chunks[-1]["start_sample"] + chunks[-1]["sample_count"] if chunks else 0):
            break
    return kept_all, per_window


def new_stats(on_event) -> dict:
    return {
        "spans": 0, "audio_seconds": 0.0, "model_seconds": 0.0, "clips": 0, "retried": 0, "retry_reasons": {},
        "quiet_spans": 0, "empty_spans": 0, "give_backs": 0, "given_back_seconds": 0.0, "sentences_returned": 0,
        "errors": [], "timeouts": 0, "on_event": on_event,
    }


def summary(stats: dict, kept: list[dict], language: str) -> dict:
    text = "\n".join(s.get("text", "") for s in kept)
    share = script_share(text, language)
    wall = stats["last_answer"] - stats["first_send"] if "first_send" in stats and "last_answer" in stats else 0.0
    return {
        "spans": stats["spans"],
        "audio_seconds": round(stats["audio_seconds"], 1),
        "wall_seconds": round(wall, 1),
        "model_seconds": round(stats["model_seconds"], 1),
        "real_time_factor": round(wall / stats["audio_seconds"], 3) if stats["audio_seconds"] else None,
        "clips_sent": stats["clips"],
        "retried_clips": stats["retried"],
        "retry_reasons": stats["retry_reasons"],
        "quiet_spans": stats["quiet_spans"],
        "empty_spans": stats["empty_spans"],
        "sentences_kept": len(kept),
        "sentences_returned": stats["sentences_returned"],
        "suspect_sentences": sum(1 for s in kept if s.get("suspect")),
        "characters": sum(len(s.get("text", "")) for s in kept),
        "letters": len(letters(text)),
        f"script_share_{language}": round(100 * share, 1) if share is not None else None,
        "give_backs": stats["give_backs"],
        "given_back_seconds": round(stats["given_back_seconds"], 1),
        "errors": stats["errors"],
    }


def parse_reference(path: str, ids: list[str]) -> list[tuple[str, str]]:
    """Lines `k07<TAB>text`, or plain lines taken in the order of `ids`."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        lines = [line.rstrip("\n") for line in handle if line.strip()]
    for number, line in enumerate(lines):
        match = re.match(r"^([kc]\d+)\t(.*)$", line)
        if match:
            rows.append((match.group(1), match.group(2)))
        elif number < len(ids):
            rows.append((ids[number], line))
        else:
            raise SystemExit(f"reference line {number + 1} has no clip id and --clip-ids has only {len(ids)}")
    return rows


def inside_repo(path: str) -> bool:
    real = os.path.realpath(path)
    return real == REPO or real.startswith(REPO + os.sep)


def report(args) -> int:
    folder = os.path.abspath(args.meeting)
    meta = load_meeting(folder)
    rate = int(meta.get("sample_rate", 48000))
    for path in (args.write_transcript, args.engine_log):
        if path and inside_repo(path):
            raise SystemExit(f"refusing to write {path}: inside the repository")
    engine_log = args.engine_log or os.path.join(args.data_root, "logs", "engine-stderr.log")
    os.makedirs(os.path.dirname(engine_log), exist_ok=True)

    gemma_events: list[tuple[float, str, str]] = []

    memory_seen: list[dict] = []

    def on_event(at, event):
        if event.get("type") == "gemma":
            gemma_events.append((at, event.get("state", ""), event.get("msg", "")))
            if isinstance(event.get("memory"), dict):
                memory_seen.append(dict(event["memory"], at=round(at - started, 1)))

    started = time.monotonic()
    engine = Engine(args.engine, args.data_root, engine_log, memory_gate=not args.no_memory_gate)
    out: dict = {"language": args.language, "meeting_sample_rate": rate}
    words: set[str] = set()
    try:
        engine.send({"cmd": "gemma_status"})
        status = engine.wait(lambda e: e.get("type") == "gemma", 30, on_event=on_event)
        out["gemma_state_at_start"] = status[1].get("state") if status else "no answer"
        if status is None or status[1].get("state") not in ("ready", "loading"):
            out["errors"] = ["the Gemma files are not ready under the data root (no download is ever started)"]
            print(json.dumps(out, indent=1, ensure_ascii=True))
            return 2
        if args.wait_ready:
            got = engine.wait(lambda e: e.get("type") == "ready", args.ready_timeout, on_event=on_event)
            out["engine_ready_seconds"] = round(got[0] - started, 1) if got else None
        tracks = ["mic", "system"] if args.track == "both" else [args.track]
        ids: list[str] = []
        windows = None
        if args.mode == "chunks":
            # one span per system chunk (the synthetic fixtures: one sentence per chunk)
            chunks = track_chunks(meta, "system")
            ids = [f"c{n:02d}" for n in range(len(chunks))]
            windows = [(c["start_sample"], c["start_sample"] + c["sample_count"]) for c in chunks]
            tracks = ["system"]
        elif args.mode == "clips" or args.reference:
            if args.clip_ids:
                ids = [x.strip() for x in args.clip_ids.split(",") if x.strip()]
            reference = parse_reference(args.reference, ids) if args.reference else None
            if reference:
                ids = [clip for clip, _ in reference]
            if not ids:
                chunks = track_chunks(meta, "system")
                total = (chunks[-1]["start_sample"] + chunks[-1]["sample_count"]) / rate if chunks else 0
                ids = [f"k{n:02d}" for n in range(int(math.ceil(total / 10)))]
            windows = [(int(clip[1:]) * 10 * rate, (int(clip[1:]) * 10 + 10) * rate) for clip in ids]
            tracks = ["system"]
        stats = new_stats(on_event)
        kept_all: list[dict] = []
        per_track = {}
        clip_texts: list[str] = []
        for track in tracks:
            before = len(kept_all)
            track_stats = new_stats(on_event)
            kept, per_window = run_spans(engine, folder, meta, track, args.language, args.give_back, track_stats,
                                         args.span_timeout, windows)
            clip_texts += per_window
            kept_all += kept
            per_track[track] = summary(track_stats, kept, args.language)
            for key in ("spans", "audio_seconds", "model_seconds", "clips", "retried", "quiet_spans", "empty_spans",
                        "give_backs", "given_back_seconds", "sentences_returned", "timeouts"):
                stats[key] += track_stats[key]
            for reason, n in track_stats["retry_reasons"].items():
                stats["retry_reasons"][reason] = stats["retry_reasons"].get(reason, 0) + n
            stats["errors"] += track_stats["errors"]
            if "first_send" in track_stats:
                stats.setdefault("first_send", track_stats["first_send"])
                stats["last_answer"] = track_stats.get("last_answer", track_stats["first_send"])
            if "first_answer_s" in track_stats and "first_answer_s" not in stats:
                stats["first_answer_s"] = track_stats["first_answer_s"]
            assert len(kept_all) >= before
        out.update(summary(stats, kept_all, args.language))
        out["tracks"] = per_track
        out["first_span_answer_seconds"] = round(stats.get("first_answer_s", 0), 1)
        loads = [at for at, state, _ in gemma_events if state == "loading"]
        readies = [at for at, state, _ in gemma_events if state == "ready" and loads and at > loads[0]]
        out["model_load_seconds"] = round(readies[0] - loads[0], 1) if loads and readies else None
        if windows is not None:
            lengths = [len(t) for t in clip_texts]
            out["clip_characters_max"] = max(lengths) if lengths else 0
            # the loop cap is 12 tokens a second: 120 for a 10 s clip, about 480 characters
            out["clip_characters_over_480"] = sum(1 for n in lengths if n > 480)
            out["clip_ids"] = ",".join(ids)
            shares = [script_share(t, args.language) for t in clip_texts]
            out["clips_under_90pct_script"] = sum(1 for s in shares if s is not None and s < 0.9)
            out["clips_under_50pct_script"] = sum(1 for s in shares if s is not None and s < 0.5)
            out["clips_without_letters"] = sum(1 for s in shares if s is None)
        if args.reference:
            refs = [text for _, text in parse_reference(args.reference, ids)]
            characters = args.language in CHARACTER_LANGUAGES
            edits, units = error_rate(refs, clip_texts, characters)
            out["error_rate_unit"] = "characters" if characters else "words"
            out["error_rate_edits"] = edits
            out["error_rate_reference_units"] = units
            out["error_rate"] = round(100 * edits / units, 1) if units else None
        out["peak_rss_mb"] = {k: round(v / 1024) for k, v in engine.peaks.items()}
        out["rss_samples"] = engine.samples
        # the engine's memory gate as its `gemma` status reported it (counts only)
        if memory_seen:
            reasons: dict = {}
            for m in memory_seen:
                key = m.get("reason") or "ok"
                reasons[key] = reasons.get(key, 0) + 1
            out["memory_gate"] = {"reports": len(memory_seen), "by_reason": reasons,
                                  "first": memory_seen[0], "last": memory_seen[-1]}
        server_pids = set(engine.server_pids)
        if args.release_check:
            engine.send({"cmd": "gemma_release"})
            t0 = time.monotonic()
            while time.monotonic() - t0 < 30 and engine.server_rows():
                time.sleep(0.2)
            out["release_server_gone_seconds"] = None if engine.server_rows() else round(time.monotonic() - t0, 1)
            out["release_pids_alive"] = sum(1 for pid in server_pids if pid_alive(pid))
        if args.idle_wait:
            t0 = time.monotonic()
            while time.monotonic() - t0 < args.idle_wait and engine.server_rows():
                time.sleep(1)
            out["idle_stop_server_gone_seconds"] = None if engine.server_rows() else round(time.monotonic() - t0, 1)
            out["idle_stop_pids_alive"] = sum(1 for pid in server_pids if pid_alive(pid))
        if args.write_transcript:
            with open(args.write_transcript, "w", encoding="utf-8") as handle:
                json.dump({"sentences": kept_all, "clips": dict(zip(ids, clip_texts)) if windows else None},
                          handle, ensure_ascii=False, indent=1)
        words = leak_words([s.get("text", "") for s in kept_all] + clip_texts)
        server_log = os.path.join(args.data_root, "logs", "gemma-server.log")
        out["server_log_check"] = text_leaks(server_log, words)
        out["engine_log_gemma_lines"] = len(gemma_lines(engine_log))
    finally:
        engine.close()
    out["engine_log_check"] = text_leaks(engine_log, words)
    out["server_pids_alive_after_shutdown"] = sum(1 for pid in engine.server_pids if pid_alive(pid))
    print(json.dumps(out, indent=1, ensure_ascii=True))
    return 0 if not out.get("errors") else 1


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


# ---------------------------------------------------------------- the dictation latency check


def latency(args) -> int:
    """`prewarm` (key down), a pause as long as the clip, `transcribe` (key up), its text to
    `polish`: key-up-to-corrected-text in the engine, N times; with --meeting, the same while a
    Gemma meeting job runs. Medians only."""
    if inside_repo(args.data_root):
        raise SystemExit("the data root must be outside the repository")
    engine_log = args.engine_log or os.path.join(args.data_root, "logs", "engine-latency-stderr.log")
    os.makedirs(os.path.dirname(engine_log), exist_ok=True)
    engine = Engine(args.engine, args.data_root, engine_log, memory_gate=not args.no_memory_gate)
    out: dict = {"dictations": args.n}
    wav = os.path.abspath(args.wav)
    with wave.open(wav) as handle:
        clip_seconds = handle.getnframes() / handle.getframerate()
    gemma_job = {"spans": 0, "running": False}

    def on_event(at, event):
        if event.get("type") == "meeting_span":
            gemma_job["spans"] += 1
            gemma_job["last"] = event.get("id")
            if feeder:
                feeder()

    feeder = None
    try:
        got = engine.wait(lambda e: e.get("type") == "ready", args.ready_timeout)
        out["engine_ready_seconds"] = round(got[0] - engine.started, 1) if got else None
        if got is None:
            out["error"] = "the engine never became ready"
            print(json.dumps(out, indent=1))
            return 2

        def one(n: int) -> float | None:
            work = os.path.join(args.data_root, "dictations", f"d{n:03d}")
            os.makedirs(work, exist_ok=True)
            path = os.path.join(work, "audio.wav")
            if not os.path.exists(path):
                os.link(wav, path) if os.stat(wav).st_dev == os.stat(work).st_dev else subprocess.run(["cp", wav, path])
            did = f"lat-{n}-{time.time_ns()}"
            engine.send({"cmd": "prewarm"})
            time.sleep(clip_seconds)
            t0 = time.monotonic()
            engine.send({"cmd": "transcribe", "path": path, "id": did, "source": "terminal"})
            asr = engine.wait(lambda e: e.get("type") in ("result", "error") and e.get("id") == did, 60, on_event)
            if asr is None or asr[1].get("type") == "error":
                return None
            pid = did + "-p"
            engine.send({"cmd": "polish", "text": asr[1].get("text", ""), "id": pid})
            pol = engine.wait(lambda e: e.get("type") in ("result", "error") and e.get("id") == pid, 60, on_event)
            if pol is None or pol[1].get("type") == "error":
                return None
            return (pol[0] - t0) * 1000

        def series(label: str) -> list[float]:
            values = []
            began = time.time()
            for n in range(args.n):
                value = one(n)
                if value is not None:
                    values.append(value)
                time.sleep(args.gap)
            out[label] = {
                "ok": len(values),
                "median_ms": round(statistics.median(values), 1) if values else None,
                "p90_ms": round(sorted(values)[int(0.9 * (len(values) - 1))], 1) if values else None,
                "wall_clock": [round(began, 1), round(time.time(), 1)],
            }
            return values

        for _ in range(3):  # warm-up, not counted
            one(999)
        series("idle")
        if args.meeting and args.resident:
            # the server loaded and answering nothing: one 10 s span, then dictations
            folder = os.path.abspath(args.meeting)
            meta = load_meeting(folder)
            rate = int(meta.get("sample_rate", 48000))
            chunks = track_chunks(meta, "system")
            covering = [c for c in chunks if c["start_sample"] < 10 * rate]
            engine.send({
                "cmd": "meeting_span", "id": "resident", "engine": "gemma", "language": args.language,
                "chunks": [{"path": os.path.join(folder, "system", c["file"]), "start_sample": c["start_sample"]} for c in covering],
                "start_sample": 0, "end_sample": 10 * rate, "mute": [],
            })
            engine.wait(lambda e: e.get("type") == "meeting_span" and e.get("id") == "resident", args.ready_timeout)
            time.sleep(3)
            series("gemma_resident_idle")
            out["resident_server_running"] = bool(engine.server_rows())
        if args.meeting:
            folder = os.path.abspath(args.meeting)
            meta = load_meeting(folder)
            rate = int(meta.get("sample_rate", 48000))
            chunks = track_chunks(meta, "system")
            starts = list(range(0, chunks[-1]["start_sample"] + chunks[-1]["sample_count"], 60 * rate))
            pending = {"i": 0}

            def feed():
                # keep exactly one Gemma span queued or running, as the bar does
                i = pending["i"]
                start = starts[i % len(starts)]
                end = min(start + 60 * rate, chunks[-1]["start_sample"] + chunks[-1]["sample_count"])
                covering = [c for c in chunks if c["start_sample"] < end and c["start_sample"] + c["sample_count"] > start]
                engine.send({
                    "cmd": "meeting_span", "id": f"busy:{i}", "engine": "gemma", "language": args.language,
                    "chunks": [{"path": os.path.join(folder, "system", c["file"]), "start_sample": c["start_sample"]} for c in covering],
                    "start_sample": start, "end_sample": end, "mute": [],
                })
                pending["i"] += 1

            feeder = feed
            feed()
            # let the server load and the first span start before dictating
            engine.wait(lambda e: e.get("type") == "gemma" and e.get("state") == "ready", args.ready_timeout, on_event)
            time.sleep(3)
            series("gemma_busy")
            feeder = None
            out["gemma_spans_answered_during"] = gemma_job["spans"]
            if out["idle"]["median_ms"] is not None and out["gemma_busy"]["median_ms"] is not None:
                out["median_delta_ms"] = round(out["gemma_busy"]["median_ms"] - out["idle"]["median_ms"], 1)
        out["peak_rss_mb"] = {k: round(v / 1024) for k, v in engine.peaks.items()}
    finally:
        engine.close()
    print(json.dumps(out, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--engine", default=os.path.join(REPO, "target", "release", "phonon"))
        p.add_argument("--data-root", default=os.environ.get("PHONON_DATA_DIR"), required=not os.environ.get("PHONON_DATA_DIR"))
        p.add_argument("--engine-log", default=None, help="the engine's stderr (default: <data-root>/logs/)")
        p.add_argument("--no-memory-gate", action="store_true", help="PHONON_GEMMA_MEMORY_GATE=off for this engine")
        p.add_argument("--ready-timeout", type=float, default=600)
        p.add_argument("--language", default="bn")

    r = sub.add_parser("report")
    common(r)
    r.add_argument("meeting")
    r.add_argument("reference", nargs="?")
    r.add_argument("--track", choices=["system", "mic", "both"], default="both")
    r.add_argument("--mode", choices=["spans", "clips", "chunks"], default="spans",
                   help="spans: as the bar plans them; clips: 10 s windows k00, k01, ...; chunks: one span per chunk")
    r.add_argument("--clip-ids", default="")
    r.add_argument("--give-back", action="store_true",
                   help="re-send a span's last sentence as Parakeet spans do (the bar no longer does for Gemma)")
    r.add_argument("--no-give-back", action="store_true", help="the default; kept for old command lines")
    r.add_argument("--wait-ready", action="store_true", help="wait for the engine's `ready` before the first span")
    r.add_argument("--span-timeout", type=float, default=2400)
    r.add_argument("--release-check", action="store_true")
    r.add_argument("--idle-wait", type=float, default=0, help="seconds to wait for the 5-minute idle stop")
    r.add_argument("--write-transcript", default=None)

    lat = sub.add_parser("latency")
    common(lat)
    lat.add_argument("wav")
    lat.add_argument("--meeting", default=None)
    lat.add_argument("-n", type=int, default=30)
    lat.add_argument("--gap", type=float, default=0.5)
    lat.add_argument("--resident", action="store_true",
                     help="also time dictations with the Gemma server loaded but idle")

    args = parser.parse_args()
    if args.data_root and inside_repo(args.data_root):
        raise SystemExit("the data root must be outside the repository")
    return report(args) if args.command == "report" else latency(args)


if __name__ == "__main__":
    sys.exit(main())
