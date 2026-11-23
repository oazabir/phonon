#!/usr/bin/env bash
# Build synthetic one-track "meetings" from the reference texts here with macOS `say`, for the
# Gemma smoke check (README.md). The audio is generated, never committed.
#
#   tests/gemma_fixtures/make_synthetic.sh <out-dir>
#
# For each language with a voice on this Mac, <out-dir>/<code>/ gets metadata.json (16 kHz, one
# system chunk per reference line, a 1 s gap between chunks, an empty mic track) and
# system/NN.wav (16 kHz mono 16-bit, from `say` through `afconvert`). guard/ is English speech
# (guard_en.txt) plus one chunk of digital silence, to be run with a non-Latin language: the
# script guard should retry the English clips and the silent chunk should send nothing.
# A language with no voice is skipped with a note on stderr.
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 <out-dir>" >&2
  exit 1
fi
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$1
# OUT itself (it may not exist yet), resolved: never the repository, inside it, or holding it
REPO=$(cd "$HERE/../.." && pwd -P)
if ! python3 -I -c '
import os, sys
out, repo = (os.path.realpath(p) for p in sys.argv[1:3])
inside = lambda a, b: a == b or a.startswith(b.rstrip("/") + "/")
sys.exit(1 if inside(out, repo) or inside(repo, out) else 0)' "$OUT" "$REPO"; then
  echo "refusing to write audio inside the repository or into a folder that holds it: $OUT" >&2
  exit 1
fi
command -v say >/dev/null || { echo "say not found (macOS only)" >&2; exit 1; }
command -v afconvert >/dev/null || { echo "afconvert not found (macOS only)" >&2; exit 1; }

# code voice reference
LANGS="es:Mónica:es.txt hi:Lekha:hi.txt ar:Majed:ar.txt zh:Tingting:zh.txt ja:Kyoko:ja.txt bn:Piya:bn.txt guard:Samantha:guard_en.txt"
VOICES=$(say -v '?')

for entry in $LANGS; do
  code=${entry%%:*}
  rest=${entry#*:}
  voice=${rest%%:*}
  ref=${rest#*:}
  if ! printf '%s\n' "$VOICES" | grep -q "^$voice "; then
    echo "skip $code: no '$voice' voice on this Mac (say -v '?')" >&2
    continue
  fi
  dir="$OUT/$code"
  rm -rf "$dir"
  mkdir -p "$dir/system" "$dir/mic"
  n=0
  while IFS= read -r line || [ -n "$line" ]; do
    [ -n "$line" ] || continue
    name=$(printf '%02d' "$n")
    say -v "$voice" -o "$dir/system/$name.aiff" -- "$line"
    afconvert -f WAVE -d LEI16@16000 -c 1 "$dir/system/$name.aiff" "$dir/system/$name.wav"
    rm -f "$dir/system/$name.aiff"
    n=$((n + 1))
  done < "$HERE/$ref"
  if [ "$code" = guard ]; then
    # 5 s of digital silence: the clip planner must send nothing for it
    python3 -I -c 'import sys, wave
w = wave.open(sys.argv[1], "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
w.writeframes(b"\0\0" * 16000 * 5); w.close()' "$dir/system/$(printf '%02d' "$n").wav"
  fi
  python3 -I - "$dir" "$code" <<'PY'
import json, os, sys, wave
folder, code = sys.argv[1], sys.argv[2]
chunks, at = [], 0
for index, name in enumerate(sorted(f for f in os.listdir(os.path.join(folder, "system")) if f.endswith(".wav"))):
    with wave.open(os.path.join(folder, "system", name)) as w:
        frames = w.getnframes()
    chunks.append({"index": index, "file": name, "start_sample": at, "sample_count": frames, "start_host_ns": 0})
    at += frames + 16000  # a 1 s gap: each chunk is a run of its own
meta = {
    "schema_version": 2, "id": "synthetic_" + code, "sample_rate": 16000, "chunk_seconds": 5,
    "started_at": "2026-01-01T00:00:00Z", "ended_at": "2026-01-01T00:01:00Z", "end_reason": "synthetic",
    "app_bundle_id": "", "app_name": "synthetic", "window_title": "", "mic_device": "", "system_source": "say",
    "started_host_ns": 0, "mic_first_sample_host_ns": 0, "system_first_sample_host_ns": 0,
    "mic_start_offset_samples": 0, "system_start_offset_samples": 0, "mic_chunks": [], "system_chunks": chunks,
}
with open(os.path.join(folder, "metadata.json"), "w", encoding="utf-8") as handle:
    json.dump(meta, handle, indent=1)
print(f"{code}: {len(chunks)} chunks, {sum(c['sample_count'] for c in chunks) / 16000:.1f} s")
PY
done
