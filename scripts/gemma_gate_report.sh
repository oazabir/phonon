#!/usr/bin/env bash
# Run a recorded meeting through the real engine's Gemma path and print counts and timings only.
#
#   PHONON_DATA_ROOT=<scratch root> scripts/gemma_gate_report.sh <meeting-folder> [reference.txt] [options]
#
# <scratch root> is a data root outside the repository whose runtime/llama-b12132-macos-arm64/ and
# models/gemma-4-e2b-it-q4_0/ already hold the pinned llama.cpp and Gemma files (symlinks are
# fine): nothing is downloaded and nothing is written under ~/Library/Application Support/Phonon.
# The engine is target/release/phonon (cargo build --release -p phonon-cli) unless --engine.
#
# Prints JSON: audio and wall seconds, real-time factor, script share (Bengali letters over all
# letters for bn), suspect sentences, empty and quiet spans, clips retried by guard reason, peak
# resident memory of llama-server, the engine and its sidecars (ps, every second), the model load
# time, and checks that the server log holds no transcript text. With reference.txt (one corrected
# 10-second clip per line, `k07<TAB>text`, or plain lines in the order of --clip-ids), the word error
# rate of those clips (character error rate for zh/ja): NFC, punctuation and symbols removed,
# casefolded, whitespace-split words, Levenshtein over words, edits / reference words.
#
# Options (scripts/gemma_gate.py report --help): --language bn, --track both|system|mic,
# --mode spans|clips|chunks, --clip-ids k03,k07, --give-back, --wait-ready, --release-check,
# --idle-wait 330, --no-memory-gate, --write-transcript <path outside the repo>.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
exec python3 -I "$HERE/gemma_gate.py" report "$@"
