#!/usr/bin/env bash
# Dictation latency in the engine, idle and while a Gemma meeting job runs (spec gate 3).
#
#   PHONON_DATA_ROOT=<scratch root> scripts/gemma_latency_check.sh <speech.wav> [--meeting <folder>] [-n 30]
#
# Each dictation is `prewarm` (key down), a pause as long as the clip, `transcribe` (key up) and
# `polish` of its text: the time from `transcribe` to the corrected text, as the engine sees it.
# This is the engine's share of the app's key-up-to-insert time (`phonon profile e2e`), without the
# app's capture, paste and streaming. Prints medians only. Same data root rules as
# scripts/gemma_gate_report.sh.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
exec python3 -I "$HERE/gemma_gate.py" latency "$@"
