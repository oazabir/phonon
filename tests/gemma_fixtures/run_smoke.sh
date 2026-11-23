#!/usr/bin/env bash
# Run the synthetic fixtures (make_synthetic.sh) through the real engine's Gemma path, one span
# per chunk, and print one line of counts per language (README.md says what each number means).
#
#   PHONON_DATA_ROOT=<scratch root> tests/gemma_fixtures/run_smoke.sh <out-dir> [gemma_gate.py options]
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <out-dir> [options]" >&2
  exit 1
fi
HERE=$(cd "$(dirname "$0")" && pwd)
REPORT="$HERE/../../scripts/gemma_gate_report.sh"
OUT=$1
shift
for code in es hi ar zh ja bn guard; do
  [ -f "$OUT/$code/metadata.json" ] || { echo "$code: not generated (no voice?)"; continue; }
  if [ "$code" = guard ]; then
    language=bn
    ref="$HERE/guard_en.txt"
  else
    language=$code
    ref="$HERE/$code.txt"
  fi
  json="$OUT/$code.report.json"
  if [ "$code" = guard ]; then
    "$REPORT" "$OUT/$code" --mode chunks --track system --language "$language" "$@" > "$json" || true
  else
    "$REPORT" "$OUT/$code" "$ref" --mode chunks --track system --language "$language" "$@" > "$json" || true
  fi
  python3 -I - "$json" "$code" "$ref" <<'PY'
import json, sys
path, code, ref = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(path))
share = next((v for k, v in d.items() if k.startswith("script_share_")), None)
line = (f"{code}: {d.get('spans')} spans, {d.get('clips_sent')} clips sent, {d.get('quiet_spans')} quiet, "
        f"script share {share}%, {d.get('clips_under_50pct_script')} chunks under 50% script, "
        f"retried {d.get('retried_clips')} {d.get('retry_reasons')}, suspect {d.get('suspect_sentences')}, "
        f"wall {d.get('wall_seconds')} s for {d.get('audio_seconds')} s")
if code != "guard":
    line += f", error rate {d.get('error_rate')}% ({d.get('error_rate_unit')}, {d.get('error_rate_edits')}/{d.get('error_rate_reference_units')})"
if d.get("errors"):
    line += f", errors {d['errors']}"
print(line)
PY
done
