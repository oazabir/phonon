#!/usr/bin/env bash
# Prove that a llama.cpp release can run Gemma 4 E2B audio transcription.
#
#   scripts/gemma_runtime_check.sh <llama-dir> <gguf-dir> <wav>
#
# <llama-dir> holds llama-server (and its dylibs), <gguf-dir> holds
# gemma-4-E2B-it-Q4_0.gguf and mmproj-gemma-4-E2B-it-Q8_0.gguf, <wav> is a short
# speech clip (about 10 s). Exits 0 and prints "OK <seconds>s <chars> chars" when
# the server starts, /health is ok, a base64 input_audio request returns
# non-empty text, and the text has neither "Thinking Process" nor "<channel|>".
# Exits 1 with the reason otherwise. The transcript itself is never printed.
set -u

if [ "$#" -ne 3 ]; then
  echo "usage: $0 <llama-dir> <gguf-dir> <wav>" >&2
  exit 1
fi

LLAMA_DIR=$1
GGUF_DIR=$2
WAV=$3
PORT=8123
PROMPT="Transcribe the following speech segment in Bengali into Bengali text."

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

SERVER="$LLAMA_DIR/llama-server"
MODEL="$GGUF_DIR/gemma-4-E2B-it-Q4_0.gguf"
MMPROJ="$GGUF_DIR/mmproj-gemma-4-E2B-it-Q8_0.gguf"
[ -x "$SERVER" ] || fail "no executable $SERVER"
[ -f "$MODEL" ] || fail "missing $MODEL"
[ -f "$MMPROJ" ] || fail "missing $MMPROJ"
[ -f "$WAV" ] || fail "missing $WAV"
command -v curl >/dev/null || fail "curl not found"
command -v python3 >/dev/null || fail "python3 not found"

WORK=$(mktemp -d)
LOG="$WORK/server.log"
PID=""
cleanup() {
  if [ -n "$PID" ]; then
    kill "$PID" 2>/dev/null
    wait "$PID" 2>/dev/null
  fi
  rm -rf "$WORK"
}
trap cleanup EXIT INT TERM

# Start the server with the given extra flags; wait up to 120 s for /health.
# Returns 0 when healthy, 1 when the process exits or the wait runs out.
start_server() {
  : >"$LOG"
  "$SERVER" -m "$MODEL" --mmproj "$MMPROJ" -ngl 99 --jinja "$@" \
    --host 127.0.0.1 --port "$PORT" -c 4096 >"$LOG" 2>&1 &
  PID=$!
  i=0
  while [ "$i" -lt 120 ]; do
    if ! kill -0 "$PID" 2>/dev/null; then
      PID=""
      return 1
    fi
    if curl -sf "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"status" *: *"ok"'; then
      return 0
    fi
    sleep 1
    i=$((i + 1))
  done
  return 1
}

if start_server --reasoning off; then
  echo "info: --reasoning off accepted"
else
  if [ -z "$PID" ] && grep -qiE "invalid argument|unknown argument|unrecognized|error: .*reasoning" "$LOG"; then
    echo "info: --reasoning is not supported by this release; relying on chat_template_kwargs enable_thinking=false only"
    start_server || { tail -n 5 "$LOG" | cut -c1-200 >&2; fail "server did not become healthy (without --reasoning)"; }
  else
    tail -n 5 "$LOG" | cut -c1-200 >&2
    fail "server did not become healthy within 120 s"
  fi
fi

# Build the request body from the WAV without echoing it anywhere.
python3 -I - "$WAV" "$PROMPT" >"$WORK/req.json" <<'PY' || fail "could not build the request"
import base64, json, sys
wav, prompt = sys.argv[1], sys.argv[2]
data = base64.b64encode(open(wav, "rb").read()).decode()
body = {
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
        ],
    }],
    "temperature": 0,
    "max_tokens": 400,
    "chat_template_kwargs": {"enable_thinking": False},
}
json.dump(body, sys.stdout)
PY

START=$(python3 -c 'import time; print(time.time())')
HTTP=$(curl -s -o "$WORK/resp.json" -w '%{http_code}' --max-time 300 \
  -H 'Content-Type: application/json' --data-binary @"$WORK/req.json" \
  "http://127.0.0.1:$PORT/v1/chat/completions") || fail "request failed"
END=$(python3 -c 'import time; print(time.time())')
[ "$HTTP" = "200" ] || fail "HTTP $HTTP from /v1/chat/completions"

# Resident memory of the server (KB) while it still holds the model.
RSS_KB=$(ps -o rss= -p "$PID" 2>/dev/null | tr -d ' ')

RESULT=$(python3 -I - "$WORK/resp.json" "$START" "$END" <<'PY'
import json, sys
resp = json.load(open(sys.argv[1]))
secs = float(sys.argv[3]) - float(sys.argv[2])
try:
    text = resp["choices"][0]["message"]["content"] or ""
except (KeyError, IndexError, TypeError):
    print("FAIL no choices[0].message.content in the response")
    sys.exit(0)
text = text.strip()
if not text:
    print("FAIL empty text")
elif "Thinking Process" in text:
    print("FAIL text contains 'Thinking Process'")
elif "<channel|>" in text:
    print("FAIL text contains '<channel|>'")
else:
    print("OK %.1fs %d chars" % (secs, len(text)))
PY
)

case "$RESULT" in
  OK*)
    echo "$RESULT"
    echo "info: resident memory ${RSS_KB:-?} KB"
    exit 0
    ;;
  *)
    fail "${RESULT#FAIL }"
    ;;
esac
