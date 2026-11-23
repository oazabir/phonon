# Gemma fixtures and gate checks

Smoke fixtures and the owner's correction request for the Gemma meeting path (spec
`docs/superpowers/specs/2026-11-17-gemma-meeting-languages-design.md`, section 11). Nothing
here is audio: the audio is generated on the Mac from the texts, and the owner's recorded call
never leaves the Mac.

## What is here

| File | What |
|---|---|
| `es.txt` `hi.txt` `ar.txt` `zh.txt` `ja.txt` `bn.txt` | Ten short sentences each, written for these fixtures (no public dataset: downloading one needs the owner's approval). One line is one clip. |
| `guard_en.txt` | Three English sentences, run with the Bengali setting: the script guard should catch the answers in Latin script and retry them. |
| `make_synthetic.sh <out-dir>` | Speaks every line with macOS `say` (Mónica, Lekha, Majed, Tingting, Kyoko, Piya, Samantha), converts it with `afconvert` to 16 kHz mono 16-bit WAV, and writes one synthetic meeting folder per language: `metadata.json` plus `system/NN.wav`, one chunk per line with a 1 s gap, no mic chunks. `guard/` also gets a 5 s chunk of digital silence. A language whose voice is missing is skipped with a note. `<out-dir>` must be outside the repository. |
| `run_smoke.sh <out-dir>` | Runs each folder through the real engine (`scripts/gemma_gate_report.sh --mode chunks`, one span per chunk) and prints one line per language. |

## Regenerate and run

```sh
cargo build --release -p phonon-cli
# a scratch data root that already holds the pinned files (symlinks are fine); nothing is downloaded
ROOT=/tmp/phonon-gate-root
mkdir -p "$ROOT/runtime" "$ROOT/models/gemma-4-e2b-it-q4_0"
ln -sfn <llama-b12132 folder> "$ROOT/runtime/llama-b12132-macos-arm64"
ln -sf <gguf folder>/gemma-4-E2B-it-Q4_0.gguf <gguf folder>/mmproj-gemma-4-E2B-it-Q8_0.gguf \
  "$ROOT/models/gemma-4-e2b-it-q4_0/"
# optional, saves the speech model's first-launch conversion: cp -cR "<Phonon data>/converted-models" "$ROOT/"
tests/gemma_fixtures/make_synthetic.sh /tmp/phonon-gemma-synth
PHONON_DATA_ROOT=$ROOT tests/gemma_fixtures/run_smoke.sh /tmp/phonon-gemma-synth
```

The engine's memory gate (`memory_gate_decision` in `crates/phonon-core/src/gemma.rs`) does not
start a job at critical memory pressure, under 1 GB of reclaimable RAM, or with RAM plus usable
swap under 3.6 GB; it then says "waiting for memory" in its log. Add `--no-memory-gate` to
`run_smoke.sh` for a measurement that must not wait (`PHONON_GEMMA_MEMORY_GATE=off`).
`PHONON_DATA_ROOT` moves the engine's and the sidecars' data folder; `phonon-audio` (terminal
recordings, microphone priority) still reads `~/Library/Application Support/Phonon`, which the
engine's meeting and Gemma paths do not use.

## What each number means

- **script share**: of the answer's letters (Unicode letters and the marks written on them, so a
  Bengali vowel sign counts), the share in the language's own script (Latin for Spanish; kanji
  and kana for Japanese). The engine's guard retries an answer under 50%.
- **chunks under 50% script**: clips whose kept answer is still mostly in another script.
- **retried**: clips whose first answer failed a guard (by reason: `wrong_script`, `loop`,
  `over_cap`, `empty`) and were asked again with the stricter prompt; **suspect**: sentences
  whose clip failed the retry too (kept and flagged).
- **clips sent / quiet**: requests the engine sent to the model, and spans it answered without
  sending anything (no speech above the gate). The guard folder's silent chunk must be quiet.
- **error rate**: word error rate against the line (character error rate for zh and ja): NFC,
  punctuation and symbols removed, casefolded, Levenshtein over whitespace-split words
  (characters), edits over reference units, summed over the ten clips.
- **wall**: seconds from the first span sent to the last answer, model load included.

These are **smoke gates, not quality claims**: `say` speech is clean, slow, single-speaker and
read from a text with no hesitations, much easier than a real call. A high error rate here is a
real problem; a low one says little about real meetings.

## The owner's Bangla call: clips to correct (gate 1)

A first real Bangla word error rate needs a hand-corrected reference. Please correct these ten
10-second clips of the recorded call (meeting `<meeting-id>`, system track; `kNN` is
seconds `NN*10` to `NN*10+10` of the call track, the same ids as the spike, so `k09` is 90-100 s).
They are spread over the call, have speech above the gate in most of their frames, and avoid
the quiet stretches and the noisy tail (`k36`-`k38`):

`k01 k04 k07 k12 k14 k16 k22 k26 k30 k34`

(`k16` is one where the model mixes in English; the others are mostly Bengali speech.)

Write one line per clip, `kNN<TAB>corrected text`, in Bengali script as spoken (English words
as you would write them), into a file outside the repository, for example
`~/Desktop/bangla_reference.txt`. Then:

```sh
PHONON_DATA_ROOT=<scratch root> scripts/gemma_gate_report.sh \
  ~/Library/Application\ Support/Phonon/Meetings/<meeting-id> ~/Desktop/bangla_reference.txt \
  --language bn --no-memory-gate
```

It prints `error_rate` (percent), `error_rate_edits` and `error_rate_reference_units` for those
clips only, with counts and timings; no text. The reference file must never be committed.

## Developer memory switches (never set by the app)

The engine reads `PHONON_GEMMA_MEMORY_GATE` from its environment, so a stray value in a shell
that launches the engine reaches it too. Only these values mean anything:

- `off` bypasses the memory gate entirely (no reading, no wait): for measurements only.
- `fake` reads the gate's inputs from `PHONON_GEMMA_FAKE_MEMORY` instead of the Mac:
  `ram=<bytes>,swap=<bytes>,disk=<bytes>,pressure=<1|2|4>`, or `@<file>` holding that line (read
  again at every check, so a test can change it while a job waits). A missing key is an
  unreadable input, and `fake` without numbers fails closed: no job starts. A pressure outside
  1, 2 and 4 is unknown and fails closed too.

Any other value (including none) is the real gate.
