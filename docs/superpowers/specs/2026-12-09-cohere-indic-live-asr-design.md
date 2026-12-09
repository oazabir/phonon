# Live ASR on Cohere Transcribe 2 Nano, with Indic Conformer for Bangla and the other Indic languages

Status: draft for approval, 2026-12-09. Owner decision recorded: Cohere replaces Parakeet.

## Intent

Phonon's live recognizer is Parakeet TDT 0.6b v2, which is English only. The owner wants dictation
in other languages. Cohere Transcribe 2 Nano (450M, Apache 2.0, released 2026-12-07) covers 14
languages and matches Parakeet on English. It has no Indic languages, so Bangla and the others
come from AI4Bharat IndicConformer 600M (MIT, one 659 MB int8 file per language, sherpa-onnx).

The user picks the language by saying its name as the first word of a dictation.

## Goals

- Dictation and live text run on Cohere Nano (macOS). English quality is no worse than Parakeet's.
- A dictation that starts with a language name is transcribed in that language and the name is not typed.
- Names of Cohere languages route to Cohere with `language=<code>`. Names of Indic Conformer
  languages that Cohere lacks route to the matching Conformer file. Anything else is plain default
  dictation (English), the name stays in the text.
- The Conformer model stays loaded after use ("warm") and is unloaded when a Cohere-language
  dictation starts, on memory pressure, and at quit.

## Non-goals and anti-goals

- Windows, Linux, iOS and Android keep Parakeet. Only the macOS sidecar changes.
- Meetings in non-English languages stay on Gemma (separate, shipped design). English meeting spans
  use the sidecar's recognizer, so they move to Cohere with it.
- No automatic language detection of the speech itself (Cohere's auto mode returns no label and
  is weaker under 4 s). The language comes from the spoken name or the default.
- Anti-goal: a dictation that merely begins with "Spanish" or "French" as an ordinary English word
  must not silently turn into a Spanish dictation and lose the word (see Decisions, gap rule).
- Not accepted as loss without being told: Cohere has no custom vocabulary, so Parakeet's in-decode
  dictionary boosting and 1.5.0 acoustic rescoring do not apply. The dictionary's post-ASR
  replacements and the refiner's vocabulary still do.

## Constraints from the code

- `sidecar/stream_asr.StreamTranscriber` re-transcribes the whole recording every round (up to 80 s)
  through `transcribe_words(samples, offset_s) -> [(word, start_s)]`. Parakeet TDT is cheap enough
  for that. Cohere's decoder is autoregressive, so its round cost grows with length. Measured, then
  tuned through the existing SCHEME (`soft_max_s`, `before_s`).
- Models are pinned: `sidecar/model_pins.json` (sha256 per file), `crates/phonon-asr/src/lib.rs`
  constants, hashed `uv` locks per sidecar script, and tests that keep them in step.
- Cohere on Apple silicon: the Neywa-Labs fork of mlx-audio (`mlx_audio/stt/models/cohere_asr_v2`)
  loads the Nano checkpoint directly, with word timestamps. It is a fork, so it is pinned by commit.
- Indic Conformer is offline CTC; sherpa-onnx `OfflineRecognizer.from_nemo_ctc`, no GPU path on
  Mac. Reported Bengali WER is 16.6%, on synthetic TTS dialogues only.

## Approaches considered

1. **Sidecar-native (chosen).** New `asr_cohere.py` and `asr_indic.py` inside the existing Python
   sidecar, behind one router; Parakeet code stays as an env-selected fallback for one release.
   Uses the sidecar's lock, pins, protocol and `StreamTranscriber` unchanged.
2. A second sidecar process per model. Cleaner unloading, but doubles startup, pins and IPC for
   a gain the router can get by dropping a Python object.
3. Port Cohere to the Metal helper (`pa`) or Rust. Fastest in principle, months of work, and
   upstream's `pa` is Parakeet-specific. Rejected for now; revisit if round latency fails.

## Design

- `sidecar/asr_router.py`: owns the session language and the warm policy.
  - `LanguageGate`: normalizes the first word; looks it up in `sidecar/asr_languages.json`
    (name and common ASR spellings -> `{engine: cohere|indic, code}`; Cohere's 14 and the 22 Conformer
    languages, Cohere wins where both have it). Runs on the first round only.
  - First round: transcribe the first ~2 s with Cohere, `language=en`, word timestamps.
    No match: the dictation continues in the default language, nothing is dropped.
    Match: lock the engine and code for the dictation; drop words that start before the name
    ends; later rounds transcribe from the name's end timestamp.
  - Warm policy: Indic engine kept after a dictation; unloaded on a Cohere-language dictation, on
    memory-pressure notice, on quit. Cohere stays resident.
- `sidecar/asr_cohere.py`: wraps mlx-audio `load`/`generate`, returns the same
  `sentences/words` shape `words_of` and the meeting-span code already read.
- `sidecar/asr_indic.py`: sherpa-onnx recognizer per language file; Conformer has no word times, so
  words get proportional times from the segment (good enough for the stream's word-start commit
  logic; verified by the replay tests).
- Pins, locks, constants and `model_pins.json` entries for Cohere Nano and the Conformer files.
- Swift side: no new UI in v1 except a default-language setting. Conformer files download on first
  use through the existing verified-download path; the consent sheet reuses the Gemma sheet's pattern.

## Decisions I made (correct any)

- Default language is English, set in a settings key (`asr_default_language`).
- The name only switches language when a pause of 250 ms or more follows it, so ordinary
  sentences starting with a language name are not hijacked. If you want the strict rule, set the gap to 0.
- A name that is in neither model (Swahili) falls through as plain English dictation.
- Native-script names (বাংলা) are in the alias table only if the spike shows Cohere writes them
  that way; otherwise the name is expected in English.
- Cohere runs bf16 first; 4-bit only if memory or speed needs it and WER holds.

## Spikes that gate the build (throwaway, no product code)

1. Cohere Nano via mlx-audio on this Mac: round latency for 2, 10, 30, 60 s windows; English WER on
   the repo's pubeval clips vs Parakeet; memory.
2. Conformer `bn` via sherpa-onnx on the 39 WhatsApp-call clips: compare with Gemma Q4_0 output;
   load time; RTF; script purity.
3. First-word gate: spoken-name clips (macOS `say`, plus real recordings if available) for every
   language name; measure how Cohere `en` writes them.

Each has a stop condition: if Cohere's round time on 30 s of audio is over about 600 ms, SCHEME is
retuned before anything is built on it; if Conformer Bangla is clearly worse than Gemma on the clips,
the Bangla route is reported back before more work.

## Left to the builder

File names beyond those above, the exact alias spellings, tests (alias table, gap rule, warm/unload
transitions, replay of recorded streams), `SPEC.md` updates, and the removal date of the Parakeet fallback.
