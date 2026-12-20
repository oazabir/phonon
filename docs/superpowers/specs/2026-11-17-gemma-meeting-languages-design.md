# Meeting notes in many languages with Gemma 4, cleanup and action items — design

Status: draft for the owner's approval. Nothing is built. Written 2026-11-17 from a read of the code
and from the speech spike of 2026-11-15/16 (numbers in section 3). Items marked **[my call]** are
decisions I made without asking; **[open]** needs the owner's answer.

Builds on `2026-11-07-meeting-transcription-design.md` (sections 11.1, 11.3, 11.9), which left the
Bangla engine and the summary model open. This document closes them.

## 1. Intent

Meeting notes today transcribe English only (Parakeet) and clean the transcript with the shipped
correction model plus a LoRA adapter. The owner's calls are in Bangla and other languages, and Parakeet
does not hear them. The owner chose Gemma 4 E2B, run through llama.cpp, after the spike: it was the only
model tried whose Bangla was readable (87% Bengali script on a real WhatsApp call, against 71% for
Omnilingual 3B and 0% for LFM3-Audio-2B).

When a call ends, Phonon should, with no click and nothing leaving the Mac:

1. **Transcribe** it in the language the user picked when they started the note taker (the pick is
   remembered), for every major language Gemma hears.
2. **Clean** the transcript up with Gemma.
3. **Review** it with Gemma and list the **follow-ups** and the **action items for each person**.

"Usable" means someone who missed the call can read the cleaned transcript and the list, and can see
which line each item came from.

## 2. What exists (read from the code, 2026-11-17)

| Piece | Where | Facts that matter here |
|---|---|---|
| Recording | `bar/Sources/MeetingRecording.swift`, `MeetingController.swift` | Two tracks, `mic/` and `system/`, 16 kHz mono 5 s WAV chunks, `metadata.json` (`MeetingMetadata`). Start by hand: Notes "Start note taker", Settings > Notes, the menu, and a play button on the hovered idle capsule. Auto start follows `meeting_mode` and per-app `meeting_rules`. |
| Popup | `MeetingPopup.swift` | Logo plus "Not now" / "Record" (or "Always / Just this once / Not now / Never"). No language anywhere. |
| Transcription | `MeetingTranscriber.swift`, `MeetingTranscript.swift`, engine `crates/phonon-core/src/meeting.rs` | After the recording stops. Each track is cut into spans of about 60 s, sent one at a time as `{"cmd":"meeting_span"}`; the engine holds a span back while any dictation is under way (holds go stale after 120 s) and hands it to the Parakeet sidecar. Answer: `{"type":"meeting_span","sentences":[{"start","end","text"}]}`. Progress file after every span; resumes after a quit. Output `transcript.json` (turns `me` / `call`). |
| Dictation removed from "me" | `MeetingTranscript.swift`, SPEC GOAL N9 | Uses per-word times from Parakeet; a sentence with no word times goes by its middle. Gemma gives no word times. |
| Cleanup | `MeetingCleanup.swift`, `MeetingCleaner.swift`, `MeetingCleanupRuntime.swift` | Chunks of 120–220 words, each cleaned by the refiner plus the meetings_v2 LoRA on a **pinned llama.cpp b12132 `llama-server`** (CPU, low priority, paused with SIGSTOP during dictation, memory gate), then checked (labels in order, content-word recall >= 0.85, etc.). Writes `transcript.cleaned.json`; never rewrites `transcript.json`. `MeetingCleanupRuntime` is a protocol (`start`, `complete(system:user:maxTokens)`, `setPaused`, `stop`), already faked in tests. Blind judging preferred this path 66–68% over uncorrected English. |
| Pinned downloads | Swift `MeetingCleanupManifest`; Rust `crates/phonon-win/src/{manifest,fetch,backends,polish}.rs` | Release tag or HF revision plus SHA-256, fetched only when needed. Windows/Linux already run `llama-server` for dictation polish; the b12132 release macOS fetches has `libmtmd` and `llama-mtmd-cli`. |
| Rust crates on the Mac | `phonon-core` (engine), `phonon-asr`, `phonon-llm`, `phonon-audio` | No HTTP client, no downloader today (only `phonon-win` has `ureq`, `sha2`, `tar`). |
| Settings | `bar/Sources/AppData.swift` (`settings.json`, schema 7, snake_case keys), `crates/phonon-win/src/settings.rs` | Unknown keys survive a write (test `unknown_keys_survive_a_write`). New optional keys need no schema bump. |
| Actions / summaries | none | Not built. `Notes.swift` has no such view. |
| Platforms | SPEC "Meeting notes (macOS)" | Recording and transcription exist on macOS only. Windows and Linux have no meeting capture. |

## 3. What the spike showed (same 39 ten-second clips of one real Bangla/English call)

Gemma 4 E2B Q4_0 (`ggml-org/gemma-4-E2B-it-GGUF`, 2.71 GB) plus its audio part
(`mmproj-gemma-4-E2B-it-Q8_0.gguf`, 0.53 GB), run with `llama-server --jinja --reasoning off` and OpenAI-style
`input_audio` (base64 WAV), prompt "Transcribe the following speech segment in Bengali into Bengali text."

- 89% Bengali-script characters; 0.16x real time (about 1–2 s for a 10 s clip, Metal) after load.
- Failures to guard against: 2 of 39 clips came back in English instead of Bengali; one noisy clip looped to
  about 2,000 characters; silence and noise produce invented text (also "Um", "Oh"); a few stray CJK or
  Myanmar characters.
- There is **no reference transcript**, so no word error rate. Quality is judged by reading.
- Other models: Omnilingual 3B under-transcribes (many clips a few characters), LFM3-Audio-2B does not list
  Bengali and loops. Only Bangla and English were tested; every other language is unverified.
- Google publishes no per-language speech list: "35+ languages out of the box, pre-trained on 140+", audio
  clips up to 30 s, 25 tokens per second of audio, mono 16 kHz.

Runtime check, 2026-11-22: the pinned llama.cpp `b12132` (macOS arm64) runs Gemma 4 E2B Q4_0 with its mmproj
and `input_audio` (non-empty text, no thinking output). `--reasoning off` is accepted. `scripts/gemma_runtime_check.sh` on a 10 s Bangla clip
returned 127 characters in 2.3 s including prompt processing (Metal, model already loaded), with the server
holding about 1.9 GB resident (`ps -o rss`, 1,978,192 KB). No pin change is needed.

## 4. Goals, non-goals, anti-goals

**Goals**
1. **Language picker at start.** Whenever the user turns the note taker on, a language can be chosen; the
   last choice is remembered and is the default next time, including for calls that start by themselves.
2. Transcribe in any language on the list in section 6 through Gemma; English still goes through Parakeet.
3. After the transcript, **clean it with Gemma**, in the meeting's language.
4. After that, **extract follow-ups and per-person action items** with Gemma. Every item points at the
   transcript line it came from; an item with no support in the text is dropped.
5. A finished meeting can be **re-transcribed in another language** from Notes (a wrong pick is
   recoverable).
6. All of it local, with no click, on the existing resume-after-quit behaviour.
7. The Gemma part is reusable on Windows and Linux without rewriting (section 5).

**Non-goals (this change)**
- Translation to English, summaries beyond the action list, diarization (the transcript stays `You` /
  `Call`), live (during-the-call) transcription.
- Windows and Linux meeting capture. The shared crate builds there; no recording or UI is added.
- Replacing the shipped dictation engine or Parakeet.
- Rewriting the Swift cleanup chunker and checker in Rust.
- Chat with the transcript.

**Anti-goals** (a failure even if it "works")
- Gemma's transcription of speech is raw: it must not paraphrase, translate or "tidy" (that is the cleanup
  step's job, and the raw `transcript.json` is never overwritten).
- Cleanup or action items that invent content: a named owner, a task or a due date nobody said.
- Dictation getting slower while a meeting is processed (hard constraint from the 2026-11-07 design).
- A 3 GB model download or load nobody agreed to; a download without showing its size first.
- Any audio or text leaving the Mac.
- English meetings getting worse than today.

## 5. Approach

### 5.1 Approaches considered

| | What | Verdict |
|---|---|---|
| **A. Engine owns one Gemma server (chosen)** | A new shared Rust crate runs one pinned `llama-server` with Gemma and the audio part, loaded once after the call. The engine's existing meeting queue sends non-English spans to it; Swift's cleaner and a new action-items step use it through the same engine. | One process, one scheduler (the dictation-priority and memory logic already live in the engine), the Rust part is reusable on Windows and Linux. Biggest change. |
| B. Two runners | Swift cleaner keeps its own server (model swapped to Gemma); the engine adds a second Gemma server for ASR. | Smaller change, but two process-management paths and the model loads twice. Rejected by the owner's pick of A. |
| C. llama.cpp inside the app (libmtmd FFI) | In-process library. | A GPU build per platform, and a crash takes the app down. The repo already chose a separate `llama-server`. Rejected. |

### 5.2 Architecture

```
Notes / capsule / popup  ──language chip──▶  settings.json `meeting_language` (remembered)
                                            └▶ Meetings/<id>/metadata.json `language`
recording stops
   │
   ▼
MeetingTranscriber (Swift) ── language == "en" ──▶ existing path: meeting_span → Parakeet
   │
   └─ language != "en" ──▶ {"cmd":"meeting_span", "engine":"gemma", "language":"bn", "mute":[…]}
                               │
                  engine meeting queue (same dictation holds) ──▶ GemmaBackend (Rust)
                               │  read chunks → mute dictation ranges → cut at pauses ≤10 s
                               │  → llama-server /v1/chat/completions (input_audio) → guards
                               ▼
              {"type":"meeting_span", sentences:[{start,end,text}] …}  → transcript.json
   │
   ▼
MeetingCleaner (Swift, existing chunker + checker) ──▶ EngineLlmRuntime ──▶ {"cmd":"llm_complete"}
   │                                                    (same Gemma server, text only)
   ▼
MeetingActions (new, Swift) ── same runtime ──▶ actions.json
```

**One server, one residency window.** The Gemma server starts when the first Gemma job of a meeting is
ready to run and stops when the meeting's transcript, cleanup and actions are all done (or after an idle
timeout), so the 3.2 GB is resident only after calls. **[my call]**

### 5.3 The shared crate **[my call]**

A new `crates/phonon-gemma`, no platform-specific code outside `server.rs` process control:

- `langs.rs`: the language table (section 6), name used in prompts, script check data.
- `prompt.rs`: ASR, cleanup and action-item prompts (strings are data, tested).
- `clips.rs`: plan a span into clips: read 16 kHz chunks, apply the mute ranges, cut at the quietest
  frame near 10 s, never over 15 s, drop clips with no frame above the speech gate (-50 dBFS RMS, the
  existing gate) so silence is never sent.
- `guard.rs`: output checks (section 7).
- `client.rs`: one local HTTP client (`ureq`, no TLS, 127.0.0.1 only) for chat completions with
  `input_audio`, a request timeout, and `chat_template_kwargs {"enable_thinking": false}` so the model does
  not think aloud.
- `server.rs`: start the pinned `llama-server`, wait for `/health`, pause and continue (SIGSTOP/SIGCONT on
  Unix; suspend on Windows later), stop, stderr to a log with no text in it.
- `assets.rs`: pinned downloads (runtime release, GGUF, mmproj), fetched and SHA-256 checked. The generic
  parts of `phonon-win`'s `fetch.rs` and `manifest.rs` move here first, as a behaviour-neutral step with
  `phonon-win` re-using them; if that proves too entangled the builder may duplicate the small download
  loop instead and note it.

`phonon-core` depends on it and adds the commands in 5.5. On macOS the engine binary gains `ureq` and
`sha2` (the engine has no HTTP client today).

### 5.4 Scheduling and memory **[my call, to be measured]**

- The meeting queue's existing rule applies unchanged: no Gemma request while a dictation hold is up, and
  a request in flight when a key goes down is allowed to finish (at most one clip, about 1–2 s).
- Between requests the server is paused with SIGSTOP while a dictation runs, as the cleanup runtime does
  today.
- Gemma runs on the Metal GPU, since the whole job is post-call and paused during dictation. The old
  cleanup deliberately used the CPU; this is a change to be checked against the dictation latency gate
  (median key-up not worse than +10 ms with a meeting job running). If the gate fails, fall back to CPU
  with fewer threads and accept a slower job.
- A memory gate like `MeetingCleanupMemory`: start only when available memory is at least about
  4.5 GB (the 3.2 GB of files plus context and Parakeet's headroom, to be measured); otherwise the job
  waits and Notes says so.

### 5.5 Engine protocol additions (JSON lines)

- `meeting_span` gains optional `"engine":"gemma"`, `"language":"<code>"`, and `"mute":[{"start_sample","end_sample"}]`
  (the bar's dictation ranges for that track, in track samples, so the engine blanks them instead of
  relying on word times). Without `engine` nothing changes.
- `{"cmd":"llm_complete","id","system","user","max_tokens","json":false}` answered by
  `{"type":"llm_complete","id","text"}` or an `error`. One at a time, with the same dictation holds.
- `{"cmd":"gemma_status"}` / `{"type":"gemma","state":"absent|downloading|ready|loading|error","pct"}` and
  `{"cmd":"gemma_fetch"}` to download after the user agreed.
- `{"cmd":"gemma_release"}`: the bar says the meeting is fully done, stop the server.

## 6. Languages **[my call]**

A table in `langs.rs`; about 40 major languages, plus **Auto**. Prompt wording from Google's ASR example:
"Transcribe the following speech segment in {Language} into {Language} text." (Auto: "in its original
language".) The list, in picker order after English: Bengali, Hindi, Urdu, Tamil, Telugu, Marathi, Gujarati,
Kannada, Malayalam, Punjabi, Nepali, Arabic, Persian, Hebrew, Turkish, Spanish, French, German, Italian,
Portuguese, Dutch, Swedish, Danish, Norwegian, Finnish, Polish, Czech, Romanian, Hungarian, Greek, Russian,
Ukrainian, Chinese, Japanese, Korean, Indonesian, Malay, Vietnamese, Thai, Filipino, Swahili.

- **English** is first and uses Parakeet. It is the default for a fresh install.
- Only Bengali (and English via Parakeet) has been tested. Every other row shows a quiet "beta" tag in the
  picker until someone has run it on real audio; the tag is a data field, removed per language as checks
  pass. The picker is searchable.
- Because Google gives no list, a language that turns out unusable is removed by editing the table, with
  no code change. Mixed speech (Bangla with English words) is spoken to the Bengali setting; the output
  keeps English words in whatever script the model chooses.

## 7. Transcription details

1. **Clips.** 5.3 `clips.rs`. A 60 s span becomes about 6–8 clips. Gemma's own limit is 30 s; 10 s is
   what the spike used.
2. **Request.** One request per clip, temperature 0, `max_tokens` = clip seconds x 12 (a cap against
   loops), thinking off.
3. **Guards** per clip, in order; a clip that fails is retried once (a stricter prompt: "Output only the
   transcript, in {Language} script, no translation"), then kept but flagged `suspect`:
   - repeated n-gram loop (the same 3–6 word run 4 or more times) or output over the cap: cut at the
     first repeat;
   - wrong script: for a language with its own script (Bengali, Devanagari, Arabic, Thai, CJK, Hangul,
     Cyrillic, Greek, Hebrew, Tamil, ...), less than 50% of letters in that script means the model
     answered in another language;
   - filler-only output for a clip with real speech energy ("Um", "Oh") is kept; for a clip near the gate
     it is dropped;
   - characters from scripts not belonging to the language or Latin (a stray ideograph in Bengali) are
     removed.
4. **Sentences.** A clip's text is split at sentence punctuation ("।", ".", "?", "!", "。") with times shared
   by character count; a clip with no punctuation is one sentence with the clip's times. Times are
   therefore approximate; Notes' click-to-seek lands within a few seconds. `words` is absent, and the
   dictation filter of N9 is replaced for the Gemma path by the `mute` ranges.
5. **Model label** in `transcript.json`: `gemma-4-e2b-it-q4_0`, plus the language code; a `suspect` flag on
   a turn is additive and optional.

## 8. Cleanup with Gemma

- Same orchestration as today (`MeetingCleanup.swift` chunker, progress files, "Clean up" button, Notes
  states), but `complete()` goes to the engine and the system prompt is a Gemma prompt, not the LoRA one:
  keep every speaker line and its label, in order; remove fillers and false starts; fix obvious
  misrecognitions; add punctuation; **keep the meeting's language and script; never translate; never add
  content**; answer only the cleaned lines.
- The TL;DR line is gone (the old one was always dropped).
- The checker keeps the structure checks (labels in order, no line lost) and the new-word and length
  limits. The content-word recall check is language-aware: words for space-separated scripts, character
  bigrams for Chinese, Japanese and Thai. Thresholds are tuned on the fixtures in section 11, not copied.
- **Which meetings get Gemma cleanup [my call]:** non-English meetings from day one. English meetings keep
  the measured refiner plus LoRA path until Gemma cleanup passes the same blind comparison on the repo's
  English fixtures (the owner's 66–68% bar); then English switches and the old runtime and its download can
  go. Until then English still pays the refiner's memory only, not Gemma's.
- The cleaned file records which model produced it.

## 9. Action items and follow-ups

A new `MeetingActions.swift` (orchestration) after cleanup; the model call goes through the same runtime.

- **Input:** the cleaned transcript when there is one, else the raw one, as numbered turns with `You` /
  `Call`. Long meetings go in windows of about 1,500 words with a short rolling note of the open items;
  results are merged and de-duplicated.
- **Output** `Meetings/<id>/actions.json` (schema 1):
  ```json
  {"schema_version":1,"model":"…","language":"bn","created_at":"…",
   "items":[{"kind":"action|followup","owner":"You|Call|<name said in the call>|unassigned",
             "task":"…","due":"as spoken, or null","turn":12,"quote":"exact words from that turn"}]}
  ```
  "Follow-up" = something to revisit or check later; "action" = a task someone took on. Items are written
  in the meeting's language.
- **Owners.** The transcript has only `You` and `Call`. An owner is a **name the speakers actually said**
  ("Priya will send it") or `You` / `Call` when the speaker volunteered ("I'll send it": the speaker's
  side); otherwise `unassigned`. The model is told never to guess a name.
- **Checks on every item:** the `quote` must be found, after whitespace and punctuation normalisation, in
  the turn it names; a `due` that is not in the quote is set to null; an owner name must occur in the
  transcript; duplicates are merged. Items failing the quote check are dropped, not repaired. Output
  that is not valid JSON gets one repair retry, then the meeting simply has no actions file and Notes
  offers "Find action items".
- **Notes UI:** a section above the transcript, grouped by person, each item with a "from 12:40" link that
  seeks the player and scrolls to the turn; a copy button. Honest empty state: "No action items found".
- **English meetings get action items too, from Gemma [my call, from the builder check].** Action items
  are the one Gemma job every meeting has, so the language model is needed even by an English-only user.
  The download sheet (section 10) is therefore also offered the first time any meeting finishes, and from
  Settings > Notes ("Action items and other languages: 3.3 GB language model"). Until the user agrees,
  an English meeting is transcribed (Parakeet) and cleaned (refiner) exactly as today, and Notes shows a
  "Find action items" button that opens the sheet. Nothing is downloaded without the click. Once installed,
  English meetings run the action-items step through the same server, so `llm_complete` has one backend
  (Gemma) and English cleanup stays on its separate refiner runtime only until section 8's comparison passes.

## 10. UI and settings

- **Settings key** `meeting_language` (string, default `"en"`), added to `AppData`. It is rewritten
  whenever the user picks a language at any start point. Auto-started calls use it. Windows' settings
  code keeps it as an unknown key (already tested).
- **Per meeting** `metadata.json` gains optional `language` (the code used) so a later "re-transcribe"
  and old folders both work (missing means `en`).
- **Where the picker appears:**
  - Hover start button on the capsule: a small chip beside the play button shows the current language;
    clicking the chip opens the searchable list, clicking play starts with it.
  - The "Record" popup (Not now / Record): the same chip. For "Always / Just this once" the chip is
    shown too; Always stores the rule only.
  - Notes "Start note taker", the menu item, and Settings > Notes: the same list as a menu.
  - Notes "Transcribe" on an old or finished meeting: a "Transcribe in..." menu (and the same for
    re-transcribing; the old transcript is kept until the new one is complete).
  ```
  ┌ capsule hover ─────────────────┐   ┌ Record popup ──────────────┐
  │  ( Bengali ▾ )   ▶ start       │   │ [Zoom logo]                │
  └────────────────────────────────┘   │ Bengali ▾  [Not now][Record]│
                                       └────────────────────────────┘
  ```
- **First use of a language that needs Gemma:** a sheet "Transcribing Bengali needs a 3.3 GB language model
  on this Mac. Download now? [Download] [Use English]" with the size and progress; nothing is fetched
  without the click. (Final wave: "Use English" only for a sheet a language pick opened, before a download;
  Esc and Close, "Hide" while downloading, close it with no settings change and the download goes on.) Calls that start by themselves with Gemma missing record normally and queue the
  transcript until the model is installed, with Notes saying so.
- **Small Macs [my call, from the builder check].** A Mac with under 12 GB of physical memory (that is, 8 GB)
  does not get the Gemma features: the picker lists the other languages greyed out with one line, "Needs a
  Mac with 16 GB of memory", English and today's cleanup are unchanged, and no download is offered. On
  larger Macs the memory gate waits, but not forever: after 30 minutes the job stops with "Not enough free
  memory. Close some apps and tap Retry", and the meeting's audio is kept so Retry works. The 12 GB line is
  a starting point to adjust once peak memory is measured.
- **Notes states** extend the existing ones: "Waiting for the language model", "Downloading ... N%",
  "Waiting for memory", "Finding action items...".
- **Language and Auto:** Auto sits at the bottom of the list ("Detect for me (beta)"); it uses the
  "original language" prompt and records the language the model reports when it can.

## 11. How we will know it works

- **Fixtures (nothing private is committed):**
  - a small public multilingual set (FLEURS-style, CC licensed) for 5 languages including Bengali, Hindi,
    Arabic, Spanish and one of Chinese or Japanese, 10 clips each, with reference text;
  - the synthetic `say`-based two-voice calls already in the repo;
  - the owner's 39-clip Bangla call stays local and private. **The owner is asked to hand-correct about
    10 of its clips** so a first real Bangla word error rate can exist. **[open]**
- **Acceptance gates.** They are a report to the owner, not a go/no-go for building: the owner has already
  chosen Gemma on the strength of the spike (readable Bangla; nothing else tested was), so phases 1–5 do not
  wait for the corrected clips. The numbers decide whether the feature is *labelled* ready, and a language
  whose guards keep tripping stays in the picker with its "beta" tag rather than being hidden. **[my call,
  from the builder check]**
  1. Bangla on the corrected clips: word error rate recorded; the owner decides if it is good enough.
  2. Public clips: at least 90% Bengali-script on Bangla clips, wrong-script clips caught by the guard and
     retried, no output over the loop cap, silence sends nothing.
  3. Dictation key-up latency with a meeting job running: median not worse than +10 ms versus idle.
  4. Memory: peak resident while Gemma runs next to Parakeet, measured on 16 GB and reported.
  5. Cleanup: no line lost, no new content (the checker passes on the fixtures); non-English cleanup
     compared by the owner on 5 chunks.
  6. Action items: on the fixtures with known tasks, every kept item has a verifiable quote; a transcript
     with no tasks gives none.
  7. English meetings: output and timing unchanged versus today.
- **Tests first** for the pure parts: language table, clip planner, guards, sentence splitter,
  action-item checker, language-aware recall, settings round trip, engine command parsing, queue
  holds with the Gemma backend, a fake `llama-server` for process control (as `polish.rs` already does).

## 12. Risks

| Risk | Mitigation |
|---|---|
| **The pinned llama.cpp b12132 may not run Gemma 4 audio.** I could only test a newer Homebrew build; running the pinned binary was blocked in my session. | First task: run the pinned release against the spike clip. If it fails, move the pin to a tested newer release and re-run the refiner and the iPhone/Android compatibility notes (the pin is shared; b10726 once lacked the refiner's architecture). |
| Accuracy outside Bangla is unknown | "beta" tag per language, removable list, fixtures, owner reports bad languages |
| Hallucination on noise and silence; loops; answering in English | Energy gate, clip planner, guards, one retry, `suspect` flag |
| 3.2 GB resident next to Parakeet and the refiner on 16 GB; worse on 8 GB | Load only after calls, memory gate, unload when done; measured |
| GPU use slows dictation | Pause during dictation, measured gate, CPU fallback |
| Gemma cleanup is worse than the tuned English refiner | English keeps the old path until a blind comparison passes |
| Action items attributed to the wrong person or invented | Only said names, quotes verified, unassigned by default |
| No word times: dictation leaks into "me" | The bar passes the dictation ranges; the engine silences them before Gemma |
| Time stamps are approximate | Documented; seek lands near, not exact |
| Engine growth: HTTP and downloads on the Mac side | Contained in `phonon-gemma`; extraction step is behaviour-neutral and tested |

## 13. Phases

0. **Verify the runtime**: pinned llama.cpp b12132 (or its replacement) runs Gemma 4 audio with
   `enable_thinking` off; record speed and memory on the spike clips. Fix the pin if needed.
1. **Shared crate and assets**: extraction from `phonon-win`, pinned manifest for Gemma files, server
   start/stop/pause, fake-server tests.
2. **ASR path**: language table, clips, guards, `meeting_span` with `engine:"gemma"`, the bar sends the
   language and mute ranges, `metadata.language`, Notes shows it. English path untouched.
3. **Picker and memory**: `meeting_language`, chips in capsule, popup, Notes and Settings; download sheet;
   "Transcribe in..." on existing meetings.
4. **Cleanup on Gemma** for non-English; blind comparison for English afterwards.
5. **Action items**: engine `llm_complete`, `MeetingActions`, `actions.json`, Notes section.
6. **Gates**: dictation latency, memory, fixtures, the owner's corrected clips.

## 14. Left to the builder

Exact clip cut points and gate thresholds; the loop detector's parameters; prompt wording within the rules
above (kept as data); the engine's HTTP timeouts and the server's context size and batch flags; the
download sheet's visual design in the Notes style; the exact memory gate number after measuring; how far
the `fetch.rs` extraction goes; window size and merge rules for long-meeting action items; whether the Rust
`llm_complete` queue is one process-wide queue or per meeting.

## 15. Calls I made, for the owner to check

1. Language list of about 40, English first, others "beta", Auto last (section 6).
2. English stays on Parakeet; English cleanup stays on the refiner until Gemma passes a blind comparison.
3. Gemma server on the Metal GPU, paused during dictation, loaded only after calls, memory gate about 4.5 GB.
4. Language chips on the hover start button and the Record popup; auto-started calls use the remembered
   language; a download sheet before the first 3.3 GB fetch.
5. Mute ranges for dictation instead of word times; approximate sentence times.
6. Action-item owners only from names said in the call, else You / Call / unassigned; quotes verified.
7. "Cross-platform" here means the Gemma runtime, prompts, guards and downloads live in a shared Rust crate
   that Windows and Linux can use; the meeting recording, cleanup orchestration and Notes UI stay macOS
   (Swift), because only macOS records meetings today.
8. Only the Q4_0 model with the Q8_0 audio part, not the MLX build.
9. English meetings also get Gemma action items, so everyone is offered the 3.3 GB download once, with a
   click, and English meetings work as today without it.
10. Macs with 8 GB do not get Gemma features (a clear greyed-out message); on larger Macs a memory wait
    times out after 30 minutes.
11. The Bangla error-rate gate reports to the owner and does not hold up building; languages that trip
    guards stay visible as beta.

## 16. Processing progress indicator with pause, resume and stop (added 2026-11-23, owner's request)

**Decision (owner, 2026-11-23): option A for the dictation-latency gate.** The measured slowdown while a
meeting job runs on a 16 GB Mac (about +120 to +470 ms median dictation latency; the +10 ms gate failed,
probably memory pressure) is accepted and documented as a known trade-off, with these mitigations: the
memory gate (section 5.4, corrected to count reclaimable memory and to require normal memory pressure), the
server loaded only after calls and released as soon as the queues are idle, and the controls below so the
user can free the memory at any moment.

**What the owner asked for**
1. A floating progress indicator in the top-right corner while meeting processing is going on.
2. It says whether memory pressure is high and whether regular work will slow down.
3. A Pause button that stops the processing and unloads the Gemma model, freeing memory and CPU.
4. A Resume button.
5. A Stop button that cancels the processing so it can be done later.

**Design (my calls where the owner left them open)**
- **When it shows:** while any meeting is being transcribed, cleaned up or searched for action items, or is
  waiting for the model (downloading or loading) or for memory; not for a meeting that only waits for a model
  that is absent, failed, unknown or too small for this Mac (nothing is progressing; Notes shows it waiting with
  the Download button). Not for dictation. It appears when the first job starts and hides a few
  seconds after the last one finishes ("Done"), or stays with the error text and a dismiss button on failure.
  With several meetings queued it shows the current one and "+N queued".
- **Where and how:** a small non-activating panel (never takes focus or the keyboard), top-right of the main
  display below the menu bar, about 320 x 96 pt, same style as the capsule's panels, not draggable.
- **Content:** title (the meeting's app name, else "Note taker"), stage text ("Transcribing", "Cleaning up",
  "Finding action items", "Waiting for the language model", "Waiting for memory", "Waiting while you dictate",
  "Paused"), a progress bar with a percentage (transcribing: track samples done / total as `fraction`;
  cleaning: chunks done / total; actions: windows done / total; the bar is indeterminate while waiting), and a
  memory line.
- **Memory line (sampled every 2 s):** macOS memory-pressure level (`kern.memorystatus_vm_pressure_level`: 1
  normal, 2 warning, 4 critical) plus reclaimable memory:
  - normal and enough free memory: "Memory is fine. No slowdown expected."
  - warning: "Memory is getting tight. Other apps may feel slower. Pause to free memory."
  - critical (or reclaimable memory under the bar): "Memory is very tight. Expect slowdowns. Pause or stop to
    free memory." The bar (controller ruling, 2026-11-23): while the model is loaded (a job running) it is the
    1.0 GB hard floor, because the model's own memory is already taken and reclaimable memory then naturally
    sits under the 3.6 GB load need (1.87-3.58 GB measured during runs on a 16 GB Mac); only while a job waits
    to load is it the 3.6 GB load need.
  - when the model is not loaded (paused, waiting, or text stages finished): "Memory is fine. No slowdown
    from this." while pressure is normal.
- **Pause:** stops sending new work (the transcriber stops sending spans, the cleaner and the action step stop
  starting chunks/windows), asks the engine to stop the Gemma server NOW (`gemma_release`, which the engine
  must honour while a request is in flight: the request ends with a "released" error), and treats the
  in-flight item's "released" error as paused, not failed: the item is put back and re-sent on Resume (progress
  files already resume at the cursor). The model memory is freed and the CPU/GPU load stops. For the English
  Parakeet path, Pause stops sending spans (the model is the dictation model, not unloaded). The state is
  shown as "Paused" with a Resume button.
- **Resume:** continues from the saved cursor; the first request reloads the model (4 to 11 s) and goes
  through the memory gate again.
- **Stop:** cancels the meeting's remaining processing; the progress files are kept with a user-stopped marker
  so nothing restarts by itself at the next launch; Notes shows the meeting as not finished with its existing
  "Transcribe" / "Transcribe in..." button (resumes from the cursor) and the model is released. "Do it later".
- **Quit while paused:** processing resumes at the next launch like any interrupted job (the model is not
  loaded until then). **Quit after Stop:** nothing restarts.
- **Dictation:** the HUD shows "Waiting while you dictate" when the engine is holding the job for a dictation.
- **Out of scope:** auto-pausing on critical memory pressure, a Settings switch to hide the HUD (the Stop
  button hides the current run's HUD), dragging the panel.
