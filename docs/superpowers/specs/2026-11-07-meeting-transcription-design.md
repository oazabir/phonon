# Meeting transcription with speaker attribution — design

Status: draft for review. Nothing is built. Written 2026-11-07 from a read of the
code (not from running it). Items marked **[my call]** are decisions I made
without asking; items marked **[open]** need the owner's answer.

## 1. Intent

Today Notes records two raw audio tracks during a call (mic, and everything the
Mac plays) and stores no text. The Notes page can only play audio back. The goal
is to turn Notes into a **meeting transcription system**:

- Transcribe on the fly, on this Mac, while the meeting happens.
- Say who spoke each line, as well as can be done.
- Leave a transcript that is usable the moment the call ends: readable, searchable,
  editable (rename speakers), exportable.

"Usable" means someone who missed the meeting can read it and trust it.

## 2. What exists (from the code)

| Piece | Where | Relevant facts |
|---|---|---|
| Call detection + prompt | `MeetingController.swift`, `MeetingDetection.swift` | Off by default. Asks before recording unless auto-start is on. |
| Capture | `MeetingRecording.swift` | Mic via `AVAudioEngine`, system audio via ScreenCaptureKit, each 48 kHz mono, closed 5 s WAV chunks, shared host clock, `metadata.json` index written atomically. Comment says a "rolling transcriber" was anticipated. Mic has no echo cancellation. |
| System-audio scope | `MeetingRecording.swift:759` | `SCContentFilter(display:, excludingWindows: [])`: **all apps' audio** on the display, except Phonon's. Music and notifications are captured as "the call". |
| Speech recognition | `crates/phonon-asr`, `sidecar/asr_server.py`, `stream_asr.py`, `stream_vad.py` | Parakeet TDT 0.6B v2 (English only) via `parakeet-mlx`, pinned. Word-level start times. A causal energy VAD exists. Windows up to ~82 s. The streaming scheme is tuned for one short dictation, not hour-long audio. |
| Correction model | `sidecar/polish_server.py` | Dictation rewriter (drops filler, fixes terms). **Wrong tool for a verbatim transcript.** |
| Engine plumbing | bar (Swift) → Rust engine → Python sidecars over JSON lines | Adding a sidecar command touches three layers. |
| Notes UI | `Notes.swift` | Lists meetings, plays audio, says "No transcript yet". Transcript button is disabled. |
| Privacy stance | README | Local and offline. No remote models. Retention window setting exists. |
| Machine | owner's Mac15,12, 16 GB | Parakeet (2.5 GB) and the refiner (2.4 GB) are already resident. |

## 3. Goals, non-goals, anti-goals

**Goals**
1. Live transcript lines appear in Notes within a few seconds of being spoken.
2. At call end the transcript is final within ~10 s for a one-hour meeting. **[my call: target]**
3. Every line is attributed: **You** (exact), or a remote speaker label.
4. Labels are fixable in the UI, and the fix applies everywhere.
5. Works with no network and sends nothing off the Mac.
6. Dictation latency does not regress while a meeting is being transcribed. This is a hard constraint: people dictate during meetings.
7. Meetings in Bangla (and English, and the two mixed) are transcribed.
8. A non-English transcript can be translated to English on request; the original is always kept.
9. When a meeting completes, a summary, decisions and an action-item list are produced on this Mac.
10. Speakers carry real names whenever the meeting app exposes them.

**Non-goals (v1)**
- Chat with the transcript.
- In-room meetings where everyone shares your mic, and a manual "start notes now" button. Owner agreed these come after calls work.
- Windows.
- Dictation in Bangla (this design is about meetings only).

**Constraint from the owner, 2026-11-07:** the language model for summaries, action items
and translation must be **under 1 GB** and understand Indic languages. LFM3-1.7B (3.5 GB)
was rejected on size.

**Added by the owner on 2026-11-07** (see section 11): meetings in Bangla and other
non-English languages; an optional translation of a transcript into English so a
memory can be built from it; a summary and an action-item list produced once the
meeting completes; real participant names from the meeting app where possible.

**Anti-goals** (failure even if it "works")
- The correction model rewrites what people said. Transcripts are verbatim apart from punctuation and capitalisation.
- Remote speech printed twice (once from the call, once as echo in the mic).
- A music track or notification sound transcribed as speech.
- Any audio or text leaving the Mac.
- Voiceprints stored without the owner opting in.
- Dictation key-up getting slower during a call.

## 4. Approach

### 4.1 Pipeline

```
mic track ───────────────┐                          ┌─ VAD segmenter ─┐
                         ├─ 16 kHz resample ─ per ──┤                 ├─ Parakeet (with left context)
system track (call app) ─┘     track                └─ (no ASR on silence)         │
                                                                                   ▼
                                       words + start/end times on the host clock
                                                                                   │
system track segments ── speaker embeddings ── online clustering ── speaker spans ─┤
                                                                                   ▼
                          echo suppression ─ word→speaker assignment ─ turn builder
                                                                                   ▼
                          events.jsonl (live, append-only) ─▶ Notes live view
                                                                                   ▼
                          final pass at call end ─▶ transcript.json (+ transcript.md)
```

### 4.2 Speaker attribution in layers

1. **Channel (exact, free).** Mic track = "You". System track = remote participants.
2. **Diarization of the system track.** Split remote speech into speakers by voice.
   Live labels are provisional ("Speaker 2"). A **final pass** at call end
   re-clusters every segment globally and relabels; ids are mapped to the live ids
   by time overlap so the UI does not reshuffle.
3. **Naming.** v1 is manual rename/merge/split in the UI. Later: calendar
   attendees as a pick list, then optional on-screen cues (conferencing app's
   active-speaker or captions via Accessibility).

Diarization is applied to the system track only in v1. The pipeline takes a track
as a parameter so the mic track can be diarized later for in-room meetings.

### 4.3 Echo (speakers, not headphones)

Without headphones the remote voice reaches the mic. Because the mic is recorded
unprocessed, the same sentence would appear as "You" and as the remote speaker.
v1 suppression: when a mic segment overlaps a system segment in time and its text
is a fuzzy match of the system text, drop the mic version; if the energy ratio
shows you are also talking (double-talk), keep both. Proper acoustic echo
cancellation is a fallback if this proves too lossy. **[my call]**

### 4.4 Call-app audio only

Change system capture from "the whole display" to **the call app's audio** (an
`SCContentFilter` that includes only the call application, as `MeetingController`
already knows its bundle id). For a browser call this means the whole browser, so
other tabs can still bleed; accepted for v1. **[my call]**

### 4.5 Where code lives **[my call]**

- **Python sidecar** owns ASR, VAD segmentation, diarization, and transcript
  assembly (`sidecar/meeting_*.py`). It is pure and testable with pytest and
  already has the models loaded.
- **Rust engine** forwards new commands (`meeting_start`, `meeting_audio`,
  `meeting_stop`) and events. No logic.
- **Swift bar** owns capture, resampling tap, persistence of events, and the UI.

One Parakeet instance serves both dictation and meetings, with **dictation having
priority** and meeting work cut into units short enough to yield. A second Parakeet
process is rejected: +2.5 GB on a 16 GB machine.

### 4.6 ASR scheme for meetings

The dictation scheme re-transcribes the whole recording on every round, which does
not scale to an hour. Use VAD-closed segments (existing `stream_vad.py`), each
transcribed in a window with ~20 s of audio before it, keeping only words that start
inside the segment. The repo's own measurements show Parakeet needs that left
context (pause cuts with 4 s context cost ~1.2 points of WER). A segment is force-cut
at ~30 s at the quietest nearby frame. Shared terms: the user dictionary and meeting
title words are passed as biasing terms through the existing `terms` command.

### 4.7 Diarization options (decide in the spike)

| Option | For | Against |
|---|---|---|
| A. sherpa-onnx: pyannote segmentation 3.0 + a speaker-embedding model | Handles overlapping speech. Windows build already ships sherpa-onnx. CPU, no GPU contention. | Clustering is offline; live mode needs our incremental wrapper. New pip dependency. |
| B. FluidAudio (Swift, CoreML) | In-process, Neural Engine (no GPU contention with dictation), has a streaming diarizer. | New dependency I could not verify here; version pinning; separate from the MLX stack. |
| C. Embed each VAD segment + online centroid clustering (own code, ONNX embedding model) | Smallest, simplest, easy to test. | Loses overlapped speech; weaker on short turns. |

Leaning: **start with C for live labels and A's embeddings/segmentation for the
final pass if the spike shows C is not enough.** Expect honest accuracy of roughly
15–25 % diarization error on 3–6 speaker calls; these are my estimates, not
measurements. **[my call, to be settled by the spike]**

### 4.8 Audio retention **[open, default is my call]**

Audio is written to a **temporary spool** while recording, because it enables crash
recovery and a more accurate final pass, then **deleted when the final transcript
is committed**. A setting, "Keep audio of meetings", keeps it and enables
click-a-line-to-hear. Default: off. Existing audio-only notes keep working and get a
"Transcribe" button that runs the same pipeline offline.

### 4.9 Data model

`Meetings/<id>/` keeps `metadata.json` (schema_version bumped) and gains:

- `events.jsonl`: append-only live log of committed segments (crash-safe).
- `transcript.json`: written atomically at the final pass.

```json
{
  "schema_version": 1,
  "meeting_id": "meeting_1730000000000",
  "language": "en",
  "speakers": [
    {"id": "you", "label": "You", "kind": "self"},
    {"id": "s1", "label": "Speaker 1", "name": null, "kind": "remote"}
  ],
  "turns": [
    {"id": "t1", "speaker": "s1", "track": "system",
     "start_ms": 12040, "end_ms": 15980, "provisional": false,
     "text": "Let's start with the budget.",
     "words": [{"w": "Let's", "start_ms": 12040, "end_ms": 12310, "conf": 0.97}]}
  ],
  "edits": []
}
```

User edits (rename, merge, reassign a line) are stored in `edits` and applied on
read, so re-running the pipeline never destroys them. `transcript.md` is rendered
from this on demand for export (also `.txt`, `.srt`, `.json`).

### 4.10 Notes UI

- Live view while recording: lines stream in, provisional ones dimmed.
- Detail view: coloured speaker turns with timestamps; rename/merge speakers; reassign
  a single line; search within and across meetings; copy and export.
- List rows show a one-line preview and speaker count.
- Honest empty states: "Transcribing…", "No speech detected", "Audio only (transcribe)".

### 4.11 Privacy and consent

Unchanged gates: off by default, ask before recording, auto-start opt-in. New: a
transcript is more searchable and more persistent than audio, so it follows the
existing retention window and the clear-everything button; apps on the private list
are still recorded and transcribed on request, but their transcript text is never
shown as a preview in the list or read for titles; voiceprints
(cross-meeting speaker recognition) are not stored in v1 and later only with an
explicit opt-in and a delete button. **[my call]**

## 5. Phases (revised 2026-11-07)

0. **Spike (throwaway).** Five questions, each answered with numbers: (a) which Bangla
   speech model, on real Bangla meeting audio from the owner; (b) which local language
   model for translation, summary and action items; (c) which diarizer; (d) what the
   meeting apps expose about who is speaking, by inspecting Zoom, Teams and Meet read-only
   during real calls; (e) dictation latency under concurrent meeting load, echo on laptop
   speakers, and call-app-only capture on Zoom, Teams and a browser.
1. **Offline pipeline, multilingual, You / Others.** Segment and transcribe existing
   `Meetings/<id>` folders behind a `MeetingASR` interface (Parakeet for English, the
   spike's winner for Bangla, a per-meeting language setting with an Auto option). Basic
   echo suppression, call-app-only capture, transcript shown in Notes, "Transcribe" on
   old notes. Immediately useful and testable on files.
2. **After-the-call intelligence.** Summary, decisions and action items from any
   transcript, run in the background when a meeting completes; "Translate to English" for
   non-English transcripts; regenerate after speakers are renamed. Needs the new local
   language model (section 11.3).
3. **Live.** Tap live buffers, stream segment events, priority scheduling against
   dictation, spool and crash recovery, delete audio after the final pass, live view.
4. **Remote speakers by voice.** Diarization with provisional live labels and the final
   re-cluster; rename, merge, reassign.
5. **Real names.** Speaker cues from the meeting app (section 11.4) fused with the
   diarization clusters; calendar attendees as a pick list.
6. **Export and search.** md, txt, srt, json; cross-meeting search.
Later: in-room meetings and a manual start button (after calls work), other languages
beyond the spike's, opt-in voiceprints.

## 6. How we will know it works

- **Fixtures.** Public meeting audio with reference transcripts and speaker labels
  (AMI-style), plus synthetic calls built from the repo's existing two-voice `say`
  approach with known truth, plus a recorded echo case.
- **Metrics and targets (my guesses, to confirm in the spike):**
  - Word error rate on the system track within ~2 points of whole-file Parakeet.
  - Diarization error ≤ 25 % on 2–4 remote speakers; speaker count within ±1.
  - Live line latency (end of speech → shown) ≤ 6 s p95.
  - Final transcript ready ≤ 10 s after stop for a one-hour call.
  - Dictation key-up latency while a meeting transcribes: median not worse than +10 ms
    versus idle.
  - Zero duplicated lines in the echo fixture.
- **Tests first** (TDD) for the pure parts: timeline/offset mapping, word→speaker
  assignment, turn merging and smoothing, echo suppression, edit application.
  `bar/Tests/MeetingTests.swift` and `tests/test_*.py` are the homes.

## 7. Risks

| Risk | Mitigation |
|---|---|
| GPU contention makes dictation slower | Priority scheduling, short work units, ANE/CPU diarization, measured gate in the spike |
| 16 GB memory pressure | One Parakeet; diarization models are tens of MB; measure resident size |
| Echo defeats "You vs others" | Echo suppression, fixture, AEC fallback; headphones are unaffected |
| Diarization is wrong on short or overlapping turns | Provisional labels, final re-cluster, cheap UI fixes, honest "Speaker N" naming |
| Bangla accuracy is much lower than English; translation compounds the errors | Pick the engine on the owner's own audio; say so in the UI; keep the original beside any translation (section 11) |
| Long meetings: thermals and battery | No ASR on silence; measure a 60-minute run |
| Crash mid-meeting | Append-only `events.jsonl` + audio spool + recovery on next launch |
| Browser calls still bleed other tabs' sound | Accepted v1; VAD plus diarization treat it as another speaker |

## 8. Left to the builder

Exact VAD thresholds, chunk sizes for the tap, the embedding model choice within the
spike, clustering thresholds, IPC message shapes, UI visual design (use the existing
Notes style), file layout of the spool.

## 9. Owner's answers (2026-11-07)

1. **Languages:** meetings can be in other languages, especially Bangla. Later, offer to
   translate non-English notes into English so a memory can be built from them.
2. **Audio:** yes, transcript only; the audio is a temporary spool deleted after the final
   pass, with an opt-in to keep it.
3. **Speaker names:** wants the best way to detect who is speaking in the popular meeting
   apps (answered in section 11.4).
4. **In-room meetings and manual start:** yes, after calls work.
5. **Summaries and action items:** prepared once the meeting completes.

Still open: see section 11.6.

## 10. Decisions added after the builder check **[my calls unless noted]**

**Defaults (confirmed by the owner in section 9).** Audio is a temporary spool deleted
after the final pass (opt-in to keep it); manual speaker rename is always available; no
in-room mode and no manual start until calls work. Superseded by section 11: languages,
summaries and speaker names.

**What a failed spike means.** The spike's numbers decide scope, not whether the
project happens:
- Dictation latency gate missed (median key-up worse by more than +10 ms while a meeting
  transcribes): live transcription (Phase 2) ships as "transcribe in small units only
  while no dictation is active, and finish after the call". The offline pipeline
  (Phase 1) is unaffected, so there is always a working fallback.
- Diarization misses its error target: Phase 3 ships with the "Speaker N" labels marked
  as approximate in the UI and the rename, merge and reassign tools as the main path;
  the You / Others split stays exact either way.
- Echo suppression leaves duplicate lines in the fixture: add acoustic echo cancellation
  against the system track before shipping Phase 1 to anyone not on headphones.

**Call-app-only capture (4.4).** Match the detected bundle id and its helper processes
(a process whose bundle id has the detected id as a prefix, such as Chromium or Zoom
helpers) when building the filter. If no running application matches, fall back to the
whole-display filter exactly as today and record `system_source` in `metadata.json` so
the transcript can say which was used. Never fail the recording over this. The change is
for all meeting recordings, since the audio is what gets transcribed. The risk to test
in the spike: a call that goes silent because the audio comes from a process outside the
filter.

**Dictation priority (4.5).** Simple queue, no mid-inference preemption. Meeting work is
cut into units of at most 10 s of audio; a dictation request waits for at most the unit
in flight (expected well under a second on this hardware, to be measured). The sidecar
serves dictation requests ahead of any queued meeting unit.

**Private-list apps (4.11).** Transcribed exactly like other calls, but excluded from
cross-meeting search and from list previews. Exporting is allowed because the owner does
it deliberately.

**Retention.** A meeting's transcript follows the existing retention window and the
clear-everything button. The temporary audio spool is deleted at the final pass
regardless of the window; audio kept by the opt-in setting follows the window too.

**Old folders and downgrades.** New fields are additive and optional; an older app reads
a new folder as "audio only" and ignores the rest.

**Edits survive re-clustering.** Edits are anchored to a time range (`start_ms`,
`end_ms`) and a speaker id, not to turn ids, so a final pass that rebuilds the turns can
re-apply them. Where a time range no longer lines up, the edit is kept in `edits` and
shown as "needs review" rather than dropped.

## 11. Languages, translation, summaries and speaker names (added 2026-11-07)

Research notes below come from web searches and model cards on 2026-11-07. None of it
was run here. Numbers are quoted as published and are not comparable across sources.

### 11.1 Bangla speech recognition

Parakeet TDT v2 is English only, so it cannot be the only engine. The code gets a
`MeetingASR` interface; Parakeet stays the English engine (fast, already resident), and a
second engine handles Bangla. Candidates:

| Candidate | What I found | Concern |
|---|---|---|
| Whisper large-v3 fine-tuned for Bengali (for example BuzzASR/bengali) | Card reports roughly 20–32 % word error on FLEURS and Common Voice 25; the table's column labels are ambiguous. A different community fine-tune reports about 44 % on FLEURS. | Licence of each fine-tune to be checked. Whisper hallucinates on silence and is weaker at word timestamps than Parakeet, so our VAD gates every segment. |
| BengaliAI fine-tuned Whisper medium | Best result (0.377 word error, private test) in a long-form Bangla ASR and diarization study (arXiv 2602.21741), where SeamlessM4T did worse than 0.60. | Still about a third of words wrong on hard long-form audio. |
| Omnilingual ASR (Meta, Apache-2.0; CoreML and MLX builds via the speech-swift project) | Covers Bengali script (`ben_Beng`). Paper reports it beating Whisper-large on aggregate multilingual benchmarks. | I found no Bengali-specific error rate. |
| AI4Bharat IndicConformer 600M | MIT, trained on 22 Indian languages; one practitioner chose it for code-switched call audio. | One case study, no benchmark found; not an Apple-silicon-ready runtime as far as I know. |
| Meta MMS | Wide coverage. | CC BY-NC 4.0: **excluded**. |

No public head-to-head on Bengali exists in what I found, so the spike runs the
candidates on **the owner's own Bangla meeting audio** (with the participants' consent,
or recordings the owner made of themself plus a colleague). Set expectations honestly:
even the best published models get a meaningful share of Bangla words wrong on real
meeting audio, so transcripts will be rougher than English ones, and Phonon should say
so in the UI.

Mixed Bangla and English in one sentence is common in South Asian meetings. The
per-meeting language setting is **English | Bangla | Auto**. Auto runs language ID on the
first speech of each track and re-checks per segment; whether to split mixed segments or
send them to the Bangla engine is a spike question.

Memory: Whisper large-v3 or Omnilingual 1B/3B adds roughly 1.5–3 GB on a machine that
already holds Parakeet and the refiner (about 5 GB). The Bangla engine loads only when a
non-English meeting starts and unloads after the final pass. To be measured on 16 GB.

Speaker embeddings are largely language independent, so diarization is expected to work
on Bangla; the same arXiv study covers Bangla diarization and is required reading for the
spike.

**Results (2026-11-15 and 2026-11-16, the owner's own Bangla and English call; superseding the "no
public head-to-head" and "untested" wording above).** The call is about 6.4 minutes, its microphone
track is silent, so only the call track was used, cut into 39 ten-second clips. There is no reference
transcript, so no word error rate: quality was judged by the share of output letters in the Bengali
script and by reading. Parakeet v3 produced no Bangla; Whisper large-v3-turbo invented text (277 s for
382 s of audio); Omnilingual CTC 300M (CoreML and MLX), 1B and 3B (MLX, real-time factor 0.06 for 300M and
1B, 0.16 for 3B): 13%, 25% and 71% Bengali-script characters, 3B under-transcribing about 10 of 39 clips;
LFM3-Audio-2B (4-bit): Bengali is not among its languages, output romanised or in other scripts, 3 clips
looped; Gemma 4 E2B (section 11.9): 87% to 89%. Gemma 4 E2B Q4_0 on llama.cpp was chosen (owner, 2026-11-17)
and is built: `2026-11-17-gemma-meeting-languages-design.md`. Measured later through the real engine with the
pinned llama.cpp b12132 (2026-11-23, 16 GB M3): 89.3% Bengali-script letters over the whole call (95.6% in the first run if
the sentences the guards flagged are left out; the 90% gate is missed by 0.7 points on a code-switched
call), speed 0.14 to 0.16 of the audio length plus 4 to 11 s to load, silence sends nothing. Bangla word
error is still unmeasured (it needs about 10 clips corrected by hand). The other languages in the picker are
unverified except English.

### 11.2 Translation to English

An on-request action on a finished non-English transcript: "Translate to English". The
original text is never replaced. Stored beside it as `translations.en` per turn, so
timestamps, speakers and edits carry over; exports can include either or both. The
English version is the input for building memory later.

Quality warning: translation runs on top of speech recognition output that already has
errors, so errors compound. The UI says "machine translation of an automatic
transcript". Engine: the same local language model as 11.3, to be benchmarked on Bangla in
the spike. NLLB is CC BY-NC and is excluded. Whisper's own translate task is a fallback
to measure, not the plan.

What "memory" means (a Phonon feature, Claude memory, something else) is unspecified;
this design only guarantees a clean English transcript, summary and action items per
meeting that something else can consume. **[open]**

### 11.3 Summary and action items when the call ends

- Trigger: the final transcript is committed. Runs in the background at low priority,
  never during a dictation, and shows "Summarising…" on the meeting.
- Output `summary.json` beside `transcript.json`:
  `summary` (short prose), `decisions[]`, `action_items[]` with `text`, `owner` (speaker
  id and name when known), `due` when stated, and `evidence` (turn time ranges) so every
  item links to the line that produced it, `open_questions[]`, plus the model name and
  version used.
- Language: English by default, from the English translation for non-English meetings
  (also built automatically when summarising), with a setting to write it in the meeting's
  language.
- Long meetings: summarise in windows, then combine; evidence time ranges are kept through
  the combine step.
- Regenerate: renaming speakers offers "Regenerate summary", because action-item owners
  are only as good as the names.
- Model: the existing correction model is a dictation rewriter and **must not** be used
  for this. A new general local language model is needed; candidates are open-weight
  Gemma- or Qwen-class models of a few billion parameters, picked by the spike on
  Bangla-to-English quality, summary quality and memory. It is downloaded only on the
  owner's consent, loaded after the call, and unloaded when done so it never sits beside
  the Bangla speech model on a 16 GB Mac. Everything stays local; there is no remote
  provider option, matching the README's stance.
- **Tested 2026-11-07: the existing refiner is not good enough.** See 11.7.

### 11.4 Detecting who is speaking in the popular meeting apps

**Priority apps (owner, 2026-11-07): Zoom, Teams, Google Meet, in that order of
evidence, not of importance.** Spike 0d inspects all three first; other apps get voice
clustering and manual naming only.

**Answer: no single method works everywhere. The best approach is to combine two signals:
voice clustering (works in every app, gives anonymous speakers) and speaker cues read from
the meeting app (gives names, but is app-specific and fragile), and to match them by
time.** Granola, the closest bot-free product, works this way: names from the meeting
app, with generic labels as the fallback.

Per app, ranked by how reliable I expect it to be:

| App | Best source of "who is speaking" | Notes |
|---|---|---|
| Zoom desktop app | Participant names and the active-speaker indicator, read through macOS Accessibility. | Granola does this, only for the desktop app, not Zoom in a browser. One open-source reader supports English and Spanish labels only, so a non-English Zoom UI is a risk. |
| Google Meet (browser) | Read the page through Accessibility: live captions carry speaker names, and the active-speaker tile is highlighted. | Granola needs a browser extension for Meet; others read the Accessibility tree. Phonon already reads browser Accessibility trees (`BrowserPage.swift`). Names via captions depend on captions being on and may be limited to people Meet captions; Meet's labels change without notice. A browser extension is a fallback, not a plan (distribution cost). |
| Microsoft Teams desktop | Not established. Needs inspection of the new Teams client's Accessibility tree during a call to see whether names and a speaking state are exposed. | Granola requires the Teams desktop app. Teams in a browser is unverified. |
| Anything else (Webex, Slack huddles, WhatsApp, a web app not on the list) | Voice clustering only, plus calendar attendees and manual naming. | |

**How the two signals combine.** The cue reader emits `(name, speaking, host-time)` a few
times a second while recording. Each diarization cluster is assigned the name whose
"speaking" intervals overlap that cluster's speech most, with a one-to-one constraint, a
confidence score, and a lag allowance (cues trail the audio). Below a confidence floor,
the cluster stays "Speaker N" and the UI offers the call's participant list to pick from.
Clusters give accurate turn boundaries; cues give names; neither alone is good enough.
The one-to-one case needs no cues: a two-person call has exactly one remote speaker, and
the calendar or participant list names them.

**Constraints.**
- Needs the Accessibility permission Phonon already requests. Reading participant names is
  new data, so it is a separate opt-in ("Read participant names from the call window").
- Apps on the private list are never read for cues.
- Names live only in that meeting's transcript. Remembering a person's voice across
  meetings is a voiceprint and stays off unless the owner opts in later.
- Prefer structural cues (element roles and position in the tree, a "speaking" attribute)
  over label text, so a different UI language does not break it. This is a design intent
  that the spike must prove per app.
- Each reader is a separate small module with a kill switch, because app updates will
  break them. A broken reader degrades to "Speaker N", never to a failed transcript.

**Spike (0d).** During a real call in each of Zoom, Teams and Meet, dump the Accessibility
tree read-only and answer: are participant names exposed, is there a speaking state, how
often does it update, and what changes with the UI language and with captions on or off.
Order the readers by what the owner actually uses.

### 11.5 Data model additions

`transcript.json` turns gain `language`, `text_original` (when the turn was machine
translated) and `translations: {"en": "..."}`. Speakers gain `name_source`
(`manual | app_cue | calendar`) and `confidence`. New file `summary.json` as in 11.3. All
additions are optional, so older readers ignore them.

### 11.6 Still open

1. ~~Which meeting apps?~~ Answered: Zoom, Teams, Google Meet.
2. Can you provide Bangla (and mixed Bangla-English) meeting audio for the spike, with
   the participants' consent? Without real audio the model choice is a guess.
3. What should "memory" be, so the English output is shaped for it?
4. Is a new language model download of a few GB acceptable for summaries and translation?

### 11.7 Test of the existing refiner on summaries and action items (2026-11-07)

Run: the installed Phonon refiner 1.7B (`Infatoshi/phonon-refiner-1.7b`) loaded with the
pinned `mlx-lm==0.31.3` and the repo's vendored LFM3 definition, greedy decoding, on two
invented meeting transcripts with known answers: a 177-word standup (3 action items,
1 decision) and a 897-word planning meeting (6 action items, 3 decisions, plus a retracted
commitment, an unconfirmed maybe, and an off-topic tangent). Files and ground truth are in
the session scratchpad (`sumtest/`). Two transcripts and a handful of prompt styles is a
small sample, so this shows the model is unsuitable rather than measuring by how much.

| Prompt style | Result |
|---|---|
| Instructions in the system prompt | Ignored. The model re-types the transcript with light cleanup, because that is the only task it was fine-tuned for. |
| Instructions after the transcript | Same: re-types the transcript. |
| Answer forced to start with "Action items:" | **Standup:** 2 of 3 items, one given to the wrong person (Aisha instead of Priya), one sub-request missed. **Planning:** all 6 real items appear among 20+ lines. The rest are duplicates, copied first-person quotes ("I'll do the press release with legal"), the retracted item (Tom's press release), a fabricated one ("I'll do the pen test with legal"), and it ends in a repetition loop. |
| Forced "Summary: In this meeting," | Fluent but thin, and wrong in places: the standup summary says Priya and Marcus "asked Aisha" to do something Aisha asked Marcus to do; the planning summary omits why the date moved. |
| Forced "Decisions:" | The three real decisions are present, bundled into one item, followed by action items and a tangent mislabelled as decisions. |

**Why, and the limit.** The model is a 1.7B LFM fine-tuned on 76,960 transcript-cleanup
examples at a maximum length of 1,024 tokens. The planning transcript alone is about 1,500
tokens, and a one-hour meeting is roughly 10,000 words, many times past anything it saw.
It has no summarisation or extraction behaviour left to prompt for; forcing a prefix
reveals a weak, extractive remnant that copies speech, cannot tell a retracted commitment
from a live one, and fabricates.

**Conclusion.** Do not use the refiner for summaries or action items. It also cannot be
used for Bangla-to-English translation by the same logic. Phase 2 needs a general
instruction-following local model; the spike compares a few candidates (a few billion
parameters, open weights, Bangla input quality included) on these same two fixtures plus
real meetings, scoring action-item precision and recall, wrong-owner and fabricated-item
counts, and handling of retracted commitments. Downloading candidates needs the owner's
go-ahead.

### 11.8 Small-model round (2026-11-07)

Same two English fixtures plus a Bangla version of the standup. I wrote the Bangla myself,
so it is a probe of understanding, not real speech or real ASR output. One prompt,
instructions in the system prompt, greedy decoding, Qwen3 thinking switched off.

**Qwen3-1.7B 4-bit (0.98 GB, `mlx-community/Qwen3-1.7B-4bit`):**

| Test | Result |
|---|---|
| English standup | 1 of 3 action items right. Gave "move the review" to Aisha (it is Priya's), missed the portal question and the invite update, and listed "the invoice will be voided" as a decision. |
| English planning meeting | **5 of 6 real action items, no fabricated items, no loop, and Tom's retracted press release correctly left out.** Missed Priya's press release. Wrote "version 1.0" for 1.1, listed tasks as decisions, duplicated one item. |
| Bangla standup | **Fails.** Garbled names ("Markas", "Prinya"), said the review stays on Thursday (it moved to Friday), wrong action items. |

So at this size an English-only summary is usable with review, and Bangla comprehension is
not. Bangla also costs about 6.5 times the tokens of English for the same meeting (1,172
tokens for 177 words), so a one-hour Bangla meeting is far too long to read directly.

**Design consequence: translate first, summarise second.** Bangla goes through a dedicated
translation model into English text, and the English summariser works on that. The two jobs
want different models.

Candidates under 1 GB (sizes as listed on Hugging Face):

| Model | Size | Job | Notes |
|---|---|---|---|
| Qwen3-1.7B 4-bit | 0.98 GB | English summary, action items | Tested above. |
| Qwen3-0.6B 4-bit | 0.35 GB | English summary | Smaller and weaker; untested. |
| Gemma 3 1B 4-bit | 0.77 GB | English summary | Google's multilingual claim covers the 4B and up; 1B coverage of Bengali unverified. Untested. |
| LFM2-700M 4-bit | 0.42 GB | English summary | Languages listed for the LFM2 family do not include Bengali as far as I found. Untested. |
| IndicTrans2 distilled 200M (Indic to English) | 0.92 GB as published (fp32); about half that in fp16 | Bangla to English translation | AI4Bharat, MIT licence, built for 22 Indic languages including Bengali. Needs its own tokenizer and a PyTorch-style runtime, so a conversion to something lighter is an engineering item. Untested. |
| Sarvam-1 2B 4-bit | 1.43 GB | Indic summaries | Indic-focused, but over the 1 GB limit. |

Not used: NLLB and MMS (non-commercial licences), LFM3-1.7B (3.5 GB).

The 1 GB limit is read here as applying to the language models. The Bangla speech model
(section 11.1) is a separate, larger budget decision that is **[open]**.

### 11.9 Gemma 4 (checked on Hugging Face 2026-11-07)

Gemma 4 is the latest Gemma generation; I found no Gemma 5 release. Apache-2.0. Sizes: E2B,
E4B, 12B, 26B-A4B (mixture of experts), 31B. The model card says 35+ languages out of the
box, pre-trained on 140+, and audio input (speech recognition and speech-to-translated-text)
on E2B, E4B and 12B. I did not find whether Bengali is among the 35+, nor the length limit
of an audio clip.

**None is under 1 GB.** The smallest MLX 4-bit build is `mlx-community/gemma-4-e2b-it-4bit`
at **3.55 GB** (E2B has 5.1 billion parameters counting its embedding tables); E4B 4-bit is
5.15 GB. This conflicts with the owner's 1 GB limit for language models. Untested: whether
Gemma 4 E2B understands Bangla well enough to justify relaxing the limit. If it does, one
model could cover Bangla translation, summaries, action items and possibly speech
recognition, loaded only after a call and unloaded afterwards. Needs a newer `mlx-lm` than
the 0.31.3 the refiner pins, to be checked.

**Results (2026-11-15 to 2026-11-23; this supersedes "I did not find whether Bengali is among the
35+", "nor the length limit" and "Untested" above).** Google publishes no per-language speech list; the
audio limit is 30 s per clip. On the same 39 clips of the owner's call (section 11.1): the MLX 4-bit build
(`mlx-community/gemma-4-e2b-it-4bit`, 3.58 GB; needed the original model's audio processor settings,
the conversion's were broken) gave 87% Bengali-script characters with fluent sentences, numbers and
English words handled, 6.4 s per 10 s clip including load, a few stray CJK, Myanmar or Devanagari
characters, and invented text on silence and noise. The llama.cpp build
(`ggml-org/gemma-4-E2B-it-GGUF`, Q4_0 2.71 GB plus the audio part Q8_0 0.53 GB, run with `llama-server
--jinja --reasoning off` and `input_audio`) was about as good: 89%, punctuation, 6 stray characters
against 19, 0.8 to 2.2 s per clip warm; 2 clips came back in English and 1 noisy clip looped to about
2,000 characters, which the output guards now catch. **Gemma 4 E2B Q4_0 on llama.cpp was chosen.** The
pinned b12132 release runs it (127 characters in 2.3 s for a 10 s clip, server about 1.9 GB resident).
Through the engine (2026-11-23): peak resident 2.1 to 3.4 GB, real-time factor 0.14 to 0.16, model load
4 to 11 s. The 1 GB limit on language models was relaxed for it by the owner's decision. Cleanup and
action items run on the same server; with a job running, dictation was measured 88 to 466 ms slower at
the median on a swapping 16 GB Mac, accepted by the owner with a memory gate and Pause and Stop
controls (SPEC "Meeting notes (macOS)").

Cache cleanup done: removed LFM3-1.7B and Qwen3-1.7B-4bit from the Hugging Face cache
(4.5 GB). `hf cache prune` must not be run: its preview lists Phonon's own refiner and
Parakeet as deletable.
