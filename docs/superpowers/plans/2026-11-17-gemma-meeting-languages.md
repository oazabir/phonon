# Gemma Meeting Languages, Cleanup and Action Items Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** After a call, Phonon transcribes it in the language the user picked (Gemma 4 E2B through a shared llama.cpp server), cleans the transcript with Gemma, and lists follow-ups and per-person action items.

**Architecture:** A new shared Rust crate `phonon-gemma` owns one pinned `llama-server` (Gemma Q4_0 plus its audio part), the language table, clip planning, output guards and a local HTTP client. The macOS engine (`phonon-core`) runs non-English meeting spans and text jobs through it on a worker thread, under the existing dictation-priority queue. Swift keeps recording, cleanup and action-item orchestration and the Notes UI, and talks to the engine over the existing JSON-lines protocol.

**Tech Stack:** Rust (workspace crates, `ureq`, `sha2`), llama.cpp b12132 `llama-server` with `libmtmd`, Swift 5.9 / SwiftUI (`bar/`), XCTest, JSON-lines engine protocol.

**Spec:** `docs/superpowers/specs/2026-11-17-gemma-meeting-languages-design.md` (approved 2026-11-17). Executors read both. Background: `docs/superpowers/specs/2026-11-07-meeting-transcription-design.md`.

**One addition to the spec (flag for the owner):** the spec's section 5.3 moves the generic parts of `phonon-win/src/fetch.rs` into `phonon-gemma`. This plan puts them in a small separate crate `phonon-fetch` instead, so `phonon-win` does not depend on a Gemma crate for downloads. Same intent, one more crate. Task 6.

## Global Constraints

Commit steps below run only when the owner has asked for commits; otherwise skip them and leave changes in the working tree.

- Gemma files (Hugging Face `ggml-org/gemma-4-E2B-it-GGUF`, revision `2a8538c2e2d4687953a86c422c7c623cfd022880`, licence apache-2.0): `gemma-4-E2B-it-Q4_0.gguf`, 2,841,481,184 bytes, sha256 `8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52`; `mmproj-gemma-4-E2B-it-Q8_0.gguf`, 557,368,096 bytes, sha256 `042cc2561806cd3b5cb5efb25cab76911e3100c43cc09d854904f921924b1429`.
- Runtime: llama.cpp release `b12132`, macOS arm64 asset sha256 `0f7b107b860d3e9b7066ddc2b90e2f417641a4fd5f37355a603a1e52a98dc461` (already pinned in `MeetingCleanupManifest` and `phonon-win/src/manifest.rs`). It has `libmtmd`; whether it runs Gemma 4 audio is **unverified until Task 0**. A pin change touches the refiner and the iPhone/Android builds (b10726 once lacked the refiner's `lfm3` architecture).
- Server flags: listen on `127.0.0.1` only; `--jinja --reasoning off`; each request also sends `chat_template_kwargs {"enable_thinking": false}`; temperature 0.
- ASR prompt (Google's): `Transcribe the following speech segment in {Language} into {Language} text.` Auto: `Transcribe the following speech segment in its original language.`
- Clips: audio 16 kHz mono; target 10 s, never over 15 s (Gemma's own limit is 30 s); a clip with no 20 ms frame above -50 dBFS RMS is never sent; `max_tokens` = clip seconds x 12.
- Memory: Macs with under 12 GB physical memory get no Gemma features (non-English languages greyed out: "Needs a Mac with 16 GB of memory"); memory gate waits for about 4.5 GB available, and gives up after 30 minutes with "Not enough free memory. Close some apps and tap Retry".
- Settings: `settings.json` key `meeting_language` (string, default `"en"`), no schema bump. `metadata.json` optional `language`; missing means `en`. `actions.json` `schema_version` 1.
- English meetings keep Parakeet for transcription and the refiner plus LoRA for cleanup, unchanged, until Gemma cleanup passes a blind comparison.
- No audio or text leaves the Mac; logs carry ids, counts and timings only, never text. Downloads only after a click, with the size shown.
- Dictation key-up latency while a meeting job runs: median not worse than +10 ms versus idle.

## Review Focus

Failure modes the spec implies but no task's main tests cover. Each has a pinning test in the task named.

1. A span with no speech (silence, or shorter than one clip) must return no sentences and send no request. Task 2 (`silent_span_plans_no_clips`), Task 8.
2. The engine restarts, or the bar re-sends a span, while one is in flight: the Gemma slot must free and the span run once. Task 7 (`a_resent_gemma_span_is_not_run_twice`).
3. A call starts by itself while Gemma is missing or the Mac has 8 GB: record normally, queue the transcript, never download, never crash. Task 11 (`autostart_without_gemma_records_and_queues`).
4. Right-to-left and no-space languages (Arabic, Hebrew, Chinese, Japanese, Thai): sentence splitting, the script guard and the cleanup recall check must work. Tasks 3, 4, 13.
5. Quitting the app, or a crash, must not leave an orphan `llama-server` holding 3 GB; a corrupt or truncated download must fail the SHA check and leave nothing that looks installed. Tasks 5, 6.

---

## File Structure

New:
- `crates/phonon-fetch/` (`src/lib.rs`): `Asset`, `Component`, `Unpack`, `fetch_component`, SHA-256 check; extracted from `phonon-win`.
- `crates/phonon-gemma/`: `src/lib.rs`, `langs.rs`, `prompt.rs`, `clips.rs`, `guard.rs`, `sentences.rs`, `client.rs`, `server.rs`, `assets.rs`, and `data/languages.json` (one source for Rust and Swift).
- `crates/phonon-core/src/gemma.rs`: the engine's Gemma host (worker thread, commands, events).
- `scripts/gemma_runtime_check.sh`: Task 0 check; `scripts/gemma_gate_report.sh`: Task 17.
- `bar/Sources/MeetingLanguages.swift`, `MeetingLanguagePicker.swift`, `GemmaModelLink.swift`, `GemmaDownloadSheet.swift`, `EngineLlmRuntime.swift`, `MeetingActions.swift`.
- Tests: `bar/Tests/MeetingLanguageTests.swift`, `MeetingGemmaTranscribeTests.swift`, `GemmaCleanupTests.swift`, `MeetingActionsTests.swift`.

Modified: `Cargo.toml` (workspace members), `crates/phonon-win/src/{fetch,manifest}.rs`, `crates/phonon-core/{Cargo.toml,src/lib.rs,src/meeting.rs}`, `bar/Sources/{AppData,MeetingRecording,MeetingController,MeetingTranscriber,MeetingCleanup,MeetingCleaner,MeetingPopup,Notes,PhononBar,MainWindow}.swift`, `SPEC.md`.

---

## Phase 0 — Verify the runtime

### Task 0: Prove the pinned llama.cpp runs Gemma 4 audio

**Files:**
- Create: `scripts/gemma_runtime_check.sh`

**Interfaces:**
- Produces: `scripts/gemma_runtime_check.sh <llama-dir> <gguf-dir> <wav>` exits 0 and prints `OK <seconds>s <chars> chars` when the server starts, `/health` is ok, a base64 `input_audio` request returns non-empty text, and the text contains neither `Thinking Process` nor `<channel|>`; exits 1 with the reason otherwise.

- [ ] **Step 1: Write the script.** It starts `<llama-dir>/llama-server -m <gguf-dir>/gemma-4-E2B-it-Q4_0.gguf --mmproj <gguf-dir>/mmproj-gemma-4-E2B-it-Q8_0.gguf -ngl 99 --jinja --reasoning off --host 127.0.0.1 --port 8123 -c 4096`, waits up to 120 s for `/health`, posts the ASR prompt plus the WAV as `input_audio` (format `wav`) to `/v1/chat/completions` with `temperature 0, max_tokens 400`, and always kills the server on exit (trap).
- [ ] **Step 2: Run it against the pinned release** (extracted from `llama-b12132-bin-macos-arm64.tar.gz`; GGUFs from the spike's `gguf/` folder) on a 10 s WAV the owner supplies.
  Run: `scripts/gemma_runtime_check.sh <llama-b12132-dir> <gguf-dir> <clip.wav>`
  Expected: `OK ...`. **If it fails** (unknown model architecture, no audio support, `--reasoning` unknown): find the newest llama.cpp release that passes, record its tag, sha256 and size in the design doc section 12 and in this plan's Global Constraints, change `LLAMA_BUILD` in `crates/phonon-win/src/manifest.rs` and `MeetingCleanupManifest.runtime` in `bar/Sources/MeetingCleanupRuntime.swift`, and run `cargo test -p phonon-win` and `swift test --filter MeetingCleanupTests` before going on. Stop and ask the owner if the new release breaks the refiner.
- [ ] **Step 3: Record the result** (tag, speed on the clip, resident memory from `ps -o rss`) as a short dated paragraph at the end of design doc section 3.
- [ ] **Step 4: Commit** `scripts/gemma_runtime_check.sh` and the doc.

---

## Phase 1 — Shared crate

### Task 1: `phonon-gemma` crate, language table, prompts

**Files:**
- Create: `crates/phonon-gemma/Cargo.toml`, `src/lib.rs`, `src/langs.rs`, `src/prompt.rs`, `data/languages.json`
- Modify: `Cargo.toml` (add `"crates/phonon-gemma"` to `members`)
- Test: inline `#[cfg(test)]` in `langs.rs`, `prompt.rs`

**Interfaces:**
- Produces:
  ```rust
  pub struct Language { pub code: &'static str, pub name: &'static str, pub engine: Engine, pub script: Script, pub verified: bool }
  pub enum Engine { Parakeet, Gemma }
  pub enum Script { Latin, Bengali, Devanagari, Arabic, Hebrew, Greek, Cyrillic, Tamil, Telugu, Kannada, Malayalam, Gujarati, Gurmukhi, Thai, Han, Kana, Hangul }
  pub fn languages() -> &'static [Language];            // from data/languages.json via include_str!
  pub fn language(code: &str) -> Option<&'static Language>;
  pub const AUTO: &str = "auto";
  pub fn asr_prompt(code: &str) -> String;               // the Global Constraints wording; unknown code or "auto" -> original-language form
  ```
- `data/languages.json` is `[{"code","name","engine","script","verified","aliases"?}]` (`aliases` optional, an array of extra search names; `bn` has `["Bangla"]`; `Language` gains `pub aliases: &'static [&'static str]`), English first (`engine: "parakeet"`, `verified: true`), then Bengali (`verified: true`), then the rest in the spec section 6 order, `auto` last (`engine: "gemma"`). Swift reads the same file (Task 10).

- [ ] **Step 1: Write failing tests:** `table_has_42_languages_plus_auto` (English plus the 41 languages of the spec's section 6 list, then `auto`: 43 rows), `codes_are_unique`, `english_is_first_and_parakeet`, `only_english_and_bengali_are_verified`, `asr_prompt_bn_is_exact` (equals `"Transcribe the following speech segment in Bengali into Bengali text."`), `asr_prompt_auto_uses_original_language`, `every_non_english_row_has_a_script`.
- [ ] **Step 2: Run** `cargo test -p phonon-gemma` — Expected: FAIL (crate missing).
- [ ] **Step 3: Implement** the crate skeleton and `langs.rs`/`prompt.rs`; parse the JSON once with `serde_json` in a `OnceLock`.
- [ ] **Step 4: Run** `cargo test -p phonon-gemma` — Expected: PASS.
- [ ] **Step 5: Commit** `feat(gemma): language table and ASR prompts`.

### Task 2: Clip planner

**Files:**
- Create: `crates/phonon-gemma/src/clips.rs`
- Test: inline tests

**Interfaces:**
- Consumes: nothing.
- Produces:
  ```rust
  pub struct Clip { pub start: usize, pub end: usize }       // sample indices into the span, 16 kHz
  pub struct ClipOptions { pub target_s: f32, pub max_s: f32, pub gate_dbfs: f32 }   // defaults 10.0, 15.0, -50.0
  pub fn plan_clips(samples: &[f32], mute: &[std::ops::Range<usize>], opts: &ClipOptions) -> Vec<Clip>;
  pub fn blank(samples: &mut [f32], mute: &[std::ops::Range<usize>]);   // zero the ranges
  ```
  `plan_clips` first blanks the mute ranges on a copy, drops stretches with no speech frames, cuts at the quietest 20 ms frame within +-2 s of `target_s`, never longer than `max_s`, and returns only clips containing a frame above the gate.

- [ ] **Step 1: Write failing tests:** `silent_span_plans_no_clips`; `short_speech_is_one_clip` (3 s tone burst); `long_speech_cuts_near_10s_in_a_pause` (25 s of tone with a 0.3 s gap at 9.4 s: first cut inside the gap); `no_clip_over_15s_without_any_pause` (30 s unbroken tone: every clip <= 15 s); `muted_dictation_is_blanked` (tone with a muted 4 s range: no clip covers samples inside it that were above the gate only there); `clips_do_not_overlap_and_stay_in_range`.
- [ ] **Step 2: Run** `cargo test -p phonon-gemma clips` — FAIL.
- [ ] **Step 3: Implement** `plan_clips`, `blank` (frame RMS over 20 ms, dBFS = 20*log10(rms)).
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(gemma): clip planner`.

### Task 3: Output guards

**Files:**
- Create: `crates/phonon-gemma/src/guard.rs`
- Test: inline tests

**Interfaces:**
- Consumes: `Script` from Task 1.
- Produces:
  ```rust
  pub struct Verdict { pub text: String, pub ok: bool, pub reason: Option<Reason> }
  pub enum Reason { Loop, WrongScript, OverCap, Empty }
  pub fn check(text: &str, script: Script, clip_seconds: f32) -> Verdict;
  ```
  Rules: cut at the first repeat of a 1–6 word run seen 4 or more times (`Loop`, `ok=false` but `text` is the cut text); output over `clip_seconds * 12` tokens-approximated by whitespace words plus chars/3 is `OverCap`; for a non-Latin `script`, fewer than 50% of letters in that script is `WrongScript`; letters from scripts that are neither `script` nor Latin are removed from `text` (a stray ideograph in Bengali) without failing; for `Script::Latin` the wrong-script rule is skipped.

- [ ] **Step 1: Write failing tests** using spike outputs as inputs: `vaya_loop_is_cut_and_flagged` ("Vaya, vaya, ..." x60), `numbered_list_loop_is_flagged`, `anupam_loop_is_flagged`, `english_answer_for_bengali_is_wrong_script` ("the main profitter mother when six a cut down" checked as `Script::Bengali` is `WrongScript`), `stray_ideograph_removed_from_bengali` (a Bengali sentence with `但是` inserted comes back without it and `ok`), `bengali_text_passes`, `arabic_and_hebrew_pass_their_scripts`, `chinese_text_without_spaces_passes_han`, `latin_language_skips_script_rule` (Spanish text passes `Script::Latin`), `empty_is_empty`.
- [ ] **Step 2: Run** `cargo test -p phonon-gemma guard` — FAIL.
- [ ] **Step 3: Implement** `check`; script membership by Unicode block ranges (no new dependency).
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(gemma): output guards`.

### Task 4: Sentence splitter

**Files:**
- Create: `crates/phonon-gemma/src/sentences.rs`
- Test: inline tests

**Interfaces:**
- Produces:
  ```rust
  pub struct TimedSentence { pub start: f64, pub end: f64, pub text: String }
  pub fn split(text: &str, clip_start_s: f64, clip_end_s: f64) -> Vec<TimedSentence>;
  ```
  Splits after `।`, `.`, `?`, `!`, `。`, `？`, `！`, `؟` (and keeps the mark); times are shared by character count across the clip; text with no mark is one sentence with the clip's times; never returns empty sentences; times are non-decreasing and the last `end` equals `clip_end_s`.

- [ ] **Step 1: Write failing tests:** `bengali_danda_splits`, `arabic_question_mark_splits`, `chinese_full_stop_splits_without_spaces`, `no_punctuation_is_one_sentence_with_clip_times`, `times_cover_the_clip_and_never_go_backwards`, `trailing_whitespace_and_empty_pieces_are_dropped`.
- [ ] **Step 2: Run** `cargo test -p phonon-gemma sentences` — FAIL.
- [ ] **Step 3: Implement** `split`.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(gemma): sentence splitter`.

### Task 5: Local client and server control

**Files:**
- Create: `crates/phonon-gemma/src/client.rs`, `src/server.rs`, `src/testing.rs` (`pub mod testing`, compiled only with cargo feature `test-support`: a fake HTTP responder on `127.0.0.1:0` that records request bodies and returns canned `choices[0].message.content`, and `fake_llama_server_script(dir) -> PathBuf` writing a shell script that answers `--version` and stays alive; Task 8 uses both)
- Modify: `crates/phonon-gemma/Cargo.toml` (`ureq = { version = "2", default-features = false, features = ["json"] }`, `base64`, `serde`, `serde_json`, `anyhow`, `libc` on unix)
- Test: inline tests with a fake `llama-server` (a shell script written to a temp dir, as `crates/phonon-win/src/polish.rs` tests do) and a `std::net::TcpListener` fake HTTP responder

**Interfaces:**
- Produces:
  ```rust
  pub struct ServerPaths { pub server: PathBuf, pub model: PathBuf, pub mmproj: PathBuf, pub log: PathBuf }
  pub struct GemmaServer { /* child, port */ }
  impl GemmaServer {
      pub fn start(paths: &ServerPaths, port: u16, ready_timeout: Duration) -> anyhow::Result<GemmaServer>;
      pub fn base_url(&self) -> String;                       // "http://127.0.0.1:<port>"
      pub fn set_paused(&self, paused: bool);                 // SIGSTOP / SIGCONT on unix
      pub fn stop(&mut self);                                 // SIGTERM, then kill after 3 s
  }
  impl Drop for GemmaServer { fn drop(&mut self) { self.stop() } }
  pub fn transcribe_clip(base_url: &str, wav_16k_mono: &[u8], prompt: &str, max_tokens: u32, timeout: Duration) -> anyhow::Result<String>;
  pub fn complete_text(base_url: &str, system: &str, user: &str, max_tokens: u32, timeout: Duration) -> anyhow::Result<String>;
  pub fn encode_wav_16k_mono(samples: &[f32]) -> Vec<u8>;
  ```
  Request body for audio: one user message with `{"type":"text"}` then `{"type":"input_audio","input_audio":{"data":<base64>,"format":"wav"}}`, plus `"temperature":0,"max_tokens":N,"chat_template_kwargs":{"enable_thinking":false}`. Reads `choices[0].message.content`, trimmed.

- [ ] **Step 1: Write failing tests:** `request_body_has_prompt_audio_and_thinking_off` (fake responder captures the body and the test parses it), `trims_and_returns_content`, `http_500_is_an_error_not_empty_text`, `timeout_is_an_error`, `start_waits_for_health_then_returns` (fake script that serves nothing is replaced by a script printing nothing and a Rust-side fake `/health`; or a script that exits 1 -> `start` returns Err with the exit status, not a hang), `drop_kills_the_child` (after dropping, `kill -0 <pid>` fails: **Review Focus 5**), `pause_and_continue_signal_the_child`, `encode_wav_has_riff_header_16000_mono_16bit`.
- [ ] **Step 2: Run** `cargo test -p phonon-gemma server client` — FAIL.
- [ ] **Step 3: Implement** both modules. Pick a free port by binding `127.0.0.1:0` and passing it; log stderr to `paths.log` (no request text is ever logged); spawn with `--host 127.0.0.1` and the flags in Global Constraints.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(gemma): local client and server control`.

### Task 6: `phonon-fetch` extraction and Gemma assets

**Files:**
- Create: `crates/phonon-fetch/{Cargo.toml,src/lib.rs}`, `crates/phonon-gemma/src/assets.rs`
- Modify: `Cargo.toml` (members), `crates/phonon-win/src/fetch.rs` and `manifest.rs` (re-export from `phonon-fetch`), `crates/phonon-win/Cargo.toml`
- Test: `cargo test -p phonon-win` (existing fetch tests unchanged and passing), new inline tests in `phonon-fetch`

**Interfaces:**
- Produces in `phonon-fetch`: the existing `Asset`, `Unpack`, `Component` types and `pub fn fetch_component(component: &Component, root: &Path, agent: &ureq::Agent, progress: &mut dyn FnMut(&Progress)) -> Result<PathBuf>` with the same atomic-install behaviour (download to `downloads/`, move only after SHA-256 matches, install into a temp dir and rename).
- Produces in `phonon-gemma::assets`:
  ```rust
  pub const LLAMA_RUNTIME_MAC_ARM64: Component;   // b12132 asset from Global Constraints (or Task 0's replacement)
  pub const GEMMA_MODEL: Component;               // two assets: the Q4_0 GGUF and the mmproj, pinned to the revision and sha256 above
  pub fn installed_paths(root: &Path) -> Option<ServerPaths>;   // None unless both sentinels exist
  pub fn total_download_bytes() -> u64;           // sum of both components' assets
  ```
  Component directories under the Phonon data root: `runtime/llama-b12132-macos-arm64` (the same one the cleanup runtime uses, so it is shared) and `models/gemma-4-e2b-it-q4_0`.

- [ ] **Step 1: Write failing tests in `phonon-fetch`:** `a_sha_mismatch_installs_nothing` (local `file://`-less test: serve a body from a `TcpListener`; component sentinel absent afterwards: **Review Focus 5**), `a_truncated_download_leaves_no_installed_component`, `a_second_run_keeps_a_finished_component`, `progress_reaches_100_percent`. In `phonon-gemma`: `gemma_manifest_pins_the_spec_values` (asserts both sha256 strings and byte counts from Global Constraints), `installed_paths_is_none_when_one_file_is_missing`, `total_download_bytes_is_3_398_849_280` (2,841,481,184 + 557,368,096).
- [ ] **Step 2: Run** `cargo test -p phonon-fetch -p phonon-gemma assets` — FAIL.
- [ ] **Step 3: Extract**: move the types and the fetch loop from `phonon-win/src/{manifest,fetch}.rs` into `phonon-fetch`; leave `pub use phonon_fetch::...` in `phonon-win` so its other modules compile unchanged. If an entanglement with `phonon-win`'s `paths` or `http` modules makes this larger than about a day of work, copy the minimum into `phonon-fetch` instead and note it in the commit message.
- [ ] **Step 4: Run** `cargo test -p phonon-fetch -p phonon-gemma -p phonon-win` — PASS (all existing `phonon-win` tests included).
- [ ] **Step 5: Commit** `refactor: extract phonon-fetch; feat(gemma): pinned assets`.

---

## Phase 2 — Engine

### Task 7: Meeting queue knows about Gemma spans

**Files:**
- Modify: `crates/phonon-core/src/meeting.rs`
- Test: inline tests in `meeting.rs`

**Interfaces:**
- Consumes: nothing new.
- Produces (changes to existing types):
  ```rust
  pub enum SpanEngine { Parakeet, Gemma { language: String } }
  pub struct SpanRequest { pub id: String, pub chunks: serde_json::Value, pub start_sample: i64, pub end_sample: i64,
                           pub engine: SpanEngine, pub mute: Vec<std::ops::Range<i64>> }   // mute in track samples
  impl SpanRequest { pub fn from_command(v: &serde_json::Value) -> Result<Self, String> }  // reads optional "engine":"gemma","language","mute":[{"start_sample","end_sample"}]
  impl MeetingSpans { pub fn next(&mut self, parakeet_idle: bool, gemma_idle: bool) -> Option<SpanRequest> }
  ```
  A Gemma span waits for `gemma_idle` (dictation quiet and the Gemma host free); a Parakeet span for `parakeet_idle`. One span in flight at a time, as today.

- [ ] **Step 1: Write failing tests:** `command_without_engine_is_parakeet`, `command_with_gemma_reads_language_and_mute`, `gemma_without_language_is_rejected` ("meeting_span needs a language for gemma"), `a_gemma_span_waits_for_gemma_idle`, `a_parakeet_span_ignores_gemma_idle`, `a_resent_gemma_span_is_not_run_twice` (**Review Focus 2**: pushing the id that is in flight is ignored; pushing one queued replaces it), `mute_ranges_with_end_before_start_are_dropped`.
- [ ] **Step 2: Run** `cargo test -p phonon-core meeting` — FAIL; also update the two existing callers of `next(idle)` and the `span()` test helper so the crate compiles.
- [ ] **Step 3: Implement** the changes; keep every existing test passing.
- [ ] **Step 4: Run** `cargo test -p phonon-core` — PASS.
- [ ] **Step 5: Commit** `feat(meeting): queue spans for the Gemma engine`.

### Task 8: Engine Gemma host and commands

**Files:**
- Create: `crates/phonon-core/src/gemma.rs`
- Modify: `crates/phonon-core/Cargo.toml` (`phonon-gemma`, `phonon-fetch`), `crates/phonon-core/src/lib.rs` (field `gemma: gemma::GemmaHost`, dispatch of new commands near the `"meeting_span"` arm at ~line 1793, `poll()` merges the host's events, `pump_meeting_spans()` routes Gemma spans, `memory_gate` using the existing `physical_memory_bytes()` at ~line 1525), protocol comment block at the top of `lib.rs`
- Test: inline tests in `gemma.rs` with a fake server. Task 5 exposes its fake-server helpers as `pub mod testing` in `phonon-gemma` behind a cargo feature `test-support` (not `pub(crate)`: `phonon-core` is another crate); `phonon-core` enables the feature in `[dev-dependencies]`.
- Audio units: a span's `start_sample`/`end_sample` and every `mute` range are in the **track's own sample rate** (16 kHz for new meetings, 48 kHz for meetings recorded before 2026-11-10). The engine reads each chunk WAV's header rate, resamples linearly to 16 kHz (as `resample_linear` in the Parakeet sidecar does) and converts span and mute sample indices by the same ratio before planning clips. Pin it with `a_48khz_chunk_is_resampled_and_mute_ranges_follow`.

**Interfaces:**
- Consumes: `phonon_gemma::{asr_prompt, clips::plan_clips, guard::check, sentences::split, client, server::GemmaServer, assets}`, `meeting::SpanRequest`.
- Produces:
  ```rust
  pub struct GemmaHost { /* worker thread, mpsc */ }
  impl GemmaHost {
      pub fn new(data_root: PathBuf) -> GemmaHost;
      pub fn busy(&self) -> bool;
      pub fn start_span(&mut self, request: meeting::SpanRequest) ;            // reads chunks, runs the clip loop on the worker
      pub fn complete(&mut self, id: String, system: String, user: String, max_tokens: u32);
      pub fn status(&self) -> GemmaState;                                      // Absent | Downloading(f32) | Ready | Loading | Error(String) | TooSmall
      pub fn fetch(&mut self);                                                 // downloads missing components, emits progress
      pub fn release(&mut self);                                               // stop the server
      pub fn set_paused(&mut self, paused: bool);
      pub fn poll(&mut self) -> Vec<GemmaEvent>;
  }
  ```
  Protocol (JSON lines), added to the `lib.rs` header comment:
  - in: `{"cmd":"gemma_status"}`, `{"cmd":"gemma_fetch"}`, `{"cmd":"gemma_release"}`, `{"cmd":"llm_complete","id","system","user","max_tokens"}`; `meeting_span` with `engine:"gemma"` from Task 7.
  - out: `{"type":"gemma","state":"absent|downloading|ready|loading|error|too_small","pct":0.4,"bytes":3398849280,"msg":""}`, `{"type":"llm_complete","id","text"}` or `{"type":"llm_complete","id","error"}`, and for spans the existing `{"type":"meeting_span","id","sentences":[...],"quiet":false,"audio_seconds":..,"seconds":..,"model":"gemma-4-e2b-it-q4_0"}` with an optional `"suspect":true` per sentence.
  A span runs: read the chunks the span names, blank `mute`, plan clips, then per clip: encode, `transcribe_clip` with `max_tokens = clip_s*12`, `guard::check`; on a failed verdict retry once with the stricter prompt (`... Output only the transcript, in {Language} script, no translation.`), else keep the guarded text and mark its sentences `suspect`; skip the model entirely when no clip plans (`"quiet":true`, no sentences: **Review Focus 1**). Machines under 12 GB physical memory report `too_small` and reject spans and `llm_complete`. The memory gate (about 4.5 GB available, injected closure) holds `start` back; after 30 minutes of waiting the span fails with the text from Global Constraints.
  The server starts lazily on the first job, is paused while `dictation` is not quiet, and stops on `gemma_release` or after 5 minutes idle.

- [ ] **Step 1: Write failing tests:** `silent_span_sends_no_request_and_reports_quiet`, `a_span_runs_one_request_per_clip_and_shifts_times_into_span_seconds`, `a_looping_answer_is_retried_once_then_flagged_suspect`, `muted_range_is_blank_in_the_clip_audio`, `llm_complete_returns_text_and_error_events`, `status_is_absent_without_files_and_too_small_under_12gb`, `memory_gate_times_out_after_30_minutes` (fake clock), `dictation_pauses_the_server_and_a_request_in_flight_still_finishes`, `release_stops_the_server_process`.
- [ ] **Step 2: Run** `cargo test -p phonon-core gemma` — FAIL.
- [ ] **Step 3: Implement** `gemma.rs`; wire `lib.rs`: `pump_meeting_spans()` calls `self.meeting_spans.next(parakeet_idle, gemma_idle)` where `gemma_idle = self.dictation.quiet(now) && !self.gemma.busy()`, hands Gemma spans to `gemma.start_span`, and `poll()` converts `GemmaEvent`s to `EngineEvent`s (new variants `Gemma{..}`, `LlmComplete{..}`) and emits them through `emit_engine_event`. A `meeting_spans.finish(Some(id))` is called when the host reports the span done.
- [ ] **Step 4: Run** `cargo test -p phonon-core` — PASS (all existing tests included); then `cargo build --release -p phonon-cli`.
- [ ] **Step 5: Commit** `feat(engine): Gemma host, spans and llm_complete`.

---

## Phase 3 — Bar: language, picker, download

### Task 9: Setting, per-meeting language, bar sends Gemma spans

**Files:**
- Modify: `bar/Sources/AppData.swift` (key `meetingLanguage = "meeting_language"`, `var meetingLanguage: String`, init param default `"en"`, `AppDataStore.setMeetingLanguage(_:)` using `updateSettings`), `bar/Sources/MeetingRecording.swift` (`MeetingMetadata.language: String?`, key `language`, `var effectiveLanguage: String { language ?? "en" }`, `func dictationSampleRanges() -> [Range<Int64>]` mapping `dictationWindows()` seconds to mic-track samples at `sampleRate`), `bar/Sources/MeetingTranscriber.swift` (send path, `handle`), `bar/Sources/MeetingController.swift` (`start(meeting:bundleID:)` stamps `metadata.language = store.settings.meetingLanguage`)
- Test: `bar/Tests/AppDataTests.swift` (add), `bar/Tests/MeetingGemmaTranscribeTests.swift` (new)

**Interfaces:**
- Also produces (moved here from Task 12 so Task 11's tests can use it): `MeetingTranscriptionJob` gains a case `.waitingForModel`, and `MeetingTranscriber` gains `var gemmaReady: () -> Bool = { true }`; a Gemma-language meeting stays `.waitingForModel` (no span sent) while `gemmaReady()` is false, and `func gemmaStateChanged()` re-checks and starts it. Add tests `a_gemma_meeting_waits_until_gemma_is_ready` and `english_meetings_never_wait_for_the_model`.
- Produces: `MeetingTranscriber` sends `"engine":"gemma","language":<code>,"mute":[{"start_sample","end_sample"}]` for the mic track only (the call track gets `mute: []`) when `metadata.effectiveLanguage != "en"`; `handle` keeps sentences exactly as they arrive (no word times, so `DictationFilter.remove` is skipped for Gemma meetings, since the engine already muted them); `suspect` sentences set `MeetingTranscript.Turn.suspect: Bool?` (additive, optional, omitted when false).

- [ ] **Step 1: Write failing tests:** `meeting_language_defaults_to_en_and_round_trips`, `unknown_keys_around_meeting_language_survive` (existing pattern in AppDataTests), `metadata_without_language_reads_as_en`, `gemma_meeting_sends_engine_language_and_mute_for_the_mic_track`, `english_meeting_sends_the_old_command_unchanged` (dictionary equality with today's keys), `gemma_sentences_skip_the_dictation_word_filter`, `suspect_sentence_marks_the_turn_and_the_flag_is_omitted_otherwise`.
- [ ] **Step 2: Run** `cd bar && swift test --filter "AppDataTests|MeetingGemmaTranscribeTests"` — FAIL.
- [ ] **Step 3: Implement** the changes above; model label for Gemma meetings comes from the engine's `model` field already read in `handle`.
- [ ] **Step 4: Run** the same filter plus `--filter MeetingTranscriptTests` — PASS.
- [ ] **Step 5: Commit** `feat(notes): meeting language setting and Gemma spans`.

### Task 10: Language list in Swift, one source

**Files:**
- Create: `bar/Sources/MeetingLanguages.swift`, `bar/Tests/MeetingLanguageTests.swift`
- Modify: `bar/Package.swift` only if resources are needed (prefer embedding the JSON as a Swift string literal generated by `scripts/gen_languages_swift.sh` from `crates/phonon-gemma/data/languages.json`, so the bar needs no bundle resource)
- Create: `scripts/gen_languages_swift.sh`

**Interfaces:**
- Produces:
  ```swift
  struct MeetingLanguage: Equatable, Identifiable { let code: String; let name: String; let usesGemma: Bool; let verified: Bool; var id: String { code } }
  enum MeetingLanguages {
      static let all: [MeetingLanguage]            // English first, "auto" last
      static func language(_ code: String) -> MeetingLanguage?
      static func search(_ query: String) -> [MeetingLanguage]   // case-insensitive, matches name or code, order kept
      static func isAvailable(_ language: MeetingLanguage, physicalMemory: UInt64) -> Bool   // English always; Gemma ones need >= 12 GiB
  }
  ```

- [ ] **Step 1: Write failing tests:** `swift_table_equals_the_rust_json` (reads `crates/phonon-gemma/data/languages.json` relative to `#filePath` and compares code, name, engine, verified for every row), `english_first_auto_last`, `search_finds_bengali_by_bangla_alias_and_code` (add an `aliases` array to the JSON for `bn`: `["Bangla"]`), `an_8gb_mac_has_only_english_available`, `a_16gb_mac_has_every_language_available`.
- [ ] **Step 2: Run** `cd bar && swift test --filter MeetingLanguageTests` — FAIL.
- [ ] **Step 3: Implement** the generator script and the file; add `aliases` to `data/languages.json` and to Task 1's loader (optional field).
- [ ] **Step 4: Run** `cargo test -p phonon-gemma` and the Swift filter — PASS.
- [ ] **Step 5: Commit** `feat(notes): meeting language list shared with the engine`.

### Task 11: The picker at every start point

**Files:**
- Create: `bar/Sources/MeetingLanguagePicker.swift` (SwiftUI chip + searchable popover)
- Modify: `bar/Sources/MeetingPopup.swift` (chip on the Record and rule cards), the capsule's hover start button view (find with `showsStartButton` in `MeetingPopup.swift`/`PhononBar.swift`), `bar/Sources/Notes.swift` (Start note taker, and `Transcribe` at ~line 620 becomes a menu "Transcribe in…"), `bar/Sources/MainWindow.swift` (Settings > Notes row "Meeting language"), `bar/Sources/MeetingController.swift` (`startManually(language: String? = nil)`, `record(language: String? = nil)`; a non-nil language is saved with `store.setMeetingLanguage` before `start`), `bar/Sources/AppData.swift` (`func transcribeMeeting(_ note: Note, language: String)` on the store that sets the note's `metadata.language` and re-queues)
- Test: `bar/Tests/MeetingPopupTests.swift` (add), `bar/Tests/MeetingGemmaTranscribeTests.swift` (add)

**Interfaces:**
- Consumes: `MeetingLanguages` (Task 10), `store.setMeetingLanguage` (Task 9).
- Produces: `MeetingLanguagePicker(selection: Binding<String>, physicalMemory: UInt64)`; greyed rows show "Needs a Mac with 16 GB of memory"; beta rows carry a "beta" tag.

- [ ] **Step 1: Write failing tests:** `picking_a_language_at_manual_start_is_saved_and_used`, `an_autostarted_call_uses_the_remembered_language`, `autostart_without_gemma_records_and_queues` (**Review Focus 3**: meeting records, `jobs[id] == .waitingForModel`, no fetch command sent), `an_8gb_mac_cannot_pick_a_gemma_language` (the controller ignores it and keeps `en`), `retranscribing_keeps_the_old_transcript_until_the_new_one_is_complete`, `popup_state_machine_is_unchanged_by_the_language_chip` (existing `MeetingFlow` tests still pass).
- [ ] **Step 2: Run** `cd bar && swift test --filter "MeetingPopupTests|MeetingGemmaTranscribeTests"` — FAIL.
- [ ] **Step 3: Implement** the picker view and the wiring above; the chip sits beside the hover play button and on the popup's Record card; "Always / Just this once" cards show it too (Always stores the rule only).
- [ ] **Step 4: Run** the filter plus `--filter MeetingRulesTests` — PASS; then build the app with `./scripts/package-bar.sh` (or the repo's usual build) and take a screenshot of the picker open with the Browser pane or the app (read the existing `DEVLOG` / `scripts/` for the run command first).
- [ ] **Step 5: Commit** `feat(notes): language picker at every start point`.

### Task 12: Model link and download sheet

**Files:**
- Create: `bar/Sources/GemmaModelLink.swift`, `bar/Sources/GemmaDownloadSheet.swift`
- Modify: `bar/Sources/PhononBar.swift` (route `{"type":"gemma"}` events to `GemmaModelLink` at the `case "meeting_span":` switch, ~line 3167, and call `MeetingTranscriber.gemmaStateChanged()` when the state changes; `llm_complete` routing belongs to Task 13), `bar/Sources/Notes.swift` (states "Waiting for the language model", "Downloading … N%", "Waiting for memory", "Find action items" button), `bar/Sources/MainWindow.swift` (Settings > Notes "Action items and other languages: 3.3 GB language model")
- Test: `bar/Tests/MeetingGemmaTranscribeTests.swift` (add)

**Interfaces:**
- Produces:
  ```swift
  enum GemmaState: Equatable { case unknown, absent, downloading(Double), loading, ready, error(String), tooSmall }
  @MainActor final class GemmaModelLink: ObservableObject {
      @Published private(set) var state: GemmaState
      var send: (([String: Any]) -> Void)?
      func refresh()                       // {"cmd":"gemma_status"}
      func download()                      // {"cmd":"gemma_fetch"}, only called from the sheet's Download button
      func release()                       // {"cmd":"gemma_release"}
      func handle(_ event: [String: Any]) // {"type":"gemma",...}
      static let downloadBytes: Int64 = 3_398_849_280
  }
  ```
  The sheet text: "Transcribing {Language} needs a 3.4 GB language model on this Mac. Download now? [Download] [Use English]" and, from the action-items entry, "Finding action items needs …"; size comes from `downloadBytes`, never hard-coded in the string.

- [ ] **Step 1: Write failing tests:** `state_follows_gemma_events`, `download_is_sent_only_by_the_button_never_by_status` (**no fetch without a click**), `too_small_hides_the_sheet_and_greys_the_languages`, `a_transcription_waits_in_waitingForModel_until_state_is_ready_then_resumes`.
- [ ] **Step 2: Run** `cd bar && swift test --filter MeetingGemmaTranscribeTests` — FAIL.
- [ ] **Step 3: Implement**; set `meetings.gemmaReady = { link.state == .ready }` at the call site so Task 9's `.waitingForModel` hold ends on the `ready` event.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(notes): language model download sheet and status`.

---

## Phase 4 — Cleanup on Gemma

### Task 13: Engine-backed runtime and Gemma cleanup prompt

**Files:**
- Create: `bar/Sources/EngineLlmRuntime.swift`
- Modify: `bar/Sources/MeetingCleanup.swift` (a second prompt `MeetingCleanupPrompt.gemmaSystem(language:)`, language-aware recall in the checker), `bar/Sources/MeetingCleaner.swift` (choose runtime by meeting language; Gemma runtime needs no adapter), `bar/Sources/PhononBar.swift` (wire `makeRuntime`)
- Test: `bar/Tests/GemmaCleanupTests.swift` (new); existing `MeetingCleanupTests.swift` must keep passing

**Interfaces:**
- Consumes: `MeetingCleanupRuntime` protocol (`start`, `complete(system:user:maxTokens:)`, `setPaused`, `stop`, `label`), `GemmaModelLink`.
- Produces:
  ```swift
  @MainActor final class EngineLlmRuntime: MeetingCleanupRuntime {
      init(send: @escaping ([String: Any]) -> Void)
      func handle(_ event: [String: Any])        // {"type":"llm_complete"}
      var label: String { "gemma-4-e2b-it-q4_0" }
  }
  enum CleanupRecall { static func recall(raw: String, cleaned: String, language: String) -> Double }
  ```
  `recall` compares words for space-separated scripts and character bigrams for Chinese, Japanese and Thai. The checker's thresholds (0.85 recall etc.) stay the existing ones for English; for Gemma meetings they are constants in a `GemmaCleanupLimits` struct, set from fixtures in this task's step 3, not copied.
  The Gemma system prompt, with `{Language}` filled: keep every speaker line and its label in order; remove fillers and false starts; fix obvious misrecognitions; add punctuation; keep the meeting's language and script; never translate; never add content; answer only the cleaned lines. No TL;DR line.

- [ ] **Step 1: Write failing tests:** `llm_runtime_matches_answers_to_requests_by_id`, `an_engine_error_fails_the_chunk_and_keeps_raw_turns`, `gemma_prompt_has_the_never_translate_rule`, `recall_uses_bigrams_for_chinese_japanese_thai_and_words_for_bengali_arabic_hebrew` (**Review Focus 4**), `a_cleaned_chunk_that_translates_to_english_is_rejected` (Bengali raw, English answer: recall near 0), `a_cleaned_chunk_that_loses_a_speaker_line_is_rejected` (structure check unchanged), `english_meetings_still_use_the_adapter_runtime`.
- [ ] **Step 2: Run** `cd bar && swift test --filter "GemmaCleanupTests|MeetingCleanupTests"` — FAIL.
- [ ] **Step 3: Implement.** Build the fixtures for the limits from `fixtures/` (add three short synthetic meetings: Bengali, Arabic, Chinese, each with a hand-written cleaned version) and choose thresholds that accept those and reject the bad answers in the tests.
- [ ] **Step 4: Run** the filter — PASS.
- [ ] **Step 5: Commit** `feat(notes): clean non-English transcripts with Gemma`.

---

## Phase 5 — Action items

### Task 14: Action-item extraction and checks

**Files:**
- Create: `bar/Sources/MeetingActions.swift`, `bar/Tests/MeetingActionsTests.swift`
- Modify: `bar/Sources/MeetingPipeline.swift` (run actions after cleanup), `bar/Sources/PhononBar.swift` (construct it)

**Interfaces:**
- Consumes: `MeetingCleanupRuntime` (an `EngineLlmRuntime`), `MeetingTranscript`, `CleanedTranscript`.
- Produces:
  ```swift
  struct ActionItem: Codable, Equatable { var kind: Kind; var owner: String; var task: String; var due: String?; var turn: Int; var quote: String
      enum Kind: String, Codable { case action, followup } }
  struct MeetingActionsFile: Codable, Equatable { var schemaVersion = 1; var model: String; var language: String; var createdAt: String; var items: [ActionItem]
      static let fileName = "actions.json"; static func load(from: URL) -> MeetingActionsFile?; func save(to: URL) throws }
  enum ActionChecker { static func verify(_ items: [ActionItem], turnTexts: [Int: String]) -> [ActionItem] }
  // turnTexts: raw turn index -> the text the model was shown for that turn (the cleaned lines of that turn joined with a space when a cleaned transcript exists, else the raw turn text). `turn` in an item is always the raw `transcript.json` turn index, so seek times come from the raw turn.
  enum ActionWindows { static func windows(turns: [MeetingTranscript.Turn], maxWords: Int = 1500) -> [[(index: Int, turn: MeetingTranscript.Turn)]] }
  @MainActor final class MeetingActions { var onFinished: ((String) -> Void)?; func enqueue(directory: URL); func resumePending(in: URL); var jobs: [String: MeetingActionsJob] }
  ```
  Prompt asks for a JSON array of `{kind, owner, task, due, turn, quote}`; owner rules in the prompt: only a name the speakers said, or `You` / `Call` when the speaker volunteered, else `unassigned`; never guess a name. `ActionChecker.verify` drops an item whose `quote` is not found (after whitespace and punctuation normalisation) in turn `turn`; sets `due` to nil when it is not in the quote; drops an owner name (other than `You`, `Call`, `unassigned`) that does not occur in any turn text; merges duplicates (same owner and normalised task).

- [ ] **Step 1: Write failing tests:** `an_item_with_a_quote_in_its_turn_is_kept`, `a_fabricated_quote_is_dropped`, `a_due_not_in_the_quote_becomes_nil`, `an_owner_name_nobody_said_becomes_a_drop`, `duplicates_merge`, `windows_split_at_1500_words_on_turn_boundaries_and_cover_every_turn`, `invalid_json_gets_one_repair_retry_then_no_file`, `a_transcript_with_no_tasks_writes_an_empty_items_array`, `bengali_quote_matches_after_normalisation`, `actions_run_for_english_meetings_when_gemma_is_ready_and_wait_otherwise`.
- [ ] **Step 2: Run** `cd bar && swift test --filter MeetingActionsTests` — FAIL.
- [ ] **Step 3: Implement**, including the progress/resume file `actions.partial.json` pattern the cleaner uses (write at start, remove after `actions.json`), and `gemma_release` once cleanup and actions are both done for the meeting.
- [ ] **Step 4: Run** the filter plus `--filter MeetingCleanupTests` — PASS.
- [ ] **Step 5: Commit** `feat(notes): action items and follow-ups from Gemma`.

### Task 15: Action items in Notes

**Files:**
- Modify: `bar/Sources/Notes.swift` (section above the transcript, grouped by owner; "from 12:40" seek link using the existing player seek; copy button; "Find action items" button; "No action items found" empty state), `bar/Sources/AppData.swift` (`actionsState(_ note:)`, `findActions(_ note:)`)
- Test: `bar/Tests/MeetingPlayerTests.swift` or a new `MeetingActionsViewTests.swift` for the pure grouping function

**Interfaces:**
- Produces: `NoteActionRows.rows(_ file: MeetingActionsFile, turns: [MeetingTranscript.Turn]) -> [NoteActionRows.Group]` (`Group { owner: String; items: [Row] }`, `Row { text, kindLabel, due, seekSeconds }`); owners ordered You, then names in first-appearance order, Call, unassigned last.

- [ ] **Step 1: Write failing tests:** `groups_follow_the_owner_order`, `seek_seconds_come_from_the_item_turn`, `empty_file_gives_no_groups_and_the_empty_state_text`, `plain_text_for_copy_lists_owner_then_items`.
- [ ] **Step 2: Run** `cd bar && swift test --filter MeetingActionsViewTests` — FAIL.
- [ ] **Step 3: Implement** the pure function first, then the SwiftUI section.
- [ ] **Step 4: Run** the filter — PASS; build the app and screenshot Notes with a fixture meeting folder that contains `transcript.json` and `actions.json`.
- [ ] **Step 5: Commit** `feat(notes): show action items`.

---

## Phase 6 — Gates and documentation

### Task 16: Fixtures and the end-to-end check

**Files:**
- Create: `scripts/gemma_gate_report.sh`, `tests/gemma_fixtures/README.md`, `bar/Tests/GemmaLiveCheck.swift` (opt in by environment, like `MeetingTranscriptLiveCheck.swift`)
- Modify: `fixtures/` (add the three synthetic meetings from Task 13 if not already committed; **no private audio is committed**)

**Interfaces:**
- Produces: `scripts/gemma_gate_report.sh <meeting-folder> [reference.txt]` runs a recorded meeting through the engine's Gemma path (engine binary over stdin/stdout) and prints: seconds, Bengali-script share, suspect count, empty-clip count, word error rate when a reference is given, peak resident memory of `llama-server` (sampled with `ps`), and the dictation-latency check below.

- [ ] **Step 1: Write the script and the live check** (skips unless `PHONON_GEMMA_LIVE=1`).
- [ ] **Step 2: Gate 3, dictation latency:** run 30 scripted dictations (the repo's existing latency harness; read `scripts/` and `DEVLOG.md` for its name) idle, then again while a Gemma span job runs; report both medians. Pass: not worse than +10 ms. If it fails, set the server to CPU (`-ngl 0`, fewer threads) in `server.rs` and re-run.
- [ ] **Step 3: Gate 4, memory:** run the owner's 39-clip call end to end on a 16 GB Mac with Parakeet resident; record peak resident of `llama-server` and the engine.
- [ ] **Step 4: Gate 1, Bangla error rate:** ask the owner to hand-correct about 10 of the 39 clips (list of clip ids from the spike's `side_by_side2.txt`), run the script with the reference, report the number. This reports to the owner; it does not block the earlier tasks.
- [ ] **Step 5: Public clips (gate 2):** five languages (Bengali, Hindi, Arabic, Spanish, one of Chinese or Japanese), 10 clips each from a CC-licensed set, reference text beside them under `tests/gemma_fixtures/`; report script share per language and any clip the guard retried.
- [ ] **Step 6: Commit** `test(gemma): gate scripts and fixtures`.

### Task 17: Documentation

**Files:**
- Modify: `SPEC.md` ("Meeting notes (macOS)": language picker, remembered language, Gemma path, cleanup for non-English, action items, 8 GB rule, the new engine commands), `docs/superpowers/specs/2026-11-07-meeting-transcription-design.md` (sections 11.1 and 11.9: Bangla engine and Gemma tested, results), `DISTRIBUTION.md` (the 3.4 GB download and its pins), `THIRD_PARTY.md` (Gemma 4 E2B, Apache-2.0; llama.cpp)

- [ ] **Step 1: Write the SPEC section** with the protocol lines from Task 8 and the settings key.
- [ ] **Step 2: Update the other three files** with the pinned values from Global Constraints.
- [ ] **Step 3: Run** `cargo test --workspace` and `cd bar && swift test` — Expected: PASS (report any failure that is not from this change separately).
- [ ] **Step 4: Commit** `docs: Gemma meeting languages`.

---

## Self-review (run before handing over)

- Spec coverage: picker and remembered language (9–11), all-language list (1, 10), Gemma ASR with clips, guards, mute, sentences (2–4, 7–8), download sheet and consent (12), cleanup (13), action items and English action items (14–15), 8 GB and memory gate and timeout (8, 10–11), cross-platform crate and fetch extraction (1–6), runtime verification (0), gates and corrected-clips report (16), docs (17). Spec "Phases" 0–6 map to this plan's Phases 0–6.
- Names used across tasks: `ServerPaths`, `GemmaServer`, `GemmaHost`, `SpanEngine`, `MeetingLanguages`, `GemmaModelLink`, `EngineLlmRuntime`, `MeetingActions`, `ActionChecker`, `NoteActionRows` — each defined once in its Interfaces block.

---

## Phase 7 — Processing indicator (addendum 2026-11-23; spec section 16)

### Task 18: Floating progress indicator with pause, resume and stop

**Files:**
- Create: `bar/Sources/MeetingProcessing.swift` (pure state, status aggregation, controller), `bar/Sources/MemoryPressureMonitor.swift`, `bar/Sources/MeetingProgressPanel.swift` (NSPanel + SwiftUI view), `bar/Tests/MeetingProcessingTests.swift`
- Modify: `bar/Sources/MeetingTranscriber.swift`, `MeetingCleaner.swift`, `MeetingActions.swift` (pause support), `bar/Sources/PhononBar.swift` (wiring), `crates/phonon-core/src/gemma.rs` (release while a request is in flight), tests in `crates/phonon-core/src/gemma_tests.rs`

**Interfaces:**
- Produces:
  ```swift
  enum MeetingProcessingStage: Equatable { case transcribing, cleaning, findingActions }
  enum MeetingProcessingState: Equatable { case running, waitingForModel, waitingForMemory, waitingWhileDictating, paused, finished, failed(String) }
  struct MeetingProcessingStatus: Equatable { meetingID: String; title: String; stage: MeetingProcessingStage; state: MeetingProcessingState; fraction: Double?; queued: Int }
  enum MemoryPressureLevel: Equatable { case normal, warning, critical }
  struct MemoryLine: Equatable { level: MemoryPressureLevel; text: String; slowdown: Bool }
  @MainActor final class MeetingProcessingController: ObservableObject {
      @Published private(set) var status: MeetingProcessingStatus?
      @Published private(set) var memory: MemoryLine
      func pause(); func resume(); func stop(); func dismiss()
  }
  ```
  The `MemoryPressureMonitor` reads `sysctlbyname("kern.memorystatus_vm_pressure_level")` (1 normal, 2 warning, 4 critical) and reclaimable memory (reuse `MeetingCleanupMemory.availableBytes()`), injectable for tests; `MemoryLine.text` is exactly the three strings in spec section 16 (plus the "no slowdown from this" variant).
- Pause semantics in each queue (`MeetingTranscriber`, `MeetingCleaner`, `MeetingActions`): `var isPaused: Bool`; while paused no new span/chunk/window is sent; an in-flight item that comes back with the engine's "released" error is put back, not failed, and not counted as a retry; `resume()` continues from the saved cursor; `stop(meetingID:)` cancels the meeting's remaining work and writes the progress file with a user-stopped marker (the existing `error` field with a fixed text, e.g. "Stopped. Transcribe again to continue.", so `resumePending` does not restart it) and removes it from the waiting/parked lists.
- Engine: `{"cmd":"gemma_release"}` while a request is in flight aborts it now: the server is stopped (SIGCONT then SIGTERM then SIGKILL after 3 s as `stop()` does), the in-flight job is answered with an error whose text is exactly `meeting model released`, and queued jobs are answered the same way; a later job starts the server again normally.

- [ ] **Step 1: Write failing tests** (exact assertions):
  - Rust: `release_aborts_a_request_in_flight_and_answers_it_released` (fake server that stalls; the answer arrives within 6 s with `meeting model released`, no child left), `a_job_after_a_release_starts_the_server_again`.
  - Swift status aggregation: `status_shows_the_transcribing_fraction_by_track_samples`, `status_shows_cleaning_by_chunks_and_actions_by_windows`, `status_is_nil_when_nothing_is_active`, `status_shows_queued_count`, `waiting_states_map_to_the_right_text` (waitingForModel, waitingForMemory from the engine's `loading` "Waiting for memory", waitingWhileDictating from the engine's `dictation` quiet=false).
  - Memory line: `memory_line_texts_for_normal_warning_critical`, `low_reclaimable_memory_counts_as_critical_when_the_model_is_loaded`, `slowdown_flag_is_false_when_the_model_is_not_loaded_and_pressure_is_normal`.
  - Controls: `pause_stops_sending_spans_and_releases_the_model` (a recording `send` sees exactly one `gemma_release` and no further `meeting_span`), `a_released_error_while_paused_requeues_the_item_without_failing_the_meeting`, `resume_sends_the_same_span_again`, `stop_marks_the_meeting_not_finished_and_it_does_not_restart_at_launch` (`resumePending` skips it; the Notes state offers Transcribe), `stop_cancels_cleaning_and_actions_too`, `pause_on_the_english_path_stops_spans_without_releasing_the_gemma_model_when_it_is_not_loaded`, `dismiss_hides_a_finished_or_failed_status`, `the_panel_hides_a_few_seconds_after_finished`.
  - Panel layout (pure): `panel_frame_is_top_right_below_the_menu_bar_and_inside_the_visible_frame` for several screen frames including one with a notch (use `visibleFrame`).
- [ ] **Step 2: Run** the failing tests (`cargo test -p phonon-core gemma`, `cd bar && swift test --filter MeetingProcessingTests`): FAIL.
- [ ] **Step 3: Implement** the engine release change first, then the pause/stop support in the three queues, then `MeetingProcessingController` (aggregates `transcriber.jobs`, `cleaner.jobs`, `actions.jobs`, `GemmaModelLink.state`, the engine `dictation` quiet event and the memory monitor; picks the active meeting; hides 4 s after finished), then the panel (non-activating `NSPanel` like `PillPanel`, never key, level above normal windows, top-right of `NSScreen.main.visibleFrame` with 12 pt margins, SwiftUI view: title, stage text, progress bar with percent, memory line with a colour dot (green/amber/red), buttons Pause/Resume, Stop, and Dismiss when finished or failed), and the wiring in `PhononBar.swift`. Do not launch the app.
- [ ] **Step 4: Run** the tests again plus the full `swift test` and `cargo test -p phonon-core -p phonon-gemma`: PASS.
- [ ] **Step 5: Commit** `feat(notes): floating progress with pause, resume and stop`.

**Task 18 amendments (2026-11-23, after Task 16's real-model run; these bind the implementer):**
- The engine's `gemma` status event now carries a `memory` object `{"level":"normal|warning|critical","reclaimable_bytes":N,"swap_free_bytes":N,"disk_free_bytes":N,"need_bytes":3600000000,"ok":bool,"reason":"pressure_critical|low_ram|low_ram_and_swap|unknown"|null}` at every gate check and every 2 s while a Gemma job is waiting or running (engine `memory_gate_decision`, spec section 16 and the owner's RAM+swap safety check). `GemmaModelLink` must parse and publish it (`@Published memory: GemmaMemory?`, nil when the engine sends none or the host is idle), and the HUD uses it: `ok == false` is the `waitingForMemory` state with the text "Waiting for memory: needs about 3.6 GB, has about X.X GB" (X.X = reclaimable + effective swap as the engine computes it, or reclaimable only if the bar lacks the swap figures: use `reclaimable_bytes + swap_free_bytes`, say which in the code comment); level `warning` or `critical` while a job is RUNNING is information for the memory line, never a block (the engine does not re-check a running job). The bar's own `MemoryPressureMonitor` sample is used only when the engine has sent no `memory` object in the last 4 s.
- Gate polish in the engine (`crates/phonon-core/src/gemma.rs`), small and tested: (a) a pressure level outside {1, 2, 4} is `unknown` (fail closed), not normal; (b) `saturating_add` in the decision arithmetic and a test with inputs near `u64::MAX` through the `fake` switch; (c) the `memory` object is omitted from the status (`null`) when the host is idle (no job waiting or running), so a failed 30-minute wait does not leave `ok:false` in every later status; (d) the memory sampler is only started when the worker thread started, and its stop flag is set on every shutdown path; (e) the `fake` memory mode and its variable `PHONON_GEMMA_FAKE_MEMORY` are documented in `tests/gemma_fixtures/README.md` (a line saying a stray `PHONON_GEMMA_MEMORY_GATE` in the environment reaches the engine, `fake` without numbers fails closed, `off` bypasses the check: a developer switch).
- `gemma_release` while a request is in flight (spec section 16): the in-flight job is answered with the error text exactly `meeting model released`; queued jobs are answered the same way; the bar treats that error as "paused" (re-queue), never as a failure, only while the controller's state is paused or stopped; at any other time it is an ordinary runtime error.
