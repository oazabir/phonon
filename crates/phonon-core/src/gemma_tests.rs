// Tests for gemma.rs, included from it (`#[path]`), so they see its private items.

use super::*;
use base64::Engine as _;
use phonon_gemma::testing::{fake_llama_server_script, FakeHttp};
use std::sync::atomic::{AtomicBool, AtomicUsize};

const SR: usize = 16_000;

/// The longest a test waits for anything that execs the fake `llama-server`: macOS assesses a
/// new executable on its first exec (0.5 s, over 7 s while other test binaries write theirs).
/// The fake is written once per test process (`phonon_gemma::testing`), so only the first exec
/// pays; this is an upper bound, never a measure.
const FIRST_EXEC: Duration = Duration::from_secs(60);

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("phonon-core-gemma-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A data root with the fake `llama-server` and empty model files where `installed_paths` looks.
fn installed_root(name: &str) -> PathBuf {
    let root = scratch(name);
    fake_llama_server_script(&root.join(assets::LLAMA_RUNTIME_MAC_ARM64.dir));
    let model_dir = root.join(assets::GEMMA_MODEL.dir);
    std::fs::create_dir_all(&model_dir).unwrap();
    for asset in assets::GEMMA_MODEL.assets {
        std::fs::write(model_dir.join(asset.name), b"x").unwrap();
    }
    assert!(assets::installed_paths(&root).is_some());
    root
}

fn config(fake: &FakeHttp) -> HostConfig {
    HostConfig {
        physical_memory: Some(32 << 30),
        available_memory: Box::new(|| Some(64 << 30)),
        memory_pressure: Box::new(|| Some(PRESSURE_NORMAL)),
        swap_free: Box::new(|| Some(8 << 30)),
        disk_free: Box::new(|| Some(100 << 30)),
        memory_gate: true,
        clock: Clock::real(),
        port: Some(fake.port()),
        ready_timeout: Duration::from_secs(10),
        request_timeout: Duration::from_secs(10),
        idle_stop: Duration::from_secs(300),
        log: Arc::new(|_: &str| {}),
        fetch: phonon_fetch::fetch_component,
    }
}

fn tone(secs: f32, amp: f32, hz: f32, rate: usize) -> Vec<f32> {
    (0..(secs * rate as f32) as usize)
        .map(|i| amp * (2.0 * std::f32::consts::PI * hz * i as f32 / rate as f32).sin())
        .collect()
}

fn silence(secs: f32, rate: usize) -> Vec<f32> {
    vec![0.0; (secs * rate as f32) as usize]
}

fn write_wav(path: &Path, rate: u32, samples: &[f32]) {
    let data_len = (samples.len() * 2) as u32;
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        wav.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    std::fs::write(path, wav).unwrap();
}

/// Cut a whole track into 5 s chunk WAVs under `dir`; `skip` chunks are left out (missing audio).
fn chunks_of(dir: &Path, rate: usize, track: &[f32], skip: &[usize]) -> Value {
    let per = 5 * rate;
    let mut out = Vec::new();
    for (k, piece) in track.chunks(per).enumerate() {
        if skip.contains(&k) {
            continue;
        }
        let path = dir.join(format!("{k:04}.wav"));
        write_wav(&path, rate as u32, piece);
        out.push(json!({"path": path.to_string_lossy(), "start_sample": k * per}));
    }
    Value::Array(out)
}

fn gemma_span(id: &str, chunks: Value, start: i64, end: i64, mute: Vec<Range<i64>>) -> SpanRequest {
    SpanRequest {
        id: id.into(),
        chunks,
        start_sample: start,
        end_sample: end,
        engine: SpanEngine::Gemma {
            language: "bn".into(),
        },
        mute,
    }
}

/// Polls until `pred` matches an event; returns every event seen up to and including it.
fn wait_for(
    host: &mut GemmaHost,
    timeout: Duration,
    mut pred: impl FnMut(&GemmaEvent) -> bool,
) -> Vec<GemmaEvent> {
    let deadline = Instant::now() + timeout;
    let mut seen = Vec::new();
    loop {
        for event in host.poll() {
            let hit = pred(&event);
            seen.push(event);
            if hit {
                return seen;
            }
        }
        assert!(Instant::now() < deadline, "timed out; saw {seen:?}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn span_body(host: &mut GemmaHost, id: &str) -> Value {
    let events = wait_for(
        host,
        FIRST_EXEC,
        |e| matches!(e, GemmaEvent::Span { id: got, .. } if got == id),
    );
    match events.into_iter().last().unwrap() {
        GemmaEvent::Span { body, .. } => body,
        _ => unreachable!(),
    }
}

fn completion(host: &mut GemmaHost, id: &str) -> Result<String, String> {
    let events = wait_for(
        host,
        FIRST_EXEC,
        |e| matches!(e, GemmaEvent::LlmComplete { id: got, .. } if got == id),
    );
    match events.into_iter().last().unwrap() {
        GemmaEvent::LlmComplete { result, .. } => result,
        _ => unreachable!(),
    }
}

/// The audio of request `body` (a `/v1/chat/completions` JSON) as 16 kHz samples, and its prompt.
fn request_audio(body: &str) -> (Vec<f32>, String, u32) {
    let v: Value = serde_json::from_str(body).unwrap();
    let parts = &v["messages"][0]["content"];
    let wav = base64::engine::general_purpose::STANDARD
        .decode(parts[1]["input_audio"]["data"].as_str().unwrap())
        .unwrap();
    assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16_000);
    let samples = wav[44..]
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32767.0)
        .collect();
    (
        samples,
        parts[0]["text"].as_str().unwrap().to_string(),
        v["max_tokens"].as_u64().unwrap() as u32,
    )
}

fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

#[cfg(unix)]
fn alive(pid: u32) -> bool {
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

#[cfg(unix)]
fn ps_state(pid: u32) -> String {
    let out = std::process::Command::new("ps")
        .args(["-o", "stat=", "-p", &pid.to_string()])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn wait_until(timeout: Duration, mut what: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while !what() {
        assert!(Instant::now() < deadline, "condition never held");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn silent_span_sends_no_request_and_reports_quiet() {
    let root = installed_root("silent");
    let fake = FakeHttp::with_content("should never be asked");
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    let chunks = chunks_of(&root, SR, &silence(10.0, SR), &[]);
    host.start_span(gemma_span("s1", chunks, 0, 10 * SR as i64, vec![]));
    assert!(host.busy());
    let body = span_body(&mut host, "s1");
    assert_eq!(body["quiet"], true);
    assert_eq!(body["sentences"], json!([]));
    assert_eq!(body["audio_seconds"], 10.0);
    assert_eq!(body["model"], MODEL_LABEL);
    assert!(fake.bodies().is_empty(), "no request for silence");
    assert_eq!(
        host.server_pid(),
        None,
        "the server never started for silence"
    );
    assert!(!host.busy());
}

#[test]
fn a_span_runs_one_request_per_clip_and_shifts_times_into_span_seconds() {
    let root = installed_root("clips");
    let fake = FakeHttp::with_content("আমি ভালো আছি। তুমি কেমন আছো?");
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    // A 40 s track: speech at 7..9 s and 25..28 s; the 15..20 s chunk is missing (silence).
    let mut track = silence(7.0, SR);
    track.extend(tone(2.0, 0.5, 220.0, SR));
    track.extend(silence(16.0, SR));
    track.extend(tone(3.0, 0.5, 220.0, SR));
    track.extend(silence(12.0, SR));
    let chunks = chunks_of(&root, SR, &track, &[3]);
    // The span is 5..35 s of the track: speech at 2..4 s and 20..23 s of the span.
    host.start_span(gemma_span(
        "t1",
        chunks,
        5 * SR as i64,
        35 * SR as i64,
        vec![],
    ));
    let body = span_body(&mut host, "t1");
    assert_eq!(body["quiet"], false, "{body}");
    assert_eq!(body["audio_seconds"], 30.0);
    assert_eq!(body["model"], "gemma-4-e2b-it-q4_0");
    let bodies = fake.bodies();
    assert_eq!(bodies.len(), 2, "one request per clip");
    let (first_audio, prompt, max_tokens) = request_audio(&bodies[0]);
    assert_eq!(
        prompt,
        "Transcribe the following speech segment in Bengali into Bengali text."
    );
    // 2 s of speech plus 150 ms either side: 2.3 s, capped at 12 tokens a second.
    assert!((first_audio.len() as f32 / SR as f32 - 2.3).abs() < 0.05);
    assert_eq!(max_tokens, (2.3f32 * 12.0).ceil() as u32);
    let sentences = body["sentences"].as_array().unwrap();
    assert_eq!(sentences.len(), 4, "{body}");
    let at = |i: usize, key: &str| sentences[i][key].as_f64().unwrap();
    assert!((at(0, "start") - 1.85).abs() < 0.03, "{body}");
    assert!((at(1, "end") - 4.15).abs() < 0.03, "{body}");
    assert!((at(2, "start") - 19.85).abs() < 0.03, "{body}");
    assert!((at(3, "end") - 23.15).abs() < 0.03, "{body}");
    assert_eq!(sentences[0]["text"], "আমি ভালো আছি।");
    assert_eq!(sentences[1]["text"], "তুমি কেমন আছো?");
    assert!(sentences.iter().all(|s| s.get("suspect").is_none()));
    assert_eq!(body["clips"], 2);
    assert_eq!(body["retried"], 0);
    assert_eq!(body["retry_reasons"], serde_json::json!({}));
    assert!(sentences
        .windows(2)
        .all(|w| w[0]["end"].as_f64() <= w[1]["start"].as_f64()));
}

#[test]
fn a_long_internal_pause_is_trimmed_before_sending() {
    let root = installed_root("trim");
    let fake = FakeHttp::with_content("ঠিক আছে।");
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    // 1 s speech, 3 s pause, 1 s speech: one clip, its pause cut to 0.2 s.
    let mut track = tone(1.0, 0.5, 220.0, SR);
    track.extend(silence(3.0, SR));
    track.extend(tone(1.0, 0.5, 220.0, SR));
    let chunks = chunks_of(&root, SR, &track, &[]);
    host.start_span(gemma_span("p1", chunks, 0, 5 * SR as i64, vec![]));
    let body = span_body(&mut host, "p1");
    let bodies = fake.bodies();
    assert_eq!(bodies.len(), 1);
    let (audio, _, _) = request_audio(&bodies[0]);
    let secs = audio.len() as f32 / SR as f32;
    assert!(secs > 2.0 && secs < 2.6, "sent {secs} s");
    // the times still cover the clip on the span's clock
    assert!((body["sentences"][0]["end"].as_f64().unwrap() - 5.0).abs() < 0.03);
}

#[test]
fn a_looping_answer_is_retried_once_then_flagged_suspect() {
    let root = installed_root("loop");
    let fake = FakeHttp::with_content("আমি আমি আমি আমি আমি আমি");
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    let mut track = silence(1.0, SR);
    track.extend(tone(3.0, 0.5, 220.0, SR));
    track.extend(silence(1.0, SR));
    let chunks = chunks_of(&root, SR, &track, &[]);
    host.start_span(gemma_span("l1", chunks, 0, 5 * SR as i64, vec![]));
    let body = span_body(&mut host, "l1");
    let bodies = fake.bodies();
    assert_eq!(bodies.len(), 2, "the first answer and one retry, no more");
    let (_, first, _) = request_audio(&bodies[0]);
    let (_, retry, _) = request_audio(&bodies[1]);
    assert_eq!(first, asr_prompt("bn"));
    assert_eq!(
        retry,
        "Transcribe the following speech segment in Bengali into Bengali text. \
         Output only the transcript, in Bengali script, no translation."
    );
    let sentences = body["sentences"].as_array().unwrap();
    assert_eq!(sentences.len(), 1, "{body}");
    assert_eq!(sentences[0]["text"], "আমি", "a loop keeps its cut text");
    assert_eq!(sentences[0]["suspect"], true);
    // counts only: one clip, asked again because it looped
    assert_eq!(body["clips"], 1);
    assert_eq!(body["retried"], 1);
    assert_eq!(body["retry_reasons"], serde_json::json!({"loop": 1}));
}

#[test]
fn a_failed_retry_keeps_the_original_text_except_a_non_empty_loop_cut() {
    let check = |raw: &str| guard::check(raw, Script::Bengali, 5.0);
    // wrong script: the original answer, as it came
    let english = "I am fine thank you";
    assert_eq!(
        kept_after_failed_retry(english, &check(english)).as_deref(),
        Some(english)
    );
    // a loop: its cut
    let looped = "আমি আমি আমি আমি আমি";
    assert_eq!(
        kept_after_failed_retry(looped, &check(looped)).as_deref(),
        Some("আমি")
    );
    // empty: nothing
    assert_eq!(kept_after_failed_retry("  ", &check("  ")), None);
    // over the cap: the original, not the cleaned text
    let long: String = (0..60).map(|i| format!("শব্দ{i} ")).collect();
    let verdict = guard::check(&long, Script::Bengali, 1.0);
    assert_eq!(verdict.reason, Some(guard::Reason::OverCap));
    assert_eq!(
        kept_after_failed_retry(&long, &verdict).as_deref(),
        Some(long.trim())
    );
}

#[test]
fn strict_prompt_names_the_script_or_none_for_auto() {
    assert_eq!(
        strict_prompt("hi"),
        "Transcribe the following speech segment in Hindi into Hindi text. \
         Output only the transcript, in Hindi script, no translation."
    );
    assert_eq!(
        strict_prompt("auto"),
        "Transcribe the following speech segment in its original language. \
         Output only the transcript, no translation."
    );
    assert_eq!(strict_prompt("xx"), strict_prompt("auto"));
    // a language's own ASR prompt (zh, in Chinese): the strict sentence is appended to it
    assert_eq!(
        strict_prompt("zh"),
        "请将以下语音转写为简体中文文本。仅输出转写内容。 \
         Output only the transcript, in Simplified Chinese script, no translation."
    );
}

#[test]
fn muted_range_is_blank_in_the_clip_audio() {
    let root = installed_root("mute");
    let fake = FakeHttp::with_content("ঠিক আছে।");
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    // The other side at 0.5 amplitude; the user's own dictation at 0.9 in 1..2 s.
    let mut track = tone(1.0, 0.5, 220.0, SR);
    track.extend(tone(1.0, 0.9, 440.0, SR));
    track.extend(tone(1.0, 0.5, 220.0, SR));
    track.extend(silence(2.0, SR));
    let chunks = chunks_of(&root, SR, &track, &[]);
    host.start_span(gemma_span("m0", chunks.clone(), 0, 5 * SR as i64, vec![]));
    span_body(&mut host, "m0");
    let mute: Vec<Range<i64>> = std::iter::once(SR as i64..2 * SR as i64).collect();
    host.start_span(gemma_span("m1", chunks, 0, 5 * SR as i64, mute));
    span_body(&mut host, "m1");
    let bodies = fake.bodies();
    assert_eq!(bodies.len(), 2);
    let (unmuted, _, _) = request_audio(&bodies[0]);
    let (muted, _, _) = request_audio(&bodies[1]);
    assert!(
        peak(&unmuted) > 0.85,
        "the dictation is there without a mute"
    );
    assert!(
        peak(&muted) < 0.55,
        "the muted dictation never reaches Gemma"
    );
    assert!(peak(&muted) > 0.45, "the rest of the speech does");
}

#[test]
fn a_48khz_chunk_is_resampled_and_mute_ranges_follow() {
    let root = installed_root("48k");
    let fake = FakeHttp::with_content("ঠিক আছে।");
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    const R: usize = 48_000;
    // A 10 s track recorded at 48 kHz: speech 1..4 s, dictation (0.9) 4..5.5 s across the chunk
    // boundary, speech 5.5..6.25 s, dictation 6.25..7 s, then silence.
    let mut track = silence(1.0, R);
    track.extend(tone(3.0, 0.5, 220.0, R));
    track.extend(tone(1.5, 0.9, 440.0, R));
    track.extend(tone(0.75, 0.5, 220.0, R));
    track.extend(tone(0.75, 0.9, 440.0, R));
    track.extend(silence(3.0, R));
    let chunks = chunks_of(&root, R, &track, &[]);
    // In track samples at 48 kHz: one range inside, one running far past the span, two outside.
    let mute = vec![
        4 * R as i64..(55 * R / 10) as i64,
        (625 * R / 100) as i64..10_000_000_000_000,
        -1_000..-5,
        i64::MIN..-1,
        1_000_000_000_000..1_000_000_000_005,
    ];
    let (start, end) = (R as i64, 8 * R as i64);
    host.start_span(gemma_span("r1", chunks, start, end, mute));
    let body = span_body(&mut host, "r1");
    assert_eq!(body["audio_seconds"], 7.0);
    assert_eq!(body["quiet"], false, "{body}");
    let bodies = fake.bodies();
    assert!(!bodies.is_empty());
    let mut sent = 0;
    for request in &bodies {
        let (audio, _, _) = request_audio(request);
        assert!(
            peak(&audio) < 0.55,
            "a muted stretch reached Gemma: {}",
            peak(&audio)
        );
        sent += audio.len();
    }
    // About 3.75 s of speech (plus padding and a short pause) at 16 kHz, not 48 kHz.
    let secs = sent as f32 / SR as f32;
    assert!(secs > 3.5 && secs < 5.0, "sent {secs} s");
    let sentences = body["sentences"].as_array().unwrap();
    let first = sentences[0]["start"].as_f64().unwrap();
    assert!(
        (first - 0.0).abs() < 0.03,
        "speech starts at the span's start: {body}"
    );
    assert!(
        sentences.last().unwrap()["end"].as_f64().unwrap() <= 5.5,
        "{body}"
    );
}

#[test]
fn llm_complete_returns_text_and_error_events() {
    let root = installed_root("llm");
    let fake = FakeHttp::with_content("  Action: send the deck.  ");
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    host.complete("c1".into(), "You list actions.".into(), "notes".into(), 256);
    assert!(host.busy());
    assert_eq!(
        completion(&mut host, "c1"),
        Ok("Action: send the deck.".into())
    );
    assert!(!host.busy());
    let body: Value = serde_json::from_str(&fake.bodies()[0]).unwrap();
    assert_eq!(body["messages"][0]["content"], "You list actions.");
    assert_eq!(body["messages"][1]["content"], "notes");
    assert_eq!(body["max_tokens"], 256);
    drop(host);

    let failing = FakeHttp::with_status(500);
    let mut host = GemmaHost::with_config(root, config(&failing));
    host.complete("c2".into(), "s".into(), "u".into(), 16);
    let error = completion(&mut host, "c2").unwrap_err();
    assert!(error.contains("500"), "{error}");
    let event = GemmaEvent::LlmComplete {
        id: "c2".into(),
        result: Err(error),
    };
    match event.into_engine_event() {
        crate::EngineEvent::LlmComplete { id, result } => {
            assert_eq!(id, "c2");
            assert!(result.is_err());
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn status_is_absent_without_files_and_too_small_under_12gb() {
    let fake = FakeHttp::with_content("x");
    let empty = scratch("absent");
    let host = GemmaHost::with_config(empty.clone(), config(&fake));
    assert_eq!(host.status(), GemmaState::Absent);
    let event = host.status_json();
    assert_eq!(event["type"], "gemma");
    assert_eq!(event["state"], "absent");
    assert_eq!(event["bytes"], 3_398_849_280u64);
    drop(host);

    let root = installed_root("ready");
    let host = GemmaHost::with_config(root.clone(), config(&fake));
    assert_eq!(host.status(), GemmaState::Ready);
    assert_eq!(host.status_json()["state"], "ready");
    drop(host);

    let small = HostConfig {
        physical_memory: Some(8 << 30),
        ..config(&fake)
    };
    let mut host = GemmaHost::with_config(root.clone(), small);
    assert_eq!(host.status(), GemmaState::TooSmall);
    assert_eq!(host.status_json()["state"], "too_small");
    let chunks = chunks_of(&root, SR, &tone(2.0, 0.5, 220.0, SR), &[]);
    host.start_span(gemma_span("small", chunks, 0, 2 * SR as i64, vec![]));
    assert!(span_body(&mut host, "small")["error"].is_string());
    host.complete("c".into(), "s".into(), "u".into(), 8);
    assert!(completion(&mut host, "c").is_err());
    assert!(
        fake.bodies().is_empty(),
        "nothing reaches the server on a small Mac"
    );
    assert!(!host.busy());
    // 12 GiB exactly is enough
    let edge = HostConfig {
        physical_memory: Some(12 << 30),
        ..config(&fake)
    };
    assert_eq!(
        GemmaHost::with_config(root, edge).status(),
        GemmaState::Ready
    );
}

#[test]
fn memory_gate_times_out_after_30_minutes() {
    let root = installed_root("gate");
    let fake = FakeHttp::with_content("x");
    let base = Instant::now();
    let now = Arc::new(Mutex::new(base));
    let (read, advance) = (now.clone(), now.clone());
    let asked = Arc::new(AtomicUsize::new(0));
    let asked_in = asked.clone();
    let cfg = HostConfig {
        available_memory: Box::new(move || {
            asked_in.fetch_add(1, Ordering::SeqCst);
            Some(500_000_000)
        }),
        swap_free: Box::new(|| Some(0)),
        disk_free: Box::new(|| Some(0)),
        clock: Clock {
            now: Box::new(move || *read.lock().unwrap()),
            sleep: Box::new(move |d| *advance.lock().unwrap() += d),
        },
        ..config(&fake)
    };
    let mut host = GemmaHost::with_config(root.clone(), cfg);
    let chunks = chunks_of(&root, SR, &tone(2.0, 0.5, 220.0, SR), &[]);
    host.start_span(gemma_span("g1", chunks, 0, 2 * SR as i64, vec![]));
    let events = wait_for(&mut host, Duration::from_secs(20), |e| {
        matches!(e, GemmaEvent::Span { .. })
    });
    assert!(
        events
            .iter()
            .any(|e| matches!(e, GemmaEvent::Status(v) if v["msg"] == "Waiting for memory")),
        "{events:?}"
    );
    let GemmaEvent::Span { body, .. } = events.last().unwrap() else {
        unreachable!()
    };
    assert_eq!(
        body["error"],
        "Not enough free memory and swap to load the language model (needs about 3.6 GB, has \
         about 0.5 GB). Close some apps and tap Retry."
    );
    let waited = *now.lock().unwrap() - base;
    assert!(waited >= Duration::from_secs(30 * 60), "{waited:?}");
    assert!(waited < Duration::from_secs(31 * 60), "{waited:?}");
    assert!(asked.load(Ordering::SeqCst) > 1, "the gate keeps looking");
    assert!(fake.bodies().is_empty());
    assert_eq!(host.server_pid(), None, "never started");
}

#[cfg(unix)]
#[test]
fn dictation_pauses_the_server_and_a_request_in_flight_still_finishes() {
    let root = installed_root("pause");
    let fake = FakeHttp::stalling(Duration::from_millis(800));
    let mut host = GemmaHost::with_config(root, config(&fake));
    host.complete("a".into(), "s".into(), "u".into(), 8);
    host.complete("b".into(), "s".into(), "u".into(), 8);
    wait_until(FIRST_EXEC, || fake.bodies().len() == 1);
    // A dictation starts while `a` is in the server.
    host.set_paused(true);
    assert_eq!(
        completion(&mut host, "a"),
        Ok("late".into()),
        "the request in flight finishes"
    );
    let pid = host.server_pid().expect("server running");
    wait_until(Duration::from_secs(3), || ps_state(pid).starts_with('T'));
    std::thread::sleep(Duration::from_millis(600));
    assert_eq!(
        fake.bodies().len(),
        1,
        "nothing new is asked while dictation runs"
    );
    host.set_paused(false);
    assert_eq!(completion(&mut host, "b"), Ok("late".into()));
    assert!(!ps_state(pid).starts_with('T'), "running again");
    assert_eq!(fake.bodies().len(), 2);
}

#[cfg(unix)]
#[test]
fn release_stops_the_server_process() {
    let root = installed_root("release");
    let fake = FakeHttp::with_content("ok");
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    host.complete("a".into(), "s".into(), "u".into(), 8);
    completion(&mut host, "a").unwrap();
    let pid = host.server_pid().expect("started lazily on the first job");
    assert!(alive(pid));
    let pidfile = root.join("logs/gemma-server.pid");
    assert_eq!(
        std::fs::read_to_string(&pidfile).unwrap().trim(),
        format!("{pid} {}", fake.port())
    );
    host.release();
    wait_until(Duration::from_secs(5), || host.server_pid().is_none());
    assert!(!alive(pid), "released: the process is gone");
    assert!(!pidfile.exists());
    // The next job starts it again; dropping the host (engine shutdown) stops it.
    host.complete("b".into(), "s".into(), "u".into(), 8);
    completion(&mut host, "b").unwrap();
    let again = host.server_pid().unwrap();
    assert_ne!(again, pid);
    drop(host);
    assert!(!alive(again), "no llama-server outlives the engine");
}

#[cfg(unix)]
#[test]
fn the_server_stops_after_the_idle_timeout() {
    let root = installed_root("idle");
    let fake = FakeHttp::with_content("ok");
    let cfg = HostConfig {
        idle_stop: Duration::from_millis(400),
        ..config(&fake)
    };
    let mut host = GemmaHost::with_config(root, cfg);
    host.complete("a".into(), "s".into(), "u".into(), 8);
    completion(&mut host, "a").unwrap();
    let pid = host.server_pid().unwrap();
    wait_until(Duration::from_secs(5), || host.server_pid().is_none());
    assert!(!alive(pid));
}

/// SIGKILLs a pid when dropped, so a failing test leaves nothing running.
#[cfg(unix)]
struct KillOnDrop(u32);

#[cfg(unix)]
impl Drop for KillOnDrop {
    fn drop(&mut self) {
        unsafe {
            libc::kill(self.0 as i32, libc::SIGKILL);
        }
    }
}

/// A shell loop whose command line reads `<sh> -c <loop> <argv0> --port <port>`, as a
/// llama-server started from `argv0` on `port` would show in `ps`.
#[cfg(unix)]
fn looking_like(argv0: &Path, port: u16) -> std::process::Child {
    std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg("while true; do sleep 1; done")
        .arg(argv0)
        .args(["--port", &port.to_string()])
        .spawn()
        .unwrap()
}

#[cfg(unix)]
#[test]
fn a_stale_server_from_a_crashed_run_is_killed_when_the_host_starts() {
    let root = installed_root("stale");
    let fake = FakeHttp::with_content("ok");
    // Our llama-server, left behind on our port by an earlier engine that crashed (and
    // SIGSTOPped, as during a dictation).
    let stale = looking_like(&server_binary(&root), 4321);
    let stale_pid = stale.id();
    let _guard = KillOnDrop(stale_pid);
    unsafe {
        libc::kill(stale_pid as i32, libc::SIGSTOP);
    }
    let reaper = std::thread::spawn(move || {
        let mut stale = stale;
        stale.wait()
    });
    std::fs::create_dir_all(root.join("logs")).unwrap();
    std::fs::write(
        root.join("logs/gemma-server.pid"),
        format!("{stale_pid} 4321"),
    )
    .unwrap();

    // No job: the host's start alone stops it.
    let host = GemmaHost::with_config(root.clone(), config(&fake));
    let started = Instant::now();
    while !reaper.is_finished() {
        assert!(
            started.elapsed() < Duration::from_secs(6),
            "stale server still running"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    reaper.join().unwrap().unwrap();
    assert!(!root.join("logs/gemma-server.pid").exists());
    drop(host);
}

#[cfg(unix)]
#[test]
fn a_pidfile_naming_someone_elses_llama_server_leaves_it_alone() {
    let root = installed_root("notours");
    let fake = FakeHttp::with_content("ok");
    let logs = root.join("logs");
    std::fs::create_dir_all(&logs).unwrap();
    let survivors = [
        // a user's own llama.cpp: "llama-server" on our port, another path
        looking_like(Path::new("/opt/homebrew/bin/llama-server"), 4321),
        // the bar's cleanup runtime: our binary, another port
        looking_like(&server_binary(&root), 4999),
        // a reused pid: nothing to do with llama
        std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap(),
    ];
    let mut survivors: Vec<_> = survivors.into_iter().collect();
    let _guards: Vec<_> = survivors.iter().map(|c| KillOnDrop(c.id())).collect();
    for child in &mut survivors {
        std::fs::write(
            logs.join("gemma-server.pid"),
            format!("{} 4321", child.id()),
        )
        .unwrap();
        let mut host = GemmaHost::with_config(root.clone(), config(&fake));
        host.complete("a".into(), "s".into(), "u".into(), 8);
        completion(&mut host, "a").unwrap();
        drop(host);
        assert!(
            matches!(child.try_wait(), Ok(None)),
            "pid {} was signalled",
            child.id()
        );
    }
    for child in &mut survivors {
        child.kill().unwrap();
        child.wait().unwrap();
    }
}

#[test]
fn only_our_binary_on_our_port_counts_as_our_server() {
    let ours = Path::new(
        "/Users/x/Library/Application Support/Phonon/runtime/llama-b12132-macos-arm64/llama-server",
    );
    let line = |argv0: &str, port: &str| {
        format!("{argv0} -m /m.gguf --host 127.0.0.1 --port {port} -c 4096")
    };
    assert!(runs_our_server(
        &line(&ours.to_string_lossy(), "4321"),
        ours,
        4321
    ));
    assert!(!runs_our_server(
        &line(&ours.to_string_lossy(), "43210"),
        ours,
        4321
    ));
    assert!(!runs_our_server(
        &line(&ours.to_string_lossy(), "5000"),
        ours,
        4321
    ));
    assert!(!runs_our_server(
        &line("/opt/homebrew/bin/llama-server", "4321"),
        ours,
        4321
    ));
    let longer = format!("{}-old", ours.display());
    assert!(!runs_our_server(&line(&longer, "4321"), ours, 4321));
    assert!(!runs_our_server(
        "grep llama-server --port 4321",
        ours,
        4321
    ));
}

#[test]
fn a_dictation_during_the_memory_wait_holds_the_start_and_the_request() {
    let root = installed_root("gatehold");
    let fake = FakeHttp::with_content("ঠিক আছে।");
    let free = Arc::new(AtomicBool::new(false));
    let free_in = free.clone();
    let cfg = HostConfig {
        available_memory: Box::new(move || {
            Some(if free_in.load(Ordering::SeqCst) {
                64 << 30
            } else {
                512 << 20
            })
        }),
        ..config(&fake)
    };
    let mut host = GemmaHost::with_config(root.clone(), cfg);
    let chunks = chunks_of(&root, SR, &tone(2.0, 0.5, 220.0, SR), &[]);
    host.start_span(gemma_span("h1", chunks, 0, 2 * SR as i64, vec![]));
    wait_for(
        &mut host,
        Duration::from_secs(10),
        |e| matches!(e, GemmaEvent::Status(v) if v["msg"] == "Waiting for memory"),
    );
    // A dictation starts during the wait, then the memory frees up.
    host.set_paused(true);
    free.store(true, Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(2_500));
    assert!(
        fake.bodies().is_empty(),
        "no request while the dictation runs"
    );
    assert_eq!(
        host.server_pid(),
        None,
        "no model load beside the dictation"
    );
    host.set_paused(false);
    let body = span_body(&mut host, "h1");
    assert_eq!(body["quiet"], false, "{body}");
    assert_eq!(fake.bodies().len(), 1);
}

fn stalled_fetch(
    _: &phonon_fetch::Component,
    _: &Path,
    _: &ureq::Agent,
    progress: &mut dyn FnMut(&phonon_fetch::Progress),
) -> anyhow::Result<PathBuf> {
    progress(&phonon_fetch::Progress {
        label: "meeting model",
        file: "gemma-4-E2B-it-Q4_0.gguf",
        done_bytes: 1,
        total_bytes: 100,
    });
    std::thread::sleep(Duration::from_secs(20));
    anyhow::bail!("stalled")
}

#[test]
fn shutdown_during_a_stalled_download_returns_promptly() {
    let fake = FakeHttp::with_content("x");
    let cfg = HostConfig {
        fetch: stalled_fetch,
        ..config(&fake)
    };
    let mut host = GemmaHost::with_config(scratch("stalled"), cfg);
    host.fetch();
    wait_for(
        &mut host,
        Duration::from_secs(5),
        |e| matches!(e, GemmaEvent::Status(v) if v["state"] == "downloading"),
    );
    assert!(host.busy());
    let started = Instant::now();
    drop(host);
    assert!(
        started.elapsed() < Duration::from_secs(7),
        "{:?}",
        started.elapsed()
    );
}

#[cfg(unix)]
#[test]
fn shutdown_during_a_slow_server_start_kills_the_child() {
    let root = installed_root("slowstart");
    let fake = FakeHttp::with_content("x");
    fake.set_ready(false); // the model never finishes loading
    let cfg = HostConfig {
        ready_timeout: Duration::from_secs(120),
        ..config(&fake)
    };
    let mut host = GemmaHost::with_config(root.clone(), cfg);
    host.complete("a".into(), "s".into(), "u".into(), 8);
    let mut pid = None;
    wait_until(FIRST_EXEC, || {
        pid = host.server_pid();
        pid.is_some()
    });
    let pid = pid.unwrap();
    let _guard = KillOnDrop(pid);
    let pidfile = root.join("logs/gemma-server.pid");
    assert_eq!(
        std::fs::read_to_string(&pidfile).unwrap().trim(),
        format!("{pid} {}", fake.port()),
        "the pidfile is written before the model loads"
    );
    let started = Instant::now();
    drop(host);
    assert!(
        started.elapsed() < Duration::from_secs(7),
        "{:?}",
        started.elapsed()
    );
    assert!(!alive(pid), "the loading server is stopped");
    assert!(!pidfile.exists());
}

#[test]
fn a_panicking_job_answers_its_id_with_an_error_and_the_next_job_runs() {
    let root = installed_root("panic");
    let fake = FakeHttp::with_content("ঠিক আছে।");
    lock(&test_hooks::PANICS).push(("panic-span".into(), test_hooks::Point::Handle));
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    let chunks = chunks_of(&root, SR, &tone(2.0, 0.5, 220.0, SR), &[]);
    host.start_span(gemma_span(
        "panic-span",
        chunks.clone(),
        0,
        2 * SR as i64,
        vec![],
    ));
    let body = span_body(&mut host, "panic-span");
    assert!(body["error"].is_string(), "{body}");
    assert!(!host.busy());
    host.start_span(gemma_span("next-span", chunks, 0, 2 * SR as i64, vec![]));
    let body = span_body(&mut host, "next-span");
    assert_eq!(body["quiet"], false, "the worker still runs: {body}");
}

#[test]
fn a_dead_worker_fails_every_id_it_owed() {
    let root = installed_root("dead");
    let fake = FakeHttp::with_content("ok");
    lock(&test_hooks::PANICS).push(("die".into(), test_hooks::Point::Worker));
    let mut host = GemmaHost::with_config(root, config(&fake));
    host.complete("die".into(), "s".into(), "u".into(), 8);
    host.complete("queued".into(), "s".into(), "u".into(), 8);
    let mut failed = Vec::new();
    wait_for(&mut host, Duration::from_secs(10), |e| {
        if let GemmaEvent::LlmComplete { id, result } = e {
            assert!(result.is_err(), "{id}: {result:?}");
            failed.push(id.clone());
        }
        failed.len() == 2
    });
    failed.sort();
    assert_eq!(failed, ["die", "queued"]);
    assert!(!host.busy(), "nothing is owed any more");
    host.complete("late".into(), "s".into(), "u".into(), 8);
    assert!(
        completion(&mut host, "late").is_err(),
        "a job after the worker died is answered too"
    );
    let started = Instant::now();
    drop(host);
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[test]
fn the_host_log_carries_no_request_or_response_text() {
    let root = installed_root("log");
    let fake = FakeHttp::with_content("SECRET-ANSWER spoken words.");
    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = lines.clone();
    let cfg = HostConfig {
        log: Arc::new(move |line: &str| sink.lock().unwrap().push(line.to_string())),
        ..config(&fake)
    };
    let mut host = GemmaHost::with_config(root.clone(), cfg);
    let chunks = chunks_of(&root, SR, &tone(2.0, 0.5, 220.0, SR), &[]);
    host.start_span(gemma_span("x1", chunks, 0, 2 * SR as i64, vec![]));
    span_body(&mut host, "x1");
    host.complete("x2".into(), "SECRET-SYSTEM".into(), "SECRET-USER".into(), 8);
    completion(&mut host, "x2").unwrap();
    host.release();
    wait_until(Duration::from_secs(5), || host.server_pid().is_none());
    drop(host);
    let lines = lines.lock().unwrap();
    assert!(
        lines.len() >= 3,
        "the host does log ids and timings: {lines:?}"
    );
    for line in lines.iter() {
        assert!(!line.contains("SECRET"), "text in the log: {line}");
        assert!(!line.contains("spoken"), "text in the log: {line}");
    }
}

#[test]
fn vm_stat_available_counts_free_inactive_speculative_and_purgeable() {
    let out = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
               Pages free:                                     4553.\n\
               Pages active:                                 214263.\n\
               Pages inactive:                               194448.\n\
               Pages speculative:                             18858.\n\
               Pages throttled:                                   0.\n\
               Pages wired down:                             244495.\n\
               Pages purgeable:                                   7.\n";
    assert_eq!(
        parse_vm_stat(out),
        Some((4553 + 194_448 + 18_858 + 7) * 16_384)
    );
    assert_eq!(parse_vm_stat("garbage"), None);
}

fn inputs(pressure: u32, ram: u64, swap: u64, disk: u64) -> MemoryInputs {
    MemoryInputs {
        pressure: Some(pressure),
        reclaimable_ram_bytes: Some(ram),
        swap_free_bytes: Some(swap),
        disk_free_bytes: Some(disk),
        need_bytes: GEMMA_NEED_BYTES,
    }
}

#[test]
fn the_memory_gate_decides_on_ram_swap_disk_and_pressure() {
    let gb = 1_000_000_000u64;
    let gib = 1u64 << 30;
    // plenty of RAM
    let d = memory_gate_decision(&inputs(PRESSURE_NORMAL, 8 * gb, 0, 0));
    assert!(d.ok && d.reason.is_none(), "{d:?}");
    // warn pressure does not hold a job that has the memory
    assert!(memory_gate_decision(&inputs(PRESSURE_WARN, 4 * gb, 0, 0)).ok);
    // RAM over the floor, RAM + swap under the need
    let d = memory_gate_decision(&inputs(PRESSURE_NORMAL, 2 * gb, gb, 0));
    assert_eq!(
        (d.ok, d.reason, d.have_bytes),
        (false, Some("low_ram_and_swap"), 3 * gb)
    );
    // lots of swap but RAM under the floor: swap alone never rescues a job
    let d = memory_gate_decision(&inputs(PRESSURE_NORMAL, 999_999_999, 100 * gb, 100 * gb));
    assert_eq!(d.reason, Some("low_ram"));
    // critical, whatever the numbers
    let d = memory_gate_decision(&inputs(PRESSURE_CRITICAL, 64 * gb, 64 * gb, 500 * gb));
    assert_eq!(d.reason, Some("pressure_critical"));
    // swap growth: capped at 4 GiB, zero with under 5 GiB of disk free
    let d = memory_gate_decision(&inputs(PRESSURE_NORMAL, gb, 0, 100 * gib));
    assert_eq!(d.effective_swap_bytes, 4 * gib);
    assert!(d.ok, "1 GB RAM + 4 GiB growable swap covers 3.6 GB");
    let d = memory_gate_decision(&inputs(PRESSURE_NORMAL, 2 * gb, 0, 5 * gib - 1));
    assert_eq!(
        (d.effective_swap_bytes, d.reason),
        (0, Some("low_ram_and_swap"))
    );
    let d = memory_gate_decision(&inputs(PRESSURE_NORMAL, 2 * gb, 100, 5 * gib + 1_000));
    assert_eq!(d.effective_swap_bytes, 1_100);
    // boundaries: exactly the need, exactly the floor
    assert!(memory_gate_decision(&inputs(PRESSURE_NORMAL, GEMMA_NEED_BYTES, 0, 0)).ok);
    let d = memory_gate_decision(&inputs(PRESSURE_NORMAL, GEMMA_NEED_BYTES - 1, 0, 0));
    assert_eq!(d.reason, Some("low_ram_and_swap"));
    let d = memory_gate_decision(&inputs(
        PRESSURE_NORMAL,
        RAM_HARD_FLOOR_BYTES,
        2_600_000_000,
        0,
    ));
    assert!(d.ok, "{d:?}");
    let d = memory_gate_decision(&inputs(
        PRESSURE_NORMAL,
        RAM_HARD_FLOOR_BYTES - 1,
        2_600_000_001,
        0,
    ));
    assert_eq!(d.reason, Some("low_ram"));
    // fail closed: unreadable RAM or pressure blocks; unreadable swap or disk counts as 0
    let mut unknown = inputs(PRESSURE_NORMAL, 8 * gb, 0, 0);
    unknown.reclaimable_ram_bytes = None;
    assert_eq!(memory_gate_decision(&unknown).reason, Some("unknown"));
    let mut unknown = inputs(PRESSURE_NORMAL, 8 * gb, 0, 0);
    unknown.pressure = None;
    assert_eq!(memory_gate_decision(&unknown).reason, Some("unknown"));
    let mut partial = inputs(PRESSURE_NORMAL, 8 * gb, 0, 0);
    partial.swap_free_bytes = None;
    partial.disk_free_bytes = None;
    assert!(memory_gate_decision(&partial).ok);
    let mut partial = inputs(PRESSURE_NORMAL, 2 * gb, 0, 0);
    partial.swap_free_bytes = None;
    partial.disk_free_bytes = None;
    assert_eq!(
        memory_gate_decision(&partial).reason,
        Some("low_ram_and_swap")
    );
}

#[test]
fn the_readers_parse_swapusage_pressure_and_fake_specs() {
    assert_eq!(
        parse_swapusage("total = 2048.00M  used = 1000.00M  free = 1048.00M  (encrypted)"),
        Some(1048 << 20)
    );
    assert_eq!(
        parse_swapusage("total = 12.00G  used = 10.61G  free = 1.39G  (encrypted)\n"),
        Some((1.39f64 * (1u64 << 30) as f64).round() as u64)
    );
    assert_eq!(
        parse_swapusage("total = 0.00M  used = 0.00M  free = 0.00M"),
        Some(0)
    );
    assert_eq!(parse_swapusage("garbage"), None);
    assert_eq!(parse_swapusage("free = 12X"), None);
    assert_eq!(parse_pressure_level("1\n"), Some(1));
    assert_eq!(parse_pressure_level("4"), Some(4));
    assert_eq!(parse_pressure_level(""), None);
    assert_eq!(memory_name(Some(1)), Some("normal"));
    assert_eq!(memory_name(Some(2)), Some("warning"));
    assert_eq!(memory_name(Some(4)), Some("critical"));
    assert_eq!(memory_name(None), None);
    let spec = "ram=500000000,swap=0,disk=0,pressure=2";
    assert_eq!(fake_memory_value(spec, "ram"), Some(500_000_000));
    assert_eq!(fake_memory_value(spec, "pressure"), Some(2));
    assert_eq!(fake_memory_value(spec, "missing"), None);
    let file = std::env::temp_dir().join(format!("phonon-fake-memory-{}", std::process::id()));
    std::fs::write(&file, "ram=4000000000, swap=1,disk=2,pressure=1\n").unwrap();
    let at = format!("@{}", file.display());
    assert_eq!(fake_memory_value(&at, "ram"), Some(4_000_000_000));
    assert_eq!(fake_memory_value(&at, "swap"), Some(1));
    std::fs::remove_file(&file).unwrap();
    assert_eq!(
        fake_memory_value(&at, "ram"),
        None,
        "an unreadable file is an unreadable input"
    );
    // the real disk reader on this machine
    assert!(disk_free_bytes().is_some_and(|bytes| bytes > 0));
}

#[test]
fn vm_stat_and_kernel_counters_give_the_same_reclaimable_bytes() {
    let fixture: Value =
        serde_json::from_str(include_str!("../../../fixtures/memory_counts.json")).unwrap();
    let expected = fixture["expected_bytes"].as_u64().unwrap();
    assert_eq!(
        parse_vm_stat(fixture["vm_stat"].as_str().unwrap()),
        Some(expected)
    );
    // the same moment from the kernel's counters: free_count already holds the speculative pages
    let k = &fixture["kernel"];
    let n = |key: &str| k[key].as_u64().unwrap();
    assert_eq!(
        reclaimable_bytes_vm_stat(
            n("free_count") - n("speculative_count"),
            n("speculative_count"),
            n("inactive_count"),
            n("purgeable_count"),
            fixture["page_size"].as_u64().unwrap()
        ),
        expected
    );
}

#[test]
fn a_blocked_job_sends_nothing_and_starts_when_memory_recovers() {
    let root = installed_root("pressure");
    let fake = FakeHttp::with_content("ঠিক আছে।");
    let ram = Arc::new(AtomicUsize::new(500_000_000));
    let (ram_in, asked) = (ram.clone(), Arc::new(AtomicUsize::new(0)));
    let asked_in = asked.clone();
    let cfg = HostConfig {
        available_memory: Box::new(move || {
            asked_in.fetch_add(1, Ordering::SeqCst);
            Some(ram_in.load(Ordering::SeqCst) as u64)
        }),
        memory_pressure: Box::new(|| Some(PRESSURE_WARN)),
        swap_free: Box::new(|| Some(0)),
        disk_free: Box::new(|| Some(0)),
        ..config(&fake)
    };
    let mut host = GemmaHost::with_config(root.clone(), cfg);
    let chunks = chunks_of(&root, SR, &tone(2.0, 0.5, 220.0, SR), &[]);
    host.start_span(gemma_span("p1", chunks, 0, 2 * SR as i64, vec![]));
    let mut waiting = false;
    wait_for(&mut host, Duration::from_secs(10), |e| {
        if matches!(e, GemmaEvent::Status(v) if v["msg"] == "Waiting for memory") {
            waiting = true;
        }
        waiting && matches!(e, GemmaEvent::Status(v) if v["memory"]["reason"] == "low_ram")
    });
    let status = host.status_json();
    assert_eq!(
        status["memory"],
        serde_json::json!({"level": "warning", "reclaimable_bytes": 500_000_000u64,
            "swap_free_bytes": 0, "disk_free_bytes": 0, "need_bytes": 3_600_000_000u64,
            "ok": false, "reason": "low_ram"})
    );
    std::thread::sleep(Duration::from_millis(1_500));
    assert!(fake.bodies().is_empty(), "nothing sent while blocked");
    assert_eq!(host.server_pid(), None, "no server while blocked");
    // the numbers recover: the waiting job starts by itself
    ram.store(4_000_000_000, Ordering::SeqCst);
    let events = wait_for(&mut host, Duration::from_secs(20), |e| {
        matches!(e, GemmaEvent::Span { .. })
    });
    let GemmaEvent::Span { body, .. } = events.last().unwrap() else {
        unreachable!()
    };
    assert!(body.get("error").is_none(), "{body}");
    assert_eq!(fake.bodies().len(), 1);
    assert!(asked.load(Ordering::SeqCst) >= 2, "the gate looked again");
    assert!(
        events.iter().any(|e| matches!(e, GemmaEvent::Status(v)
            if v["memory"]["ok"] == true && v["memory"]["reason"] == Value::Null)),
        "the reading that let it start went out: {events:?}"
    );
    // the job is answered: the host is idle and its status carries no memory object
    assert!(host.status_json().get("memory").is_none());
}

#[test]
fn the_status_reports_memory_every_2_s_while_a_job_runs() {
    let root = installed_root("memreport");
    let fake = FakeHttp::stalling(Duration::from_millis(4_500));
    let cfg = HostConfig {
        memory_pressure: Box::new(|| Some(PRESSURE_WARN)),
        available_memory: Box::new(|| Some(3_000_000_000)),
        ..config(&fake)
    };
    let mut host = GemmaHost::with_config(root, cfg);
    assert!(
        host.status_json().get("memory").is_none(),
        "no reading before a job"
    );
    host.complete("m1".into(), "s".into(), "u".into(), 8);
    let mut reports = 0;
    let events = wait_for(&mut host, Duration::from_secs(20), |e| {
        if matches!(e, GemmaEvent::Status(v)
            if v["memory"]["level"] == "warning" && v["memory"]["reclaimable_bytes"] == 3_000_000_000u64)
        {
            reports += 1;
        }
        matches!(e, GemmaEvent::LlmComplete { .. })
    });
    assert!(matches!(
        events.last(),
        Some(GemmaEvent::LlmComplete { .. })
    ));
    // a 4.5 s request: one reading when it arrived and one at least every 2 s after
    assert!(reports >= 3, "{reports} memory reports");
}

#[test]
fn with_the_gate_off_nothing_is_read_and_the_job_runs() {
    let root = installed_root("gateoff");
    let fake = FakeHttp::with_content("ঠিক আছে।");
    let cfg = HostConfig {
        available_memory: Box::new(|| None),
        memory_pressure: Box::new(|| Some(PRESSURE_CRITICAL)),
        memory_gate: false,
        ..config(&fake)
    };
    let mut host = GemmaHost::with_config(root.clone(), cfg);
    let chunks = chunks_of(&root, SR, &tone(2.0, 0.5, 220.0, SR), &[]);
    host.start_span(gemma_span("o1", chunks, 0, 2 * SR as i64, vec![]));
    let body = span_body(&mut host, "o1");
    assert!(body.get("error").is_none(), "{body}");
    assert!(host.status_json().get("memory").is_none());
}

#[test]
fn only_an_explicit_off_turns_the_memory_gate_off() {
    assert!(memory_gate_off(Some("off")));
    for value in [
        None,
        Some(""),
        Some("0"),
        Some("false"),
        Some("OFF"),
        Some("on"),
    ] {
        assert!(!memory_gate_off(value), "{value:?}");
    }
}

#[test]
fn engine_events_render_the_protocol_shapes() {
    let ok = GemmaEvent::LlmComplete {
        id: "c".into(),
        result: Ok("text".into()),
    };
    let err = GemmaEvent::LlmComplete {
        id: "c".into(),
        result: Err("boom".into()),
    };
    assert_eq!(
        crate::llm_complete_json(&ok.into_engine_event()),
        Some(json!({"type":"llm_complete","id":"c","text":"text"}))
    );
    assert_eq!(
        crate::llm_complete_json(&err.into_engine_event()),
        Some(json!({"type":"llm_complete","id":"c","error":"boom"}))
    );
}

// MARK: release while a request is in flight (spec section 16), gate polish (Task 18 amendments)

#[cfg(unix)]
#[test]
fn release_aborts_a_request_in_flight_and_answers_it_released() {
    let root = installed_root("release-inflight");
    let fake = FakeHttp::stalling(Duration::from_secs(30));
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    host.complete("a".into(), "s".into(), "u".into(), 8);
    let chunks = chunks_of(&root, SR, &tone(2.0, 0.5, 220.0, SR), &[]);
    host.start_span(gemma_span("queued-span", chunks, 0, 2 * SR as i64, vec![]));
    wait_until(FIRST_EXEC, || fake.bodies().len() == 1);
    let pid = host.server_pid().expect("server running with `a` in it");
    let started = Instant::now();
    host.release();
    let mut answers: Vec<(String, String)> = Vec::new();
    wait_for(&mut host, Duration::from_secs(6), |e| {
        match e {
            GemmaEvent::LlmComplete { id, result } => {
                answers.push((id.clone(), result.clone().err().unwrap_or_default()))
            }
            GemmaEvent::Span { id, body } => answers.push((
                id.clone(),
                body["error"].as_str().unwrap_or_default().to_string(),
            )),
            _ => {}
        }
        answers.len() == 2
    });
    assert!(
        started.elapsed() < Duration::from_secs(6),
        "{:?}",
        started.elapsed()
    );
    answers.sort();
    assert_eq!(
        answers,
        [
            ("a".to_string(), "meeting model released".to_string()),
            (
                "queued-span".to_string(),
                "meeting model released".to_string()
            ),
        ]
    );
    wait_until(Duration::from_secs(6), || {
        host.server_pid().is_none() && !alive(pid)
    });
    assert!(
        started.elapsed() < Duration::from_secs(7),
        "{:?}",
        started.elapsed()
    );
    assert!(
        !root.join("logs/gemma-server.pid").exists(),
        "no child left"
    );
    assert_eq!(
        fake.bodies().len(),
        1,
        "the queued span never reached the server"
    );
    assert!(!host.busy());
    let started = Instant::now();
    drop(host);
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[cfg(unix)]
#[test]
fn a_job_after_a_release_starts_the_server_again() {
    let root = installed_root("release-again");
    let fake = FakeHttp::stalling(Duration::from_millis(1_500));
    let mut host = GemmaHost::with_config(root, config(&fake));
    host.complete("a".into(), "s".into(), "u".into(), 8);
    wait_until(FIRST_EXEC, || fake.bodies().len() == 1);
    let pid = host.server_pid().unwrap();
    host.release();
    assert_eq!(
        completion(&mut host, "a"),
        Err("meeting model released".to_string())
    );
    // sent right after the release, while the old server may still be stopping
    host.complete("b".into(), "s".into(), "u".into(), 8);
    assert_eq!(completion(&mut host, "b"), Ok("late".into()));
    let again = host.server_pid().expect("started again for `b`");
    assert_ne!(again, pid);
    assert!(!alive(pid), "the released server is gone");
    // a release with nothing in flight still just stops the server
    host.release();
    wait_until(Duration::from_secs(5), || host.server_pid().is_none());
    assert!(!alive(again));
}

#[test]
fn a_pressure_level_outside_1_2_4_is_unknown_and_fails_closed() {
    for level in [0u32, 3, 5, 8, 17] {
        let d = memory_gate_decision(&inputs(level, 64_000_000_000, 0, 0));
        assert_eq!((d.ok, d.reason), (false, Some("unknown")), "level {level}");
        assert_eq!(memory_name(Some(level)), None, "level {level}");
    }
    assert_eq!(memory_name(Some(PRESSURE_NORMAL)), Some("normal"));
    assert_eq!(memory_name(Some(PRESSURE_WARN)), Some("warning"));
    assert_eq!(memory_name(Some(PRESSURE_CRITICAL)), Some("critical"));
}

#[test]
fn the_gate_arithmetic_saturates_near_u64_max_through_the_fake_switch() {
    let max = u64::MAX;
    let spec = format!("ram={max},swap={max},disk={max},pressure=1");
    let read = |key| fake_memory_value(&spec, key);
    let inputs = MemoryInputs {
        pressure: fake_pressure(&spec),
        reclaimable_ram_bytes: read("ram"),
        swap_free_bytes: read("swap"),
        disk_free_bytes: read("disk"),
        need_bytes: GEMMA_NEED_BYTES,
    };
    assert_eq!(inputs.reclaimable_ram_bytes, Some(max));
    let d = memory_gate_decision(&inputs);
    assert!(d.ok, "{d:?}");
    assert_eq!(d.have_bytes, max);
    assert_eq!(d.effective_swap_bytes, max);
    // a fake pressure that does not fit a level is unknown, not a truncated number
    assert_eq!(fake_pressure(&format!("pressure={max}")), None);
    assert_eq!(fake_pressure("pressure=4"), Some(PRESSURE_CRITICAL));
    // `fake` without numbers fails closed
    let none = MemoryInputs {
        pressure: fake_pressure(""),
        reclaimable_ram_bytes: fake_memory_value("", "ram"),
        swap_free_bytes: None,
        disk_free_bytes: None,
        need_bytes: GEMMA_NEED_BYTES,
    };
    assert_eq!(memory_gate_decision(&none).reason, Some("unknown"));
}

#[test]
fn the_status_has_no_memory_object_when_the_host_is_idle() {
    let root = installed_root("memidle");
    let fake = FakeHttp::with_content("ok");
    let mut host = GemmaHost::with_config(root, config(&fake));
    host.complete("i1".into(), "s".into(), "u".into(), 8);
    let events = wait_for(&mut host, Duration::from_secs(20), |e| {
        matches!(e, GemmaEvent::LlmComplete { .. })
    });
    assert!(
        events
            .iter()
            .any(|e| matches!(e, GemmaEvent::Status(v) if v.get("memory").is_some())),
        "a reading while the job was with the worker: {events:?}"
    );
    assert!(!host.busy());
    assert!(
        host.status_json().get("memory").is_none(),
        "idle: no memory"
    );
    // later status events (a release, a state change) carry none either
    host.release();
    std::thread::sleep(Duration::from_millis(300));
    for event in host.poll() {
        if let GemmaEvent::Status(v) = event {
            assert!(v.get("memory").is_none(), "{v}");
        }
    }
}

#[test]
fn no_memory_sampler_runs_without_a_worker_and_shutdown_stops_it() {
    let root = installed_root("sampler");
    let fake = FakeHttp::with_content("ok");
    let host = GemmaHost::with_config(root, config(&fake));
    assert!(
        host.sampler.is_some(),
        "the worker started, so the sampler did"
    );
    let mut host = host;
    let started = Instant::now();
    host.shutdown();
    assert!(host.shared.stopping());
    assert!(host.sampler.is_none(), "joined at shutdown");
    assert!(started.elapsed() < Duration::from_secs(2));
}

// MARK: final wave (C1, I4, I5, M2, M1, M3, M8)

#[cfg(unix)]
#[test]
fn the_exit_signal_handler_kills_only_a_published_pid() {
    assert_eq!(exit_signals(0), &[] as &[libc::c_int]);
    assert_eq!(exit_signals(1), &[] as &[libc::c_int]);
    assert_eq!(
        exit_signals(u32::MAX),
        &[] as &[libc::c_int],
        "never a group"
    );
    assert_eq!(exit_signals(4242), &[libc::SIGCONT, libc::SIGKILL]);
    let slot = AtomicU32::new(0);
    publish_server_pid(&slot, 0);
    assert_eq!(slot.load(Ordering::SeqCst), 0);
    publish_server_pid(&slot, 4242);
    assert_eq!(slot.load(Ordering::SeqCst), 4242);
    clear_server_pid(&slot, 777);
    assert_eq!(
        slot.load(Ordering::SeqCst),
        4242,
        "another server's stop leaves it"
    );
    clear_server_pid(&slot, 4242);
    assert_eq!(slot.load(Ordering::SeqCst), 0);
}

/// Run only by `sigterm_kills_the_server_of_an_engine_within_a_second`, in a child process: a
/// host with a running (then paused) fake server, as an engine with Gemma loaded.
#[cfg(unix)]
#[test]
#[ignore = "helper process for sigterm_kills_the_server_of_an_engine_within_a_second"]
fn sigterm_helper_process() {
    let Ok(root) = std::env::var("PHONON_TEST_SIGTERM_ROOT") else {
        return;
    };
    let root = PathBuf::from(root);
    install_exit_signal_handlers();
    let fake = FakeHttp::with_content("ok");
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    host.complete("a".into(), "s".into(), "u".into(), 8);
    completion(&mut host, "a").unwrap();
    let pid = host.server_pid().unwrap();
    host.set_paused(true); // a dictation: the server is SIGSTOPped
    std::fs::write(root.join("helper.pid"), pid.to_string()).unwrap();
    std::thread::sleep(Duration::from_secs(60));
}

#[cfg(unix)]
#[test]
fn sigterm_kills_the_server_of_an_engine_within_a_second() {
    use std::os::unix::process::ExitStatusExt;
    let root = installed_root("sigterm");
    let mut helper = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "gemma::tests::sigterm_helper_process",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("PHONON_TEST_SIGTERM_ROOT", &root)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let _helper_guard = KillOnDrop(helper.id());
    let pid_path = root.join("helper.pid");
    wait_until(FIRST_EXEC, || {
        std::fs::read_to_string(&pid_path).is_ok_and(|t| t.parse::<u32>().is_ok())
    });
    let pid: u32 = std::fs::read_to_string(&pid_path).unwrap().parse().unwrap();
    let _server_guard = KillOnDrop(pid);
    wait_until(Duration::from_secs(5), || ps_state(pid).starts_with('T'));
    let pidfile = root.join("logs/gemma-server.pid");
    assert!(pidfile.exists());

    let sent = Instant::now();
    unsafe {
        libc::kill(helper.id() as i32, libc::SIGTERM);
    }
    let status = helper.wait().unwrap();
    assert_eq!(status.signal(), Some(libc::SIGTERM), "dies of the signal");
    wait_until(Duration::from_secs(1), || !alive(pid));
    assert!(
        sent.elapsed() < Duration::from_secs(1),
        "{:?}",
        sent.elapsed()
    );

    // The pidfile stays (the handler only signals); the next start's stale check clears it
    // without signalling anything.
    assert!(pidfile.exists());
    let fake = FakeHttp::with_content("ok");
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    wait_until(Duration::from_secs(5), || !pidfile.exists());
    host.complete("b".into(), "s".into(), "u".into(), 8);
    assert_eq!(completion(&mut host, "b"), Ok("ok".into()));
    let again = host.server_pid().unwrap();
    assert_ne!(again, pid);
    drop(host);
    assert!(!alive(again));
}

#[test]
fn a_release_answers_the_gemma_spans_still_queued_in_the_engine() {
    use crate::meeting::MeetingSpans;
    let root = installed_root("release-queued");
    let fake = FakeHttp::with_content("ঠিক আছে।");
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    let chunks = chunks_of(&root, SR, &tone(2.0, 0.5, 220.0, SR), &[]);
    let mut spans = MeetingSpans::default();
    spans.push(gemma_span("held", chunks.clone(), 0, 2 * SR as i64, vec![]));
    let parakeet = SpanRequest {
        id: "parakeet".into(),
        engine: SpanEngine::Parakeet,
        ..gemma_span("parakeet", chunks, 0, 2 * SR as i64, vec![])
    };
    spans.push(parakeet);
    // a dictation holds both back (the engine's pump: neither engine idle)
    assert!(spans.next(false, false).is_none());
    let answered = host.release_queued(&mut spans);
    assert_eq!(answered.len(), 1);
    match &answered[0] {
        GemmaEvent::Span { id, body } => {
            assert_eq!(id, "held");
            assert_eq!(body["error"], RELEASED);
        }
        other => panic!("{other:?}"),
    }
    // the hold ends: only the Parakeet span is left, and no server is spawned
    assert_eq!(
        spans.next(true, true).map(|r| r.id),
        Some("parakeet".into())
    );
    assert!(spans.finish(Some("parakeet")));
    assert!(spans.next(true, true).is_none());
    std::thread::sleep(Duration::from_millis(500));
    assert!(host
        .poll()
        .iter()
        .all(|e| !matches!(e, GemmaEvent::Span { .. })));
    assert_eq!(host.server_pid(), None, "the model never loads again");
    assert!(fake.bodies().is_empty());
}

#[cfg(unix)]
#[test]
fn a_failed_server_start_fails_its_job_and_the_next_job_starts_the_server() {
    let root = installed_root("startfail");
    let runtime = root.join(assets::LLAMA_RUNTIME_MAC_ARM64.dir);
    phonon_gemma::testing::fake_llama_server_failing_as_server(&runtime);
    let fake = FakeHttp::with_content("ok");
    fake.set_ready(false); // only the child's exit ends the start
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    host.complete("a".into(), "s".into(), "u".into(), 8);
    let error = completion(&mut host, "a").unwrap_err();
    assert!(error.contains("exited before it was ready"), "{error}");
    assert_eq!(host.status_json()["state"], "ready", "no sticky error");
    assert_eq!(host.server_pid(), None);
    fake.set_ready(true);
    fake_llama_server_script(&runtime);
    host.complete("b".into(), "s".into(), "u".into(), 8);
    assert_eq!(completion(&mut host, "b"), Ok("ok".into()));
    assert!(
        host.server_pid().is_some(),
        "the next job started the server"
    );
    assert_eq!(host.status_json()["state"], "ready");
}

#[test]
fn a_panic_after_the_pid_publish_leaves_no_stale_pid_or_pidfile() {
    let root = installed_root("panic-pid");
    let fake = FakeHttp::with_content("ok");
    fake.set_ready(false);
    lock(&test_hooks::PANIC_AFTER_PID).push(root.clone());
    let mut host = GemmaHost::with_config(root.clone(), config(&fake));
    host.complete("a".into(), "s".into(), "u".into(), 8);
    assert_eq!(completion(&mut host, "a"), Err(WORKER_FAILED.to_string()));
    assert_eq!(host.server_pid(), None);
    assert!(!root.join("logs/gemma-server.pid").exists());
    lock(&test_hooks::PANIC_AFTER_PID).retain(|r| r != &root);
}

#[cfg(unix)]
#[test]
fn an_idle_host_wakes_up_on_no_timer() {
    let root = installed_root("wakeups");
    let fake = FakeHttp::with_content("ok");
    let mut host = GemmaHost::with_config(root, config(&fake));
    assert!(host.sampler.is_some());
    std::thread::sleep(Duration::from_millis(1_000));
    assert_eq!(host.shared.wakeups.load(Ordering::SeqCst), 0, "never used");
    // a job runs (the sampler and the worker tick), then the server is released
    host.complete("a".into(), "s".into(), "u".into(), 8);
    completion(&mut host, "a").unwrap();
    host.release();
    wait_until(Duration::from_secs(5), || host.server_pid().is_none());
    std::thread::sleep(Duration::from_millis(300));
    let after = host.shared.wakeups.load(Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(1_000));
    assert_eq!(
        host.shared.wakeups.load(Ordering::SeqCst),
        after,
        "idle again: no wake-ups"
    );
    let started = Instant::now();
    drop(host);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "a parked sampler still stops"
    );
}

#[test]
fn the_memory_gate_switch_logs_one_line_when_set() {
    assert_eq!(memory_gate_notice(None), None);
    let off = memory_gate_notice(Some("off")).unwrap();
    assert_eq!(off.lines().count(), 1);
    assert!(off.contains("off"), "{off}");
    let fake = memory_gate_notice(Some("fake")).unwrap();
    assert_eq!(fake.lines().count(), 1);
    assert!(fake.contains("fake"), "{fake}");
    assert_ne!(off, fake);
    let other = memory_gate_notice(Some("ram=1")).unwrap();
    assert!(!other.contains("ram=1"), "no values: {other}");
}

#[test]
fn a_host_with_an_empty_data_root_is_unavailable_and_writes_nothing() {
    let fake = FakeHttp::with_content("ok");
    let mut host = GemmaHost::with_config(PathBuf::new(), config(&fake));
    assert!(
        host.worker.is_none() && host.sampler.is_none(),
        "nothing runs"
    );
    let status = host.status_json();
    assert_eq!(status["state"], "error");
    assert_eq!(status["msg"], NO_DATA_ROOT);
    host.fetch();
    host.complete("a".into(), "s".into(), "u".into(), 8);
    assert_eq!(completion(&mut host, "a"), Err(NO_DATA_ROOT.to_string()));
    let relative = GemmaHost::with_config(PathBuf::from("Phonon"), config(&fake));
    assert_eq!(relative.status_json()["state"], "error");
    assert!(!Path::new("logs/gemma-server.pid").exists());
    assert!(fake.bodies().is_empty());
}
