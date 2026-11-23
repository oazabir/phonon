// Tests for gemma.rs, included from it (`#[path]`), so they see its private items.

use super::*;
use base64::Engine as _;
use phonon_gemma::testing::{fake_llama_server_script, FakeHttp};
use std::sync::atomic::{AtomicBool, AtomicUsize};

const SR: usize = 16_000;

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
        Duration::from_secs(20),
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
        Duration::from_secs(20),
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
    assert_eq!(
        strict_prompt("zh"),
        "Transcribe the following speech segment in Simplified Chinese into Simplified Chinese text. \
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
            Some(2_000_000_000)
        }),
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
        "Not enough free memory. Close some apps and tap Retry"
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
    wait_until(Duration::from_secs(10), || fake.bodies().len() == 1);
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
                1 << 30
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
    wait_until(Duration::from_secs(5), || {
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

#[test]
fn the_gate_needs_3_5_gb_and_no_memory_pressure() {
    assert!(memory_gate_open(Some(3_500_000_000), Some(1)));
    assert!(!memory_gate_open(Some(3_499_999_999), Some(1)));
    // 4,375 MB: what the old 4.5 GB gate refused on a 16 GB Mac with the usual apps open
    assert!(memory_gate_open(Some(4_375_000_000), Some(1)));
    assert!(!memory_gate_open(Some(8 << 30), Some(2)), "warn");
    assert!(!memory_gate_open(Some(8 << 30), Some(4)), "critical");
    assert!(memory_gate_open(None, None), "unknown lets the job run");
    assert!(memory_gate_open(Some(8 << 30), None));
    assert!(!memory_gate_open(None, Some(2)));
    assert_eq!(parse_pressure_level("1\n"), Some(1));
    assert_eq!(parse_pressure_level("4"), Some(4));
    assert_eq!(parse_pressure_level(""), None);
}

#[test]
fn a_job_waits_out_memory_pressure_and_starts_when_it_ends() {
    let root = installed_root("pressure");
    let fake = FakeHttp::with_content("ঠিক আছে।");
    let level = Arc::new(AtomicUsize::new(2));
    let (level_in, asked) = (level.clone(), Arc::new(AtomicUsize::new(0)));
    let asked_in = asked.clone();
    let cfg = HostConfig {
        memory_pressure: Box::new(move || {
            asked_in.fetch_add(1, Ordering::SeqCst);
            Some(level_in.load(Ordering::SeqCst) as u32)
        }),
        ..config(&fake)
    };
    let mut host = GemmaHost::with_config(root.clone(), cfg);
    let chunks = chunks_of(&root, SR, &tone(2.0, 0.5, 220.0, SR), &[]);
    host.start_span(gemma_span("p1", chunks, 0, 2 * SR as i64, vec![]));
    wait_for(
        &mut host,
        Duration::from_secs(10),
        |e| matches!(e, GemmaEvent::Status(v) if v["msg"] == "Waiting for memory"),
    );
    assert!(fake.bodies().is_empty(), "nothing sent under pressure");
    // pressure back to normal: the waiting job starts by itself
    level.store(1, Ordering::SeqCst);
    let body = span_body(&mut host, "p1");
    assert!(body.get("error").is_none(), "{body}");
    assert_eq!(fake.bodies().len(), 1);
    assert!(asked.load(Ordering::SeqCst) >= 2, "the gate looked again");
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
