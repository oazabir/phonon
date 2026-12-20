//! HTTP client for the local `llama-server`: audio clips and plain text in, trimmed text out.
//! No request or response text is ever logged; errors carry the status or transport reason only.

use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine;
use serde_json::{json, Value};

/// Transcribes one WAV clip (16 kHz mono) with `prompt`; returns `choices[0].message.content`, trimmed.
pub fn transcribe_clip(
    base_url: &str,
    wav_16k_mono: &[u8],
    prompt: &str,
    max_tokens: u32,
    timeout: Duration,
) -> Result<String> {
    let audio = base64::engine::general_purpose::STANDARD.encode(wav_16k_mono);
    let body = json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}},
            ],
        }],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    post_completion(base_url, &body, timeout)
}

/// Runs a text-only completion (system + user); returns `choices[0].message.content`, trimmed.
/// An answer cut at `max_tokens` (`finish_reason: "length"`) is an error: a truncated cleanup
/// must never be used.
pub fn complete_text(
    base_url: &str,
    system: &str,
    user: &str,
    max_tokens: u32,
    timeout: Duration,
) -> Result<String> {
    let body = json!({
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    let (text, finish) = post_completion_with_finish(base_url, &body, timeout)?;
    if finish.as_deref() == Some("length") {
        bail!("llama-server stopped at the token limit ({max_tokens}); the answer is cut");
    }
    Ok(text)
}

fn post_completion(base_url: &str, body: &Value, timeout: Duration) -> Result<String> {
    post_completion_with_finish(base_url, body, timeout).map(|(text, _)| text)
}

/// The trimmed content and `choices[0].finish_reason`, when the server gave one.
fn post_completion_with_finish(
    base_url: &str,
    body: &Value,
    timeout: Duration,
) -> Result<(String, Option<String>)> {
    let agent = ureq::AgentBuilder::new().timeout(timeout).build();
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let response = match agent.post(&url).send_json(body) {
        Ok(response) => response,
        // The error body is the server's own text; it is dropped, never logged.
        Err(ureq::Error::Status(code, _)) => bail!("llama-server answered HTTP {code}"),
        Err(ureq::Error::Transport(t)) => bail!("llama-server request failed: {:?}", t.kind()),
    };
    let reply: Value = response
        .into_json()
        .context("llama-server reply is not JSON")?;
    let content = reply["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| anyhow!("llama-server reply has no choices[0].message.content"))?;
    let finish = reply["choices"][0]["finish_reason"]
        .as_str()
        .map(str::to_string);
    Ok((content.trim().to_string(), finish))
}

/// 16-bit PCM mono 16 kHz WAV (44-byte header) from f32 samples, clamped to [-1, 1].
pub fn encode_wav_16k_mono(samples: &[f32]) -> Vec<u8> {
    const RATE: u32 = 16_000;
    let data_len = (samples.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + samples.len() * 2);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&RATE.to_le_bytes());
    wav.extend_from_slice(&(RATE * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for &sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        wav.extend_from_slice(&value.to_le_bytes());
    }
    wav
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::FakeHttp;
    use serde_json::Value;

    const T: Duration = Duration::from_secs(5);

    #[test]
    fn request_body_has_prompt_audio_and_thinking_off() {
        let fake = FakeHttp::with_content("ok");
        let wav = encode_wav_16k_mono(&[0.0, 0.5, -0.5]);
        transcribe_clip(&fake.base_url(), &wav, "Transcribe this.", 321, T).unwrap();
        let bodies = fake.bodies();
        assert_eq!(bodies.len(), 1);
        let body: Value = serde_json::from_str(&bodies[0]).unwrap();
        let parts = &body["messages"][0]["content"];
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[0]["text"], "Transcribe this.");
        assert_eq!(parts[1]["type"], "input_audio");
        assert_eq!(parts[1]["input_audio"]["format"], "wav");
        use base64::Engine;
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(parts[1]["input_audio"]["data"].as_str().unwrap())
            .unwrap();
        assert_eq!(decoded, wav);
        assert_eq!(body["temperature"], 0);
        assert_eq!(body["max_tokens"], 321);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn trims_and_returns_content() {
        let fake = FakeHttp::with_content("  \n hello world \n");
        let text = transcribe_clip(&fake.base_url(), &[0u8; 4], "p", 10, T).unwrap();
        assert_eq!(text, "hello world");
        let text = complete_text(&fake.base_url(), "sys", "usr", 10, T).unwrap();
        assert_eq!(text, "hello world");
        let body: Value = serde_json::from_str(&fake.bodies()[1]).unwrap();
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], "sys");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["content"], "usr");
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn http_500_is_an_error_not_empty_text() {
        let fake = FakeHttp::with_status(500);
        let err = transcribe_clip(&fake.base_url(), &[0u8; 4], "p", 10, T).unwrap_err();
        assert!(err.to_string().contains("500"), "{err}");
        assert!(complete_text(&fake.base_url(), "s", "u", 10, T).is_err());
    }

    #[test]
    fn a_completion_cut_at_the_token_limit_is_an_error_but_a_clip_is_not() {
        let fake = FakeHttp::with_truncated("Speaker 1: half a li");
        let err = complete_text(&fake.base_url(), "s", "u", 10, T).unwrap_err();
        assert!(err.to_string().contains("token limit"), "{err}");
        // the ASR guard judges over-long clip text itself
        let text = transcribe_clip(&fake.base_url(), &[0u8; 4], "p", 10, T).unwrap();
        assert_eq!(text, "Speaker 1: half a li");
    }

    #[test]
    fn timeout_is_an_error() {
        let fake = FakeHttp::stalling(Duration::from_secs(3));
        let started = std::time::Instant::now();
        let result = transcribe_clip(
            &fake.base_url(),
            &[0u8; 4],
            "p",
            10,
            Duration::from_millis(300),
        );
        assert!(result.is_err());
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn encode_wav_has_riff_header_16000_mono_16bit() {
        let wav = encode_wav_16k_mono(&[0.0, 1.0, -1.0, 2.0, -2.0]);
        assert_eq!(wav.len(), 44 + 5 * 2);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 36 + 10);
        assert_eq!(&wav[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(wav[16..20].try_into().unwrap()), 16);
        assert_eq!(u16::from_le_bytes(wav[20..22].try_into().unwrap()), 1); // PCM
        assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 1); // mono
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16000);
        assert_eq!(u32::from_le_bytes(wav[28..32].try_into().unwrap()), 32000);
        assert_eq!(u16::from_le_bytes(wav[32..34].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(wav[34..36].try_into().unwrap()), 16);
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 10);
        let s = |i: usize| i16::from_le_bytes(wav[44 + 2 * i..46 + 2 * i].try_into().unwrap());
        assert_eq!((s(0), s(1), s(2)), (0, 32767, -32767));
        assert_eq!((s(3), s(4)), (32767, -32767)); // clamped
    }
}
