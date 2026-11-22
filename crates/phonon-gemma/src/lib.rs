//! Gemma 4 E2B meeting transcription: the language table and the ASR prompts live here.
//! Later modules (clips, guards, sentences, client, server, assets) join the same crate.

pub mod assets;
pub mod clips;
pub mod client;
pub mod guard;
pub mod langs;
pub mod prompt;
pub mod sentences;
pub mod server;
#[cfg(any(test, feature = "test-support"))]
pub mod testing;

pub use langs::{language, languages, Engine, Language, Script, AUTO};
pub use prompt::asr_prompt;
