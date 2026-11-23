//! The meeting-language table. `data/languages.json` is the single source: Rust parses it here and
//! the Swift app reads the same file.

use serde::Deserialize;
use std::sync::OnceLock;

/// The pseudo-language that lets Gemma transcribe whatever it hears.
pub const AUTO: &str = "auto";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Engine {
    Parakeet,
    Gemma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum Script {
    Latin,
    Bengali,
    Devanagari,
    Arabic,
    Hebrew,
    Greek,
    Cyrillic,
    Tamil,
    Telugu,
    Kannada,
    Malayalam,
    Gujarati,
    Gurmukhi,
    Thai,
    Han,
    Kana,
    Hangul,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Language {
    pub code: &'static str,
    pub name: &'static str,
    /// The name the ASR prompts use: `prompt_name` in the JSON when present (zh: "Simplified
    /// Chinese", asking for Simplified characters), else `name`.
    pub prompt_name: &'static str,
    /// The whole ASR prompt, used instead of the template when present (`asr_prompt` in the
    /// JSON; zh: the instruction written in Simplified Chinese, which keeps the answers in
    /// Simplified characters where naming the script in English did only partly).
    pub asr_prompt: Option<&'static str>,
    pub engine: Engine,
    pub script: Script,
    pub verified: bool,
    pub aliases: &'static [&'static str],
}

/// One row of `data/languages.json` as written; leaked once into the `'static` table below.
#[derive(Deserialize)]
struct Row {
    code: String,
    name: String,
    #[serde(default)]
    prompt_name: Option<String>,
    #[serde(default)]
    asr_prompt: Option<String>,
    engine: Engine,
    script: Script,
    verified: bool,
    #[serde(default)]
    aliases: Vec<String>,
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// Every row, in picker order: English, Bengali, the rest, then `auto`.
pub fn languages() -> &'static [Language] {
    static TABLE: OnceLock<Vec<Language>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let rows: Vec<Row> = serde_json::from_str(include_str!("../data/languages.json"))
            .expect("data/languages.json is valid");
        rows.into_iter()
            .map(|r| Language {
                code: leak(r.code),
                prompt_name: leak(r.prompt_name.unwrap_or_else(|| r.name.clone())),
                asr_prompt: r.asr_prompt.map(leak),
                name: leak(r.name),
                engine: r.engine,
                script: r.script,
                verified: r.verified,
                aliases: Box::leak(
                    r.aliases
                        .into_iter()
                        .map(leak)
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                ),
            })
            .collect()
    })
}

pub fn language(code: &str) -> Option<&'static Language> {
    languages().iter().find(|l| l.code == code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_has_42_languages_plus_auto() {
        let all = languages();
        assert_eq!(all.len(), 43, "English + 41 listed languages + auto");
        assert_eq!(all.last().unwrap().code, AUTO);
        assert_eq!(all.iter().filter(|l| l.code != AUTO).count(), 42);
    }

    #[test]
    fn codes_are_unique() {
        let mut codes: Vec<_> = languages().iter().map(|l| l.code).collect();
        codes.sort_unstable();
        let n = codes.len();
        codes.dedup();
        assert_eq!(codes.len(), n);
    }

    #[test]
    fn english_is_first_and_parakeet() {
        let en = &languages()[0];
        assert_eq!(en.code, "en");
        assert_eq!(en.engine, Engine::Parakeet);
        assert!(languages()[1..].iter().all(|l| l.engine == Engine::Gemma));
    }

    #[test]
    fn only_english_and_bengali_are_verified() {
        let verified: Vec<_> = languages()
            .iter()
            .filter(|l| l.verified)
            .map(|l| l.code)
            .collect();
        assert_eq!(verified, ["en", "bn"]);
    }

    #[test]
    fn every_non_english_row_has_a_script() {
        // The type forces a script on every row; this checks the ones that must not be Latin.
        for (code, script) in [
            ("bn", Script::Bengali),
            ("hi", Script::Devanagari),
            ("ne", Script::Devanagari),
            ("mr", Script::Devanagari),
            ("ur", Script::Arabic),
            ("fa", Script::Arabic),
            ("pa", Script::Gurmukhi),
            ("zh", Script::Han),
            ("ja", Script::Kana),
            ("ko", Script::Hangul),
            ("th", Script::Thai),
            ("ru", Script::Cyrillic),
            ("uk", Script::Cyrillic),
            ("el", Script::Greek),
            ("he", Script::Hebrew),
            ("es", Script::Latin),
            (AUTO, Script::Latin),
        ] {
            assert_eq!(language(code).unwrap().script, script, "{code}");
        }
        assert!(languages().iter().all(|l| !l.name.is_empty()));
    }

    #[test]
    fn spec_order_after_english_and_bengali() {
        let codes: Vec<_> = languages().iter().map(|l| l.code).collect();
        assert_eq!(&codes[..6], ["en", "bn", "hi", "ur", "ta", "te"]);
        assert_eq!(&codes[codes.len() - 3..], ["fil", "sw", AUTO]);
    }

    #[test]
    fn bengali_has_the_bangla_alias_and_lookup_misses_unknown() {
        assert_eq!(language("bn").unwrap().aliases, ["Bangla"]);
        assert!(language("xx").is_none());
    }
}
