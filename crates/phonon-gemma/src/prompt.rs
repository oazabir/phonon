//! ASR prompts for Gemma (Google's wording).

use crate::langs::{language, AUTO};

/// `Transcribe the following speech segment in {Language} into {Language} text.`; `auto` and any
/// unknown code use the original-language form.
pub fn asr_prompt(code: &str) -> String {
    match language(code).filter(|l| l.code != AUTO) {
        Some(l) => format!(
            "Transcribe the following speech segment in {0} into {0} text.",
            l.prompt_name
        ),
        None => "Transcribe the following speech segment in its original language.".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asr_prompt_bn_is_exact() {
        assert_eq!(
            asr_prompt("bn"),
            "Transcribe the following speech segment in Bengali into Bengali text."
        );
    }

    #[test]
    fn asr_prompt_uses_the_prompt_name_when_there_is_one() {
        assert_eq!(
            asr_prompt("zh"),
            "Transcribe the following speech segment in Simplified Chinese into Simplified Chinese text."
        );
        // the picker name stays
        assert_eq!(crate::langs::language("zh").unwrap().name, "Chinese");
        // no prompt_name: the name
        assert_eq!(
            asr_prompt("ja"),
            "Transcribe the following speech segment in Japanese into Japanese text."
        );
    }

    #[test]
    fn asr_prompt_auto_uses_original_language() {
        assert_eq!(
            asr_prompt("auto"),
            "Transcribe the following speech segment in its original language."
        );
    }

    #[test]
    fn asr_prompt_unknown_code_uses_original_language() {
        assert_eq!(asr_prompt("xx"), asr_prompt("auto"));
    }
}
