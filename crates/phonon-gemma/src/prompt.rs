//! ASR prompts for Gemma (Google's wording).

use crate::langs::{language, AUTO};

/// `Transcribe the following speech segment in {Language} into {Language} text.`, or the
/// language's own `asr_prompt` when it has one; `auto` and any unknown code use the
/// original-language form.
pub fn asr_prompt(code: &str) -> String {
    match language(code).filter(|l| l.code != AUTO) {
        Some(l) => match l.asr_prompt {
            Some(own) => own.to_string(),
            None => format!(
                "Transcribe the following speech segment in {0} into {0} text.",
                l.prompt_name
            ),
        },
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
    fn asr_prompt_uses_the_languages_own_prompt_when_there_is_one() {
        // zh: the instruction in Simplified Chinese (the English template named the script and
        // still came back mostly in Traditional characters)
        assert_eq!(
            asr_prompt("zh"),
            "请将以下语音转写为简体中文文本。仅输出转写内容。"
        );
        let with_own: Vec<_> = crate::langs::languages()
            .iter()
            .filter(|l| l.asr_prompt.is_some())
            .map(|l| l.code)
            .collect();
        assert_eq!(with_own, ["zh"]);
    }

    #[test]
    fn asr_prompt_uses_the_prompt_name_when_there_is_one() {
        assert_eq!(
            crate::langs::language("zh").unwrap().prompt_name,
            "Simplified Chinese"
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
