//! Sentence splitter for Gemma clip answers. Gemma gives no word times, so each clip's
//! sentences share the clip's time range in proportion to their character counts.

#[derive(Debug, Clone, PartialEq)]
pub struct TimedSentence {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Split `text` after each sentence-ending mark (a run of marks stays together; a `.`
/// between two digits, as in `3.5`, is not a mark) and share `clip_start_s..clip_end_s`
/// across the sentences by character count. No empty sentences; times never go backwards;
/// the last `end` is exactly `clip_end_s`.
pub fn split(text: &str, clip_start_s: f64, clip_end_s: f64) -> Vec<TimedSentence> {
    let chars: Vec<char> = text.chars().collect();
    let mut raw: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        current.push(c);
        i += 1;
        if !is_mark(c) {
            continue;
        }
        let in_number = c == '.'
            && i >= 2
            && chars[i - 2].is_ascii_digit()
            && chars.get(i).is_some_and(|n| n.is_ascii_digit());
        if in_number {
            continue;
        }
        while i < chars.len() && is_mark(chars[i]) {
            current.push(chars[i]);
            i += 1;
        }
        raw.push(std::mem::take(&mut current));
    }
    raw.push(current);

    let pieces: Vec<&str> = raw
        .iter()
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    let total: usize = pieces.iter().map(|p| p.chars().count()).sum();
    if total == 0 {
        return Vec::new();
    }

    let duration = clip_end_s - clip_start_s;
    let last = pieces.len() - 1;
    let mut seen = 0usize;
    let mut start = clip_start_s;
    let mut out = Vec::with_capacity(pieces.len());
    for (idx, piece) in pieces.iter().enumerate() {
        seen += piece.chars().count();
        let end = if idx == last {
            clip_end_s
        } else {
            clip_start_s + duration * (seen as f64 / total as f64)
        };
        out.push(TimedSentence {
            start,
            end,
            text: (*piece).to_string(),
        });
        start = end;
    }
    out
}

/// Marks that end a sentence. They stay on the sentence they end.
fn is_mark(c: char) -> bool {
    matches!(
        c,
        '।' | '॥' | '.' | '?' | '!' | '。' | '？' | '！' | '؟' | '۔'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(v: &[TimedSentence]) -> Vec<&str> {
        v.iter().map(|s| s.text.as_str()).collect()
    }

    #[test]
    fn bengali_danda_splits() {
        let s = split("আমি ভালো আছি। তুমি কেমন আছো? ঠিক আছে॥", 0.0, 10.0);
        assert_eq!(texts(&s), vec!["আমি ভালো আছি।", "তুমি কেমন আছো?", "ঠিক আছে॥"]);
    }

    #[test]
    fn arabic_question_mark_splits() {
        let s = split("كيف حالك؟ أنا بخير.", 2.0, 6.0);
        assert_eq!(texts(&s), vec!["كيف حالك؟", "أنا بخير."]);
    }

    #[test]
    fn chinese_full_stop_splits_without_spaces() {
        let s = split("你好。今天天气很好！你呢？", 0.0, 6.0);
        assert_eq!(texts(&s), vec!["你好。", "今天天气很好！", "你呢？"]);
        // 3 + 7 + 3 chars of 13 -> char counts, not bytes
        assert!((s[0].end - 6.0 * 3.0 / 13.0).abs() < 1e-9);
    }

    #[test]
    fn no_punctuation_is_one_sentence_with_clip_times() {
        let s = split("hello there friend", 1.5, 4.5);
        assert_eq!(s.len(), 1);
        assert_eq!((s[0].start, s[0].end), (1.5, 4.5));
        assert_eq!(s[0].text, "hello there friend");
    }

    #[test]
    fn times_cover_the_clip_and_never_go_backwards() {
        let s = split("One. Two two! Three three three? Four", 3.0, 11.7);
        assert_eq!(s.first().unwrap().start, 3.0);
        assert_eq!(s.last().unwrap().end, 11.7);
        for w in s.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }
        for x in &s {
            assert!(x.end >= x.start);
        }
    }

    #[test]
    fn trailing_whitespace_and_empty_pieces_are_dropped() {
        let s = split("  Hi.   \n  ", 0.0, 2.0);
        assert_eq!(texts(&s), vec!["Hi."]);
        assert!(split("   ", 0.0, 2.0).is_empty());
        assert!(split("", 0.0, 2.0).is_empty());
    }

    #[test]
    fn decimal_point_inside_a_number_does_not_split() {
        let s = split("It costs 3.5 dollars. Meet at 10.30 sharp.", 0.0, 4.0);
        assert_eq!(
            texts(&s),
            vec!["It costs 3.5 dollars.", "Meet at 10.30 sharp."]
        );
    }

    #[test]
    fn urdu_full_stop_splits() {
        let s = split("میں ٹھیک ہوں۔ آپ کیسے ہیں؟", 0.0, 8.0);
        assert_eq!(texts(&s), vec!["میں ٹھیک ہوں۔", "آپ کیسے ہیں؟"]);
        assert_eq!(s[0].start, 0.0);
        assert_eq!(s[0].end, s[1].start);
        assert!(s[0].end > 0.0 && s[0].end < 8.0);
        assert_eq!(s[1].end, 8.0);
    }

    #[test]
    fn run_of_marks_stays_with_its_sentence() {
        let s = split("Really?! Wait... Yes.", 0.0, 3.0);
        assert_eq!(texts(&s), vec!["Really?!", "Wait...", "Yes."]);
    }
}
