//! Output guards for Gemma clip answers: catches loops, wrong-script output, runaway length
//! and stray letters from unrelated scripts. The engine retries once on a failed verdict.

use crate::langs::Script;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    pub text: String,
    pub ok: bool,
    pub reason: Option<Reason>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    Loop,
    WrongScript,
    OverCap,
    Empty,
}

/// Tokens allowed per second of audio before an answer counts as runaway.
const TOKENS_PER_SECOND: f32 = 12.0;
/// A 1..=MAX_RUN_WORDS word run seen this many times back to back is a loop.
const MAX_RUN_WORDS: usize = 6;
const MIN_REPEATS: usize = 4;
/// Longest unit of a whitespace-free loop, in characters.
const MAX_RUN_CHARS: usize = 12;
/// Consecutive counting numbers (1, 2, 3, ...) of this length are a counting loop.
const MIN_COUNTING_RUN: usize = 5;
/// Share of letters that must be in the expected script.
const MIN_SCRIPT_SHARE: f32 = 0.5;

/// Check one clip answer. `text` in the verdict is cleaned (loop cut, stray letters removed);
/// `ok` is false for `Loop`, `WrongScript`, `OverCap` and `Empty`.
pub fn check(text: &str, script: Script, clip_seconds: f32) -> Verdict {
    let text = text.trim();
    if text.is_empty() {
        return Verdict {
            text: String::new(),
            ok: false,
            reason: Some(Reason::Empty),
        };
    }

    let (text, looped) = match cut_loop(text) {
        Some(cut) => (cut, true),
        None => (text, false),
    };

    let wrong_script = script != Script::Latin && script_share(text, script) < MIN_SCRIPT_SHARE;
    let cleaned = if wrong_script || script == Script::Latin {
        text.to_string()
    } else {
        strip_foreign(text, script)
    };

    let reason = if looped {
        Some(Reason::Loop)
    } else if wrong_script {
        Some(Reason::WrongScript)
    } else if approx_tokens(text) > clip_seconds * TOKENS_PER_SECOND {
        Some(Reason::OverCap)
    } else {
        None
    };
    Verdict {
        text: cleaned,
        ok: reason.is_none(),
        reason,
    }
}

/// Whitespace words plus chars/3, except scripts that tokenise near one token per character
/// (Han, Kana, Hangul: 1 each; Thai: 1/2 each, its marks and vowels share tokens).
fn approx_tokens(text: &str) -> f32 {
    let (mut dense, mut thai, mut other) = (0usize, 0usize, 0usize);
    for c in text.chars() {
        match block(c) {
            Some(Block::Of(Script::Han | Script::Kana | Script::Hangul)) => dense += 1,
            Some(Block::Of(Script::Thai)) => thai += 1,
            _ => other += 1,
        }
    }
    text.split_whitespace().count() as f32 + dense as f32 + thai as f32 / 2.0 + other as f32 / 3.0
}

/// If the text loops, the text cut at the first repeat; else `None`.
fn cut_loop(text: &str) -> Option<&str> {
    let words: Vec<(usize, usize, String)> = {
        let base = text.as_ptr() as usize;
        text.split_whitespace()
            .map(|w| {
                let start = w.as_ptr() as usize - base;
                let key = w
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase();
                (start, start + w.len(), key)
            })
            .collect()
    };

    let repeat = (0..words.len()).find_map(|i| {
        (1..=MAX_RUN_WORDS).find_map(|n| {
            if i + n > words.len() {
                return None;
            }
            let mut repeats = 1;
            let mut j = i + n;
            while j + n <= words.len() && (0..n).all(|k| words[j + k].2 == words[i + k].2) {
                repeats += 1;
                j += n;
            }
            // Keep the first occurrence of the run, drop the rest.
            (repeats >= MIN_REPEATS).then(|| words[i + n - 1].1)
        })
    });

    let counting = (0..words.len()).find_map(|i| {
        let mut len = 1;
        let mut prev: u64 = words[i].2.parse().ok()?;
        while let Some(next) = words.get(i + len).and_then(|w| w.2.parse::<u64>().ok()) {
            if prev.checked_add(1) != Some(next) {
                break;
            }
            prev = next;
            len += 1;
        }
        // Drop the whole run.
        (len >= MIN_COUNTING_RUN).then(|| words[i].0)
    });

    let cut = [repeat, counting, cut_char_loop(text)]
        .into_iter()
        .flatten()
        .min()?;
    Some(text[..cut].trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, ',' | ';' | '，' | '、' | '；')
    }))
}

/// Scripts written without spaces, where a loop is one whitespace word.
fn is_unspaced_letter(c: char) -> bool {
    matches!(
        block(c),
        Some(Block::Of(Script::Han | Script::Kana | Script::Thai))
    )
}

/// Byte offset to cut at for the earliest run of a 1..=MAX_RUN_CHARS char unit, made of
/// unspaced-script letters and punctuation, repeated MIN_REPEATS or more times back to back.
/// Keeps the first occurrence of the unit. The search is bounded: each start tries at most
/// MAX_RUN_CHARS unit lengths and stops at the first mismatch.
fn cut_char_loop(text: &str) -> Option<usize> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let letter: Vec<bool> = chars.iter().map(|&(_, c)| is_unspaced_letter(c)).collect();
    for i in 0..chars.len() {
        if !letter[i] {
            continue;
        }
        for p in 1..=MAX_RUN_CHARS {
            let need = p * (MIN_REPEATS - 1);
            if i + p + need > chars.len() {
                break;
            }
            let unit = i..i + p;
            let unit_ok = chars[unit.clone()]
                .iter()
                .zip(&letter[unit])
                .all(|(&(_, c), &l)| l || !c.is_alphanumeric());
            if unit_ok && (i..i + need).all(|j| chars[j].1 == chars[j + p].1) {
                return Some(chars.get(i + p).map_or(text.len(), |&(b, _)| b));
            }
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Block {
    Latin,
    Myanmar,
    Of(Script),
}

/// Unicode block of a character, `None` for digits, punctuation, whitespace and symbols.
fn block(c: char) -> Option<Block> {
    use Block::*;
    let u = c as u32;
    let r = |lo: u32, hi: u32| (lo..=hi).contains(&u);
    if c.is_ascii() {
        return c.is_ascii_alphabetic().then_some(Latin);
    }
    // Danda and double danda are the full stop of Bengali, Gurmukhi, Gujarati and others;
    // Devanagari digits and Vedic marks are Common/Inherited. None of them pick a script.
    if r(0x0964, 0x096F) || r(0x0951, 0x0954) {
        return None;
    }
    Some(
        if r(0x00C0, 0x024F) && u != 0xD7 && u != 0xF7 || r(0x1E00, 0x1EFF) {
            Latin
        } else if r(0x0370, 0x03FF) || r(0x1F00, 0x1FFF) {
            Of(Script::Greek)
        } else if r(0x0400, 0x052F) || r(0x1C80, 0x1C8F) || r(0x2DE0, 0x2DFF) || r(0xA640, 0xA69F) {
            Of(Script::Cyrillic)
        } else if r(0x0590, 0x05FF) || r(0xFB1D, 0xFB4F) {
            Of(Script::Hebrew)
        } else if r(0x0600, 0x06FF)
            || r(0x0750, 0x077F)
            || r(0x08A0, 0x08FF)
            || r(0xFB50, 0xFDFF)
            || r(0xFE70, 0xFEFF)
        {
            Of(Script::Arabic)
        } else if r(0x0900, 0x097F) || r(0xA8E0, 0xA8FF) {
            Of(Script::Devanagari)
        } else if r(0x0980, 0x09FF) {
            Of(Script::Bengali)
        } else if r(0x0A00, 0x0A7F) {
            Of(Script::Gurmukhi)
        } else if r(0x0A80, 0x0AFF) {
            Of(Script::Gujarati)
        } else if r(0x0B80, 0x0BFF) {
            Of(Script::Tamil)
        } else if r(0x0C00, 0x0C7F) {
            Of(Script::Telugu)
        } else if r(0x0C80, 0x0CFF) {
            Of(Script::Kannada)
        } else if r(0x0D00, 0x0D7F) {
            Of(Script::Malayalam)
        } else if r(0x0E00, 0x0E7F) {
            Of(Script::Thai)
        } else if r(0x1000, 0x109F) || r(0xAA60, 0xAA7F) {
            Myanmar
        } else if r(0x1100, 0x11FF) || r(0x3130, 0x318F) || r(0xA960, 0xA97F) || r(0xAC00, 0xD7FF) {
            Of(Script::Hangul)
        } else if r(0x3040, 0x30FF) || r(0x31F0, 0x31FF) || r(0xFF66, 0xFF9F) {
            Of(Script::Kana)
        } else if r(0x3400, 0x4DBF) || r(0x4E00, 0x9FFF) || r(0xF900, 0xFAFF) || r(0x20000, 0x2FA1F)
        {
            Of(Script::Han)
        } else {
            return None;
        },
    )
}

/// Whether a block is at home in `script`: Latin always is, and Japanese uses kanji.
fn belongs(b: Block, script: Script) -> bool {
    match b {
        Block::Latin => true,
        Block::Myanmar => false,
        Block::Of(s) => s == script || (script == Script::Kana && s == Script::Han),
    }
}

/// Share of the letters that are in `script` itself (Latin letters count against it).
fn script_share(text: &str, script: Script) -> f32 {
    let (mut total, mut own) = (0usize, 0usize);
    for b in text.chars().filter_map(block) {
        total += 1;
        if b != Block::Latin && belongs(b, script) {
            own += 1;
        }
    }
    if total == 0 {
        1.0
    } else {
        own as f32 / total as f32
    }
}

/// Remove letters from scripts that are neither `script` nor Latin, then tidy spacing.
fn strip_foreign(text: &str, script: Script) -> String {
    let mut removed = false;
    let kept: String = text
        .chars()
        .filter(|&c| {
            let keep = block(c).is_none_or(|b| belongs(b, script));
            removed |= !keep;
            keep
        })
        .collect();
    if removed {
        kept.split_whitespace().collect::<Vec<_>>().join(" ")
    } else {
        kept
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BENGALI: &str = "আমি আজকে মিটিংয়ে বাংলায় কথা বলছি এবং সবাই বুঝতে পারছে";

    fn vaya() -> String {
        vec!["Vaya,"; 60].join(" ")
    }

    #[test]
    fn vaya_loop_is_cut_and_flagged() {
        let input = format!("Hola a todos. {}", vaya());
        let v = check(&input, Script::Latin, 10.0);
        assert!(!v.ok);
        assert_eq!(v.reason, Some(Reason::Loop));
        assert_eq!(v.text, "Hola a todos. Vaya");
    }

    #[test]
    fn numbered_list_loop_is_flagged() {
        let input = (1..=136)
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let v = check(&input, Script::Latin, 10.0);
        assert!(!v.ok);
        assert_eq!(v.reason, Some(Reason::Loop));
        assert_eq!(v.text, "");
    }

    #[test]
    fn numbered_list_after_text_cuts_before_the_run() {
        let input = format!(
            "Okay so here we go. {}",
            (1..=40)
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let v = check(&input, Script::Latin, 60.0);
        assert_eq!(v.reason, Some(Reason::Loop));
        assert_eq!(v.text, "Okay so here we go.");
    }

    #[test]
    fn huge_numbers_do_not_overflow() {
        let v = check(
            "18446744073709551615 18446744073709551615 18446744073709551616 x",
            Script::Latin,
            10.0,
        );
        assert!(v.ok);
        let v = check(
            "18446744073709551615 18446744073709551616",
            Script::Latin,
            10.0,
        );
        assert!(v.ok);
    }

    #[test]
    fn anupam_loop_is_flagged() {
        let input = format!("{} {}", "ধন্যবাদ", vec!["Anupam,"; 40].join(" "));
        let v = check(&input, Script::Bengali, 10.0);
        assert!(!v.ok);
        assert_eq!(v.reason, Some(Reason::Loop));
        assert!(v.text.matches("Anupam").count() <= 1);
    }

    #[test]
    fn multi_word_loop_is_flagged() {
        let v = check(
            "so we agreed so we agreed so we agreed so we agreed",
            Script::Latin,
            10.0,
        );
        assert_eq!(v.reason, Some(Reason::Loop));
        assert_eq!(v.text, "so we agreed");
    }

    #[test]
    fn three_repeats_are_not_a_loop() {
        let v = check("no no no way", Script::Latin, 10.0);
        assert!(v.ok);
        assert_eq!(v.text, "no no no way");
    }

    #[test]
    fn english_answer_for_bengali_is_wrong_script() {
        let v = check(
            "the main profitter mother when six a cut down",
            Script::Bengali,
            10.0,
        );
        assert!(!v.ok);
        assert_eq!(v.reason, Some(Reason::WrongScript));
    }

    #[test]
    fn stray_ideograph_removed_from_bengali() {
        let input = "আমি আজকে 但是 মিটিংয়ে বাংলায় কথা বলছি";
        let v = check(input, Script::Bengali, 10.0);
        assert!(v.ok);
        assert_eq!(v.reason, None);
        assert!(!v.text.contains('但') && !v.text.contains('是'));
        assert_eq!(v.text, "আমি আজকে মিটিংয়ে বাংলায় কথা বলছি");
    }

    #[test]
    fn stray_myanmar_and_hangul_removed_from_bengali() {
        let input = "আমি আজকে မြန်မာ মিটিংয়ে 한국어 বাংলায় কথা বলছি";
        let v = check(input, Script::Bengali, 10.0);
        assert!(v.ok);
        assert_eq!(v.text, "আমি আজকে মিটিংয়ে বাংলায় কথা বলছি");
    }

    #[test]
    fn bengali_text_passes() {
        let v = check(BENGALI, Script::Bengali, 10.0);
        assert!(v.ok);
        assert_eq!(v.reason, None);
        assert_eq!(v.text, BENGALI);
    }

    #[test]
    fn english_words_inside_bengali_are_kept() {
        let input = "আমি আজকে meeting এ বাংলায় কথা বলছি এবং সবাই বুঝতে পারছে";
        let v = check(input, Script::Bengali, 10.0);
        assert!(v.ok);
        assert_eq!(v.text, input);
    }

    #[test]
    fn arabic_and_hebrew_pass_their_scripts() {
        let ar = check("مرحبا بكم في الاجتماع اليوم", Script::Arabic, 10.0);
        assert!(ar.ok);
        let he = check("שלום וברוכים הבאים לפגישה היום", Script::Hebrew, 10.0);
        assert!(he.ok);
        let wrong = check("שלום וברוכים הבאים לפגישה היום", Script::Arabic, 10.0);
        assert_eq!(wrong.reason, Some(Reason::WrongScript));
    }

    #[test]
    fn chinese_text_without_spaces_passes_han() {
        let input = "今天的会议我们讨论产品发布计划";
        let v = check(input, Script::Han, 10.0);
        assert!(v.ok);
        assert_eq!(v.text, input);
    }

    #[test]
    fn japanese_keeps_kanji_and_kana() {
        let input = "今日の会議で製品の発表について話します";
        let v = check(input, Script::Kana, 10.0);
        assert!(v.ok);
        assert_eq!(v.text, input);
    }

    #[test]
    fn latin_language_skips_script_rule() {
        let v = check(
            "Hola a todos, bienvenidos a la reunión de hoy.",
            Script::Latin,
            10.0,
        );
        assert!(v.ok);
        assert_eq!(v.reason, None);
    }

    #[test]
    fn latin_script_never_rejects_or_strips_other_scripts() {
        let v = check(BENGALI, Script::Latin, 10.0);
        assert!(v.ok);
        assert_eq!(v.text, BENGALI);
    }

    #[test]
    fn over_cap_is_flagged() {
        let input = vec!["word"; 30]
            .iter()
            .enumerate()
            .map(|(i, w)| format!("{w}{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let v = check(&input, Script::Latin, 1.0);
        assert!(!v.ok);
        assert_eq!(v.reason, Some(Reason::OverCap));
        let v = check(&input, Script::Latin, 30.0);
        assert!(v.ok);
    }

    #[test]
    fn empty_is_empty() {
        for input in ["", "   \n "] {
            let v = check(input, Script::Bengali, 10.0);
            assert!(!v.ok);
            assert_eq!(v.reason, Some(Reason::Empty));
            assert_eq!(v.text, "");
        }
    }

    #[test]
    fn danda_survives_in_indic_scripts() {
        for (text, script) in [
            ("আমি আজকে বাংলায় কথা বলছি।", Script::Bengali),
            ("আমি আজকে বাংলায় কথা বলছি। ধন্যবাদ॥", Script::Bengali),
            ("ਮੈਂ ਅੱਜ ਮੀਟਿੰਗ ਵਿੱਚ ਪੰਜਾਬੀ ਬੋਲ ਰਿਹਾ ਹਾਂ।", Script::Gurmukhi),
            ("હું આજે મીટિંગમાં ગુજરાતીમાં બોલું છું।", Script::Gujarati),
            ("मैं आज बैठक में हिंदी बोल रहा हूँ।", Script::Devanagari),
        ] {
            assert_eq!(script_share(text, script), 1.0, "{text}");
            let v = check(text, script, 10.0);
            assert!(v.ok, "{text}");
            assert_eq!(v.text, text);
        }
    }

    #[test]
    fn danda_does_not_rescue_or_sink_the_share() {
        // A lone danda must not count as Devanagari letters against a Bengali sentence.
        let v = check("আমি আসব। ।। ॥ ", Script::Bengali, 10.0);
        assert!(v.ok);
    }

    #[test]
    fn digits_and_punctuation_survive_a_strip() {
        let input = "আমি 2024 সালে ०१२ টাকা, ৫% দিলাম! (মিটিং) 但是 ok?";
        let v = check(input, Script::Bengali, 10.0);
        assert!(v.ok);
        assert_eq!(v.text, "আমি 2024 সালে ०१२ টাকা, ৫% দিলাম! (মিটিং) ok?");
    }

    #[test]
    fn chinese_loop_is_cut_and_flagged() {
        let input = format!("好的，{}", "谢谢".repeat(30));
        let v = check(&input, Script::Han, 10.0);
        assert!(!v.ok);
        assert_eq!(v.reason, Some(Reason::Loop));
        // The repeated unit is the single character 谢; both of its spellings are one loop.
        assert_eq!(v.text, "好的，谢");
    }

    #[test]
    fn japanese_loop_is_cut_and_flagged() {
        let input = "ありがとう".repeat(30);
        let v = check(&input, Script::Kana, 10.0);
        assert!(!v.ok);
        assert_eq!(v.reason, Some(Reason::Loop));
        assert_eq!(v.text, "ありがとう");
    }

    #[test]
    fn thai_loop_is_cut_and_flagged() {
        let input = format!("สวัสดีครับ {}", "ขอบคุณ".repeat(30));
        let v = check(&input, Script::Thai, 10.0);
        assert!(!v.ok);
        assert_eq!(v.reason, Some(Reason::Loop));
        assert_eq!(v.text, "สวัสดีครับ ขอบคุณ");
    }

    #[test]
    fn unspaced_loop_with_punctuation_unit_is_flagged() {
        let input = "谢谢，".repeat(12);
        let v = check(&input, Script::Han, 10.0);
        assert_eq!(v.reason, Some(Reason::Loop));
        assert_eq!(v.text, "谢谢");
    }

    #[test]
    fn unspaced_runaway_without_a_repeat_is_over_cap() {
        // 200 distinct-ish Han chars in 10s: 1 token each blows the 120 cap.
        let input: String = (0..200u32)
            .map(|n| char::from_u32(0x4E00 + n * 7).unwrap())
            .collect();
        let v = check(&input, Script::Han, 10.0);
        assert_eq!(v.reason, Some(Reason::OverCap));
    }

    #[test]
    fn normal_cjk_and_thai_sentences_pass() {
        let zh = "今天的会议我们讨论了产品发布计划，大家都同意下周开始测试，谢谢大家。";
        let ja = "今日の会議ではAIのroadmapについて話し、来週からテストを始めます。ありがとうございます。";
        let th = "สวัสดีครับ ยินดีต้อนรับสู่การประชุมวันนี้ เราจะคุยกันเรื่องแผนผลิตภัณฑ์ใหม่";
        for (text, script) in [(zh, Script::Han), (ja, Script::Kana), (th, Script::Thai)] {
            let v = check(text, script, 10.0);
            assert!(v.ok, "{text}: {:?}", v.reason);
            assert_eq!(v.text, text);
        }
    }

    #[test]
    fn diacritics_survive_in_arabic_and_hebrew() {
        let ar = "مَرْحَبًا بِكُمْ فِي الِاجْتِمَاعِ اليَوْمَ";
        let he = "שָׁלוֹם וּבְרוּכִים הַבָּאִים לַפְּגִישָׁה הַיּוֹם";
        for (text, script) in [(ar, Script::Arabic), (he, Script::Hebrew)] {
            let v = check(text, script, 10.0);
            assert!(v.ok);
            assert_eq!(v.text, text);
        }
    }

    #[test]
    fn long_unspaced_text_is_fast() {
        let input: String = (0..4000u32)
            .map(|n| char::from_u32(0x4E00 + n % 2000).unwrap())
            .collect();
        let t = std::time::Instant::now();
        let _ = check(&input, Script::Han, 600.0);
        assert!(t.elapsed().as_secs() < 2);
    }
}
