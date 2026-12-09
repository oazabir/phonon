import Foundation

// The checks on a Gemma cleanup answer (spec section 8): the English checks' structure (labels
// in order, no line lost, "Speaker N: words") with units that work in every script. The
// English checks (MeetingCleanupValidator) count a-z words only, so a Bengali or Chinese
// line has no words at all for them; these count words in any script for languages written
// with spaces, and character bigrams for Chinese, Japanese and Thai, written without them.

/// Content recall and the units it counts.
enum CleanupRecall {
    enum Units: Equatable {
        /// Runs of letters, marks and digits between spaces and punctuation.
        case words
        /// Adjacent pairs of characters (grapheme clusters) inside each such run; a run of one
        /// character is itself.
        case bigrams
    }

    /// Languages written without spaces between words. The language table has no script
    /// column, so this goes by code.
    static let bigramLanguages: Set<String> = ["zh", "ja", "th"]

    /// By code; "auto" (or an unknown code) by the text: bigrams when most of its letters are
    /// Han, kana or Thai.
    static func units(for language: String, text: String) -> Units {
        if bigramLanguages.contains(language) { return .bigrams }
        if MeetingLanguages.language(language) != nil, language != MeetingLanguages.auto { return .words }
        var spaceless = 0
        var letters = 0
        for scalar in text.unicodeScalars where scalar.properties.isAlphabetic {
            letters += 1
            switch scalar.value {
            case 0x3040...0x30FF, 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF, 0x0E00...0x0E7F, 0x20000...0x2FFFF:
                spaceless += 1
            default: break
            }
        }
        return letters > 0 && 2 * spaceless > letters ? .bigrams : .words
    }

    /// Hesitations and backchannels, per script, that a line may consist of and still be
    /// dropped and that do not count as content (the English list of obj_meet.py included: people
    /// code-switch). Kept short: a word here is one the checker lets the model delete.
    static let fillerWords: Set<String> = Set(
        MeetingCleanupValidator.fillers.union([
            // Bengali
            "উম", "উমম", "আ", "আহ", "এ", "এহ", "হুম", "মানে", "হ্যাঁ", "আচ্ছা", "ওকে",
            // Hindi
            "उम", "अं", "हम्म", "मतलब", "हाँ", "हां", "अच्छा",
            // Arabic (after normalize: hamza seats folded to bare alef)
            "امم", "اممم", "مم", "اه", "ااه", "هممم", "يعني", "طيب", "نعم", "ايوه", "اوكي",
            // Hebrew
            "אממ", "אה", "אהה", "כאילו", "כן", "אוקיי",
            // Latin-script languages
            "ähm", "äh", "euh", "pues", "bueno", "vale", "sí", "tipo", "né",
        ]).map(normalize))

    /// Interjections taken out of Chinese, Japanese and Thai text before its bigrams are counted,
    /// longest first. Only sounds that are never part of a content word.
    static let fillerRuns: [String] = ([
        "えーと", "ええと", "えっと", "うーん", "あのー", "えー", "あー",
        "เอ่อ", "อืม", "อ่า", "เออ",
        "嗯", "呃", "啊", "哦", "额", "唔", "噢", "诶", "欸",
    ] as [String]).map(normalize)

    /// Whole lines that hold nothing but a backchannel in those languages ("好的。" for "okay.").
    static let fillerLines: Set<String> = Set(([
        "好", "好的", "对", "对对", "是的", "嗯嗯", "好吧", "行",
        "はい", "うん", "そうですね", "ええ",
        "ครับ", "ค่ะ", "คะ",
    ] as [String]).map(normalize))

    /// NFC, lower case, Arabic harakat, Hebrew points, tatweel and zero-width joiners out, and
    /// Arabic hamza seats and alef maqsura folded (أ إ آ ٱ to ا, ى to ي): a model that adds the
    /// vowel marks or fixes a hamza has not changed a word.
    static func normalize(_ text: String) -> String {
        var out = String.UnicodeScalarView()
        for scalar in text.precomposedStringWithCanonicalMapping.lowercased().unicodeScalars {
            switch scalar.value {
            case 0x064B...0x065F, 0x0670, 0x0640, 0x200C, 0x200D: continue
            case 0x0591...0x05C7 where scalar.properties.generalCategory == .nonspacingMark: continue
            case 0x0623, 0x0625, 0x0622, 0x0671: out.append("\u{0627}")
            case 0x0649: out.append("\u{064A}")
            default: out.append(scalar)
            }
        }
        return String(out)
    }

    static func isContent(_ character: Character) -> Bool {
        character.unicodeScalars.contains { $0.properties.isAlphabetic || $0.properties.numericType != nil }
            || character == "'" || character == "\u{2019}"
    }

    /// The runs of content characters, split at spaces and punctuation.
    private static func runs(_ text: String) -> [[Character]] {
        var out: [[Character]] = []
        var current: [Character] = []
        for character in normalize(text) {
            if isContent(character) {
                current.append(character)
            } else if !current.isEmpty {
                out.append(current)
                current = []
            }
        }
        if !current.isEmpty { out.append(current) }
        return out
    }

    static func units(_ text: String, units kind: Units) -> [String] {
        switch kind {
        case .words:
            return runs(text).map { String($0).trimmingCharacters(in: CharacterSet(charactersIn: "'\u{2019}")) }
                .filter { !$0.isEmpty }
        case .bigrams:
            return runs(text).flatMap { run -> [String] in
                guard run.count > 1 else { return [String(run)] }
                return (1..<run.count).map { String(run[$0 - 1]) + String(run[$0]) }
            }
        }
    }

    static func units(_ text: String, language: String) -> [String] {
        units(text, units: units(for: language, text: text))
    }

    /// The units that are content: fillers left out.
    static func contentUnits(_ text: String, units kind: Units) -> [String] {
        switch kind {
        case .words: return units(text, units: kind).filter { !fillerWords.contains($0) }
        case .bigrams: return units(withoutFillerRuns(text, separator: " "), units: kind)
        }
    }

    /// The text with every interjection taken out, leaving `separator` in its place.
    static func withoutFillerRuns(_ text: String, separator: String) -> String {
        var out = normalize(text)
        for run in fillerRuns { out = out.replacingOccurrences(of: run, with: separator) }
        return out
    }

    /// Whether a line holds only fillers (it may then be dropped).
    static func fillerOnly(_ text: String, units kind: Units) -> Bool {
        switch kind {
        case .words:
            return units(text, units: kind).allSatisfy { fillerWords.contains($0) }
        case .bigrams:
            let rest = runs(withoutFillerRuns(text, separator: " ")).map { String($0) }
            return rest.isEmpty || (rest.count == 1 && fillerLines.contains(rest[0]))
                || rest.allSatisfy { fillerLines.contains($0) || fillerWords.contains($0) }
        }
    }

    /// The share of `source` (a multiset) found in `output`.
    static func recall(of source: [String], in output: [String]) -> Double {
        MeetingCleanupValidator.recall(of: source, in: output)
    }

    /// Of the raw text's content units (fillers left out), the share the cleaned text kept:
    /// words for space-separated scripts, character bigrams for Chinese, Japanese and Thai. 1 for
    /// a raw text with no content.
    static func recall(raw: String, cleaned: String, language: String) -> Double {
        let kind = units(for: language, text: raw)
        return recall(of: contentUnits(raw, units: kind), in: units(cleaned, units: kind))
    }

    /// Multiset count of units.
    static func counts(_ units: [String]) -> [String: Int] {
        var out: [String: Int] = [:]
        for unit in units { out[unit, default: 0] += 1 }
        return out
    }
}

/// The Gemma checker's limits, set on the three synthetic fixtures
/// (fixtures/meeting_cleanup_gemma_cases.json: Bengali, Arabic, Chinese) and their bad answers,
/// not copied from the English ones. Units are words, or bigrams for Chinese, Japanese and Thai.
/// Measured (GemmaCleanupValidator.measure), hand cleanups: chunk recall 0.883 bn / 0.886 ar /
/// 0.841 zh, lowest long-line recall 0.786 / 0.917 / 0.727, new units 1.82 / 0.00 / 5.13 per
/// 100, length 0.833 / 0.820 / 0.857 of the input. A rejected answer is asked again as two
/// halves and a half that still fails keeps its raw lines, so a false rejection costs a
/// cleanup, never words; the limits lean strict. Not yet measured on real Gemma answers.
struct GemmaCleanupLimits {
    /// Rejects translations (recall 0.000 in all three fixtures), a dropped speaker line that got
    /// past the structure check (0.614-0.700) and the Chinese line cut short (0.682); the
    /// lowest hand cleanup is 0.841 (false starts cost recall, as in English, where the bar is
    /// 0.85 for a model measured on 190 chunks: lower here, unmeasured on Gemma's answers).
    static let minChunkRecall = 0.75
    /// A long line, in words (the English 12) ...
    static let longLineWords = 12
    /// ... or in bigrams: 12 Chinese words are about 20 characters.
    static let longLineBigrams = 20
    /// Rejects the Bengali line cut to its first sentence (4 of its 14 content words kept, 0.29)
    /// while the chunk's recall still passes (0.767); the lowest hand cleanup line is 0.727
    /// (Chinese, two misheard characters fixed). English: 0.5; 0.6 is still under every
    /// fixture line with room to spare.
    static let minLongLineRecall = 0.6
    /// Rejects every invented-content answer: a four-word Arabic clause (8.70 per 100), a Bengali
    /// sentence (12.90), a Chinese sentence (18.68). The most a hand cleanup adds is 5.13
    /// (Chinese: a fixed character makes two new bigrams). English allows 10 (its model's most
    /// was 5.7), which would let the Arabic invention through.
    static let maxNewWordsPer100 = 7.0
    /// A cleaned word this close to a raw word the answer dropped is a correction, not an added
    /// word (words only; bigram scripts keep the bigram count). Real Gemma, 2026-11-23: a Bengali chunk had 13 new
    /// words in 158, 9 of them within 2 edits of a raw word (misrecognitions fixed), and was
    /// rejected at 10.19 per 100.
    static let correctionMaxEdits = 2
    static let correctionMinScalars = 3
    /// A cleanup removes words, so it is never longer than the input (hand cleanups 0.82-0.86,
    /// the invented answers 0.92-1.00); 1.3 leaves room for words split apart (a Bengali
    /// compound, an Arabic clitic) and rejects a line said twice (the test's 1.9). English:
    /// 2.2, which also had to allow the adapter's TL;DR line.
    static let maxLengthRatio = 1.3
}

/// The checks on a Gemma answer, before anything of it is used.
enum GemmaCleanupValidator {
    static func check(_ chunk: CleanupChunk, output: String, language: String) -> CleanupOutcome {
        guard let answer = MeetingCleanupValidator.parse(output) else { return .rejected("unlabelled line") }
        let input = chunk.lines
        let rawText = input.map(\.text).joined(separator: "\n")
        let kind = CleanupRecall.units(for: language, text: rawText)
        let filler: (String) -> Bool = { CleanupRecall.fillerOnly($0, units: kind) }
        let overlap: (String, String) -> Int = { a, b in
            var have = CleanupRecall.counts(CleanupRecall.units(b, units: kind))
            var shared = 0
            for unit in CleanupRecall.units(a, units: kind) where (have[unit] ?? 0) > 0 {
                have[unit]! -= 1
                shared += 1
            }
            return shared
        }
        guard let at = MeetingCleanupValidator.align(input, answer, fillerOnly: filler, overlap: overlap) else {
            return .rejected(MeetingCleanupValidator.structuralReason(input, answer, fillerOnly: filler))
        }
        var cleaned = [String?](repeating: nil, count: input.count)
        for (line, index) in zip(answer, at) where !line.text.isEmpty { cleaned[index] = line.text }
        // A label kept with nothing after it is a dropped line: only a filler line may go.
        for (index, line) in input.enumerated() where cleaned[index] == nil && !filler(line.text) {
            return .rejected("speaker line lost")
        }

        let cleanedText = cleaned.compactMap { $0 }.joined(separator: "\n")
        let inputUnits = CleanupRecall.units(rawText, units: kind)
        let outputUnits = CleanupRecall.units(cleanedText, units: kind)
        // Recall first (the English checks test the length first): a translation is then named
        // for what it lost, not for its length in another script's units.
        let content = CleanupRecall.contentUnits(rawText, units: kind)
        if CleanupRecall.recall(of: content, in: outputUnits) < GemmaCleanupLimits.minChunkRecall {
            return .rejected("content lost")
        }
        if Double(outputUnits.count) > GemmaCleanupLimits.maxLengthRatio * Double(max(1, inputUnits.count)) {
            return .rejected("too long")
        }
        let longLine = kind == .bigrams ? GemmaCleanupLimits.longLineBigrams : GemmaCleanupLimits.longLineWords
        for (index, line) in input.enumerated() {
            let units = CleanupRecall.contentUnits(line.text, units: kind)
            guard units.count >= longLine else { continue }
            if CleanupRecall.recall(of: units, in: CleanupRecall.units(cleaned[index] ?? "", units: kind))
                < GemmaCleanupLimits.minLongLineRecall
            {
                return .rejected("line cut short")
            }
        }
        if newPer100(rawText: rawText, output: outputUnits, units: kind) > GemmaCleanupLimits.maxNewWordsPer100 {
            return .rejected("words added")
        }
        return .cleaned(cleaned)
    }

    /// New units per 100 of the output: more of a unit than the raw text had. For bigrams the
    /// raw text is counted also with its interjections cut out and the rest joined, so the pair
    /// a removed filler leaves behind ("我们嗯今天" -> "们今") is not new.
    ///
    /// For words, an output word that corrects a raw word is not new: a raw word the answer no
    /// longer has (its count in the answer is lower than in the raw text) and that is within
    /// `GemmaCleanupLimits.correctionMaxEdits` edits of it (Levenshtein over Unicode scalars after
    /// NFC; both at least `GemmaCleanupLimits.correctionMinScalars` long). Each missing raw word
    /// stands for one correction. An invented sentence keeps every raw word, so it has nothing to
    /// correct and all its words count.
    static func newPer100(rawText: String, output: [String], units kind: CleanupRecall.Units) -> Double {
        let rawUnits = CleanupRecall.units(rawText, units: kind)
        var have = CleanupRecall.counts(rawUnits)
        if kind == .bigrams {
            let joined = CleanupRecall.counts(
                CleanupRecall.units(CleanupRecall.withoutFillerRuns(rawText, separator: ""), units: kind))
            have.merge(joined) { max($0, $1) }
        }
        let outputCounts = CleanupRecall.counts(output)
        var extras: [(String, Int)] = outputCounts.compactMap { key, count in
            let extra = count - (have[key] ?? 0)
            return extra > 0 ? (key, extra) : nil
        }
        extras.sort { $0.0 < $1.0 }  // the same answer counts the same every time
        var added = extras.reduce(0) { $0 + $1.1 }
        if kind == .words {
            // raw words the answer dropped, one entry per missing occurrence
            var missing: [[Unicode.Scalar]] = CleanupRecall.counts(rawUnits).sorted { $0.key < $1.key }.flatMap {
                key, count in
                Array(repeating: scalars(key), count: max(0, count - (outputCounts[key] ?? 0)))
            }
            for (word, extra) in extras {
                let letters = scalars(word)
                for _ in 0..<extra {
                    guard let at = correctionIndex(letters, in: missing) else { break }
                    missing.remove(at: at)
                    added -= 1
                }
            }
        }
        return 100 * Double(added) / Double(max(1, output.count))
    }

    /// The index of a raw word in `raw` that `word` is a correction of, or nil.
    static func correctionIndex(_ word: [Unicode.Scalar], in raw: [[Unicode.Scalar]]) -> Int? {
        let least = GemmaCleanupLimits.correctionMinScalars
        let most = GemmaCleanupLimits.correctionMaxEdits
        guard word.count >= least else { return nil }
        return raw.firstIndex { candidate in
            candidate.count >= least && abs(candidate.count - word.count) <= most
                && editDistance(word, candidate, atMost: most) <= most
        }
    }

    private static func scalars(_ word: String) -> [Unicode.Scalar] {
        Array(word.precomposedStringWithCanonicalMapping.unicodeScalars)
    }

    /// Levenshtein distance over scalars, stopping early once every path passes `atMost`.
    static func editDistance(_ a: [Unicode.Scalar], _ b: [Unicode.Scalar], atMost: Int = .max) -> Int {
        if a.isEmpty { return b.count }
        if b.isEmpty { return a.count }
        var previous = Array(0...b.count)
        for (i, x) in a.enumerated() {
            var current = [i + 1]
            current.reserveCapacity(b.count + 1)
            for (j, y) in b.enumerated() {
                current.append(min(previous[j + 1] + 1, current[j] + 1, previous[j] + (x == y ? 0 : 1)))
            }
            if current.min()! > atMost { return atMost + 1 }
            previous = current
        }
        return previous[b.count]
    }

    /// The numbers the limits are set from, for one answer (tests and tuning): chunk recall,
    /// lowest long-line recall, new units per 100, length ratio.
    static func measure(_ chunk: CleanupChunk, output: String, language: String)
        -> (recall: Double, longLine: Double?, newPer100: Double, ratio: Double)?
    {
        guard let answer = MeetingCleanupValidator.parse(output) else { return nil }
        let rawText = chunk.lines.map(\.text).joined(separator: "\n")
        let kind = CleanupRecall.units(for: language, text: rawText)
        let cleanedText = answer.map(\.text).joined(separator: "\n")
        let inputUnits = CleanupRecall.units(rawText, units: kind)
        let outputUnits = CleanupRecall.units(cleanedText, units: kind)
        let longLine = kind == .bigrams ? GemmaCleanupLimits.longLineBigrams : GemmaCleanupLimits.longLineWords
        var lowest: Double?
        if case .cleaned(let lines) = check(chunk, output: output, language: language) {
            for (index, line) in chunk.lines.enumerated() {
                let units = CleanupRecall.contentUnits(line.text, units: kind)
                guard units.count >= longLine else { continue }
                let value = CleanupRecall.recall(of: units, in: CleanupRecall.units(lines[index] ?? "", units: kind))
                lowest = min(lowest ?? 1, value)
            }
        }
        return (
            CleanupRecall.recall(of: CleanupRecall.contentUnits(rawText, units: kind), in: outputUnits), lowest,
            newPer100(rawText: rawText, output: outputUnits, units: kind),
            Double(outputUnits.count) / Double(max(1, inputUnits.count))
        )
    }
}
