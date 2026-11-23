import Foundation

// Chunks for the Gemma cleanup. The English chunker (MeetingCleanupChunker.chunks(_:)) counts
// space-separated words and ends sentences at . ? ! only: a Chinese, Japanese or Thai turn is
// then one "word", is never split, never ends a chunk, and a chunk can hold hundreds of turns,
// more than the engine server's 4096-token context. For a Gemma meeting the unit is the
// character in those languages (words elsewhere), 。！？ ؟ । ॥ also end sentences, and every chunk is
// checked against the context by a conservative token estimate and halved until it fits.
// English meetings never come here: `chunks(_:language:)` with "en" is the English chunker.

/// A conservative estimate of Gemma's tokens, and what fits in its server's context.
enum GemmaTokenBudget {
    /// llama-server's `-c 4096` for the meeting model (crates/phonon-gemma).
    static let context = 4096
    /// The chat template's own tokens and slack for the estimate.
    static let margin = 160

    /// Han, kana and Thai: about one token per character; counted at 1.2.
    private static func spaceless(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x3040...0x30FF, 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF, 0x0E00...0x0E7F, 0x20000...0x2FFFF:
            return true
        default: return false
        }
    }

    /// Per space-separated token: 1.2 per character with Han, kana or Thai in it, 5 for a word in
    /// another non-Latin script (Indic, Arabic, Hebrew, Cyrillic, ...), 2 otherwise; plus one per
    /// line break.
    static func estimate(_ text: String) -> Int {
        var total = 0.0
        for token in text.split(whereSeparator: \.isWhitespace) {
            if token.unicodeScalars.contains(where: spaceless) {
                total += 1.2 * Double(token.count)
            } else if token.unicodeScalars.contains(where: { $0.value >= 0x0370 && $0.properties.isAlphabetic }) {
                total += 5
            } else {
                total += 2
            }
        }
        total += Double(text.filter { $0 == "\n" }.count)
        return Int(total.rounded(.up))
    }

    static func promptTokens(system: String, user: String) -> Int { estimate(system) + estimate(user) }

    /// The cleaned lines are never longer than the input lines (the checker rejects 1.3x).
    static func answerTokens(user: String) -> Int { estimate(user) + 32 }

    static func fits(system: String, user: String) -> Bool {
        promptTokens(system: system, user: user) + answerTokens(user: user) + margin <= context
    }

    /// The answer cap: the estimated answer, never more than what the context leaves.
    static func maxTokens(system: String, user: String) -> Int {
        max(1, min(answerTokens(user: user), context - promptTokens(system: system, user: user) - margin))
    }
}

extension CleanupChunk {
    /// The Gemma cleanup's answer cap (GemmaTokenBudget.maxTokens).
    func gemmaMaxTokens(system: String) -> Int { GemmaTokenBudget.maxTokens(system: system, user: prompt) }
}

extension MeetingCleanupChunker {
    /// Units and sizes of a Gemma meeting's lines and chunks.
    struct Budget: Equatable {
        /// Count characters (letters and digits, not spaces or punctuation), else words.
        var characters: Bool
        var minUnits: Int
        var maxUnits: Int
        /// A turn is split at the first sentence end at or after this many units...
        var splitAtSentence: Int
        /// ...or here (in characters: at the last space after `splitAtSentence`, if any).
        var splitHard: Int
    }

    /// Space-separated languages: the English sizes.
    static let wordBudget = Budget(characters: false, minUnits: 120, maxUnits: 220, splitAtSentence: 120, splitHard: 160)
    /// Chinese, Japanese, Thai: about the English chunk's share of the context (220 English
    /// words are about 300 tokens; 450 characters about 540).
    static let characterBudget = Budget(
        characters: true, minUnits: 300, maxUnits: 450, splitAtSentence: 200, splitHard: 250)

    static let gemmaSentenceEnds: Set<Character> = [".", "?", "!", "。", "！", "？", "؟", "।", "॥"]
    private static let closers: Set<Character> = ["\"", "'", "\u{201D}", "\u{2019}", "」", "』", ")", "）", "»"]

    static func budget(language: String, text: String) -> Budget {
        CleanupRecall.units(for: language, text: text) == .bigrams ? characterBudget : wordBudget
    }

    /// A sentence end in any of the meeting languages, closing quotes and brackets passed over.
    static func endsSentence(_ text: String, gemma: Bool) -> Bool {
        guard gemma else { return endsSentence(text) }
        var rest = Substring(text.trimmingCharacters(in: .whitespacesAndNewlines))
        while let last = rest.last, closers.contains(last) { rest = rest.dropLast() }
        guard let last = rest.last else { return false }
        return gemmaSentenceEnds.contains(last)
    }

    static func units(_ text: String, _ budget: Budget) -> Int {
        budget.characters
            ? text.filter(CleanupRecall.isContent).count : text.split(whereSeparator: \.isWhitespace).count
    }

    /// One turn as one or more line texts, split as the budget says.
    static func pieces(_ text: String, _ budget: Budget) -> [String] {
        var out: [String] = []
        func emit(_ piece: String) {
            let trimmed = piece.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { out.append(trimmed) }
        }
        if !budget.characters {
            var current: [String] = []
            for word in text.split(whereSeparator: \.isWhitespace).map(String.init) {
                current.append(word)
                if (current.count >= budget.splitAtSentence && endsSentence(word, gemma: true))
                    || current.count >= budget.splitHard
                {
                    emit(current.joined(separator: " "))
                    current = []
                }
            }
            emit(current.joined(separator: " "))
            return out
        }
        var current = ""
        var count = 0
        /// Where the last space after `splitAtSentence` units is, in `current`.
        var space: String.Index?
        for character in text {
            current.append(character)
            if CleanupRecall.isContent(character) { count += 1 }
            if count >= budget.splitAtSentence && gemmaSentenceEnds.contains(character) {
                emit(current)
                current = ""
                count = 0
                space = nil
            } else if character.isWhitespace && count >= budget.splitAtSentence {
                space = current.index(before: current.endIndex)
            } else if count >= budget.splitHard {
                if let space {
                    emit(String(current[..<space]))
                    current = String(current[space...])
                    count = units(current, budget)
                } else {
                    emit(current)
                    current = ""
                    count = 0
                }
                space = nil
            }
        }
        emit(current)
        return out
    }

    /// The lines of a meeting in `language`; English: `lines(_:)` exactly.
    static func lines(_ turns: [MeetingTranscript.Turn], language: String) -> [CleanupLine] {
        guard language != MeetingLanguages.defaultCode else { return lines(turns) }
        let budget = budget(language: language, text: turns.map(\.text).joined(separator: "\n"))
        let names = labels(turns)
        var out: [CleanupLine] = []
        for (index, turn) in turns.enumerated() {
            for piece in pieces(turn.text, budget) {
                out.append(CleanupLine(turn: index, label: names[turn.speaker]!, text: piece))
            }
        }
        return out
    }

    /// The chunks of a meeting in `language`; English: `chunks(_:)` exactly. Otherwise whole lines,
    /// closed at a sentence end once `minUnits` is reached and before a line that would pass
    /// `maxUnits`, and then halved until each fits the Gemma context with its answer.
    static func chunks(_ turns: [MeetingTranscript.Turn], language: String) -> [CleanupChunk] {
        guard language != MeetingLanguages.defaultCode else { return chunks(turns) }
        let budget = budget(language: language, text: turns.map(\.text).joined(separator: "\n"))
        var grouped: [[CleanupLine]] = []
        var current: [CleanupLine] = []
        var units = 0
        func close() {
            if !current.isEmpty { grouped.append(current) }
            current = []
            units = 0
        }
        for line in lines(turns, language: language) {
            let count = self.units(line.text, budget)
            if !current.isEmpty && units + count > budget.maxUnits { close() }
            current.append(line)
            units += count
            if units >= budget.minUnits && units <= budget.maxUnits && endsSentence(line.text, gemma: true) { close() }
        }
        close()
        let system = MeetingCleanupPrompt.gemmaSystem(language: language)
        func fitted(_ lines: [CleanupLine]) -> [[CleanupLine]] {
            let chunk = CleanupChunk(index: 0, lines: lines)
            guard !GemmaTokenBudget.fits(system: system, user: chunk.prompt),
                let (a, b) = halves(chunk, budget: budget)
            else { return [lines] }
            return fitted(a.lines) + fitted(b.lines)
        }
        return grouped.flatMap(fitted).enumerated().map { CleanupChunk(index: $0.offset, lines: $0.element) }
    }

    /// A rejected chunk's second pass for a meeting in `language`; English: `halves(_:)` exactly.
    static func halves(_ chunk: CleanupChunk, language: String) -> (CleanupChunk, CleanupChunk)? {
        guard language != MeetingLanguages.defaultCode else { return halves(chunk) }
        return halves(chunk, budget: budget(language: language, text: chunk.lines.map(\.text).joined(separator: "\n")))
    }

    /// Two chunks cut at the line boundary nearest half the units. A one-line chunk (a long turn
    /// of a call whose mic was silent) has its line cut in two (`splitLine`); nil when the line
    /// cannot be cut (one word).
    static func halves(_ chunk: CleanupChunk, budget: Budget) -> (CleanupChunk, CleanupChunk)? {
        if chunk.lines.count == 1 {
            let line = chunk.lines[0]
            guard let (first, second) = splitLine(line.text, budget) else { return nil }
            return (
                CleanupChunk(index: chunk.index, lines: [CleanupLine(turn: line.turn, label: line.label, text: first)]),
                CleanupChunk(index: chunk.index, lines: [CleanupLine(turn: line.turn, label: line.label, text: second)])
            )
        }
        guard chunk.lines.count >= 2 else { return nil }
        let counts = chunk.lines.map { units($0.text, budget) }
        let total = counts.reduce(0, +)
        var best = 1
        var bestGap = Int.max
        var sum = 0
        for cut in 1..<chunk.lines.count {
            sum += counts[cut - 1]
            let gap = abs(2 * sum - total)
            if gap < bestGap {
                bestGap = gap
                best = cut
            }
        }
        return (
            CleanupChunk(index: chunk.index, lines: Array(chunk.lines[..<best])),
            CleanupChunk(index: chunk.index, lines: Array(chunk.lines[best...]))
        )
    }

    /// One line's text cut in two near the middle of its units: after the sentence end nearest
    /// the middle, else at the space nearest it, else (Chinese, Japanese, Thai with no space or
    /// sentence end) at the middle character. The first part keeps the space it was cut at, so
    /// `first + second == text` exactly. Nil when either part would hold no content (one word,
    /// one character).
    static func splitLine(_ text: String, _ budget: Budget) -> (String, String)? {
        let chars = Array(text)
        guard chars.count >= 2 else { return nil }
        // content units before each cut position 0...chars.count
        var before = [0]
        var words = 0
        var inWord = false
        for character in chars {
            if budget.characters {
                before.append(before.last! + (CleanupRecall.isContent(character) ? 1 : 0))
            } else {
                if !character.isWhitespace && !inWord { words += 1 }
                inWord = !character.isWhitespace
                before.append(words)
            }
        }
        let total = before.last!
        guard total >= 2 else { return nil }
        func valid(_ cut: Int) -> Bool { cut > 0 && cut < chars.count && before[cut] > 0 && before[cut] < total }
        func distance(_ cut: Int) -> Int { abs(2 * before[cut] - total) }
        func nearest(_ cuts: [Int]) -> Int? { cuts.filter(valid).min { distance($0) < distance($1) } }
        // after a sentence end (and its closers and the space after it)
        var sentenceCuts: [Int] = []
        var spaceCuts: [Int] = []
        for index in chars.indices {
            if chars[index].isWhitespace {
                spaceCuts.append(index + 1)
            }
            if gemmaSentenceEnds.contains(chars[index]) {
                var cut = index + 1
                while cut < chars.count, closers.contains(chars[cut]) { cut += 1 }
                while cut < chars.count, chars[cut].isWhitespace { cut += 1 }
                sentenceCuts.append(cut)
            }
        }
        let middle: [Int] = budget.characters ? [(1...chars.count - 1).min { distance($0) < distance($1) }!] : []
        guard let cut = nearest(sentenceCuts) ?? nearest(spaceCuts) ?? nearest(middle) else { return nil }
        // a cut inside a run of spaces moves past it, so no part begins with a space
        var end = cut
        while end < chars.count, chars[end].isWhitespace { end += 1 }
        guard valid(end) || end == cut else { return nil }
        return (String(chars[..<end]), String(chars[end...]))
    }
}
