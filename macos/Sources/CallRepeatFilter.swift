import Foundation

// A call played through the speakers is transcribed twice, as "Call" and as "You" (SPEC "Meeting
// notes", speaker echo). A "You" sentence that only repeats what the call said at the same moment
// is dropped. Only used on a meeting in which the echo was found (CallEcho.swift): without it
// (headphones) a repeated sentence is the user's own.

enum CallRepeatFilter {
    /// Call sentences this close in time to a mic sentence are what it is compared with.
    static let slackSeconds = 5.0
    /// Fewer words than this ("Yeah, okay.") are never judged: both sides say them.
    static let minWords = 3
    /// Up to this many words, every one must be repeated; a longer sentence...
    static let shortWords = 5
    /// ...is dropped when this share of its words is (the model mishears some of an echo).
    static let minRepeatedShare = 0.7
    /// A shorter stretch than this is a chance match and counts for nothing.
    static let minRun = 2
    /// From a sentence that stays, a stretch this long copied from the call is still taken out.
    static let longRun = 8

    static func remove(
        _ mic: [TimedSentence], call: [TimedSentence]
    ) -> (kept: [TimedSentence], removedWords: Int) {
        let heard = call.sorted { $0.start < $1.start }.map { (sentence: $0, words: words($0.text).map(\.key)) }
        var kept: [TimedSentence] = []
        var removed = 0
        for sentence in mic {
            let mine = words(sentence.text)
            let near = heard.filter {
                $0.sentence.start <= sentence.end + slackSeconds && $0.sentence.end >= sentence.start - slackSeconds
            }.flatMap(\.words)
            guard mine.count >= minWords, !near.isEmpty else {
                kept.append(sentence)
                continue
            }
            let runs = commonRuns(mine.map(\.key)[...], near[...]).filter { $0.count >= minRun }
            let repeated = runs.reduce(0) { $0 + $1.count }
            let needed = mine.count <= shortWords ? 1.0 : minRepeatedShare
            if Double(repeated) >= needed * Double(mine.count) {
                removed += mine.count
                continue
            }
            let copied = runs.filter { $0.count >= longRun }
            guard !copied.isEmpty else {
                kept.append(sentence)
                continue
            }
            let gone = Set(copied.flatMap { Array($0) })
            removed += gone.count
            // by the text's own tokens, so what stays keeps its spelling and punctuation
            let dropped = Set(gone.map { mine[$0].token })
            var result = sentence
            result.text = tokens(sentence.text).enumerated().filter { !dropped.contains($0.offset) }
                .map(\.element).joined(separator: " ")
            result.words = nil
            kept.append(result)
        }
        return (kept, removed)
    }

    private static func tokens(_ text: String) -> [String] {
        text.split(whereSeparator: \.isWhitespace).map(String.init)
    }

    /// The words to compare (any script, case and punctuation aside), each with its token's index.
    private static func words(_ text: String) -> [(key: String, token: Int)] {
        tokens(text).enumerated().compactMap { index, token in
            let key = CleanupRecall.units(token, units: .words).joined()
            return key.isEmpty ? nil : (key, index)
        }
    }

    /// The stretches of `mine` also found, in order, in `other`: the longest common stretch,
    /// then the same on what is left either side of it. Returned as index ranges of `mine`.
    private static func commonRuns(_ mine: ArraySlice<String>, _ other: ArraySlice<String>) -> [Range<Int>] {
        guard !mine.isEmpty, !other.isEmpty else { return [] }
        var best = (mine: 0, other: 0, length: 0)
        var previous = [Int](repeating: 0, count: other.count + 1)
        for i in mine.indices {
            var row = [Int](repeating: 0, count: other.count + 1)
            for (j, word) in other.enumerated() where mine[i] == word {
                row[j + 1] = previous[j] + 1
                if row[j + 1] > best.length {
                    best = (i - row[j + 1] + 1, other.startIndex + j - row[j + 1] + 1, row[j + 1])
                }
            }
            previous = row
        }
        guard best.length > 0 else { return [] }
        let before = commonRuns(mine[mine.startIndex..<best.mine], other[other.startIndex..<best.other])
        let after = commonRuns(
            mine[(best.mine + best.length)..<mine.endIndex], other[(best.other + best.length)..<other.endIndex])
        return before + [best.mine..<(best.mine + best.length)] + after
    }
}
