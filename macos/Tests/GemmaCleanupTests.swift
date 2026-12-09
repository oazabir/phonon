import Foundation
import XCTest

@testable import PhononBar

// Cleanup of non-English meetings with Gemma (spec section 8): the engine-backed runtime, the
// Gemma prompt, the language-aware checks and the cleaner's choice of runtime by language.

private let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .deletingLastPathComponent().deletingLastPathComponent()

/// A chunk from "Speaker N: words" lines (fixture input).
private func chunk(_ text: String) -> CleanupChunk {
    let lines = text.components(separatedBy: "\n").enumerated().compactMap { index, line -> CleanupLine? in
        guard let labelled = MeetingCleanupValidator.labelled(line) else { return nil }
        return CleanupLine(turn: index, label: labelled.label, text: labelled.text)
    }
    return CleanupChunk(index: 0, lines: lines)
}

private struct GemmaFixture: Decodable {
    struct Bad: Decodable {
        var kind: String
        var verdict: String
        var output: String
    }

    struct Case: Decodable {
        var id: String
        var language: String
        var input: String
        var cleaned: String
        var bad: [Bad]
    }

    var about: String
    var cases: [Case]

    static func load() throws -> GemmaFixture {
        let data = try Data(contentsOf: repo.appendingPathComponent("fixtures/meeting_cleanup_gemma_cases.json"))
        return try JSONDecoder().decode(GemmaFixture.self, from: data)
    }
}

/// A stand-in engine: records every command and answers each `llm_complete` on a later turn of
/// the main actor, with `reply` (nil: no answer at all).
@MainActor
private final class FakeEngine {
    var sent: [[String: Any]] = []
    var runtime: EngineLlmRuntime!
    var ready = true
    /// Default: the user turn back unchanged (a cleanup that changed nothing passes every check).
    var reply: (([String: Any]) -> [String: Any]?)? = { command in
        ["type": "llm_complete", "id": command["id"] as! String, "text": command["user"] as! String]
    }

    init() {
        runtime = EngineLlmRuntime(
            send: { [unowned self] command in
                self.sent.append(command)
                guard let answer = self.reply?(command) else { return }
                Task { @MainActor in self.runtime.handle(answer) }
            },
            isReady: { [unowned self] in self.ready })
    }

    var completions: [[String: Any]] { sent.filter { $0["cmd"] as? String == "llm_complete" } }
}

@MainActor
private final class AdapterRuntime: MeetingCleanupRuntime {
    var started = 0
    var systems: [String] = []
    var label: String { "adapter" }
    func start() async throws { started += 1 }
    func complete(system: String, user: String, maxTokens: Int) async throws -> String {
        systems.append(system)
        return user + "\nTL;DR: x"
    }
    func setPaused(_ paused: Bool) {}
    func stop() {}
}

final class GemmaCleanupTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("phonon-gemma-cleanup-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    @MainActor
    private func waitUntil(_ what: String, _ condition: () -> Bool) async {
        for _ in 0..<400 where !condition() {
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        XCTAssertTrue(condition(), what)
    }

    /// A meeting folder: metadata.json with `language` (nil: none, an English meeting from before
    /// languages) and a transcript of `turns` turns of 60 words each.
    private func meeting(_ id: String, language: String?, turns: Int = 6) throws -> (URL, MeetingTranscript) {
        let folder = root.appendingPathComponent(id, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var metadata = MeetingMetadata(id: id, startedAt: "2026-11-17T12:00:00Z", startedHostNs: 0)
        metadata.language = language
        try JSONEncoder().encode(metadata).write(to: folder.appendingPathComponent("metadata.json"))
        let word = language == nil || language == "en" ? "word" : "কথা"
        var built: [MeetingTranscript.Turn] = []
        for index in 0..<turns {
            let words = (0..<60).map { "\(word)\(index)x\($0)" }
            built.append(
                MeetingTranscript.Turn(
                    startSeconds: Double(index * 20), endSeconds: Double(index * 20 + 19),
                    speaker: index % 2 == 0 ? .me : .call, text: words.joined(separator: " ") + "."))
        }
        let transcript = MeetingTranscript(model: "m", createdAt: "", turns: built)
        try transcript.save(to: folder)
        return (folder, transcript)
    }

    @MainActor
    private func cleaner(
        adapter: MeetingCleanupRuntime, engine: FakeEngine, free: UInt64? = 8 << 30
    ) -> MeetingCleaner {
        let cleaner = MeetingCleaner(
            environment: .init(
                available: { true }, physicalMemory: { 32 << 30 }, availableMemory: { free },
                makeRuntime: { (adapter, "adaptersha") },
                gemmaRuntime: { engine.runtime }, gemmaReady: { engine.ready }))
        cleaner.setEngineReady(true)
        cleaner.setDictationQuiet(true)
        return cleaner
    }

    // MARK: - The runtime

    @MainActor
    func testLlmRuntimeMatchesAnswersToRequestsById() async throws {
        var sent: [[String: Any]] = []
        let runtime = EngineLlmRuntime(send: { sent.append($0) }, isReady: { true })
        XCTAssertEqual(runtime.label, "gemma-4-e2b-it-q4_0")
        try await runtime.start()
        let first = Task { try await runtime.complete(system: "sys", user: "one", maxTokens: 11) }
        let second = Task { try await runtime.complete(system: "sys", user: "two", maxTokens: 22) }
        await waitUntil("both sent") { sent.count == 2 }
        XCTAssertTrue(sent.allSatisfy { $0["cmd"] as? String == "llm_complete" && $0["system"] as? String == "sys" })
        let ids = sent.compactMap { $0["id"] as? String }
        XCTAssertEqual(Set(ids).count, 2, "each request has its own id")
        let byUser = Dictionary(uniqueKeysWithValues: sent.map { ($0["user"] as! String, $0) })
        XCTAssertEqual(byUser["one"]?["max_tokens"] as? Int, 11)
        XCTAssertEqual(byUser["two"]?["max_tokens"] as? Int, 22)

        // answered out of order
        runtime.handle(["type": "llm_complete", "id": byUser["two"]!["id"]!, "text": "answer two"])
        runtime.handle(["type": "llm_complete", "id": byUser["one"]!["id"]!, "text": "answer one"])
        let one = try await first.value
        let two = try await second.value
        XCTAssertEqual(one, "answer one")
        XCTAssertEqual(two, "answer two")
        XCTAssertEqual(runtime.pendingCount, 0)
    }

    @MainActor
    func testAnEngineErrorAnswerThrowsItsText() async throws {
        var sent: [[String: Any]] = []
        let runtime = EngineLlmRuntime(send: { sent.append($0) }, isReady: { true })
        let request = Task { try await runtime.complete(system: "s", user: "u", maxTokens: 5) }
        await waitUntil("sent") { sent.count == 1 }
        runtime.handle(["type": "llm_complete", "id": sent[0]["id"]!, "error": "The meeting model is not installed"])
        do {
            _ = try await request.value
            XCTFail("an error answer throws")
        } catch {
            XCTAssertEqual(error as? EngineLlmError, .engine("The meeting model is not installed"))
            XCTAssertTrue(error.localizedDescription.contains("The meeting model is not installed"))
        }
    }

    @MainActor
    func testPendingRequestsFailWhenTheEngineStops() async throws {
        var sent: [[String: Any]] = []
        let runtime = EngineLlmRuntime(send: { sent.append($0) }, isReady: { true })
        let a = Task { try await runtime.complete(system: "s", user: "a", maxTokens: 5) }
        let b = Task { try await runtime.complete(system: "s", user: "b", maxTokens: 5) }
        await waitUntil("sent") { sent.count == 2 }
        runtime.engineStopped()
        for task in [a, b] {
            do {
                _ = try await task.value
                XCTFail("fails when the engine stops")
            } catch {
                XCTAssertEqual(error as? EngineLlmError, .engineStopped)
            }
        }
        XCTAssertEqual(runtime.pendingCount, 0)
        // a late answer from the old engine changes nothing
        runtime.handle(["type": "llm_complete", "id": sent[0]["id"]!, "text": "late"])
        XCTAssertEqual(runtime.pendingCount, 0)
    }

    @MainActor
    func testStrayAndDuplicateAnswersAreIgnored() async throws {
        var sent: [[String: Any]] = []
        let runtime = EngineLlmRuntime(send: { sent.append($0) }, isReady: { true })
        let request = Task { try await runtime.complete(system: "s", user: "u", maxTokens: 5) }
        await waitUntil("sent") { sent.count == 1 }
        let id = sent[0]["id"] as! String
        runtime.handle(["type": "llm_complete", "id": "nobody", "text": "stray"])
        runtime.handle(["type": "gemma", "id": id, "text": "another event"])
        runtime.handle(["type": "llm_complete", "text": "no id"])
        XCTAssertEqual(runtime.pendingCount, 1, "still waiting for its own answer")
        runtime.handle(["type": "llm_complete", "id": id, "text": "mine"])
        runtime.handle(["type": "llm_complete", "id": id, "text": "a duplicate"])
        let text = try await request.value
        XCTAssertEqual(text, "mine")
    }

    @MainActor
    func testStartThrowsUntilTheModelIsReadyAndPausingIsTheEngines() async throws {
        var ready = false
        var sent: [[String: Any]] = []
        let runtime = EngineLlmRuntime(send: { sent.append($0) }, isReady: { ready })
        do {
            try await runtime.start()
            XCTFail("not ready")
        } catch {
            XCTAssertEqual(error as? EngineLlmError, .notReady)
        }
        ready = true
        try await runtime.start()
        runtime.setPaused(true)
        runtime.stop()
        XCTAssertTrue(sent.isEmpty, "start, pause and stop send nothing: the engine owns the server")
    }

    // MARK: - The prompt

    func testGemmaPromptHasTheNeverTranslateRule() {
        let bengali = MeetingCleanupPrompt.gemmaSystem(language: "bn")
        XCTAssertTrue(bengali.contains("NEVER translate"))
        XCTAssertTrue(bengali.contains("NEVER add"))
        XCTAssertTrue(bengali.contains("Bengali"))
        XCTAssertTrue(bengali.contains("Speaker N: words"))
        XCTAssertFalse(bengali.contains("{Language}"))
        XCTAssertFalse(bengali.contains("TL;DR"), "no TL;DR line any more")
        XCTAssertEqual(bengali, MeetingCleanupPrompt.gemmaTemplate.replacingOccurrences(of: "{Language}", with: "Bengali"))
        let auto = MeetingCleanupPrompt.gemmaSystem(language: "auto")
        XCTAssertTrue(auto.contains("the language of the transcript"))
        XCTAssertTrue(MeetingCleanupPrompt.gemmaSystem(language: "zh").contains("Chinese"))
        XCTAssertNotEqual(bengali, MeetingCleanupPrompt.system, "not the adapter's prompt")
    }

    // MARK: - Recall (Review Focus 4)

    func testRecallUsesBigramsForChineseJapaneseThaiAndWordsForBengaliArabicHebrew() {
        // Chinese: 我们今天开会 has 5 bigrams; 明天 for 今天 keeps 我们, 天开, 开会
        XCTAssertEqual(CleanupRecall.recall(raw: "我们今天开会", cleaned: "我们明天开会", language: "zh"), 3.0 / 5, accuracy: 1e-9)
        // by words it would be one token and nothing kept
        XCTAssertEqual(CleanupRecall.recall(raw: "我们今天开会", cleaned: "我们明天开会", language: "bn"), 0)
        // punctuation splits runs: 好的。我们 has 好的 and 我们, no 的我
        XCTAssertEqual(CleanupRecall.units("好的。我们", language: "zh"), ["好的", "我们"])
        XCTAssertEqual(CleanupRecall.recall(raw: "好的。我们", cleaned: "好的我们", language: "zh"), 1)
        // Japanese: 会議は明日です has 6 bigrams, 会議は明日 keeps 4
        XCTAssertEqual(CleanupRecall.recall(raw: "会議は明日です", cleaned: "会議は明日", language: "ja"), 4.0 / 6, accuracy: 1e-9)
        // Thai: grapheme clusters (วั, ดี, รั with their marks): สวัสดีครับ is 7 characters, 6 bigrams
        XCTAssertEqual(CleanupRecall.units("สวัสดีครับ", language: "th").count, 6)
        XCTAssertEqual(CleanupRecall.recall(raw: "สวัสดีครับ", cleaned: "สวัสดี", language: "th"), 3.0 / 6, accuracy: 1e-9)
        // Bengali words, vowel signs kept inside the word
        XCTAssertEqual(CleanupRecall.units("আমরা আজকে বাজেট দেখব।", language: "bn"), ["আমরা", "আজকে", "বাজেট", "দেখব"])
        XCTAssertEqual(
            CleanupRecall.recall(raw: "আমরা আজকে বাজেট দেখব।", cleaned: "আমরা কাল বাজেট দেখব।", language: "bn"), 0.75)
        // Arabic words; harakat and hamza seats do not count as a change
        XCTAssertEqual(
            CleanupRecall.recall(raw: "نبدأ الاجتماع الآن", cleaned: "نبدأ الاجتماع غدا", language: "ar"), 2.0 / 3,
            accuracy: 1e-9)
        XCTAssertEqual(CleanupRecall.recall(raw: "سأتصل غدا صباحا", cleaned: "سأتصل غدًا صباحًا", language: "ar"), 1)
        XCTAssertEqual(CleanupRecall.recall(raw: "أرسل", cleaned: "ارسل", language: "ar"), 1)
        // Hebrew words
        XCTAssertEqual(
            CleanupRecall.recall(raw: "אנחנו נתחיל את הפגישה", cleaned: "אנחנו נתחיל את הישיבה", language: "he"), 0.75)
        // fillers are not content: dropping them costs nothing
        XCTAssertEqual(CleanupRecall.recall(raw: "উম আমরা আজকে", cleaned: "আমরা আজকে", language: "bn"), 1)
        XCTAssertEqual(CleanupRecall.recall(raw: "嗯我们开会", cleaned: "我们开会", language: "zh"), 1)
        // a repeated word removed (a false start) is a lost word, as in the English check
        XCTAssertEqual(CleanupRecall.recall(raw: "আজকে আজকে কথা", cleaned: "আজকে কথা", language: "bn"), 2.0 / 3, accuracy: 1e-9)
        // "auto" goes by the text: Han text by bigrams, Bengali by words
        XCTAssertEqual(CleanupRecall.recall(raw: "我们今天开会", cleaned: "我们明天开会", language: "auto"), 3.0 / 5, accuracy: 1e-9)
        XCTAssertEqual(
            CleanupRecall.recall(raw: "আমরা আজকে বাজেট দেখব।", cleaned: "আমরা কাল বাজেট দেখব।", language: "auto"), 0.75)
        XCTAssertEqual(CleanupRecall.recall(raw: "", cleaned: "anything", language: "bn"), 1)
    }

    // MARK: - The checker

    func testACleanedChunkThatTranslatesToEnglishIsRejected() throws {
        let bengali = try XCTUnwrap(GemmaFixture.load().cases.first { $0.language == "bn" })
        let translated = try XCTUnwrap(bengali.bad.first { $0.kind == "translated" })
        let input = chunk(bengali.input)
        let raw = input.lines.map(\.text).joined(separator: "\n")
        let answer = try XCTUnwrap(MeetingCleanupValidator.parse(translated.output)).map(\.text).joined(separator: "\n")
        XCTAssertLessThan(CleanupRecall.recall(raw: raw, cleaned: answer, language: "bn"), 0.05)
        XCTAssertEqual(GemmaCleanupValidator.check(input, output: translated.output, language: "bn"), .rejected("content lost"))
    }

    func testACleanedChunkThatLosesASpeakerLineIsRejected() throws {
        let input = chunk(
            "Speaker 1: আমরা আজকে বাজেটের ব্যাপারে কথা বলব।\nSpeaker 2: গত মাসে বিজ্ঞাপনের খরচ বেশি হয়েছে।\n"
                + "Speaker 1: কত টাকা বেশি হয়েছে?")
        let lost = "Speaker 1: আমরা আজকে বাজেটের ব্যাপারে কথা বলব।\nSpeaker 1: কত টাকা বেশি হয়েছে?"
        guard case .rejected = GemmaCleanupValidator.check(input, output: lost, language: "bn") else {
            return XCTFail("a lost line is rejected")
        }
        // a kept label with nothing after it is a dropped line too
        let emptied = "Speaker 1: আমরা আজকে বাজেটের ব্যাপারে কথা বলব।\nSpeaker 2:\nSpeaker 1: কত টাকা বেশি হয়েছে?"
        guard case .rejected = GemmaCleanupValidator.check(input, output: emptied, language: "bn") else {
            return XCTFail("an emptied line is rejected")
        }
        // swapped speakers, and a line without the format
        let swapped = "Speaker 2: আমরা আজকে বাজেটের ব্যাপারে কথা বলব।\nSpeaker 1: গত মাসে বিজ্ঞাপনের খরচ বেশি হয়েছে।\nSpeaker 1: কত টাকা বেশি হয়েছে?"
        XCTAssertEqual(GemmaCleanupValidator.check(input, output: swapped, language: "bn"), .rejected("speaker order"))
        let preamble = "Here are the cleaned lines:\n" + input.prompt
        XCTAssertEqual(GemmaCleanupValidator.check(input, output: preamble, language: "bn"), .rejected("unlabelled line"))
        // the same lines back are fine, and a Bengali filler-only line may go
        let withFiller = chunk("Speaker 1: আমরা কথা বলব।\nSpeaker 2: উম\nSpeaker 1: কত টাকা?")
        XCTAssertEqual(
            GemmaCleanupValidator.check(withFiller, output: "Speaker 1: আমরা কথা বলব।\nSpeaker 1: কত টাকা?", language: "bn"),
            .cleaned(["আমরা কথা বলব।", nil, "কত টাকা?"]))
    }

    func testTheSyntheticFixturesPassAndTheirBadAnswersFail() throws {
        let fixture = try GemmaFixture.load()
        XCTAssertTrue(fixture.about.hasPrefix("SYNTHETIC"))
        XCTAssertEqual(Set(fixture.cases.map(\.language)), ["bn", "ar", "zh"])
        for item in fixture.cases {
            let input = chunk(item.input)
            XCTAssertEqual(Set(input.lines.map(\.label)), ["Speaker 1", "Speaker 2"], item.id)
            guard case .cleaned(let lines) = GemmaCleanupValidator.check(input, output: item.cleaned, language: item.language)
            else {
                XCTFail("the hand cleanup passes: \(item.id) \(GemmaCleanupValidator.check(input, output: item.cleaned, language: item.language))")
                continue
            }
            XCTAssertEqual(lines.count, input.lines.count, item.id)
            XCTAssertEqual(lines.filter { $0 == nil }.count, 1, "only the filler-only line goes: \(item.id)")
            XCTAssertTrue(Set(item.bad.map(\.kind)).isSuperset(of: ["translated", "dropped_line", "invented"]), item.id)
            for bad in item.bad {
                XCTAssertEqual(
                    GemmaCleanupValidator.check(input, output: bad.output, language: item.language),
                    .rejected(bad.verdict), "\(item.id) \(bad.kind)")
            }
        }
    }

    private func newPer100(raw: String, cleaned: String) -> Double {
        GemmaCleanupValidator.newPer100(
            rawText: raw, output: CleanupRecall.units(cleaned, units: .words), units: .words)
    }

    func testASpellingFixOfADroppedRawWordIsNotAnAddedWord() {
        XCTAssertEqual(
            newPer100(raw: "we will meet the custmer tomorow at the office",
                      cleaned: "we will meet the customer tomorrow at the office"), 0)
        // an invented clause keeps every raw word: all its words are new ("the" a second time too)
        XCTAssertEqual(
            newPer100(raw: "we will meet the customer", cleaned: "we will meet the customer and sign the contract"),
            400.0 / 9.0, accuracy: 1e-9)
        // a near word added while the raw word stays is new: nothing was corrected
        XCTAssertEqual(newPer100(raw: "we meet the customer", cleaned: "we meet the customer customers"), 20)
        // too short to judge, and too far: new
        XCTAssertEqual(newPer100(raw: "go to it", cleaned: "go to at"), 100.0 / 3.0, accuracy: 1e-9)
        XCTAssertEqual(newPer100(raw: "meet the customer", cleaned: "meet the costumes"), 100.0 / 3.0, accuracy: 1e-9)
    }

    func testABengaliInflectionFixIsACorrection() {
        // কালকে -> কাল (2 scalars fewer), যাবো -> যাব (1): corrections of dropped raw words
        XCTAssertEqual(newPer100(raw: "আমি কালকে অফিসে যাবো", cleaned: "আমি কাল অফিসে যাব"), 0)
        XCTAssertEqual(newPer100(raw: "আমি অফিসে যাবো", cleaned: "আমি অফিসে যাবো যাব"), 25)
        let scalars = { (text: String) in Array(text.unicodeScalars) }
        XCTAssertEqual(GemmaCleanupValidator.editDistance(scalars("কালকে"), scalars("কাল")), 2)
        XCTAssertEqual(GemmaCleanupValidator.editDistance(scalars("যাবো"), scalars("যাব")), 1)
        XCTAssertEqual(GemmaCleanupValidator.editDistance(scalars("kitten"), scalars("sitting")), 3)
        XCTAssertEqual(GemmaCleanupValidator.editDistance(scalars("kitten"), scalars("sitting"), atMost: 1), 2)
        // NFC: a decomposed é is the same word
        XCTAssertEqual(newPer100(raw: "caf\u{0065}\u{0301} noir", cleaned: "café noir"), 0)
    }

    func testAOneLineChunkIsCutInTwoAndJoinedBack() throws {
        let sentence = "আমরা আজকে বাজেটের ব্যাপারে কথা বলব কারণ গত মাসে বিজ্ঞাপনের খরচ অনেক বেশি হয়ে গেছে।"
        var words: [String] = []
        while words.count < 150 { words += sentence.split(separator: " ").map(String.init) }
        let text = words.prefix(150).joined(separator: " ")
        XCTAssertEqual(text.split(separator: " ").count, 150)
        let chunk = CleanupChunk(index: 3, lines: [CleanupLine(turn: 7, label: "Speaker 1", text: text)])
        let (a, b) = try XCTUnwrap(MeetingCleanupChunker.halves(chunk, language: "bn"))
        XCTAssertEqual(a.lines.count, 1)
        XCTAssertEqual(b.lines.count, 1)
        XCTAssertEqual(a.lines[0].text + b.lines[0].text, text, "nothing lost")
        XCTAssertEqual([a.index, b.index, a.lines[0].turn, b.lines[0].turn], [3, 3, 7, 7])
        let aWords = a.lines[0].wordCount
        let bWords = b.lines[0].wordCount
        XCTAssertEqual(aWords + bWords, 150)
        XCTAssertLessThan(aWords, 150)
        XCTAssertLessThan(bWords, 150)
        XCTAssertTrue(a.lines[0].text.trimmingCharacters(in: .whitespaces).hasSuffix("।"), "cut at a sentence end")
        XCTAssertLessThanOrEqual(abs(aWords - bWords), 14, "near the middle (one sentence is 14 words)")
        // both parts cleaned: one cleaned line again, joined with the space it was cut at
        let joined = CleanupOutcome.combine(
            .cleaned(["প্রথম অংশ।"]), .cleaned(["দ্বিতীয় অংশ।"]), halves: (a, b), original: "words added", chunk: chunk)
        XCTAssertEqual(joined, .cleaned(["প্রথম অংশ। দ্বিতীয় অংশ।"]))
        // a part rejected: the line keeps its raw text
        let mixed = CleanupOutcome.combine(
            .cleaned(["প্রথম অংশ।"]), .rejected("content lost"), halves: (a, b), original: "words added", chunk: chunk)
        XCTAssertEqual(mixed, .mixed([text], raw: [0], reason: "content lost"))
        XCTAssertEqual(
            CleanupOutcome.combine(.rejected("x"), .rejected("y"), halves: (a, b), original: "words added", chunk: chunk),
            .rejected("words added"))
        // the cleaned file maps the joined line to its turn
        let result = CleanupChunkResult(chunk: 3, outcome: joined)
        XCTAssertEqual(result.lines?.count, chunk.lines.count)
    }

    func testAOneWordLineCannotBeCut() {
        let chunk = CleanupChunk(index: 0, lines: [CleanupLine(turn: 0, label: "Speaker 1", text: "হ্যাঁ।")])
        XCTAssertNil(MeetingCleanupChunker.halves(chunk, language: "bn"))
        let han = CleanupChunk(index: 0, lines: [CleanupLine(turn: 0, label: "Speaker 1", text: "好")])
        XCTAssertNil(MeetingCleanupChunker.halves(han, language: "zh"))
        // a Chinese line with no sentence end or space is cut at its middle character
        let line = "我们明天上午和销售团队开会讨论预算"
        let zh = CleanupChunk(index: 0, lines: [CleanupLine(turn: 0, label: "Speaker 1", text: line)])
        let parts = MeetingCleanupChunker.halves(zh, language: "zh")
        XCTAssertEqual(parts.map { $0.0.lines[0].text + $0.1.lines[0].text }, line)
        XCTAssertEqual(parts.map { $0.0.lines[0].text.count }, line.count / 2)
        // English one-line chunks keep the adapter's rule: no second pass
        let english = CleanupChunk(index: 0, lines: [CleanupLine(turn: 0, label: "Speaker 1", text: "one two. three four.")])
        XCTAssertNil(MeetingCleanupChunker.halves(english, language: "en"))
    }

    func testTooLongAndCutShortAnswersAreRejected() {
        let long = "আমরা আজকে বাজেটের ব্যাপারে কথা বলব কারণ গত মাসে বিজ্ঞাপনের খরচ অনেক বেশি হয়ে গেছে আর আমাদের সেটা কমাতে হবে।"
        let input = chunk("Speaker 1: \(long)\nSpeaker 2: ঠিক আছে।")
        XCTAssertEqual(
            GemmaCleanupValidator.check(input, output: "Speaker 1: \(long) \(long)\nSpeaker 2: ঠিক আছে।", language: "bn"),
            .rejected("too long"))
        // the long line keeps only its first words: under the per-line limit
        XCTAssertEqual(
            GemmaCleanupValidator.check(input, output: "Speaker 1: আমরা আজকে বাজেটের।\nSpeaker 2: ঠিক আছে।", language: "bn"),
            .rejected("content lost"))
        XCTAssertEqual(GemmaCleanupValidator.check(input, output: input.prompt, language: "bn"), .cleaned([long, "ঠিক আছে।"]))
    }

    // MARK: - Chunks that fit the Gemma context

    private func turns(_ texts: [String]) -> [MeetingTranscript.Turn] {
        texts.enumerated().map { index, text in
            MeetingTranscript.Turn(
                startSeconds: Double(index), endSeconds: Double(index) + 1, speaker: index % 2 == 0 ? .me : .call,
                text: text)
        }
    }

    /// Every chunk's estimated prompt plus answer fits the 4096-token context, its answer cap
    /// is the whole estimated answer, and no line is lost or reordered.
    private func assertFits(
        _ chunks: [CleanupChunk], language: String, turns: [MeetingTranscript.Turn], file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let system = MeetingCleanupPrompt.gemmaSystem(language: language)
        for chunk in chunks {
            let prompt = GemmaTokenBudget.promptTokens(system: system, user: chunk.prompt)
            let answer = GemmaTokenBudget.answerTokens(user: chunk.prompt)
            XCTAssertLessThanOrEqual(prompt + answer + GemmaTokenBudget.margin, 4096, "chunk \(chunk.index)", file: file, line: line)
            XCTAssertEqual(chunk.gemmaMaxTokens(system: system), answer, file: file, line: line)
            XCTAssertLessThanOrEqual(prompt + chunk.gemmaMaxTokens(system: system), 4096, file: file, line: line)
        }
        XCTAssertEqual(chunks.map(\.index), Array(0..<chunks.count), file: file, line: line)
        let texts = chunks.flatMap(\.lines).map(\.text).joined()
        XCTAssertEqual(
            texts.filter { !$0.isWhitespace }, turns.map(\.text).joined().filter { !$0.isWhitespace }, "nothing lost",
            file: file, line: line)
    }

    func testAThreeHundredTurnChineseMeetingMakesChunksThatFitTheContext() {
        let sentences = ["我们今天主要讨论一下下个月的上线计划。", "好的。", "测试那边说还有三个问题没有解决，我们要先看登录的问题。", "嗯", "下周五之前再测一遍吧？"]
        let meeting = turns((0..<300).map { sentences[$0 % sentences.count] })
        let chunks = MeetingCleanupChunker.chunks(meeting, language: "zh")
        XCTAssertGreaterThan(chunks.count, 10, "not a few huge chunks")
        let budget = MeetingCleanupChunker.characterBudget
        for chunk in chunks {
            XCTAssertLessThanOrEqual(chunk.lines.map { MeetingCleanupChunker.units($0.text, budget) }.reduce(0, +), budget.maxUnits)
        }
        assertFits(chunks, language: "zh", turns: meeting)
        // the English chunker on the same turns: one chunk of every turn, far over the context
        let english = MeetingCleanupChunker.chunks(meeting)
        XCTAssertFalse(
            english.allSatisfy { GemmaTokenBudget.fits(system: MeetingCleanupPrompt.gemmaSystem(language: "zh"), user: $0.prompt) })
    }

    func testAThreeThousandCharacterChineseTurnIsSplitIntoLinesThatFit() {
        let sentence = "这个季度我们的用户增长比预期慢了一些主要原因是市场预算减少了"  // 30 characters, no sentence end
        let monologue = String(repeating: sentence, count: 100)
        XCTAssertEqual(monologue.count, 3000)
        let meeting = turns([monologue])
        let lines = MeetingCleanupChunker.lines(meeting, language: "zh")
        XCTAssertEqual(lines.count, 12, "hard splits at 250 characters")
        XCTAssertTrue(lines.allSatisfy { $0.text.count <= 250 && $0.turn == 0 })
        let chunks = MeetingCleanupChunker.chunks(meeting, language: "zh")
        XCTAssertGreaterThan(chunks.count, 1)
        assertFits(chunks, language: "zh", turns: meeting)
        // a turn with sentence ends is split at the first one after 200 characters
        let withEnds = String(repeating: "我们今天主要讨论一下下个月的上线计划。", count: 30)  // 18 characters each
        let split = MeetingCleanupChunker.lines(turns([withEnds]), language: "zh")
        XCTAssertTrue(split.allSatisfy { $0.text.hasSuffix("。") })
        XCTAssertEqual(split.first?.text.count, 19 * 12, "18 letters and a 。 each: the 12th sentence passes 200 letters and ends the line")
    }

    func testJapaneseThaiArabicAndBengaliSentenceEndsCloseLines() {
        XCTAssertTrue(MeetingCleanupChunker.endsSentence("会議は明日です。", gemma: true))
        XCTAssertTrue(MeetingCleanupChunker.endsSentence("本当ですか？」", gemma: true), "a closing quote is passed over")
        XCTAssertTrue(MeetingCleanupChunker.endsSentence("هل وصل التقرير؟", gemma: true))
        XCTAssertTrue(MeetingCleanupChunker.endsSentence("আমরা কথা বলব।", gemma: true))
        XCTAssertFalse(MeetingCleanupChunker.endsSentence("আমরা কথা বলব।", gemma: false), "the English rule is unchanged")
        XCTAssertFalse(MeetingCleanupChunker.endsSentence("会議は明日です", gemma: true))

        // Japanese: 25 characters a sentence, 20 sentences in one turn: lines end at 。 after 200
        let japanese = String(repeating: "明日の会議では新しい製品の計画について話し合います。", count: 20)
        let jaLines = MeetingCleanupChunker.lines(turns([japanese]), language: "ja")
        XCTAssertGreaterThan(jaLines.count, 1)
        XCTAssertTrue(jaLines.allSatisfy { $0.text.hasSuffix("。") })
        assertFits(MeetingCleanupChunker.chunks(turns([japanese]), language: "ja"), language: "ja", turns: turns([japanese]))

        // Thai has no sentence mark: a long turn is cut at a space after 200 characters
        let thai = Array(repeating: "พรุ่งนี้เราจะประชุมเรื่องแผนการตลาด", count: 20).joined(separator: " ")
        let thLines = MeetingCleanupChunker.lines(turns([thai]), language: "th")
        XCTAssertGreaterThan(thLines.count, 1)
        let piece = "พรุ่งนี้เราจะประชุมเรื่องแผนการตลาด"
        XCTAssertTrue(thLines.allSatisfy { $0.text.hasSuffix(piece) }, "cut between phrases, not inside one")
        assertFits(MeetingCleanupChunker.chunks(turns([thai]), language: "th"), language: "th", turns: turns([thai]))

        // Arabic and Bengali by words: ؟ and । end the line once 120 words are reached
        let arabic = Array(repeating: "هل وصل التقرير من فريق المبيعات اليوم؟", count: 40).joined(separator: " ")
        let arLines = MeetingCleanupChunker.lines(turns([arabic]), language: "ar")
        XCTAssertEqual(arLines.first?.text.split(separator: " ").count, 126, "the first ؟ at or after 120 words")
        XCTAssertTrue(arLines.allSatisfy { $0.text.hasSuffix("؟") })
        let bengali = Array(repeating: "আমরা আজকে বাজেটের ব্যাপারে কথা বলব।", count: 40).joined(separator: " ")
        let bnLines = MeetingCleanupChunker.lines(turns([bengali]), language: "bn")
        XCTAssertEqual(bnLines.first?.text.split(separator: " ").count, 120)
        XCTAssertTrue(bnLines.allSatisfy { $0.text.hasSuffix("।") })
        // a Bengali chunk closes at a । once it holds 120 words
        let bnMeeting = turns(Array(repeating: Array(repeating: "আমরা আজকে বাজেটের ব্যাপারে কথা বলব।", count: 5).joined(separator: " "), count: 12))
        let bnChunks = MeetingCleanupChunker.chunks(bnMeeting, language: "bn")
        XCTAssertEqual(bnChunks.map(\.wordCount), [120, 120, 120])
        assertFits(bnChunks, language: "bn", turns: bnMeeting)
    }

    func testEnglishMeetingsGetExactlyTheAdapterChunks() throws {
        let english = turns(
            (0..<40).map { index in
                (0..<(17 + index * 7 % 50)).map { "w\(index)x\($0)" }.joined(separator: " ")
                    + (index % 3 == 0 ? "." : index % 3 == 1 ? "?" : "")
            } + [Array(repeating: "long", count: 400).joined(separator: " ") + "。"])
        XCTAssertEqual(MeetingCleanupChunker.chunks(english, language: "en"), MeetingCleanupChunker.chunks(english))
        XCTAssertEqual(MeetingCleanupChunker.lines(english, language: "en"), MeetingCleanupChunker.lines(english))
        let first = MeetingCleanupChunker.chunks(english)[0]
        XCTAssertEqual(
            MeetingCleanupChunker.halves(first, language: "en")?.0, MeetingCleanupChunker.halves(first)?.0)
        // and the public eval fixture's chunks, as the adapter saw them
        struct Fixture: Decodable { var cases: [Item] }
        struct Item: Decodable { var input: String }
        let data = try Data(contentsOf: repo.appendingPathComponent("fixtures/meeting_cleanup_cases.json"))
        for item in try JSONDecoder().decode(Fixture.self, from: data).cases {
            let lines = chunk(item.input).lines
            let meeting = lines.map {
                MeetingTranscript.Turn(startSeconds: 0, endSeconds: 1, speaker: $0.label == "Speaker 1" ? .me : .call, text: $0.text)
            }
            XCTAssertEqual(MeetingCleanupChunker.chunks(meeting, language: "en"), MeetingCleanupChunker.chunks(meeting))
        }
    }

    func testTheAnswerCapIsWhatTheContextLeaves() {
        let system = MeetingCleanupPrompt.gemmaSystem(language: "zh")
        let small = chunk("Speaker 1: 我们今天主要讨论一下下个月的上线计划。\nSpeaker 2: 好的。")
        XCTAssertEqual(small.gemmaMaxTokens(system: system), GemmaTokenBudget.answerTokens(user: small.prompt))
        // a prompt too big for the context: the cap is the room left, never the whole context
        let huge = CleanupChunk(index: 0, lines: [CleanupLine(turn: 0, label: "Speaker 1", text: String(repeating: "我们", count: 1400))])
        let prompt = GemmaTokenBudget.promptTokens(system: system, user: huge.prompt)
        XCTAssertEqual(huge.gemmaMaxTokens(system: system), max(1, 4096 - prompt - GemmaTokenBudget.margin))
        XCTAssertFalse(GemmaTokenBudget.fits(system: system, user: huge.prompt))
        // the estimate: 1.2 a character for Han, 5 a Bengali word, 2 an English word, 1 a line break
        XCTAssertEqual(GemmaTokenBudget.estimate("我们开会"), 5)
        XCTAssertEqual(GemmaTokenBudget.estimate("আমরা কথা বলব"), 15)
        XCTAssertEqual(GemmaTokenBudget.estimate("we meet\ntoday"), 7)
    }

    // MARK: - The cleaner

    @MainActor
    func testEnglishMeetingsStillUseTheAdapterRuntime() async throws {
        let (english, _) = try meeting("meeting_en", language: nil)
        let (bengali, bengaliTranscript) = try meeting("meeting_bn", language: "bn")
        let adapter = AdapterRuntime()
        let engine = FakeEngine()
        let cleaner = cleaner(adapter: adapter, engine: engine)
        var finished: [String] = []
        cleaner.onFinished = { finished.append($0) }
        cleaner.enqueue(directory: english)
        cleaner.enqueue(directory: bengali)
        await waitUntil("both cleaned") { finished.count == 2 }

        XCTAssertEqual(adapter.started, 1, "the adapter runtime ran for the English meeting only")
        let englishChunks = MeetingCleanupChunker.chunks(MeetingTranscript.load(from: english)!.turns)
        XCTAssertEqual(adapter.systems, Array(repeating: MeetingCleanupPrompt.system, count: englishChunks.count))
        let englishCleaned = try XCTUnwrap(CleanedTranscript.load(from: english))
        XCTAssertEqual(englishCleaned.runtime, "adapter")
        XCTAssertEqual(englishCleaned.adapterSHA256, "adaptersha")
        XCTAssertEqual(englishCleaned.language, "en")

        let bengaliChunks = MeetingCleanupChunker.chunks(bengaliTranscript.turns, language: "bn")
        XCTAssertEqual(engine.completions.count, bengaliChunks.count)
        XCTAssertEqual(engine.completions.map { $0["user"] as? String }, bengaliChunks.map(\.prompt))
        XCTAssertTrue(engine.completions.allSatisfy { $0["system"] as? String == MeetingCleanupPrompt.gemmaSystem(language: "bn") })
        let system = MeetingCleanupPrompt.gemmaSystem(language: "bn")
        XCTAssertEqual(engine.completions.map { $0["max_tokens"] as? Int }, bengaliChunks.map { $0.gemmaMaxTokens(system: system) })
        let bengaliCleaned = try XCTUnwrap(CleanedTranscript.load(from: bengali))
        XCTAssertEqual(bengaliCleaned.runtime, "gemma-4-e2b-it-q4_0")
        XCTAssertEqual(bengaliCleaned.language, "bn")
        XCTAssertEqual(bengaliCleaned.adapterSHA256, "", "no adapter")
        XCTAssertEqual(bengaliCleaned.rawChunks, 0)
        XCTAssertTrue(bengaliCleaned.matches(bengaliTranscript))
        XCTAssertTrue(cleaner.isIdle)
    }

    @MainActor
    func testTheAdapterMemoryGateDoesNotHoldAGemmaCleanup() async throws {
        let (english, _) = try meeting("meeting_en", language: "en")
        let (arabic, _) = try meeting("meeting_ar", language: "ar")
        let adapter = AdapterRuntime()
        let engine = FakeEngine()
        let cleaner = cleaner(adapter: adapter, engine: engine, free: 1_000_000_000)
        var finished: [String] = []
        cleaner.onFinished = { finished.append($0) }
        cleaner.enqueue(directory: english)
        cleaner.enqueue(directory: arabic)
        await waitUntil("arabic cleaned") { finished == ["meeting_ar"] }
        if case .failed(let message) = cleaner.jobs["meeting_en"] {
            XCTAssertTrue(message.hasPrefix("Not cleaned: only 1.0 GB"))
        } else {
            XCTFail("the English meeting is skipped for memory")
        }
        XCTAssertEqual(adapter.started, 0)
        XCTAssertEqual(CleanedTranscript.load(from: arabic)?.language, "ar")
    }

    @MainActor
    func testAnEngineErrorFailsTheChunkAndKeepsRawTurns() async throws {
        let (folder, transcript) = try meeting("meeting_bn", language: "bn")
        let chunks = MeetingCleanupChunker.chunks(transcript.turns, language: "bn")
        XCTAssertGreaterThan(chunks.count, 1)
        let engine = FakeEngine()
        engine.reply = { command in
            let id = command["id"] as! String
            let user = command["user"] as! String
            return user == chunks[0].prompt
                ? ["type": "llm_complete", "id": id, "error": "llama-server answered HTTP 500"]
                : ["type": "llm_complete", "id": id, "text": user]
        }
        let cleaner = cleaner(adapter: AdapterRuntime(), engine: engine)
        var finished: [String] = []
        cleaner.onFinished = { finished.append($0) }
        cleaner.enqueue(directory: folder)
        await waitUntil("finished") { finished == ["meeting_bn"] }

        XCTAssertEqual(engine.completions.count, chunks.count + 1, "the failing chunk is asked once more, then kept raw")
        let cleaned = try XCTUnwrap(CleanedTranscript.load(from: folder))
        XCTAssertEqual(cleaned.rawChunks, 1)
        let rawTurns = Set(chunks[0].lines.map(\.turn))
        for (index, turn) in cleaned.turns.enumerated() {
            XCTAssertEqual(turn.text, transcript.turns[index].text)
            XCTAssertEqual(turn.source, rawTurns.contains(index) ? .raw : .cleaned)
        }
        XCTAssertNil(cleaner.jobs["meeting_bn"], "done, not failed")
    }

    @MainActor
    func testAMeetingWhoseEveryChunkTheEngineRefusedFailsAndCanBeRetried() async throws {
        let (folder, transcript) = try meeting("meeting_bn", language: "bn")
        let engine = FakeEngine()
        engine.reply = { command in
            ["type": "llm_complete", "id": command["id"] as! String, "error": "Not enough free memory for the meeting model"]
        }
        let cleaner = cleaner(adapter: AdapterRuntime(), engine: engine)
        var finished: [String] = []
        cleaner.onFinished = { finished.append($0) }
        cleaner.enqueue(directory: folder)
        await waitUntil("failed") { cleaner.isIdle }
        XCTAssertEqual(cleaner.jobs["meeting_bn"], .failed("Not enough free memory for the meeting model"))
        XCTAssertNil(CleanedTranscript.load(from: folder), "no all-raw cleanup that would block a retry")
        XCTAssertEqual(MeetingCleanupProgress.load(from: folder)?.error, "Not enough free memory for the meeting model")
        XCTAssertEqual(MeetingCleanupProgress.load(from: folder)?.results, [], "no chunk counts as done")
        XCTAssertTrue(finished.isEmpty)

        // memory is free again: the button (or a later enqueue) cleans it
        engine.reply = { command in
            ["type": "llm_complete", "id": command["id"] as! String, "text": command["user"] as! String]
        }
        cleaner.enqueue(directory: folder)
        await waitUntil("cleaned") { finished == ["meeting_bn"] }
        XCTAssertEqual(CleanedTranscript.load(from: folder)?.rawChunks, 0)
        XCTAssertTrue(CleanedTranscript.load(from: folder)?.matches(transcript) == true)
    }

    /// I10: a memory wait that timed out in the engine (each try can wait 30 minutes) fails the
    /// meeting at once: one request, no second try, no other chunk.
    @MainActor
    func testAMemoryTimeoutOnTheFirstChunkFailsTheMeetingAfterOneRequest() async throws {
        let (folder, transcript) = try meeting("meeting_bn", language: "bn")
        XCTAssertGreaterThan(MeetingCleanupChunker.chunks(transcript.turns, language: "bn").count, 1)
        let timeout =
            "Not enough free memory and swap to load the language model (needs about 3.6 GB, has about 1.2 GB). "
            + "Close some apps and tap Retry."
        let engine = FakeEngine()
        engine.reply = { command in ["type": "llm_complete", "id": command["id"] as! String, "error": timeout] }
        let cleaner = cleaner(adapter: AdapterRuntime(), engine: engine)
        var finished: [String] = []
        cleaner.onFinished = { finished.append($0) }
        cleaner.enqueue(directory: folder)
        await waitUntil("failed") { cleaner.isIdle }
        XCTAssertEqual(engine.completions.count, 1, "exactly one request")
        XCTAssertEqual(cleaner.jobs["meeting_bn"], .failed(timeout))
        XCTAssertEqual(MeetingCleanupProgress.load(from: folder)?.results, [], "the chunk is not done")
        XCTAssertNil(CleanedTranscript.load(from: folder))
        XCTAssertTrue(finished.isEmpty)
        for terminal in ["The meeting model is not installed", "Needs a Mac with 16 GB of memory", "too_small"] {
            XCTAssertTrue(MeetingCleaner.isTerminalEngineError(terminal), terminal)
        }
        XCTAssertFalse(MeetingCleaner.isTerminalEngineError("llama-server answered HTTP 500"))
        XCTAssertFalse(MeetingCleaner.isTerminalEngineError(MeetingProcessingText.released))
    }

    @MainActor
    func testAGemmaCleanupWaitsWhileTheModelIsNotReadyThenRunsOnce() async throws {
        let (bengali, transcript) = try meeting("meeting_bn", language: "bn")
        let (english, _) = try meeting("meeting_en", language: nil)
        let adapter = AdapterRuntime()
        let engine = FakeEngine()
        engine.ready = false
        let cleaner = cleaner(adapter: adapter, engine: engine)
        var finished: [String] = []
        cleaner.onFinished = { finished.append($0) }
        cleaner.enqueue(directory: bengali)
        cleaner.enqueue(directory: english)
        // the English meeting behind it is not held up
        await waitUntil("english cleaned") { finished == ["meeting_en"] }
        XCTAssertEqual(cleaner.jobs["meeting_bn"], .queued, "waiting, not failed")
        XCTAssertTrue(engine.sent.isEmpty)
        XCTAssertFalse(cleaner.isIdle)
        // another state that is not ready changes nothing
        cleaner.gemmaStateChanged()
        try await Task.sleep(nanoseconds: 30_000_000)
        XCTAssertTrue(engine.sent.isEmpty)

        engine.ready = true
        cleaner.gemmaStateChanged()
        await waitUntil("bengali cleaned") { finished == ["meeting_en", "meeting_bn"] }
        cleaner.gemmaStateChanged()
        try await Task.sleep(nanoseconds: 30_000_000)
        XCTAssertEqual(engine.completions.count, MeetingCleanupChunker.chunks(transcript.turns, language: "bn").count, "each chunk once")
        XCTAssertEqual(finished, ["meeting_en", "meeting_bn"])
        XCTAssertTrue(cleaner.isIdle)
    }

    @MainActor
    func testAnEngineRestartMidChunkWaitsAndAsksAgain() async throws {
        let (folder, transcript) = try meeting("meeting_bn", language: "bn", turns: 2)
        let engine = FakeEngine()
        engine.reply = nil
        let cleaner = cleaner(adapter: AdapterRuntime(), engine: engine)
        var finished: [String] = []
        cleaner.onFinished = { finished.append($0) }
        cleaner.enqueue(directory: folder)
        await waitUntil("asked") { engine.completions.count == 1 }
        // the engine goes away with the request in flight, and the model is unknown again
        engine.ready = false
        cleaner.setEngineReady(false)
        engine.runtime.engineStopped()
        try await Task.sleep(nanoseconds: 30_000_000)
        XCTAssertEqual(engine.completions.count, 1, "nothing is asked while the engine is gone")
        if case .running = cleaner.jobs["meeting_bn"] {} else { XCTFail("still running, not failed") }
        // back: asked again, and this time answered
        engine.reply = { command in
            ["type": "llm_complete", "id": command["id"] as! String, "text": command["user"] as! String]
        }
        cleaner.setEngineReady(true)
        engine.ready = true
        cleaner.gemmaStateChanged()
        await waitUntil("finished") { finished == ["meeting_bn"] }
        XCTAssertEqual(engine.completions.count, 1 + MeetingCleanupChunker.chunks(transcript.turns, language: "bn").count)
        XCTAssertEqual(CleanedTranscript.load(from: folder)?.rawChunks, 0)
    }

    @MainActor
    func testAGemmaMeetingIsNotQueuedOnAMacTooSmallForTheModel() throws {
        let (folder, _) = try meeting("meeting_bn", language: "bn")
        let engine = FakeEngine()
        let cleaner = MeetingCleaner(
            environment: .init(
                available: { true }, physicalMemory: { 8 << 30 }, availableMemory: { 8 << 30 },
                makeRuntime: { (AdapterRuntime(), "adaptersha") },
                gemmaRuntime: { engine.runtime }, gemmaReady: { true }))
        cleaner.enqueue(directory: folder)
        XCTAssertNil(cleaner.jobs["meeting_bn"])
        XCTAssertTrue(cleaner.isIdle)
    }
}
