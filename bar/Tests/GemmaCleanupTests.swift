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

    func testTheGemmaOutputCapCountsCharactersForScriptsWithoutSpaces() {
        let chinese = chunk("Speaker 1: 我们今天主要讨论一下下个月的上线计划。\nSpeaker 2: 好的。")
        XCTAssertGreaterThanOrEqual(chinese.gemmaMaxTokens, 96 + chinese.lines.map(\.text.count).reduce(0, +))
        XCTAssertGreaterThanOrEqual(chinese.gemmaMaxTokens, chinese.maxTokens)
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

        let bengaliChunks = MeetingCleanupChunker.chunks(bengaliTranscript.turns)
        XCTAssertEqual(engine.completions.count, bengaliChunks.count)
        XCTAssertEqual(engine.completions.map { $0["user"] as? String }, bengaliChunks.map(\.prompt))
        XCTAssertTrue(engine.completions.allSatisfy { $0["system"] as? String == MeetingCleanupPrompt.gemmaSystem(language: "bn") })
        XCTAssertEqual(engine.completions.map { $0["max_tokens"] as? Int }, bengaliChunks.map(\.gemmaMaxTokens))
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
        let engine = FakeEngine()
        engine.reply = { command in
            ["type": "llm_complete", "id": command["id"] as! String, "error": "Not enough free memory for the meeting model"]
        }
        let cleaner = cleaner(adapter: AdapterRuntime(), engine: engine)
        var finished: [String] = []
        cleaner.onFinished = { finished.append($0) }
        cleaner.enqueue(directory: folder)
        await waitUntil("finished") { finished == ["meeting_bn"] }

        let chunks = MeetingCleanupChunker.chunks(transcript.turns)
        XCTAssertEqual(engine.completions.count, 2 * chunks.count, "each chunk is asked once more, then kept raw")
        let cleaned = try XCTUnwrap(CleanedTranscript.load(from: folder))
        XCTAssertEqual(cleaned.rawChunks, chunks.count)
        XCTAssertEqual(cleaned.turns.map(\.text), transcript.turns.map(\.text))
        XCTAssertTrue(cleaned.turns.allSatisfy { $0.source == .raw })
        XCTAssertNil(cleaner.jobs["meeting_bn"], "done, not failed")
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
        XCTAssertEqual(engine.completions.count, MeetingCleanupChunker.chunks(transcript.turns).count, "each chunk once")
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
        XCTAssertEqual(engine.completions.count, 1 + MeetingCleanupChunker.chunks(transcript.turns).count)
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
