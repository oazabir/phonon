import Foundation
import XCTest

@testable import PhononBar

// Action items and follow-ups (spec section 9): the checks on every item, the windows sized by
// the Gemma token estimate, the prompt, the answer parser and the queue that runs after cleanup.

/// A stand-in engine for both Gemma jobs: cleanup prompts get their user turn back unchanged,
/// action prompts get `actions(command)` (nil: no answer at all).
@MainActor
private final class FakeEngine {
    var sent: [[String: Any]] = []
    var runtime: EngineLlmRuntime!
    var ready = true
    var actions: ([String: Any]) -> [String: Any]? = { command in
        ["type": "llm_complete", "id": command["id"] as! String, "text": "[]"]
    }

    init() {
        runtime = EngineLlmRuntime(
            send: { [unowned self] command in
                self.sent.append(command)
                let answer: [String: Any]?
                if (command["system"] as? String)?.contains("action items") == true {
                    answer = self.actions(command)
                } else {
                    answer = ["type": "llm_complete", "id": command["id"] as! String, "text": command["user"] as! String]
                }
                guard let answer else { return }
                Task { @MainActor in self.runtime.handle(answer) }
            },
            isReady: { [unowned self] in self.ready })
    }

    var completions: [[String: Any]] { sent.filter { $0["cmd"] as? String == "llm_complete" } }
    var actionRequests: [[String: Any]] {
        completions.filter { ($0["system"] as? String)?.contains("action items") == true }
    }

    static func text(_ command: [String: Any], _ text: String) -> [String: Any] {
        ["type": "llm_complete", "id": command["id"] as! String, "text": text]
    }
}

private func item(
    _ kind: ActionItem.Kind = .action, owner: String = "You", task: String, due: String? = nil, turn: Int,
    quote: String
) -> ActionItem {
    ActionItem(kind: kind, owner: owner, task: task, due: due, turn: turn, quote: quote)
}

final class MeetingActionsTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("phonon-meeting-actions-\(UUID().uuidString)", isDirectory: true)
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

    @MainActor
    private func settle() async {
        for _ in 0..<20 { await Task.yield() }
        try? await Task.sleep(nanoseconds: 20_000_000)
    }

    /// A meeting folder with metadata.json (`language`) and a transcript of `texts`, one turn
    /// each, alternating You / Call.
    private func meeting(_ id: String, language: String?, texts: [String]) throws -> (URL, MeetingTranscript) {
        let folder = root.appendingPathComponent(id, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var metadata = MeetingMetadata(id: id, startedAt: "2026-11-17T12:00:00Z", startedHostNs: 0)
        metadata.language = language
        try JSONEncoder().encode(metadata).write(to: folder.appendingPathComponent("metadata.json"))
        let turns = texts.enumerated().map { index, text in
            MeetingTranscript.Turn(
                startSeconds: Double(index * 20), endSeconds: Double(index * 20 + 19),
                speaker: index % 2 == 0 ? .me : .call, text: text)
        }
        let transcript = MeetingTranscript(model: "m", createdAt: "", turns: turns)
        try transcript.save(to: folder)
        return (folder, transcript)
    }

    private let englishTexts = [
        "Thanks for joining, let's go through the launch plan.",
        "Sure. Priya said she will send the budget by Friday.",
        "Okay, I'll send the deck to everyone tomorrow.",
        "Let's check the numbers again next week.",
    ]

    @MainActor
    private func actions(_ engine: FakeEngine) -> MeetingActions {
        let actions = MeetingActions(runtime: engine.runtime, gemmaReady: { engine.ready })
        actions.setEngineReady(true)
        return actions
    }

    // MARK: - The checks

    func test_an_item_with_a_quote_in_its_turn_is_kept() {
        let texts = [0: "Okay, I'll send the deck to everyone tomorrow."]
        let kept = item(task: "Send the deck", due: "tomorrow", turn: 0, quote: "I'll send the deck to everyone tomorrow")
        XCTAssertEqual(ActionChecker.verify([kept], turnTexts: texts), [kept])
    }

    func test_a_fabricated_quote_is_dropped() {
        let texts = [0: "Okay, I'll send the deck to everyone tomorrow.", 1: "Sounds good."]
        let invented = item(task: "Book the venue", turn: 0, quote: "I'll book the venue")
        let wrongTurn = item(task: "Send the deck", turn: 1, quote: "I'll send the deck")
        let noTurn = item(task: "Send the deck", turn: 7, quote: "I'll send the deck")
        XCTAssertEqual(ActionChecker.verify([invented, wrongTurn, noTurn], turnTexts: texts), [])
    }

    func test_a_due_not_in_the_quote_becomes_nil() {
        let texts = [0: "Okay, I'll send the deck to everyone tomorrow."]
        let checked = ActionChecker.verify(
            [item(task: "Send the deck", due: "Friday", turn: 0, quote: "I'll send the deck")], turnTexts: texts)
        XCTAssertEqual(checked.count, 1)
        XCTAssertNil(checked.first?.due)
        let inQuote = ActionChecker.verify(
            [item(task: "Send the deck", due: "Tomorrow", turn: 0, quote: "send the deck to everyone tomorrow")],
            turnTexts: texts)
        XCTAssertEqual(inQuote.first?.due, "Tomorrow")
    }

    func test_an_owner_name_nobody_said_becomes_unassigned() {
        let texts = [
            0: "Priya said she will send the budget by Friday.", 1: "Okay, I'll send the deck.",
            2: "We also need the same planning doc reviewed.",
        ]
        let said = item(owner: "Priya", task: "Send the budget", turn: 0, quote: "she will send the budget")
        let speaker = item(owner: "You", task: "Send the deck", turn: 1, quote: "I'll send the deck")
        let call = item(owner: "Call", task: "Send the deck", turn: 1, quote: "Okay, I'll send the deck")
        let nobody = item(owner: "unassigned", task: "Review the planning doc", turn: 2, quote: "the same planning doc reviewed")
        XCTAssertEqual(ActionChecker.verify([said, speaker, call, nobody], turnTexts: texts), [said, speaker, call, nobody])

        // a name nobody said keeps the task, with no owner
        let guessed = item(owner: "Rahul", task: "Send the budget", turn: 0, quote: "she will send the budget")
        XCTAssertEqual(ActionChecker.verify([guessed], turnTexts: texts).map(\.owner), ["unassigned"])
        // inside another word is not the name: Al in "also", Ann in "planning", Sam in "same", Ed in "need"
        for name in ["Al", "Ann", "Sam", "Ed"] {
            let checked = ActionChecker.verify(
                [item(owner: name, task: "Review the planning doc", turn: 2, quote: "the same planning doc reviewed")],
                turnTexts: texts)
            XCTAssertEqual(checked.map(\.owner), ["unassigned"], name)
        }
        // pronouns and generic words are nobody's name; `You` only exactly
        for generic in ["Me", "I", "We", "us", "you", "YOU", "someone", "Everyone", "team"] {
            let checked = ActionChecker.verify(
                [item(owner: generic, task: "Review the planning doc", turn: 2, quote: "We also need the same")],
                turnTexts: texts)
            XCTAssertEqual(checked.map(\.owner), ["unassigned"], generic)
        }
        // a name in Han in a Chinese turn
        let zh = [0: "好的，小王明天把报告发给你。"]
        XCTAssertEqual(
            ActionChecker.verify([item(owner: "小王", task: "发报告", turn: 0, quote: "小王明天把报告发给你")], turnTexts: zh)
                .map(\.owner), ["小王"])
        // a quote failure still drops the item, whoever the owner
        XCTAssertEqual(
            ActionChecker.verify(
                [item(owner: "Priya", task: "Send the budget", turn: 1, quote: "she will send the budget")],
                turnTexts: texts), [])
    }

    func test_a_tiny_quote_or_a_task_not_in_its_turn_is_dropped() {
        let texts = [
            0: "Thanks for joining, this is the plan. Okay, I think we're done.",
            1: "好的，我明天把报告发给你。",
            2: "Let's bathe decking boards later.",
        ]
        // a one-word and a two-word quote say nothing: an invented task with them is dropped
        for quote in ["I", "Okay", "the plan", "we're done"] {
            XCTAssertEqual(
                ActionChecker.verify([item(task: "Book the venue", turn: 0, quote: quote)], turnTexts: texts), [], quote)
        }
        // one and three Chinese characters are too short
        for quote in ["我", "好的我"] {
            XCTAssertEqual(ActionChecker.verify([item(task: "发报告", turn: 1, quote: quote)], turnTexts: texts), [], quote)
        }
        // long enough and really there: kept
        XCTAssertEqual(
            ActionChecker.verify([item(task: "Make the plan", turn: 0, quote: "this is the plan")], turnTexts: texts).count, 1)
        XCTAssertEqual(
            ActionChecker.verify([item(task: "发报告", turn: 1, quote: "把报告发给你")], turnTexts: texts).count, 1)
        // word boundaries: "the deck" is not in "bathe decking"
        XCTAssertEqual(
            ActionChecker.verify([item(task: "Board the deck", turn: 2, quote: "bathe deck")], turnTexts: texts), [])
        XCTAssertEqual(
            ActionChecker.verify([item(task: "Boards", turn: 2, quote: "Let's bathe the deck")], turnTexts: texts), [])
        // a real quote with a task whose words are nowhere in it or its turn: dropped
        XCTAssertEqual(
            ActionChecker.verify([item(task: "Book the venue", turn: 0, quote: "this is the plan")], turnTexts: texts), [])
        XCTAssertEqual(
            ActionChecker.verify([item(task: "订机票", turn: 1, quote: "把报告发给你")], turnTexts: texts), [])
        // one Han name in an English meeting does not make English matching space-free
        let mixed = [0: "Bathe decking now, 王 said."]
        XCTAssertEqual(
            ActionChecker.verify([item(task: "Clean the deck", turn: 0, quote: "bathe deck ing now")], turnTexts: mixed), [])
    }

    func test_duplicates_merge() {
        let texts = [0: "Okay, I'll send the deck to everyone tomorrow.", 1: "Yes, I'll send the deck."]
        let first = item(task: "Send the deck.", turn: 0, quote: "I'll send the deck")
        let again = item(task: "send  the DECK", due: "tomorrow", turn: 0, quote: "send the deck to everyone tomorrow")
        let later = item(task: "Send the deck", turn: 1, quote: "I'll send the deck")
        let other = item(owner: "Call", task: "Send the deck", turn: 1, quote: "I'll send the deck")
        let merged = ActionChecker.verify([first, again, later, other], turnTexts: texts)
        XCTAssertEqual(merged.count, 2, "same owner and task once; another owner stays")
        XCTAssertEqual(merged[0].turn, 0)
        XCTAssertEqual(merged[0].quote, "I'll send the deck")
        XCTAssertEqual(merged[0].due, "tomorrow", "a due from a duplicate fills the kept item's")
        XCTAssertEqual(merged[1].owner, "Call")
    }

    func test_bengali_quote_matches_after_normalisation() {
        // decomposed vowel sign in the turn, punctuation and spacing that differ in the quote
        let turn = "ঠিক আছে,   আমি কালকে রিপোর্টটা   পাঠিয়ে দেব।".decomposedStringWithCanonicalMapping
        let texts = [0: turn]
        let quote = "আমি কালকে রিপোর্টটা পাঠিয়ে দেব".precomposedStringWithCanonicalMapping
        let kept = item(task: "রিপোর্ট পাঠানো", due: "কালকে", turn: 0, quote: quote)
        let checked = ActionChecker.verify([kept], turnTexts: texts)
        XCTAssertEqual(checked.count, 1)
        XCTAssertEqual(checked.first?.due, "কালকে")
        XCTAssertEqual(
            ActionChecker.verify([item(task: "x", turn: 0, quote: "আমি রিপোর্টটা পাঠাব")], turnTexts: texts), [])
        // Chinese: spaces do not count
        let zh = [0: "好的，我明天把报告发给你。"]
        XCTAssertEqual(
            ActionChecker.verify([item(task: "发报告", turn: 0, quote: "我明天 把报告 发给你")], turnTexts: zh).count, 1)
    }

    // MARK: - Windows

    private func turns(_ texts: [String]) -> [MeetingTranscript.Turn] {
        texts.enumerated().map { index, text in
            MeetingTranscript.Turn(
                startSeconds: Double(index), endSeconds: Double(index) + 1, speaker: index % 2 == 0 ? .me : .call,
                text: text)
        }
    }

    private func assertWindows(_ texts: [String], language: String, file: StaticString = #filePath, line: UInt = #line) {
        let input = turns(texts)
        let windows = ActionWindows.windows(turns: input, language: language)
        XCTAssertFalse(windows.isEmpty, file: file, line: line)
        let system = MeetingActionsPrompt.system(language: language)
        // the largest note there can be
        let note = MeetingActionsPrompt.note(
            (0..<200).map { item(task: "task number \($0) " + String(repeating: "কথা ", count: 20), turn: 0, quote: "q") })
        for window in windows {
            let user = MeetingActionsPrompt.user(window, note: note)
            XCTAssertLessThan(
                GemmaTokenBudget.promptTokens(system: system, user: user), MeetingActionsPrompt.promptBudget,
                "\(language): a window stays under the prompt budget", file: file, line: line)
            XCTAssertGreaterThan(
                GemmaTokenBudget.context - GemmaTokenBudget.promptTokens(system: system, user: user)
                    - GemmaTokenBudget.margin, 1500, "room for the answer", file: file, line: line)
        }
        // every turn once, in order, on turn boundaries (a split turn's parts are consecutive)
        let flat = windows.flatMap { $0 }
        var rebuilt: [Int: [String]] = [:]
        var order: [Int] = []
        for piece in flat {
            if order.last != piece.index { order.append(piece.index) }
            rebuilt[piece.index, default: []].append(piece.text)
        }
        XCTAssertEqual(order, Array(0..<texts.count), "\(language): every turn once, in order", file: file, line: line)
        for (index, text) in texts.enumerated() {
            let squeezed = { (s: String) in s.filter { !$0.isWhitespace } }
            XCTAssertEqual(
                squeezed(rebuilt[index]!.joined(separator: " ")), squeezed(text), "turn \(index) whole",
                file: file, line: line)
            let pieces = flat.filter { $0.index == index }
            if pieces.count == 1 {
                XCTAssertNil(pieces[0].part, file: file, line: line)
            } else {
                XCTAssertEqual(pieces.map(\.part), (1...pieces.count).map { $0 }, file: file, line: line)
                XCTAssertTrue(pieces.allSatisfy { $0.parts == pieces.count }, file: file, line: line)
            }
            XCTAssertTrue(pieces.allSatisfy { $0.speaker == input[index].speaker }, file: file, line: line)
        }
    }

    func test_windows_cover_every_turn_once_on_turn_boundaries_and_stay_under_the_token_budget() {
        let english = (0..<40).map { t in (0..<60).map { "word\(t)x\($0)" }.joined(separator: " ") + "." }
        assertWindows(english, language: "en")
        XCTAssertGreaterThan(ActionWindows.windows(turns: turns(english), language: "en").count, 1)

        let bengali = (0..<40).map { t in (0..<60).map { "কথা\(t)ক\($0)" }.joined(separator: " ") + "।" }
        assertWindows(bengali, language: "bn")
        // the same words in Bengali make more windows than in English
        XCTAssertGreaterThan(
            ActionWindows.windows(turns: turns(bengali), language: "bn").count,
            ActionWindows.windows(turns: turns(english), language: "en").count)

        let chinese = (0..<40).map { _ in String(repeating: "我们明天开会讨论预算。", count: 20) }
        assertWindows(chinese, language: "zh")

        // one giant turn in the middle is split into numbered parts that keep its index
        var giant = english.prefix(3).map { $0 }
        giant.append((0..<3000).map { "huge\($0)" }.joined(separator: " ") + ".")
        giant.append("Done.")
        assertWindows(giant, language: "en")
        let pieces = ActionWindows.windows(turns: turns(giant), language: "en").flatMap { $0 }.filter { $0.index == 3 }
        XCTAssertGreaterThan(pieces.count, 1)
        let user = MeetingActionsPrompt.user([pieces[0]], note: "")
        XCTAssertTrue(user.contains("[3] Call (part 1 of \(pieces.count)): huge0 "), user.prefix(200).description)

        let giantBengali = [(0..<2000).map { "কথা\($0)" }.joined(separator: " ")]
        assertWindows(giantBengali, language: "bn")
        let giantChinese = [String(repeating: "我们明天开会讨论预算", count: 400)]
        assertWindows(giantChinese, language: "zh")
    }

    // MARK: - The prompt and the parser

    func test_the_prompt_asks_for_a_json_array_in_the_meeting_language() {
        let system = MeetingActionsPrompt.system(language: "bn")
        XCTAssertTrue(system.contains("Bengali"))
        XCTAssertTrue(system.contains("JSON array"))
        XCTAssertTrue(system.contains("unassigned"))
        XCTAssertTrue(system.contains("Never guess a name"))
        XCTAssertTrue(MeetingActionsPrompt.system(language: "auto").contains("the language of the transcript"))
        XCTAssertTrue(MeetingActionsPrompt.system(language: "en").contains("English"))
        let window = ActionWindows.windows(turns: turns(["Hello.", "I'll send it."]), language: "en")[0]
        let user = MeetingActionsPrompt.user(window, note: "")
        XCTAssertTrue(user.contains("[0] You: Hello."))
        XCTAssertTrue(user.contains("[1] Call: I'll send it."))
    }

    /// The checker drops quotes under 3 words ("will email"): the prompt asks for the clause.
    func test_the_prompt_asks_for_the_whole_clause_as_the_quote() {
        XCTAssertTrue(
            MeetingActionsPrompt.system(language: "en").contains(
                "quote: the whole clause the item comes from (several words, at least three), including any due "
                    + "date, copied exactly from that turn."))
    }

    /// A lowercase "call" is not the Call speaker: it maps to unassigned as "you" does; "Call" stays.
    func test_a_lowercase_call_owner_is_unassigned() {
        let turns = [0: "Okay, I'll send the deck tomorrow."]
        XCTAssertEqual(ActionChecker.owner("Call", turns: turns), "Call")
        for raw in ["call", "CALL", " call "] {
            XCTAssertEqual(ActionChecker.owner(raw, turns: turns), "unassigned", raw)
        }
        XCTAssertTrue(ActionChecker.genericOwners.contains("call"))
    }

    func test_a_code_fenced_answer_parses() {
        let answer = """
            Here are the items:
            ```json
            [{"kind":"action","owner":"You","task":"Send the deck","due":null,"turn":2,"quote":"I'll send the deck"},
             {"kind":"followup","owner":"unassigned","task":"Check [the] numbers","due":"next week","turn":"3","quote":"check the numbers"}]
            ```
            Let me know [if] you need more.
            """
        let items = ActionAnswer.parse(answer)
        XCTAssertEqual(items?.count, 2)
        XCTAssertEqual(items?[0], item(task: "Send the deck", turn: 2, quote: "I'll send the deck"))
        XCTAssertEqual(items?[1].kind, .followup)
        XCTAssertEqual(items?[1].turn, 3)
        XCTAssertEqual(items?[1].due, "next week")
        XCTAssertEqual(ActionAnswer.parse("Turn [2] has it: []"), [])
        XCTAssertNil(ActionAnswer.parse("I could not find anything."))
        XCTAssertNil(ActionAnswer.parse("[{\"kind\": \"action\", "))
    }

    func test_the_file_round_trips_with_snake_case_keys() throws {
        let file = MeetingActionsFile(
            model: "gemma", language: "bn", createdAt: "2026-11-17T12:00:00Z",
            items: [item(task: "t", turn: 1, quote: "q")])
        try file.save(to: root)
        let raw = try String(contentsOf: root.appendingPathComponent(MeetingActionsFile.fileName), encoding: .utf8)
        XCTAssertTrue(raw.contains("\"schema_version\" : 1"))
        XCTAssertTrue(raw.contains("\"created_at\""))
        XCTAssertTrue(raw.contains("\"due\" : null"), "a due that is not there is written as null")
        XCTAssertEqual(MeetingActionsFile.load(from: root), file)
    }

    // MARK: - The queue

    @MainActor
    func test_a_transcript_with_no_tasks_writes_an_empty_items_array() async throws {
        let engine = FakeEngine()
        let (folder, _) = try meeting("m1", language: "bn", texts: ["নমস্কার।", "ভালো আছি।"])
        let actions = actions(engine)
        var finished: [String] = []
        actions.onFinished = { finished.append($0) }
        actions.enqueue(directory: folder)
        await waitUntil("finished") { finished == ["m1"] }
        let file = try XCTUnwrap(MeetingActionsFile.load(from: folder))
        XCTAssertEqual(file.items, [])
        XCTAssertEqual(file.language, "bn")
        XCTAssertEqual(file.model, EngineLlmRuntime.modelLabel)
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.appendingPathComponent("actions.partial.json").path))
        XCTAssertNil(actions.jobs["m1"])
        XCTAssertTrue(actions.isIdle)
    }

    @MainActor
    func test_items_are_checked_and_written() async throws {
        let engine = FakeEngine()
        engine.actions = { command in
            FakeEngine.text(command, """
                [{"kind":"action","owner":"You","task":"Send the deck","due":"tomorrow","turn":2,"quote":"I'll send the deck to everyone tomorrow"},
                 {"kind":"action","owner":"Priya","task":"Send the budget","due":"Friday","turn":1,"quote":"she will send the budget by Friday"},
                 {"kind":"action","owner":"Rahul","task":"Book a room","due":null,"turn":0,"quote":"let's go through the launch plan"},
                 {"kind":"followup","owner":"unassigned","task":"Check the numbers","due":"next month","turn":3,"quote":"check the numbers again"},
                 {"kind":"action","owner":"You","task":"Invent","due":null,"turn":3,"quote":"I will invent this"}]
                """)
        }
        let (folder, _) = try meeting("m1", language: "en", texts: englishTexts)
        let actions = actions(engine)
        var finished = false
        actions.onFinished = { _ in finished = true }
        actions.enqueue(directory: folder)
        await waitUntil("finished") { finished }
        let items = try XCTUnwrap(MeetingActionsFile.load(from: folder)).items
        XCTAssertEqual(items.map(\.task), ["Send the deck", "Send the budget", "Check the numbers"])
        XCTAssertEqual(items[2].due, nil)
        let request = try XCTUnwrap(engine.actionRequests.first)
        XCTAssertEqual(request["system"] as? String, MeetingActionsPrompt.system(language: "en"))
        XCTAssertTrue((request["user"] as? String)?.contains("[2] You: Okay, I'll send the deck") == true)
        let maxTokens = try XCTUnwrap(request["max_tokens"] as? Int)
        XCTAssertGreaterThan(maxTokens, 1500)
        XCTAssertLessThanOrEqual(
            maxTokens + GemmaTokenBudget.promptTokens(system: request["system"] as! String, user: request["user"] as! String),
            GemmaTokenBudget.context)
    }

    @MainActor
    func test_invalid_json_gets_one_repair_retry_then_no_file() async throws {
        let engine = FakeEngine()
        engine.actions = { FakeEngine.text($0, "Sure! The action items are: send the deck.") }
        let (folder, _) = try meeting("m1", language: "en", texts: englishTexts)
        let actions = actions(engine)
        actions.enqueue(directory: folder)
        await waitUntil("failed") { if case .failed = actions.jobs["m1"] { return true } else { return false } }
        XCTAssertEqual(engine.actionRequests.count, 2, "one repair retry")
        XCTAssertTrue((engine.actionRequests[1]["user"] as? String)?.contains("Return only the JSON array") == true)
        XCTAssertNil(MeetingActionsFile.load(from: folder))
        XCTAssertTrue(actions.isIdle)

        // a repair that works writes the file
        let engine2 = FakeEngine()
        var asked = 0
        engine2.actions = { command in
            asked += 1
            return FakeEngine.text(command, asked == 1 ? "[{\"kind\": " : "[]")
        }
        let (folder2, _) = try meeting("m2", language: "en", texts: englishTexts)
        let actions2 = self.actions(engine2)
        var finished = false
        actions2.onFinished = { _ in finished = true }
        actions2.enqueue(directory: folder2)
        await waitUntil("finished") { finished }
        XCTAssertEqual(MeetingActionsFile.load(from: folder2)?.items, [])
    }

    @MainActor
    func test_an_engine_error_fails_writes_no_file_and_is_retryable() async throws {
        let engine = FakeEngine()
        engine.actions = { ["type": "llm_complete", "id": $0["id"] as! String, "error": "Not enough free memory"] }
        let (folder, _) = try meeting("m1", language: "bn", texts: ["আমি কালকে রিপোর্টটা পাঠিয়ে দেব।"])
        let actions = actions(engine)
        var failed: [String] = []
        actions.onFailed = { failed.append($0) }
        actions.enqueue(directory: folder)
        await waitUntil("failed") { failed == ["m1"] }
        XCTAssertEqual(actions.jobs["m1"], .failed("Not enough free memory"))
        XCTAssertNil(MeetingActionsFile.load(from: folder))
        XCTAssertEqual(MeetingActionsProgress.load(from: folder)?.error, "Not enough free memory")

        // not resumed at launch
        let relaunch = self.actions(engine)
        relaunch.resumePending(in: root)
        await settle()
        XCTAssertNil(relaunch.jobs["m1"])

        // asked again: runs
        engine.actions = { FakeEngine.text($0, "[]") }
        var finished = false
        actions.onFinished = { _ in finished = true }
        actions.enqueue(directory: folder)
        await waitUntil("finished") { finished }
        XCTAssertEqual(MeetingActionsFile.load(from: folder)?.items, [])
        XCTAssertNil(actions.jobs["m1"])
    }

    @MainActor
    func test_a_quit_resumes_from_the_partial_file() async throws {
        let engine = FakeEngine()
        engine.actions = { _ in nil }  // never answered: the app quits mid-request
        let (folder, _) = try meeting("m1", language: "bn", texts: ["আমি কালকে রিপোর্টটা পাঠিয়ে দেব।"])
        let first = actions(engine)
        first.enqueue(directory: folder)
        await waitUntil("asked") { engine.actionRequests.count == 1 }
        XCTAssertTrue(FileManager.default.fileExists(atPath: folder.appendingPathComponent("actions.partial.json").path))
        first.shutdown()

        let engine2 = FakeEngine()
        engine2.actions = { command in
            FakeEngine.text(command, """
                [{"kind":"action","owner":"You","task":"রিপোর্ট পাঠানো","due":"কালকে","turn":0,"quote":"আমি কালকে রিপোর্টটা পাঠিয়ে দেব"}]
                """)
        }
        let relaunch = actions(engine2)
        var finished = false
        relaunch.onFinished = { _ in finished = true }
        relaunch.resumePending(in: root)
        await waitUntil("resumed") { finished }
        XCTAssertEqual(MeetingActionsFile.load(from: folder)?.items.map(\.due), ["কালকে"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.appendingPathComponent("actions.partial.json").path))
    }

    @MainActor
    func test_the_quote_check_uses_the_cleaned_text_when_there_is_one() async throws {
        let engine = FakeEngine()
        let (folder, transcript) = try meeting(
            "m1", language: "en", texts: ["Um so so I I'll uh send the the deck tomorrow", "Great."])
        let cleaned = CleanedTranscript(
            source: CleanupSource(transcript), runtime: "r", adapterSHA256: "", createdAt: "", chunks: 1, rawChunks: 0,
            turns: [.init(text: "So I'll send the deck tomorrow.", source: .cleaned), .init(text: "Great.", source: .cleaned)],
            language: "en")
        try cleaned.save(to: folder)
        engine.actions = { command in
            FakeEngine.text(command, """
                [{"kind":"action","owner":"You","task":"Send the deck","due":"tomorrow","turn":0,"quote":"I'll send the deck tomorrow"}]
                """)
        }
        let actions = actions(engine)
        var finished = false
        actions.onFinished = { _ in finished = true }
        actions.enqueue(directory: folder)
        await waitUntil("finished") { finished }
        XCTAssertTrue((engine.actionRequests[0]["user"] as? String)?.contains("[0] You: So I'll send the deck tomorrow.") == true)
        XCTAssertEqual(MeetingActionsFile.load(from: folder)?.items.count, 1, "quoted from the cleaned line: kept")
        XCTAssertFalse(
            ActionChecker.verify(
                [item(task: "Send the deck", turn: 0, quote: "I'll send the deck tomorrow")],
                turnTexts: [0: transcript.turns[0].text]
            ).count == 1, "the raw turn would not contain it")
    }

    // MARK: - Stale actions

    @MainActor
    func test_a_retranscription_during_the_job_discards_the_stale_result_and_runs_again() async throws {
        let engine = FakeEngine()
        var held: [String: Any]?
        engine.actions = { command in
            if held == nil {
                held = command
                return nil
            }
            return FakeEngine.text(command, "[]")
        }
        let (folder, _) = try meeting("m1", language: "bn", texts: ["আমি কালকে রিপোর্টটা পাঠিয়ে দেব।"])
        let actions = actions(engine)
        var finished = 0
        actions.onFinished = { _ in finished += 1 }
        actions.enqueue(directory: folder)
        await waitUntil("asked") { held != nil }
        // the re-transcription swaps in a new transcript and removes what was made from the old
        let new = MeetingTranscript(
            model: "m", createdAt: "",
            turns: [.init(startSeconds: 0, endSeconds: 5, speaker: .call, text: "তুমি পরশু বাজেটটা পাঠিয়ে দিও।")])
        try new.save(to: folder)
        for name in MeetingTranscriber.derivedFiles { try? FileManager.default.removeItem(at: folder.appendingPathComponent(name)) }
        engine.runtime.handle(FakeEngine.text(held!, "[]"))
        await waitUntil("ran again") { finished == 1 }
        XCTAssertEqual(engine.actionRequests.count, 2, "asked again")
        XCTAssertTrue((engine.actionRequests[1]["user"] as? String)?.contains("বাজেটটা") == true, "on the new transcript")
        XCTAssertEqual(MeetingActionsFile.load(from: folder)?.source, MeetingActions.source(output: folder))
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.appendingPathComponent("actions.partial.json").path))
    }

    @MainActor
    func test_a_stale_actions_file_is_replaced_and_a_current_one_is_not_run_again() async throws {
        let engine = FakeEngine()
        let (folder, _) = try meeting("m1", language: "bn", texts: ["আমি কালকে রিপোর্টটা পাঠিয়ে দেব।"])
        let actions = actions(engine)
        var finished = 0
        actions.onFinished = { _ in finished += 1 }
        actions.enqueue(directory: folder)
        await waitUntil("first") { finished == 1 }
        XCTAssertNotNil(MeetingActionsFile.load(from: folder)?.source)

        // up to date: not run again
        actions.enqueue(directory: folder)
        await settle()
        XCTAssertEqual(engine.actionRequests.count, 1)

        // a new transcript (re-transcribed) with the old actions.json still there: replaced
        try MeetingTranscript(
            model: "m", createdAt: "",
            turns: [.init(startSeconds: 0, endSeconds: 5, speaker: .me, text: "আমি পরশু বাজেটটা পাঠিয়ে দেব।")]
        ).save(to: folder)
        actions.enqueue(directory: folder)
        await waitUntil("replaced") { finished == 2 }
        XCTAssertEqual(engine.actionRequests.count, 2)
        XCTAssertEqual(MeetingActionsFile.load(from: folder)?.source, MeetingActions.source(output: folder))

        // a file from before `source`: current while the transcript is not newer, stale after
        var old = try XCTUnwrap(MeetingActionsFile.load(from: folder))
        old.source = nil
        try old.save(to: folder)
        let files = FileManager.default
        let transcriptPath = folder.appendingPathComponent(MeetingTranscript.fileName).path
        let actionsPath = folder.appendingPathComponent(MeetingActionsFile.fileName).path
        try files.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -60)], ofItemAtPath: transcriptPath)
        actions.enqueue(directory: folder)
        await settle()
        XCTAssertEqual(engine.actionRequests.count, 2, "an older file of this transcript stays")
        try files.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -120)], ofItemAtPath: actionsPath)
        actions.enqueue(directory: folder)
        await waitUntil("old file replaced") { finished == 3 }
        XCTAssertEqual(engine.actionRequests.count, 3)
    }

    // MARK: - After cleanup

    @MainActor
    private func cleaner(_ engine: FakeEngine, available: Bool = true, adapter: Bool = true) -> MeetingCleaner {
        let cleaner = MeetingCleaner(
            environment: .init(
                available: { available }, physicalMemory: { 32 << 30 }, availableMemory: { 8 << 30 },
                makeRuntime: {
                    guard adapter else { throw CleanupSetupError.baseModel }
                    return (AdapterRuntime(), "sha")
                },
                gemmaRuntime: { engine.runtime }, gemmaReady: { engine.ready }))
        cleaner.setEngineReady(true)
        cleaner.setDictationQuiet(true)
        return cleaner
    }

    @MainActor
    private func link(_ engine: FakeEngine, ready: Bool) -> GemmaModelLink {
        let link = GemmaModelLink()
        link.send = { engine.sent.append($0) }
        link.handle(["type": "gemma", "state": ready ? "ready" : "absent"])
        return link
    }

    @MainActor
    func test_actions_run_for_english_meetings_when_gemma_is_ready_and_wait_or_skip_otherwise() async throws {
        // English, Gemma not installed: skipped, nothing downloaded, nothing asked
        let engine = FakeEngine()
        engine.ready = false
        let link = link(engine, ready: false)
        let transcriber = MeetingTranscriber()
        let cleaner = cleaner(engine)
        let actions = MeetingActions(runtime: engine.runtime, gemmaReady: { link.state == .ready })
        actions.setEngineReady(true)
        MeetingPipeline.connect(
            transcriber: transcriber, cleaner: cleaner, actions: actions, link: link, meetings: root, changed: {})
        let (english, _) = try meeting("en1", language: "en", texts: englishTexts)
        var cleaned = false
        let chain = cleaner.onFinished
        cleaner.onFinished = { cleaned = true; chain?($0) }
        cleaner.enqueue(directory: english)
        await waitUntil("cleaned") { cleaned }
        await settle()
        XCTAssertNil(actions.jobs["en1"])
        XCTAssertNil(MeetingActionsFile.load(from: english))
        XCTAssertEqual(engine.actionRequests.count, 0)
        XCTAssertFalse(engine.sent.contains { $0["cmd"] as? String == "gemma_fetch" }, "never a download")
        XCTAssertFalse(FileManager.default.fileExists(atPath: english.appendingPathComponent("actions.partial.json").path))

        // a Gemma-language meeting waits for the model and runs once it is ready
        let (bengali, _) = try meeting("bn1", language: "bn", texts: ["আমি কালকে রিপোর্টটা পাঠিয়ে দেব।"])
        actions.enqueue(directory: bengali)
        await settle()
        XCTAssertEqual(actions.jobs["bn1"], .queued)
        XCTAssertEqual(engine.actionRequests.count, 0)
        engine.ready = true
        link.handle(["type": "gemma", "state": "ready"])
        var done: [String] = []
        let chained = actions.onFinished
        actions.onFinished = { done.append($0); chained?($0) }
        actions.gemmaStateChanged()
        await waitUntil("ran") { done == ["bn1"] }
        await settle()
        XCTAssertEqual(engine.actionRequests.count, 1, "once")
        XCTAssertNotNil(MeetingActionsFile.load(from: bengali))

        // English with Gemma ready: runs after its cleanup
        let (english2, _) = try meeting("en2", language: "en", texts: englishTexts)
        cleaned = false
        cleaner.enqueue(directory: english2)
        await waitUntil("english actions") { done.contains("en2") }
        XCTAssertEqual(engine.actionRequests.count, 2)
        XCTAssertNotNil(MeetingActionsFile.load(from: english2))
    }

    /// I9: an English meeting whose cleanup ends while the model's server is starting (`loading`)
    /// is not skipped as "not installed": its job waits and runs once the model is ready.
    @MainActor
    func test_an_english_meeting_finishing_while_gemma_loads_queues_its_actions() async throws {
        let engine = FakeEngine()
        engine.ready = false
        let link = link(engine, ready: true)
        link.handle(["type": "gemma", "state": "loading", "msg": "Starting the meeting model"])
        XCTAssertEqual(link.state, .loading)
        let actions = MeetingActions(
            runtime: engine.runtime, gemmaReady: { link.state == .ready },
            gemmaInstalled: { [.ready, .loading].contains(link.state) })
        actions.setEngineReady(true)
        let (english, _) = try meeting("en-loading", language: "en", texts: englishTexts)
        actions.enqueue(directory: english)
        await settle()
        XCTAssertEqual(actions.jobs["en-loading"], .queued)
        XCTAssertEqual(engine.actionRequests.count, 0, "nothing asked before ready")
        var done: [String] = []
        actions.onFinished = { done.append($0) }
        engine.ready = true
        link.handle(["type": "gemma", "state": "ready"])
        actions.gemmaStateChanged()
        await waitUntil("ran") { done == ["en-loading"] }
        XCTAssertEqual(engine.actionRequests.count, 1)
        // absent is still a skip
        link.handle(["type": "gemma", "state": "absent"])
        let (other, _) = try meeting("en-absent", language: "en", texts: englishTexts)
        actions.enqueue(directory: other)
        XCTAssertNil(actions.jobs["en-absent"])
    }

    @MainActor
    func test_actions_run_on_the_raw_transcript_when_cleanup_is_unavailable_or_fails() async throws {
        let engine = FakeEngine()
        let link = link(engine, ready: true)
        // the adapter cannot be made: the English cleanup fails
        let cleaner = cleaner(engine, adapter: false)
        let actions = MeetingActions(runtime: engine.runtime, gemmaReady: { link.state == .ready })
        actions.setEngineReady(true)
        let transcriber = MeetingTranscriber()
        MeetingPipeline.connect(
            transcriber: transcriber, cleaner: cleaner, actions: actions, link: link, meetings: root, changed: {})
        var done: [String] = []
        let chained = actions.onFinished
        actions.onFinished = { done.append($0); chained?($0) }
        let (failing, _) = try meeting("m1", language: "en", texts: englishTexts)
        cleaner.enqueue(directory: failing)
        await waitUntil("actions after a failed cleanup") { done == ["m1"] }
        XCTAssertTrue((engine.actionRequests[0]["user"] as? String)?.contains("[1] Call: Sure. Priya said") == true)
        if case .failed = cleaner.jobs["m1"] {} else { XCTFail("the cleanup failed") }

        // cleanup not available at all: the transcript goes straight to actions
        let unavailable = self.cleaner(engine, available: false)
        let actions2 = MeetingActions(runtime: engine.runtime, gemmaReady: { link.state == .ready })
        actions2.setEngineReady(true)
        let transcriber2 = MeetingTranscriber()
        MeetingPipeline.connect(
            transcriber: transcriber2, cleaner: unavailable, actions: actions2, link: link, meetings: root,
            changed: {})
        var done2: [String] = []
        let chained2 = actions2.onFinished
        actions2.onFinished = { done2.append($0); chained2?($0) }
        let (raw, _) = try meeting("m2", language: "en", texts: englishTexts)
        _ = raw
        transcriber2.onFinished?("m2")
        await waitUntil("actions without cleanup") { done2 == ["m2"] }
    }

    @MainActor
    func test_release_is_sent_once_when_every_queue_is_idle() async throws {
        let engine = FakeEngine()
        let link = link(engine, ready: true)
        var gate: [CheckedContinuation<Void, Never>] = []
        var holding = true
        engine.actions = { command in
            // hold the first meeting's answer until the second one is queued
            if holding {
                Task { @MainActor in
                    await withCheckedContinuation { gate.append($0) }
                    engine.runtime.handle(FakeEngine.text(command, "[]"))
                }
                return nil
            }
            return FakeEngine.text(command, "[]")
        }
        let cleaner = cleaner(engine)
        let actions = MeetingActions(runtime: engine.runtime, gemmaReady: { link.state == .ready })
        actions.setEngineReady(true)
        let transcriber = MeetingTranscriber()
        MeetingPipeline.connect(
            transcriber: transcriber, cleaner: cleaner, actions: actions, link: link, meetings: root, changed: {})
        var done: [String] = []
        let chained = actions.onFinished
        actions.onFinished = { done.append($0); chained?($0) }
        let releases = { engine.sent.filter { $0["cmd"] as? String == "gemma_release" }.count }

        let (a, _) = try meeting("a", language: "bn", texts: ["আমি কালকে রিপোর্টটা পাঠিয়ে দেব।"])
        let (b, _) = try meeting("b", language: "bn", texts: ["ঠিক আছে।"])
        cleaner.enqueue(directory: a)
        await waitUntil("a asked") { engine.actionRequests.count == 1 }
        cleaner.enqueue(directory: b)
        await settle()
        XCTAssertEqual(releases(), 0, "not while a queue has work")
        holding = false
        for waiter in gate { waiter.resume() }
        await waitUntil("both done") { done == ["a", "b"] }
        await settle()
        XCTAssertEqual(releases(), 1, "once, when everything is idle")
        await settle()
        XCTAssertEqual(releases(), 1)
    }
}

@MainActor
private final class AdapterRuntime: MeetingCleanupRuntime {
    var label: String { "adapter" }
    func start() async throws {}
    func complete(system: String, user: String, maxTokens: Int) async throws -> String { user + "\nTL;DR: x" }
    func setPaused(_ paused: Bool) {}
    func stop() {}
}
