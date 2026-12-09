import XCTest

@testable import PhononBar

/// The echo text check (SPEC "Meeting notes", speaker echo): "You" sentences
/// that only repeat what the call said at the same moment. All text here is invented.
final class CallRepeatFilterTests: XCTestCase {
    private func sentence(_ start: Double, _ end: Double, _ text: String) -> TimedSentence {
        TimedSentence(start: start, end: end, text: text)
    }

    private func kept(_ mic: [TimedSentence], _ call: [TimedSentence]) -> [String] {
        CallRepeatFilter.remove(mic, call: call).kept.map(\.text)
    }

    func testASentenceTheCallSaidAtTheSameTimeIsDropped() {
        let text = "The garden show opens on Saturday and the tickets are at the gate."
        let result = CallRepeatFilter.remove(
            [sentence(10, 15, text)], call: [sentence(10.1, 15.2, text)])
        XCTAssertTrue(result.kept.isEmpty)
        XCTAssertEqual(result.removedWords, 13)
    }

    func testAnEchoWithAFewMisheardWordsIsDropped() {
        let call = sentence(20, 25, "And after that we can paint the fence and we can fix the old gate.")
        let echo = sentence(20, 25, "And after that we can paint the fence and fix the cold gate.")
        XCTAssertEqual(kept([echo], [call]), [])
    }

    func testAnEchoSpreadOverTwoCallSentencesIsDropped() {
        let call = [sentence(30, 32, "We bought the paint."), sentence(32, 35, "The brushes arrive on Monday.")]
        let echo = sentence(30, 35, "We bought the paint, the brushes arrive on Monday.")
        XCTAssertEqual(kept([echo], call), [])
    }

    func testTheUsersOwnWordsAtTheSameTimeAreKept() {
        let call = sentence(40, 44, "The garden show opens on Saturday.")
        let own = sentence(41, 45, "I can bring the ladder if someone drives me there.")
        XCTAssertEqual(kept([own], [call]), [own.text])
    }

    func testAReplyThatQuotesPartOfTheCallIsKept() {
        let call = sentence(50, 54, "Can you water the roses before Friday?")
        let reply = sentence(54.5, 59, "Before Friday is tight, but my neighbour can probably water them for me.")
        XCTAssertEqual(kept([reply], [call]), [reply.text])
    }

    func testALongRunCopiedFromTheCallLeavesAMixedSentence() {
        let call = sentence(60, 66, "the nursery delivers the new soil to the back door early next week")
        let mixed = sentence(
            60, 72,
            "the nursery delivers the new soil to the back door early next week so I will leave the side entrance "
                + "unlocked and put a note on the shed for whoever arrives first")
        XCTAssertEqual(
            kept([mixed], [call]),
            ["so I will leave the side entrance unlocked and put a note on the shed for whoever arrives first"])
    }

    func testTheSameWordsLongAfterAreKept() {
        let text = "The garden show opens on Saturday."
        XCTAssertEqual(kept([sentence(100, 103, text)], [sentence(60, 63, text)]), [text])
    }

    func testShortAnswersAreKept() {
        let call = sentence(70, 71, "Yeah, okay.")
        XCTAssertEqual(kept([sentence(70.2, 71, "Yeah, okay.")], [call]), ["Yeah, okay."])
    }

    func testAThreeWordSentenceNeedsEveryWordRepeated() {
        let call = sentence(80, 82, "See you Monday.")
        XCTAssertEqual(kept([sentence(80, 82, "See you Monday.")], [call]), [])
        XCTAssertEqual(kept([sentence(80, 82, "See you Tuesday.")], [call]), ["See you Tuesday."])
    }

    func testOtherScriptsAreCompared() {
        let call = sentence(90, 94, "আমরা শনিবার সকালে বাগানে যাব।")
        XCTAssertEqual(kept([sentence(90, 94, "আমরা শনিবার সকালে বাগানে যাব")], [call]), [])
    }

    // MARK: - The transcript

    private func transcript(echoHeard: Bool?) -> [MeetingTranscript.Turn] {
        var progress = MeetingTranscriptProgress()
        let said = "The garden show opens on Saturday."
        progress.mic.sentences = [sentence(1, 4, said), sentence(5, 7, "I will bring the ladder.")]
        progress.system.sentences = [sentence(1, 4, said)]
        progress.echoHeard = echoHeard
        let metadata = MeetingMetadata(id: "m", startedAt: "2026-11-30T12:00:00Z", startedHostNs: 0)
        return TurnMerger.transcript(progress, metadata: metadata).turns
    }

    func testAMeetingWithEchoLosesTheRepeats() {
        XCTAssertEqual(
            transcript(echoHeard: true).map(\.text),
            ["The garden show opens on Saturday.", "I will bring the ladder."])
        XCTAssertEqual(transcript(echoHeard: true).map(\.speaker), [.call, .me])
    }

    /// Headphones: the mic never heard the call, so a repeat is the user's own.
    func testAMeetingWithoutEchoKeepsEverySentence() {
        XCTAssertEqual(transcript(echoHeard: nil).count, 3)
        XCTAssertEqual(transcript(echoHeard: false).count, 3)
    }
}
