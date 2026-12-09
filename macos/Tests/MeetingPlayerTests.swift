import AppKit
import XCTest

@testable import PhononBar

/// The Notes player: a click always ends in the state the button shows, the
/// scrubber's jump sticks, and closing the window silences it.
@MainActor
final class MeetingPlayerTests: XCTestCase {
    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("player-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    /// A 6 s meeting: one mic track of 1 s chunks of a tone.
    private func makeNote() throws -> MeetingNote {
        let folder = directory.appendingPathComponent("Meetings/p1", isDirectory: true)
        let rate = 8_000
        let chunks = 6
        let trackFolder = folder.appendingPathComponent("mic", isDirectory: true)
        try FileManager.default.createDirectory(at: trackFolder, withIntermediateDirectories: true)
        for index in 0..<chunks {
            var data = ChunkedWavWriter.header(samples: rate, rate: rate)
            for n in 0..<rate {
                let value = Int16(8_000 * sin(Double(n) * 2 * .pi * 440 / Double(rate)))
                withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
            }
            try data.write(to: trackFolder.appendingPathComponent(ChunkedWavWriter.fileName(index)))
        }
        var metadata = MeetingMetadata(
            id: "p1", startedAt: "2026-11-04T08:30:00Z", startedHostNs: 0)
        metadata.sampleRate = rate
        metadata.micChunks = (0..<chunks).map {
            MeetingChunk(
                index: $0, file: ChunkedWavWriter.fileName($0), startSample: Int64($0 * rate),
                sampleCount: Int64(rate))
        }
        metadata.micStartOffsetSamples = 0
        return MeetingNote(metadata: metadata, directory: folder)
    }

    private func wait(
        _ what: String, timeout: TimeInterval = 10, until condition: () -> Bool
    ) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() {
            if Date() > deadline { XCTFail("timed out waiting for \(what)"); return }
            try await Task.sleep(nanoseconds: 20_000_000)
        }
    }

    func testPlayThenPauseBeforeTheAudioLoadedStaysSilent() async throws {
        let note = try makeNote()
        let player = MeetingPlayer()
        player.toggle(note)
        XCTAssertTrue(player.playing)
        player.toggle(note)  // second click while the first is still loading
        XCTAssertFalse(player.playing)
        try await Task.sleep(nanoseconds: 1_500_000_000)
        XCTAssertFalse(player.playing)
        XCTAssertFalse(player.isAudible, "the overtaken start must not begin playing")
    }

    func testPlayingFlagTracksTheAudio() async throws {
        let note = try makeNote()
        let player = MeetingPlayer()
        player.toggle(note)
        try await wait("audio to start") { player.isAudible }
        XCTAssertTrue(player.playing)
        player.toggle(note)
        XCTAssertFalse(player.playing)
        XCTAssertFalse(player.isAudible)
        player.toggle(note)
        try await wait("audio to resume") { player.isAudible }
        XCTAssertTrue(player.playing)
        player.stop()
    }

    func testClosingTheWindowSilencesIt() async throws {
        let note = try makeNote()
        let player = MeetingPlayer()
        player.toggle(note)
        try await wait("audio to start") { player.isAudible }
        let window = NSWindow(
            contentRect: .init(x: 0, y: 0, width: 10, height: 10), styleMask: [.titled],
            backing: .buffered, defer: true)
        window.isReleasedWhenClosed = false
        NotificationCenter.default.post(name: NSWindow.willCloseNotification, object: window)
        XCTAssertFalse(player.playing)
        XCTAssertFalse(player.isAudible)
    }

    func testClosingAPanelLeavesItPlaying() async throws {
        let note = try makeNote()
        let player = MeetingPlayer()
        player.toggle(note)
        try await wait("audio to start") { player.isAudible }
        let panel = NSPanel(
            contentRect: .init(x: 0, y: 0, width: 10, height: 10), styleMask: [.titled],
            backing: .buffered, defer: true)
        panel.isReleasedWhenClosed = false
        NotificationCenter.default.post(name: NSWindow.willCloseNotification, object: panel)
        XCTAssertTrue(player.playing)
        player.stop()
    }

    func testSeekWhilePlayingSticksAndPlaybackContinuesFromThere() async throws {
        let note = try makeNote()
        let player = MeetingPlayer()
        player.toggle(note)
        try await wait("audio to start") { player.isAudible }
        player.seek(note, to: 0.75)
        XCTAssertEqual(player.position, 4.5, accuracy: 1e-9)
        try await Task.sleep(nanoseconds: 300_000_000)
        XCTAssertGreaterThanOrEqual(player.position, 4.4, "the play head must not fall back")
        XCTAssertTrue(player.isAudible)
        player.stop()
    }

    func testSeekBeforePlayStartsFromThere() async throws {
        let note = try makeNote()
        let player = MeetingPlayer()
        player.seek(note, to: 0.5)
        XCTAssertEqual(player.position, 3, accuracy: 1e-9)
        player.toggle(note)
        try await wait("audio to start") { player.isAudible }
        XCTAssertGreaterThanOrEqual(player.position, 2.9)
        player.stop()
    }

    func testPlayAfterTheEndStartsOver() async throws {
        let note = try makeNote()
        let player = MeetingPlayer()
        player.toggle(note)
        try await wait("audio to start") { player.isAudible }
        player.seek(note, to: 0.97)
        try await wait("the meeting to end", timeout: 10) { !player.playing }
        XCTAssertFalse(player.isAudible)
        player.toggle(note)
        XCTAssertTrue(player.playing)
        try await wait("audio to restart") { player.isAudible }
        XCTAssertLessThan(player.position, 2, "a finished meeting replays from the top")
        player.stop()
    }
}
