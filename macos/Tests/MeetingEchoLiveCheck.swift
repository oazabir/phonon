import XCTest

@testable import PhononBar

/// A recorded meeting transcribed again on the real speech sidecar, with or without the echo
/// fix, opt in only. Point it at a COPY of a meeting folder:
///
///     PHONON_ECHO_LIVE_DIR=<copy of Meetings/<id>> PHONON_ECHO_LIVE_OUT=<empty folder> \
///     PHONON_ECHO_LIVE_PYTHON=<the sidecar environment's python3> \
///     PHONON_ECHO_LIVE_SIDECAR=<sidecar/asr_server.py> PHONON_ECHO_LIVE_FIX=on|off \
///         swift test --filter MeetingEchoLiveCheck
///
/// Runs `MeetingTranscriber` itself; only the engine between it and the sidecar is stood in
/// for (it passes a span through, as phonon-core does). Writes transcript.json and .txt to OUT.
/// Prints counts and timings, never text.
final class MeetingEchoLiveCheck: XCTestCase {
    private final class Sidecar {
        private let process = Process()
        private let input = Pipe()
        private let output = Pipe()
        private var buffer = Data()

        init(python: String, script: String) throws {
            process.executableURL = URL(fileURLWithPath: python)
            process.arguments = [script]
            process.standardInput = input
            process.standardOutput = output
            // its log is not kept
            process.standardError = FileHandle.nullDevice
            try process.run()
        }

        /// The next event of one of `types`; nil when the sidecar is gone.
        func next(_ types: Set<String>) -> [String: Any]? {
            while true {
                while let end = buffer.firstIndex(of: 0x0A) {
                    let line = Data(buffer[buffer.startIndex..<end])
                    buffer.removeSubrange(buffer.startIndex...end)
                    guard let event = try? JSONSerialization.jsonObject(with: line) as? [String: Any],
                        let type = event["type"] as? String, types.contains(type)
                    else { continue }
                    return event
                }
                let data = output.fileHandleForReading.availableData
                if data.isEmpty { return nil }
                buffer.append(data)
            }
        }

        func send(_ command: [String: Any]) throws {
            var data = try JSONSerialization.data(withJSONObject: command)
            data.append(0x0A)
            try input.fileHandleForWriting.write(contentsOf: data)
        }

        func stop() { process.terminate() }
    }

    @MainActor
    func testTranscribeARecordedMeeting() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["PHONON_ECHO_LIVE_DIR"], let outPath = env["PHONON_ECHO_LIVE_OUT"],
            let python = env["PHONON_ECHO_LIVE_PYTHON"], let script = env["PHONON_ECHO_LIVE_SIDECAR"]
        else { throw XCTSkip("set PHONON_ECHO_LIVE_DIR, _OUT, _PYTHON and _SIDECAR to run") }
        let fix = env["PHONON_ECHO_LIVE_FIX"] != "off"
        let folder = URL(fileURLWithPath: path, isDirectory: true)
        let out = URL(fileURLWithPath: outPath, isDirectory: true)
        let metadata = try JSONDecoder().decode(
            MeetingMetadata.self, from: Data(contentsOf: folder.appendingPathComponent("metadata.json")))
        XCTAssertEqual(metadata.effectiveLanguage, "en", "this check stands in for the Parakeet path only")

        let sidecar = try Sidecar(python: python, script: script)
        defer { sidecar.stop() }
        XCTAssertNotNil(sidecar.next(["ready"]), "the sidecar started")

        var queue: [[String: Any]] = []
        var heard = false
        var finished = false
        let transcriber = MeetingTranscriber()
        transcriber.outputDirectory = { _ in out }
        transcriber.runAnalysis = { work, done in done(work()) }
        if !fix { transcriber.echoEligible = { _, _, _ in false } }
        transcriber.send = { queue.append($0) }
        transcriber.onFinished = { _ in
            finished = true
            // the progress file is still there
            heard = MeetingTranscriptProgress.load(from: out)?.echoHeard == true
        }
        let started = Date()
        transcriber.enqueue(directory: folder, replace: false)
        transcriber.setEngineReady(true)
        var spans = 0
        while !queue.isEmpty {
            var command = queue.removeFirst()
            command["cmd"] = "transcribe_span"
            try sidecar.send(command)
            var reply = try XCTUnwrap(sidecar.next(["span", "error"]), "an answer")
            XCTAssertEqual(reply["type"] as? String, "span", "\(reply["msg"] ?? "")")
            reply["type"] = "meeting_span"
            spans += 1
            transcriber.handle(reply)
        }
        XCTAssertTrue(finished)
        let transcript = try XCTUnwrap(MeetingTranscript.load(from: out))
        try transcript.plainText.write(
            to: out.appendingPathComponent("transcript.txt"), atomically: true, encoding: .utf8)
        print(
            String(
                format: "ECHO transcribe fix %@: %d spans, echo heard %@, %d turns, %d words, %.0f s taken",
                fix ? "on" : "off", spans, heard ? "yes" : "no", transcript.turns.count, transcript.wordCount,
                Date().timeIntervalSince(started)))
    }
}
