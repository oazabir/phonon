import XCTest

@testable import PhononBar

/// The engine helper dying under the bar (a crash, a kill, a quit in progress) must cost a
/// restart, never the app: SIGPIPE is ignored, writes to the dead pipe are errors, the exit is
/// reported once, and a restarted engine works.
final class EngineClientTests: XCTestCase {
    private var logURL: URL!

    override func setUp() {
        super.setUp()
        PhononBarMain.ignoreBrokenPipes()
        logURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("phonon-engine-test-\(UUID().uuidString).log")
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: logURL)
        super.tearDown()
    }

    /// `/bin/cat` stands in for the engine: every line sent comes back as an event.
    private func echoClient() -> EngineClient {
        let client = EngineClient()
        client.executable = "/bin/cat"
        client.arguments = []
        client.logURL = logURL
        return client
    }

    func testSigpipeIsIgnored() {
        var current = sigaction()
        sigaction(SIGPIPE, nil, &current)
        XCTAssertEqual(unsafeBitCast(current.__sigaction_u.__sa_handler, to: Int.self), unsafeBitCast(SIG_IGN, to: Int.self))
    }

    func testKilledEngineIsReportedOnceAndARestartWorks() throws {
        let client = echoClient()
        var received: [[String: Any]] = []
        var exits = 0
        var echoed = expectation(description: "echo before the kill")
        client.onEvent = { event in
            received.append(event)
            echoed.fulfill()
        }
        let exited = expectation(description: "exit reported")
        client.onExit = {
            exits += 1
            exited.fulfill()
        }
        try client.start()
        client.send(["type": "first"])
        wait(for: [echoed], timeout: 5)

        // kill the engine mid-session, then keep writing as the bar would
        let pid = try XCTUnwrap(client.processIdentifier)
        kill(pid, SIGKILL)
        for index in 0..<50 {
            client.send(["type": "after-kill", "index": index, "pad": String(repeating: "x", count: 4096)])
            usleep(1000)
        }
        wait(for: [exited], timeout: 5)
        XCTAssertEqual(exits, 1)

        // recovery: a restarted engine answers again
        echoed = expectation(description: "echo after the restart")
        try client.start()
        client.send(["type": "second"])
        wait(for: [echoed], timeout: 5)
        XCTAssertEqual(received.last?["type"] as? String, "second")
        XCTAssertEqual(exits, 1)
        client.shutdown()
    }

    func testShutdownTwiceAndSendAfterShutdownAreSafe() throws {
        let client = echoClient()
        var exits = 0
        client.onExit = { exits += 1 }
        try client.start()
        client.send(["type": "hello"])
        client.shutdown()
        client.shutdown()  // the quit path and applicationWillTerminate both shut down
        client.send(["type": "late"])  // dropped, no write to the closed pipe
        RunLoop.main.run(until: Date().addingTimeInterval(0.3))
        XCTAssertEqual(exits, 0)  // a requested shutdown is not an engine loss
    }

    /// Quit frees the meeting model first: `gemma_release`, then `shutdown`, end of input, and a
    /// wait for the engine to exit on its own (here `cat` records the lines and exits at EOF).
    func testQuitSendsGemmaReleaseBeforeShutdownAndWaitsForTheExit() throws {
        let record = logURL.deletingPathExtension().appendingPathExtension("sent")
        defer { try? FileManager.default.removeItem(at: record) }
        let client = EngineClient()
        client.executable = "/bin/sh"
        client.arguments = ["-c", "cat > \"$0\"", record.path]
        client.logURL = logURL
        try client.start()
        let pid = try XCTUnwrap(client.processIdentifier)
        let started = Date()
        client.shutdown()
        XCTAssertLessThan(Date().timeIntervalSince(started), 0.9, "an engine that exits is not killed")
        let lines = try String(contentsOf: record, encoding: .utf8)
            .split(separator: "\n").map(String.init)
        XCTAssertEqual(lines, ["{\"cmd\":\"gemma_release\"}", "{\"cmd\":\"shutdown\"}"])
        XCTAssertFalse(Self.isRunning(pid), "exited on its own")
    }

    /// An engine that does not exit within the grace is terminated after it, with the release
    /// already sent.
    func testQuitTerminatesAnEngineThatOutstaysTheGrace() throws {
        let record = logURL.deletingPathExtension().appendingPathExtension("sent")
        defer { try? FileManager.default.removeItem(at: record) }
        let client = EngineClient()
        client.executable = "/bin/sh"
        client.arguments = ["-c", "cat > \"$0\"; sleep 30", record.path]
        client.logURL = logURL
        try client.start()
        let pid = try XCTUnwrap(client.processIdentifier)
        let started = Date()
        client.shutdown()
        let took = Date().timeIntervalSince(started)
        XCTAssertGreaterThanOrEqual(took, EngineClient.shutdownGrace - 0.05)
        XCTAssertLessThan(took, EngineClient.shutdownGrace + 1.0)
        let lines = try String(contentsOf: record, encoding: .utf8)
            .split(separator: "\n").map(String.init)
        XCTAssertEqual(lines.first, "{\"cmd\":\"gemma_release\"}")
        let gone = Date().addingTimeInterval(3)
        while Self.isRunning(pid) && Date() < gone { usleep(20_000) }
        XCTAssertFalse(Self.isRunning(pid), "terminated after the grace")
    }

    /// The pid runs (not gone, not a zombie waiting to be reaped).
    private static func isRunning(_ pid: Int32) -> Bool {
        let ps = Process()
        ps.executableURL = URL(fileURLWithPath: "/bin/ps")
        ps.arguments = ["-o", "stat=", "-p", String(pid)]
        let pipe = Pipe()
        ps.standardOutput = pipe
        try? ps.run()
        ps.waitUntilExit()
        let state = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return !state.isEmpty && !state.hasPrefix("Z")
    }

    func testEngineStderrGoesToTheLog() throws {
        let client = EngineClient()
        client.executable = "/bin/sh"
        client.arguments = ["-c", "echo 'engine said goodbye' >&2"]
        client.logURL = logURL
        let exited = expectation(description: "exit")
        client.onExit = { exited.fulfill() }
        try client.start()
        wait(for: [exited], timeout: 5)
        let log = try String(contentsOf: logURL, encoding: .utf8)
        XCTAssertTrue(log.contains("=== engine started"))
        XCTAssertTrue(log.contains("engine said goodbye"))
    }
}
