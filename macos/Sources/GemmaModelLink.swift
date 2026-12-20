import Foundation

/// Where the language model (Gemma) stands, as the engine reports it
/// (`{"type":"gemma","state":...}`).
enum GemmaState: Equatable {
    /// The engine has not said yet (it is starting, or restarting).
    case unknown
    /// The model files are not installed.
    case absent
    /// A download the user started, 0...1.
    case downloading(Double)
    /// A server is starting (or waiting for memory: see `GemmaModelLink.message`).
    case loading
    /// The files are installed and checked. The server itself starts with the first job.
    case ready
    case error(String)
    /// This Mac has too little memory for the model.
    case tooSmall
}

/// The bar's view of the engine's language model: asks for its status and shows what comes
/// back. It never downloads by itself: `{"cmd":"gemma_fetch"}` is sent from `download()` and
/// from nowhere else, and `download()` is called only from the download sheet's buttons.
@MainActor
final class GemmaModelLink: ObservableObject {
    /// The size of the download (the runtime and the model): what the sheet tells the user.
    nonisolated static let downloadBytes: Int64 = 3_398_849_280
    /// What the engine says while a job waits for free memory (state `loading`).
    nonisolated static let waitingForMemory = "Waiting for memory"

    @Published private(set) var state: GemmaState = .unknown
    /// The engine's last note with the state ("Waiting for memory", an error's text).
    @Published private(set) var message = ""
    /// The engine's memory reading while a Gemma job waits or runs (its `memory` object); nil
    /// when the last status carried none (the host is idle) or the engine is gone.
    @Published private(set) var memory: GemmaMemory?
    /// When `memory` came.
    private(set) var memoryAt: Date?
    var now: () -> Date = Date.init
    /// Sends a command to the engine.
    var send: (([String: Any]) -> Void)?
    /// The state changed to a different one (a download's progress step counts).
    var onStateChange: ((GemmaState) -> Void)?

    /// Ask the engine where the model stands. Never downloads.
    func refresh() {
        send?(["cmd": "gemma_status"])
    }

    /// Start the download. Only the download sheet's button calls this; the engine never starts
    /// one by itself. Nothing is sent while one runs, once the model is there, or on a Mac too
    /// small for it.
    func download() {
        switch state {
        case .downloading, .ready, .tooSmall: return
        case .unknown, .absent, .loading, .error: break
        }
        send?(["cmd": "gemma_fetch"])
    }

    /// Let go of the model's memory (stop the server) until the next job needs it.
    func release() {
        send?(["cmd": "gemma_release"])
    }

    /// The engine went away: nothing is known until it is back and asked again.
    func engineStopped() {
        message = ""
        memory = nil
        memoryAt = nil
        state = .unknown
    }

    func handle(_ event: [String: Any]) {
        guard let parsed = Self.parse(event) else { return }
        message = parsed.message
        let reading = GemmaMemory.parse(event["memory"])
        if reading != memory { memory = reading }
        memoryAt = reading == nil ? nil : now()
        guard parsed.state != state else { return }
        state = parsed.state
        onStateChange?(parsed.state)
    }

    /// `{"type":"gemma","state":"absent|downloading|ready|loading|error|too_small","pct":0...1,
    /// "msg":...}`, or nil for any other event or a state this build does not know.
    nonisolated static func parse(_ event: [String: Any]) -> (state: GemmaState, message: String)? {
        guard event["type"] as? String == "gemma", let name = event["state"] as? String else { return nil }
        let message = event["msg"] as? String ?? ""
        switch name {
        case "absent": return (.absent, message)
        case "downloading":
            let pct = (event["pct"] as? NSNumber)?.doubleValue ?? 0
            return (.downloading(min(max(pct, 0), 1)), message)
        case "loading": return (.loading, message)
        case "ready": return (.ready, message)
        case "error": return (.error(message.isEmpty ? "The language model stopped." : message), message)
        case "too_small": return (.tooSmall, message)
        default: return nil
        }
    }
}
