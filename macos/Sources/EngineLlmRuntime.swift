import Foundation

/// Why an engine completion did not come back with text.
enum EngineLlmError: LocalizedError, Equatable {
    /// The language model is not installed (or its state is not known yet).
    case notReady
    /// The engine answered with an error: too little memory on this Mac, the model not
    /// installed, a memory wait that timed out, a failed worker.
    case engine(String)
    /// The engine stopped or restarted with the request in flight.
    case engineStopped

    var errorDescription: String? {
        switch self {
        case .notReady: return "The language model is not ready."
        case .engine(let message): return "The language model could not clean this part: \(message)"
        case .engineStopped: return "The engine stopped before the language model answered."
        }
    }
}

/// Meeting cleanup on the engine's Gemma server (spec section 8): each chunk is one
/// `{"cmd":"llm_complete","id","system","user","max_tokens"}`, answered by
/// `{"type":"llm_complete","id","text"}` or `{"type":"llm_complete","id","error"}`. The engine
/// owns the server, its memory gate and the dictation holds, so starting, pausing and stopping
/// here send nothing; one instance serves every meeting.
@MainActor
final class EngineLlmRuntime: MeetingCleanupRuntime {
    nonisolated static let modelLabel = "gemma-4-e2b-it-q4_0"

    private let send: ([String: Any]) -> Void
    private let isReady: () -> Bool
    private var pending: [String: CheckedContinuation<String, Error>] = [:]
    private var counter = 0
    /// Ids from an earlier app run can never match this one's.
    private let prefix = "llm-" + UUID().uuidString.prefix(8).lowercased()

    /// `isReady`: whether the model is installed (`GemmaModelLink.state == .ready`).
    init(send: @escaping ([String: Any]) -> Void, isReady: @escaping () -> Bool = { true }) {
        self.send = send
        self.isReady = isReady
    }

    var label: String { Self.modelLabel }

    /// Requests sent and not answered yet.
    var pendingCount: Int { pending.count }

    func start() async throws {
        guard isReady() else { throw EngineLlmError.notReady }
    }

    func complete(system: String, user: String, maxTokens: Int) async throws -> String {
        counter += 1
        let id = "\(prefix)-\(counter)"
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                pending[id] = continuation
                send(["cmd": "llm_complete", "id": id, "system": system, "user": user, "max_tokens": maxTokens])
            }
        } onCancel: {
            Task { @MainActor [weak self] in self?.finish(id, with: .failure(CancellationError())) }
        }
    }

    /// The engine pauses Gemma itself during dictation.
    func setPaused(_ paused: Bool) {}

    /// The engine stops its server when the model is released; nothing to do per meeting.
    func stop() {}

    /// `{"type":"llm_complete"}`. An answer for an id that is not waiting (a stray, a duplicate,
    /// one from before a restart) is ignored.
    func handle(_ event: [String: Any]) {
        guard event["type"] as? String == "llm_complete", let id = event["id"] as? String else { return }
        if let error = event["error"] as? String {
            finish(id, with: .failure(EngineLlmError.engine(error)))
        } else if let text = event["text"] as? String {
            finish(id, with: .success(text))
        } else {
            finish(id, with: .failure(EngineLlmError.engine("no text in the answer")))
        }
    }

    /// The engine exited or restarted: nothing sent to it will be answered.
    func engineStopped() {
        let waiting = pending
        pending.removeAll()
        for continuation in waiting.values { continuation.resume(throwing: EngineLlmError.engineStopped) }
    }

    private func finish(_ id: String, with result: Result<String, Error>) {
        guard let continuation = pending.removeValue(forKey: id) else { return }
        continuation.resume(with: result)
    }
}
