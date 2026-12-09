import Foundation

/// After a call: the recording stops, its transcript is made, then it is cleaned, then its
/// action items are found, with no click (GOAL N5). The transcriber, the cleaner and the action
/// finder each keep their own progress file, so a quit at any point resumes at the next launch;
/// this joins them so the hand-offs survive a quit too. The Notes buttons stay as retries.
@MainActor
enum MeetingPipeline {
    /// A finished transcript goes to the cleaner (which waits for dictation to be quiet and for
    /// its memory gate), then to the action finder: after its cleanup, or right away when the
    /// meeting will not be cleaned, and on the raw text when its cleanup failed. `changed`
    /// reloads Notes after each step. Once every queue is idle after Gemma work, the model is
    /// released (`gemma_release`) so its server does not stay resident.
    static func connect(
        transcriber: MeetingTranscriber, cleaner: MeetingCleaner, actions: MeetingActions, link: GemmaModelLink,
        meetings: URL, changed: @escaping @MainActor () -> Void
    ) {
        let release = GemmaRelease(
            isIdle: { [weak transcriber, weak cleaner, weak actions] in
                (transcriber?.isIdle ?? true) && (cleaner?.isIdle ?? true) && (actions?.isIdle ?? true)
            },
            release: { [weak link] in link?.release() })
        func folder(_ id: String) -> URL { meetings.appendingPathComponent(id, isDirectory: true) }
        /// Gemma ran for this meeting (its language is not English: transcribed or cleaned by it).
        func usedGemma(_ id: String) -> Bool { MeetingCleaner.language(of: folder(id)) != MeetingLanguages.defaultCode }

        transcriber.onFinished = { [weak cleaner, weak actions] id in
            changed()
            if cleaner?.enqueue(directory: folder(id)) != true { actions?.enqueue(directory: folder(id)) }
            if usedGemma(id) { release.armed = true }
            release.settle()
        }
        cleaner.onFinished = { [weak actions] id in
            changed()
            actions?.enqueue(directory: folder(id))
            if usedGemma(id) { release.armed = true }
            release.settle()
        }
        // the cleanup failed: action items from the raw transcript
        cleaner.onFailed = { [weak actions] id in
            changed()
            actions?.enqueue(directory: folder(id))
            if usedGemma(id) { release.armed = true }
            release.settle()
        }
        actions.onFinished = { _ in
            changed()
            release.armed = true
            release.settle()
        }
        actions.onFailed = { _ in
            changed()
            release.armed = true
            release.settle()
        }
    }

    /// At launch: transcripts a quit interrupted, transcripts finished but not yet handed to the
    /// cleaner, then cleanups and action-item jobs a quit interrupted.
    static func resume(transcriber: MeetingTranscriber, cleaner: MeetingCleaner, actions: MeetingActions, meetings: URL) {
        transcriber.resumePending(in: meetings)
        cleaner.resumePending(in: meetings)
        actions.resumePending(in: meetings)
    }
}

/// Sends `gemma_release` once when every meeting queue is idle after Gemma work: the check runs
/// on the next main-actor turn, so hand-offs made in the same turn (a resume's loop) count as
/// work and several finishes in a row send one release.
@MainActor
final class GemmaRelease {
    /// Gemma work happened since the last release.
    var armed = false
    private var scheduled = false
    private let isIdle: () -> Bool
    private let release: () -> Void

    init(isIdle: @escaping () -> Bool, release: @escaping () -> Void) {
        self.isIdle = isIdle
        self.release = release
    }

    func settle() {
        guard armed, !scheduled else { return }
        scheduled = true
        Task { @MainActor [self] in
            scheduled = false
            guard armed, isIdle() else { return }
            armed = false
            release()
        }
    }
}
