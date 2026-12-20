import Foundation

/// Transcribes recorded meetings both while recording is in progress and after it stops, one
/// at a time through the engine's meeting queue (`{"cmd":"meeting_span"}`, answered by
/// `{"type":"meeting_span"}`). While a meeting records, closed chunks roll into spans once buffered
/// and each finished span updates `transcript.partial.json`, `transcript.txt`, and
/// `Meetings/latest.txt`; after the recording stops, any trailing tail is finished and
/// `transcript.json` is written. The engine decides when each span may use the speech model, so a
/// dictation always goes first. Logs carry meeting ids, counts and timings only, never what was
/// said.
@MainActor
final class MeetingTranscriber {
    /// Sends a command to the engine.
    var send: (([String: Any]) -> Void)?
    var onJobsChanged: (([String: MeetingTranscriptionJob]) -> Void)?
    /// A meeting's transcript.json is written.
    var onFinished: ((String) -> Void)?
    /// Where a meeting's transcript files go: its own folder (a check can point elsewhere).
    var outputDirectory: (URL) -> URL = MeetingTranscriber.defaultOutput

    /// Where a meeting's transcript files go by default: its own folder.
    nonisolated static func defaultOutput(_ directory: URL) -> URL { directory }

    /// Whether a mic span holds the call played through the speakers (CallEcho.swift): the
    /// meeting's transcript then drops "You" lines that repeat the call.
    var echoHeard: @Sendable (MeetingSpan, MeetingMetadata, URL) -> Bool = {
        MeetingEcho.heard(span: $0, metadata: $1, directory: $2)
    }
    /// Whether a span can be analysed at all (cheap: metadata and two file checks). Spans that
    /// cannot go out at once.
    var echoEligible: (MeetingSpan, MeetingMetadata, URL) -> Bool = {
        MeetingEcho.canHear(span: $0, metadata: $1, directory: $2)
    }
    /// Runs the echo analysis (a minute of both tracks) off the main thread and hands its
    /// result back on the main thread.
    var runAnalysis: (@escaping @Sendable () -> Bool, @escaping @Sendable (Bool) -> Void) -> Void = {
        work, done in
        DispatchQueue.global(qos: .utility).async {
            let result = work()
            DispatchQueue.main.async { done(result) }
        }
    }
    /// Bumped for every analysis started: a result for an older one (the engine went away and
    /// the span was planned again) is dropped.
    private var analysisToken = 0

    /// Where a re-transcription writes until it is complete (the old transcript stays beside it).
    static let stagingName = "retranscribe"
    /// Files made from a transcript, which a new transcript makes stale.
    static let derivedFiles = [
        CleanedTranscript.fileName, MeetingCleanupProgress.fileName, MeetingActionsFile.fileName,
        MeetingActionsProgress.fileName,
    ]
    /// Meetings whose current or queued run is a replacement for an existing transcript.
    private var replacing: Set<String> = []
    /// The language metadata.json had before a "Transcribe in..." replacement wrote the new one
    /// (`language`: nil when the key was absent), by meeting id: put back when the replacement
    /// ends without its swap (stopped, failed, unreadable), so the old transcript keeps the
    /// language its Clean up and action items are run in.
    private var replacedLanguage: [String: MeetingLanguageRestore] = [:]

    private func staging(_ directory: URL) -> URL {
        outputDirectory(directory).appendingPathComponent(Self.stagingName, isDirectory: true)
    }

    private func output(for directory: URL) -> URL {
        replacing.contains(directory.lastPathComponent) ? staging(directory) : outputDirectory(directory)
    }

    private func endReplacement(_ directory: URL) {
        let id = directory.lastPathComponent
        let restore = replacedLanguage.removeValue(forKey: id)
        guard replacing.remove(id) != nil else { return }
        try? FileManager.default.removeItem(at: staging(directory))
        if let restore { Self.writeLanguage(restore.language, in: directory) }
    }

    /// Set (or, for nil, remove) metadata.json's `language`, keeping its other keys.
    private static func writeLanguage(_ language: String?, in directory: URL) {
        let url = directory.appendingPathComponent("metadata.json")
        guard let data = try? Data(contentsOf: url),
            var object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else { return }
        object["language"] = language
        guard let out = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else { return }
        try? out.write(to: url, options: .atomic)
    }
    /// Whether the Gemma model can take a span now. A meeting in a Gemma language (anything but
    /// English) waits, as `.waitingForModel`, until it can; English meetings never ask.
    var gemmaReady: () -> Bool = { true }

    private(set) var jobs: [String: MeetingTranscriptionJob] = [:] {
        didSet { if jobs != oldValue { onJobsChanged?(jobs) } }
    }
    private var waiting: [URL] = []
    /// Gemma-language meetings held back until `gemmaReady()`; they go to the front of the
    /// line when `gemmaStateChanged()` finds it true.
    private var parked: [URL] = []
    private var current: Job?
    private var liveMetadata: [String: MeetingMetadata] = [:]
    private(set) var engineReady = false

    private struct Job {
        let id: String
        let directory: URL
        let output: URL
        var metadata: MeetingMetadata
        var live: Bool
        var progress: MeetingTranscriptProgress
        var inFlight: (id: String, span: MeetingSpan)?
        let started = Date()
        var spans = 0
        var dictatedWordsRemoved = 0
    }

    var isIdle: Bool { current == nil && waiting.isEmpty && parked.isEmpty }

    /// The user paused the processing (the progress panel): no span is sent and no meeting
    /// starts; a span in flight that comes back "released" is put back. Clearing it sends the
    /// span at the saved cursor.
    /// The span that was in flight when Pause sent `gemma_release`: its "released" answer puts
    /// it back, whether or not the user resumed before the answer came.
    private var releasePendingSpan: String?

    /// Pause sent `gemma_release`: the span in flight (if any) will come back "released".
    func releaseSent() {
        releasePendingSpan = current?.inFlight?.id
    }

    var isPaused = false {
        didSet {
            guard isPaused != oldValue, !isPaused else { return }
            if current == nil { startNext() } else { sendNextSpan() }
        }
    }

    /// Stop: the meeting's remaining transcription is cancelled for now. Its progress file keeps
    /// the cursor and gets the user-stopped marker (`MeetingProcessingText.stopped` as its
    /// error), so `resumePending` leaves it and Notes offers Transcribe, which goes on from the
    /// cursor. A queued or parked meeting is taken out of line the same way. A re-transcription
    /// ends as a failed one does: the old transcript stays and the staged run is dropped.
    func stop(meetingID id: String) {
        if let job = current, job.id == id {
            releasePendingSpan = nil
            var progress = job.progress
            progress.error = MeetingProcessingText.stopped
            if replacing.contains(id) {
                endReplacement(job.directory)
            } else {
                try? progress.save(to: job.output)
            }
            NSLog("phonon meeting transcript: \(id) stopped by the user after \(job.spans) spans")
            current = nil
            jobs[id] = nil
            startNext()
            return
        }
        let lined = (waiting + parked).first { $0.lastPathComponent == id }
        waiting.removeAll { $0.lastPathComponent == id }
        parked.removeAll { $0.lastPathComponent == id }
        guard let directory = lined else { return }
        if replacing.contains(id) {
            endReplacement(directory)
        } else {
            let output = outputDirectory(directory)
            var progress = MeetingTranscriptProgress.load(from: output) ?? MeetingTranscriptProgress()
            progress.error = MeetingProcessingText.stopped
            try? FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
            try? progress.save(to: output)
        }
        NSLog("phonon meeting transcript: \(id) taken out of line by the user")
        jobs[id] = nil
    }

    /// Update (or start tracking) a live recording so closed chunks stream into `transcript.txt`
    /// and `Meetings/latest.txt` while the call is still under way.
    func updateLive(directory: URL, metadata: MeetingMetadata) {
        let id = directory.lastPathComponent
        let output = outputDirectory(directory)
        guard
            !FileManager.default.fileExists(
                atPath: output.appendingPathComponent(MeetingTranscript.fileName).path)
        else { return }
        liveMetadata[id] = metadata
        if var job = current, job.id == id {
            job.metadata = metadata
            job.live = true
            current = job
            sendNextSpan()
            return
        }
        try? FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let textURL = output.appendingPathComponent(MeetingTranscript.textFileName)
        if !FileManager.default.fileExists(atPath: textURL.path) {
            let progress = MeetingTranscriptProgress.load(from: output) ?? MeetingTranscriptProgress()
            try? TurnMerger.transcript(progress, metadata: metadata).saveText(
                to: output, metadata: metadata, status: .recording)
            MeetingTranscriptFiles.updateLatestText(for: output, id: id, metadata: metadata)
        }
        if !waiting.contains(where: { $0.lastPathComponent == id }) {
            waiting.append(directory)
            jobs[id] = .running(0)
            startNext()
        }
    }

    /// Cancel and forget a discarded live recording (Undo).
    func cancel(directory: URL) {
        let id = directory.lastPathComponent
        let output = outputDirectory(directory)
        liveMetadata.removeValue(forKey: id)
        waiting.removeAll { $0.lastPathComponent == id }
        if current?.id == id { current = nil }
        jobs[id] = nil
        if output.lastPathComponent == id {
            MeetingTranscriptFiles.refreshLatestTextAfterRemoval(
                of: id, root: output.deletingLastPathComponent())
        }
        startNext()
    }

    /// Transcribe the meeting in `directory` (after its recording stopped, or from the Notes
    /// button), resuming from its progress file when there is one.
    ///
    /// `replace` transcribes again over a finished transcript: the run works in a staging folder
    /// and the old transcript (and its cleaned copy) stays until the new one is complete. A
    /// meeting parked for the Gemma model is taken out of the park and lined up again, so a new
    /// language (its metadata.json is read again when it starts) takes effect. `restoring`: the
    /// language metadata.json had before this replacement's new one, put back if the
    /// replacement ends without its swap (the first one given is kept while it is replacing).
    func enqueue(directory: URL, replace: Bool = false, restoring: MeetingLanguageRestore? = nil) {
        let id = directory.lastPathComponent
        let wasLive = liveMetadata.removeValue(forKey: id) != nil
        if wasLive {
            if var job = current, job.id == id {
                job.live = false
                if let fresh = Self.loadMetadata(from: directory) { job.metadata = fresh }
                if job.metadata.micChunks.isEmpty && job.metadata.systemChunks.isEmpty {
                    dropEmptyJob(job)
                    return
                }
                try? writeText(job, status: .transcribing)
                current = job
                if job.inFlight == nil { sendNextSpan() }
                return
            }
            if waiting.contains(where: { $0.lastPathComponent == id }) {
                startNext()
                return
            }
        }
        guard current?.id != id, !waiting.contains(where: { $0.lastPathComponent == id }) else {
            return
        }
        parked.removeAll { $0.lastPathComponent == id }
        let output = outputDirectory(directory)
        let hasTranscript = FileManager.default.fileExists(
            atPath: output.appendingPathComponent(MeetingTranscript.fileName).path)
        if replace {
            if let restoring, replacedLanguage[id] == nil, !replacing.contains(id) {
                replacedLanguage[id] = restoring
            }
            replacing.insert(id)
            try? FileManager.default.removeItem(at: staging(directory))
        } else if hasTranscript {
            return
        }
        waiting.append(directory)
        jobs[id] = .queued
        startNext()
    }

    /// The engine is up (its `ready` event) or gone. A span in flight to an engine that went
    /// away is sent again once the next one is ready.
    func setEngineReady(_ ready: Bool) {
        engineReady = ready
        if !ready {
            current?.inFlight = nil
            releasePendingSpan = nil
            return
        }
        if current == nil { startNext() } else { sendNextSpan() }
    }

    /// The Gemma model's state changed (ready, loading, absent): meetings waiting for it start
    /// if it can take them now.
    func gemmaStateChanged() {
        guard !parked.isEmpty, gemmaReady() else { return }
        waiting = parked + waiting
        parked = []
        startNext()
    }

    /// Meetings whose transcription a quit or crash interrupted (a progress file without an
    /// error and no transcript): picked up again at launch. A progress file beside a written
    /// transcript means the quit came after the transcript and before its hand-off to cleanup
    /// (`finish` drops the file only after `onFinished`): the hand-off is made now.
    func resumePending(in root: URL, fileManager: FileManager = .default) {
        let folders =
            (try? fileManager.contentsOfDirectory(
                at: root, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])) ?? []
        for folder in folders.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            guard MeetingNote.isMeetingDirectory(folder, fileManager: fileManager) else { continue }
            let output = outputDirectory(folder)
            // a re-transcription a quit interrupted starts over if asked again; the old stays
            try? fileManager.removeItem(at: staging(folder))
            guard let progress = MeetingTranscriptProgress.load(from: output) else { continue }
            let marker = output.appendingPathComponent(MeetingTranscriptProgress.fileName)
            if fileManager.fileExists(atPath: output.appendingPathComponent(MeetingTranscript.fileName).path) {
                onFinished?(folder.lastPathComponent)
                try? fileManager.removeItem(at: marker)
                continue
            }
            guard progress.error == nil else { continue }
            enqueue(directory: folder)
        }
    }

    /// Leave a progress marker for a meeting whose recording stopped as the app quit, so the
    /// next launch transcribes it.
    nonisolated static func markPending(directory: URL) {
        guard MeetingTranscriptProgress.load(from: directory) == nil else { return }
        try? MeetingTranscriptProgress().save(to: directory)
    }

    private static func loadMetadata(from directory: URL) -> MeetingMetadata? {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("metadata.json")) else {
            return nil
        }
        return try? JSONDecoder().decode(MeetingMetadata.self, from: data)
    }

    private func startNext() {
        guard current == nil, !isPaused, !waiting.isEmpty else { return }
        let directory = waiting.removeFirst()
        let id = directory.lastPathComponent
        let output = output(for: directory)
        let isLive = liveMetadata[id] != nil
        guard let metadata = liveMetadata[id] ?? Self.loadMetadata(from: directory) else {
            liveMetadata.removeValue(forKey: id)
            endReplacement(directory)
            jobs[id] = .failed("This meeting's metadata.json could not be read.")
            startNext()
            return
        }
        // A live recording is never parked: its spans are heard as they are recorded.
        if !isLive, metadata.effectiveLanguage != "en", !gemmaReady(),
            !(metadata.micChunks.isEmpty && metadata.systemChunks.isEmpty)
        {
            // Gemma is not ready: the recording waits (English meetings behind it go on).
            parked.append(directory)
            jobs[id] = .waitingForModel
            startNext()
            return
        }
        if metadata.micChunks.isEmpty && metadata.systemChunks.isEmpty && !isLive {
            // A recording that never started: nothing to hear, and Notes does not list it.
            endReplacement(directory)
            try? FileManager.default.removeItem(
                at: output.appendingPathComponent(MeetingTranscriptProgress.fileName))
            jobs[id] = nil
            startNext()
            return
        }
        var progress = MeetingTranscriptProgress.load(from: output) ?? MeetingTranscriptProgress()
        progress.error = nil
        let job = Job(
            id: id, directory: directory, output: output, metadata: metadata, live: isLive,
            progress: progress)
        do {
            try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
            try progress.save(to: output)
            try writeText(job, status: isLive ? .recording : .transcribing)
        } catch {
            liveMetadata.removeValue(forKey: id)
            endReplacement(directory)
            jobs[id] = .failed("Could not save transcription progress: \(error.localizedDescription)")
            startNext()
            return
        }
        NSLog(
            "phonon meeting transcript: \(id) started (mic at \(progress.mic.cursor), "
                + "system at \(progress.system.cursor)\(isLive ? ", live" : ""))")
        current = job
        sendNextSpan()
    }

    private func dropEmptyJob(_ job: Job) {
        try? FileManager.default.removeItem(
            at: job.output.appendingPathComponent(MeetingTranscriptProgress.fileName))
        try? FileManager.default.removeItem(
            at: job.output.appendingPathComponent(MeetingTranscript.textFileName))
        current = nil
        jobs[job.id] = nil
        if job.output.lastPathComponent == job.id {
            MeetingTranscriptFiles.refreshLatestTextAfterRemoval(
                of: job.id, root: job.output.deletingLastPathComponent())
        }
        startNext()
    }

    private func writeText(_ job: Job, status: MeetingTranscript.LiveStatus) throws {
        let transcript = TurnMerger.transcript(job.progress, metadata: job.metadata)
        try transcript.saveText(to: job.output, metadata: job.metadata, status: status)
        MeetingTranscriptFiles.updateLatestText(
            for: job.output, id: job.id, metadata: job.metadata)
    }

    private func chunks(_ track: MeetingTrack, of metadata: MeetingMetadata) -> [MeetingChunk] {
        track == .mic ? metadata.micChunks : metadata.systemChunks
    }

    /// How far the meeting is, by track samples transcribed, 0...1.
    static func fraction(
        _ progress: MeetingTranscriptProgress, metadata: MeetingMetadata, live: Bool = false
    ) -> Double {
        var done: Int64 = 0
        var total: Int64 = 0
        for track in [MeetingTrack.mic, .system] {
            let chunks = track == .mic ? metadata.micChunks : metadata.systemChunks
            let length = chunks.map { $0.startSample + $0.sampleCount }.max() ?? 0
            total += length
            done += progress[track].done ? length : min(length, max(0, progress[track].cursor))
        }
        if total == 0 { return live ? 0 : 1 }
        return Double(done) / Double(total)
    }

    private func sendNextSpan() {
        guard engineReady, var job = current, job.inFlight == nil else { return }
        job.live = liveMetadata[job.id] != nil
        if job.live, let fresh = liveMetadata[job.id] { job.metadata = fresh }
        let tracks: [MeetingTrack] =
            job.live && job.progress.system.cursor < job.progress.mic.cursor
            ? [.system, .mic] : [.mic, .system]
        for track in tracks where job.live || !job.progress[track].done {
            if let span = MeetingSpanPlanner.next(
                track: track, chunks: chunks(track, of: job.metadata),
                cursor: job.progress[track].cursor, rate: job.metadata.sampleRate, live: job.live)
            {
                // paused: the span goes at Resume, from this cursor
                guard !isPaused else {
                    current = job
                    return
                }
                let spanID = "\(job.id):\(track.rawValue):\(span.startSample)"
                job.inFlight = (spanID, span)
                current = job
                jobs[job.id] = .running(
                    Self.fraction(job.progress, metadata: job.metadata, live: job.live))
                let folder = job.directory.appendingPathComponent(track.rawValue, isDirectory: true)
                var command: [String: Any] = [
                    "cmd": "meeting_span", "id": spanID,
                    "chunks": span.chunks.map {
                        [
                            "path": folder.appendingPathComponent($0.file).path,
                            "start_sample": $0.startSample,
                        ] as [String: Any]
                    },
                    "start_sample": span.startSample, "end_sample": span.endSample,
                ]
                if job.metadata.effectiveLanguage != "en" {
                    // The engine blanks the dictations itself (no word times to filter by):
                    // the mic track's, in its own samples; the call track has none.
                    let ranges = track == .mic ? job.metadata.dictationSampleRanges() : []
                    command["engine"] = "gemma"
                    command["language"] = job.metadata.effectiveLanguage
                    command["mute"] = ranges.map {
                        ["start_sample": $0.lowerBound, "end_sample": $0.upperBound] as [String: Any]
                    }
                }
                let metadata = job.metadata
                let directory = job.directory
                // one span with echo marks the meeting: nothing more to find out
                guard job.progress.echoHeard != true, echoEligible(span, metadata, directory) else {
                    send?(command)
                    return
                }
                analysisToken += 1
                let token = analysisToken
                let jobID = job.id
                let heard = echoHeard
                let plain = CommandBox(command)
                runAnalysis({ heard(span, metadata, directory) }) { [weak self] echo in
                    MainActor.assumeIsolated {
                        self?.send(plain.command, echo: echo, token: token, job: jobID, span: spanID)
                    }
                }
                return
            }
            if !job.live { job.progress[track].done = true }
        }
        if job.live {
            if !waiting.isEmpty {
                current = nil
                waiting.append(job.directory)
                jobs[job.id] = .queued
                startNext()
            } else {
                current = job
                jobs[job.id] = .running(
                    Self.fraction(job.progress, metadata: job.metadata, live: true))
            }
            return
        }
        current = job
        finish(job)
    }

    /// A command carried through the analysis (written once, read back on the main thread).
    private struct CommandBox: @unchecked Sendable {
        let command: [String: Any]
        init(_ command: [String: Any]) { self.command = command }
    }

    /// A mic span's analysis is back: note the echo and send the span, unless it is no longer
    /// the one in flight.
    private func send(_ command: [String: Any], echo: Bool, token: Int, job id: String, span spanID: String) {
        guard token == analysisToken, engineReady, var job = current, job.id == id,
            job.inFlight?.id == spanID
        else { return }
        // paused meanwhile: nothing goes out; Resume plans the span again from the cursor
        guard !isPaused else {
            job.inFlight = nil
            current = job
            return
        }
        if echo {
            job.progress.echoHeard = true
            current = job
            NSLog("phonon meeting transcript: \(id) the call is heard on the mic")
        }
        send?(command)
    }

    /// `{"type":"meeting_span"}` from the engine.
    func handle(_ ev: [String: Any]) {
        guard let id = ev["id"] as? String, var job = current, let inFlight = job.inFlight,
            inFlight.id == id
        else { return }
        job.inFlight = nil
        job.live = liveMetadata[job.id] != nil
        if let fresh = liveMetadata[job.id] ?? Self.loadMetadata(from: job.directory) {
            job.metadata = fresh
        }
        if let error = ev["error"] as? String {
            if error == MeetingProcessingText.released, releasePendingSpan == id {
                // the user's Pause unloaded the model under this span: it goes again (now, if
                // Resume came before this answer; else at Resume), and is no failure
                releasePendingSpan = nil
                NSLog("phonon meeting transcript: \(job.id) span put back (paused)")
                current = job
                sendNextSpan()
                return
            }
            fail(job, message: error)
            return
        }
        let sentences = Self.sentences(ev["sentences"])
        // Gemma's sentence times are estimates: no give-back (MeetingSpanPlanner.advance). A span
        // is Gemma's when the meeting's language sends it there or the answer names the model.
        let gemma =
            job.metadata.effectiveLanguage != "en" || (ev["model"] as? String) == EngineLlmRuntime.modelLabel
        let (planned, cursor) = MeetingSpanPlanner.advance(
            inFlight.span, sentences: sentences, rate: job.metadata.sampleRate, giveBack: !gemma)
        let track = inFlight.span.track
        var kept = planned
        if track == .mic && job.metadata.effectiveLanguage == "en" {
            let filtered = DictationFilter.remove(kept, windows: job.metadata.dictationWindows())
            kept = filtered.kept
            job.dictatedWordsRemoved += filtered.removedWords
        }
        // word times are only for that; the progress file keeps sentences
        job.progress[track].sentences += kept.map {
            TimedSentence(start: $0.start, end: $0.end, text: $0.text, suspect: $0.suspect)
        }
        job.progress[track].cursor = cursor
        if let model = ev["model"] as? String, !model.isEmpty { job.progress.model = model }
        job.spans += 1
        do {
            try job.progress.save(to: job.output)
            try writeText(job, status: job.live ? .recording : .transcribing)
        } catch {
            fail(job, message: "Could not save transcription progress: \(error.localizedDescription)")
            return
        }
        current = job
        sendNextSpan()
    }

    static func sentences(_ value: Any?) -> [TimedSentence] {
        guard let rows = value as? [[String: Any]] else { return [] }
        return rows.compactMap { row in
            guard let text = row["text"] as? String,
                let start = (row["start"] as? NSNumber)?.doubleValue
            else { return nil }
            let end = (row["end"] as? NSNumber)?.doubleValue ?? start
            let words = (row["words"] as? [[String: Any]])?.compactMap { word -> TimedWord? in
                guard let text = word["text"] as? String, let start = (word["start"] as? NSNumber)?.doubleValue
                else { return nil }
                let end = (word["end"] as? NSNumber)?.doubleValue ?? start
                return TimedWord(start: start, end: max(start, end), text: text)
            }
            let suspect = (row["suspect"] as? NSNumber)?.boolValue
            return TimedSentence(
                start: start, end: max(start, end), text: text, words: words,
                suspect: suspect == true ? true : nil)
        }
    }

    private func fail(_ job: Job, message: String) {
        liveMetadata.removeValue(forKey: job.id)
        var progress = job.progress
        progress.error = message
        try? progress.save(to: job.output)
        // A replacement that fails leaves the old transcript as it was, and no staged leftovers.
        endReplacement(job.directory)
        NSLog("phonon meeting transcript: \(job.id) failed after \(job.spans) spans")
        current = nil
        jobs[job.id] = .failed(message)
        startNext()
    }

    private func finish(_ job: Job) {
        var finalJob = job
        if let fresh = Self.loadMetadata(from: finalJob.directory) { finalJob.metadata = fresh }
        let transcript = TurnMerger.transcript(finalJob.progress, metadata: finalJob.metadata)
        do {
            try transcript.save(to: finalJob.output)
            try transcript.saveText(
                to: finalJob.output, metadata: finalJob.metadata, status: .complete)
            MeetingTranscriptFiles.updateLatestText(
                for: finalJob.output, id: finalJob.id, metadata: finalJob.metadata)
        } catch {
            fail(finalJob, message: "Could not save the transcript: \(error.localizedDescription)")
            return
        }
        NSLog(
            "phonon meeting transcript: \(finalJob.id) done: \(transcript.turns.count) turns, "
                + "\(transcript.wordCount) words, \(finalJob.dictatedWordsRemoved) dictated words left out "
                + "(\(finalJob.metadata.dictations?.count ?? 0) dictations), "
                + "\(TurnMerger.tracks(finalJob.progress, metadata: finalJob.metadata).repeatedWords) echoed words left out, "
                + "\(finalJob.spans) spans in "
                + String(format: "%.1f s", Date().timeIntervalSince(finalJob.started)))
        if replacing.contains(finalJob.id), !swapIn(finalJob) {
            fail(finalJob, message: "Could not replace the old transcript.")
            return
        }
        current = nil
        jobs[finalJob.id] = nil
        // Hand off (cleanup writes its own progress file) before the marker goes, so a quit in
        // between still hands it off at the next launch (`resumePending`).
        onFinished?(finalJob.id)
        try? FileManager.default.removeItem(
            at: finalJob.output.appendingPathComponent(MeetingTranscriptProgress.fileName))
        startNext()
    }

    /// The complete staged transcript replaces transcript.json in one atomic step; what was made
    /// from the old one (the cleaned copy, its progress, action items) goes, so cleanup runs
    /// again on the new transcript; the staging folder is deleted.
    private func swapIn(_ job: Job) -> Bool {
        let files = FileManager.default
        let real = outputDirectory(job.directory)
        do {
            _ = try files.replaceItemAt(
                real.appendingPathComponent(MeetingTranscript.fileName),
                withItemAt: job.output.appendingPathComponent(MeetingTranscript.fileName))
        } catch {
            return false
        }
        for name in Self.derivedFiles { try? files.removeItem(at: real.appendingPathComponent(name)) }
        replacedLanguage[job.id] = nil  // swapped: the new language is the transcript's now
        endReplacement(job.directory)
        return true
    }
}

/// The `language` a meeting's metadata.json had before a replacement (nil: no key).
struct MeetingLanguageRestore: Equatable {
    var language: String?
}
