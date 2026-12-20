import SwiftUI

/// What the download sheet says, with no SwiftUI in it.
struct GemmaDownloadSheetModel: Equatable {
    /// Why the model is wanted: a meeting language, or the action items (Task 15 uses the
    /// second).
    enum Reason: Equatable {
        case language(String)
        case actionItems

        /// The reason for a meeting language code; "auto" reads as "other languages".
        static func forLanguage(_ code: String) -> Reason {
            guard let language = MeetingLanguages.language(code), code != MeetingLanguages.auto else {
                return .language("other languages")
            }
            return .language(language.name)
        }
    }

    /// What a button (or Esc) does.
    enum Action: Equatable {
        case download
        /// Back to English: only for a sheet a language pick opened, before a download runs.
        case useEnglish
        /// The action-items offer declined: no meeting waits for the model.
        case notNow
        /// The sheet closes and nothing else changes (a download keeps going).
        case close
    }

    struct ButtonSpec: Equatable {
        var title: String
        var action: Action
        var enabled = true
    }

    var reason: Reason
    var state: GemmaState
    var bytes: Int64 = GemmaModelLink.downloadBytes
    /// The sheet came from a language pick (Notes or Settings picker), not from the Settings
    /// row or a Notes waiting row: only then is "Use English" offered.
    var fromLanguagePick = false

    private var downloading: Bool {
        if case .downloading = state { return true }
        return false
    }

    static func sizeText(_ bytes: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .decimal
        formatter.allowedUnits = [.useGB, .useMB]
        return formatter.string(fromByteCount: bytes)
    }

    var title: String { "Language model" }

    var body: String {
        let subject: String
        switch reason {
        case .language(let name): subject = "Transcribing \(name)"
        case .actionItems: subject = "Finding action items"
        }
        return "\(subject) needs a \(Self.sizeText(bytes)) language model on this Mac. Download now?"
    }

    /// "Download", "Retry" after an error, nothing while it downloads or once the model is
    /// installed (`loading`: its server is starting).
    var primaryTitle: String? {
        switch state {
        case .downloading, .loading, .ready, .tooSmall: return nil
        case .error: return "Retry"
        case .unknown, .absent: return "Download"
        }
    }

    /// Download waits until the engine has said where the model stands.
    var primaryEnabled: Bool { state != .unknown }

    /// A language pick falls back to English and an action-items offer is declined, both only
    /// before a download runs; nil otherwise.
    var secondaryTitle: String? {
        guard !downloading else { return nil }
        switch reason {
        case .language: return fromLanguagePick ? "Use English" : nil
        case .actionItems: return "Not now"
        }
    }

    /// The neutral way out: "Hide" while the download runs (it keeps going), else "Close".
    /// Absent where "Not now" already says it (an action-items offer before a download).
    var closeTitle: String? {
        if downloading { return "Hide" }
        if case .actionItems = reason { return nil }
        return "Close"
    }

    /// What Esc does: never a settings change.
    var cancelAction: Action {
        if !downloading, case .actionItems = reason { return .notNow }
        return .close
    }

    /// The buttons, left to right (the primary last).
    var buttons: [ButtonSpec] {
        var out: [ButtonSpec] = []
        if let title = closeTitle { out.append(ButtonSpec(title: title, action: .close)) }
        if let title = secondaryTitle {
            out.append(ButtonSpec(title: title, action: reason == .actionItems ? .notNow : .useEnglish))
        }
        if let title = primaryTitle {
            out.append(ButtonSpec(title: title, action: .download, enabled: primaryEnabled))
        }
        return out
    }

    var progress: Double? {
        if case .downloading(let pct) = state { return pct }
        return nil
    }

    var progressText: String? {
        progress.map { "Downloading… \(Int(($0 * 100).rounded()))%" }
    }

    var errorText: String? {
        if case .error(let message) = state { return message }
        return nil
    }

    /// False where there is nothing to offer: a Mac too small for the model (the picker greys
    /// the languages there) and a model that is already installed (`ready`, or `loading`: its
    /// server is starting).
    var opens: Bool {
        switch state {
        case .tooSmall, .ready, .loading: return false
        default: return true
        }
    }
}

/// A request to show the sheet (`NativeAppStore.gemmaSheet`).
struct GemmaSheetRequest: Identifiable, Equatable {
    let id = UUID()
    var reason: GemmaDownloadSheetModel.Reason
    var fromLanguagePick = false
}

/// "Transcribing Bengali needs a 3.4 GB language model on this Mac. Download now?" with the
/// Download button (Retry after an error), Close (Hide while downloading; Esc), Use English
/// after a language pick, and the download's progress.
struct GemmaDownloadSheet: View {
    @ObservedObject var store: NativeAppStore
    let request: GemmaSheetRequest

    private var model: GemmaDownloadSheetModel {
        GemmaDownloadSheetModel(
            reason: request.reason, state: store.gemmaState, fromLanguagePick: request.fromLanguagePick)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(model.title).font(.system(size: 17, weight: .semibold))
            Text(model.body)
                .fixedSize(horizontal: false, vertical: true)
            if let progress = model.progress, let text = model.progressText {
                VStack(alignment: .leading, spacing: 6) {
                    ProgressView(value: progress)
                    Text(text).font(.mono(12)).foregroundStyle(EmberTheme.mute)
                }
            }
            if let error = model.errorText {
                Text(error)
                    .font(.system(size: 12.5))
                    .foregroundStyle(EmberTheme.warm)
                    .textSelection(.enabled)
            }
            HStack(spacing: 10) {
                Spacer()
                ForEach(model.buttons, id: \.title) { spec in
                    if spec.action == .download {
                        Button(spec.title) { store.performGemmaSheetAction(.download) }
                            .buttonStyle(PillButtonStyle(primary: true))
                            .keyboardShortcut(.defaultAction)
                            .disabled(!spec.enabled)
                    } else if spec.action == model.cancelAction {
                        Button(spec.title) { store.performGemmaSheetAction(spec.action) }
                            .buttonStyle(PillButtonStyle(primary: false))
                            .keyboardShortcut(.cancelAction)
                    } else {
                        Button(spec.title) { store.performGemmaSheetAction(spec.action) }
                            .buttonStyle(PillButtonStyle(primary: false))
                    }
                }
            }
        }
        .padding(22)
        .frame(width: 420)
        .background(EmberTheme.window)
        .foregroundStyle(EmberTheme.ink)
        .onChange(of: store.gemmaState) { _, _ in store.closeGemmaSheetIfDone() }
    }
}

/// What Notes says under a meeting that waits for the language model.
enum GemmaWaitLine {
    static let downloadButtonTitle = "Download language model…"

    static func text(state: GemmaState, message: String) -> String {
        switch state {
        case .downloading(let pct):
            return "Downloading the language model… \(Int((pct * 100).rounded()))%"
        case .loading where message == GemmaModelLink.waitingForMemory:
            return GemmaModelLink.waitingForMemory
        case .tooSmall:
            return MeetingLanguagePickerModel.memoryReason
        case .error(let text):
            return "The language model could not be installed: \(text)"
        case .unknown, .absent, .loading, .ready:
            return "Waiting for the language model"
        }
    }

    /// Where the sheet has something to offer: not installed, or the last try failed.
    static func showsDownloadButton(_ state: GemmaState) -> Bool {
        switch state {
        case .absent, .error: return true
        default: return false
        }
    }
}

/// The waiting line with, where it helps, the button that opens the download sheet.
struct GemmaWaitRow: View {
    var state: GemmaState
    var message: String
    var suffix = ""
    var onOffer: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            ProgressView().controlSize(.small)
            Text(GemmaWaitLine.text(state: state, message: message) + suffix)
                .foregroundStyle(EmberTheme.mute)
            if GemmaWaitLine.showsDownloadButton(state) {
                Button(GemmaWaitLine.downloadButtonTitle, action: onOffer)
                    .buttonStyle(PillButtonStyle(primary: false))
                    .help("Download the language model that transcribes other languages, on this Mac")
            }
        }
    }
}

/// The Settings > Notes "Language model" row.
struct GemmaSettingsRowModel: Equatable {
    var state: GemmaState

    var status: String {
        switch state {
        case .absent, .error: return "Not installed"
        case .downloading(let pct): return "Installing \(Int((pct * 100).rounded()))%"
        case .loading, .ready: return "Installed"
        case .tooSmall: return MeetingLanguagePickerModel.memoryReason
        case .unknown: return "Checking…"
        }
    }

    var buttonTitle: String? {
        switch state {
        case .absent, .error: return "Download…"
        default: return nil
        }
    }
}

struct GemmaSettingsRow: View {
    @ObservedObject var store: NativeAppStore

    var body: some View {
        let model = GemmaSettingsRowModel(state: store.gemmaState)
        HStack(spacing: 10) {
            Text(model.status).foregroundStyle(EmberTheme.mute)
            if let title = model.buttonTitle {
                Button(title) { store.requestGemmaSheet(.forLanguage(MeetingLanguages.auto)) }
                    .buttonStyle(PillButtonStyle(primary: false))
            }
        }
        .onAppear { store.refreshGemmaStatus() }
    }
}
