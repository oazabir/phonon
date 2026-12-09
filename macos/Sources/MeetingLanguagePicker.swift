import SwiftUI

/// What the language list shows, with no SwiftUI in it: the chip's title, the rows (search
/// applied), which are greyed and why, and which carry the "beta" tag.
struct MeetingLanguagePickerModel: Equatable {
    struct Row: Equatable, Identifiable {
        let code: String
        let title: String
        /// "beta" for a language not yet checked end to end.
        let tag: String?
        let isEnabled: Bool
        /// Why a greyed row is greyed.
        let reason: String?
        let isSelected: Bool
        var id: String { code }
    }

    static let autoTitle = "Detect for me"
    static let betaTag = "beta"
    static let memoryReason = "Needs a Mac with 16 GB of memory"

    var selection: String
    var physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory
    var query = ""

    static func title(of language: MeetingLanguage) -> String {
        language.code == MeetingLanguages.auto ? autoTitle : language.name
    }

    /// What is shown as chosen: the stored code, or English when it is not in the list or this
    /// Mac cannot do it (so a greyed row is never shown selected, and a recording is never
    /// started in it: `MeetingController.makeMetadata` falls back the same way).
    var shownSelection: String {
        select(selection) ?? MeetingLanguages.defaultCode
    }

    /// The chip: the shown language's name.
    var chipTitle: String {
        MeetingLanguages.language(shownSelection).map(Self.title(of:)) ?? shownSelection
    }

    /// The list in picker order, narrowed by `query` (names, codes and aliases, and the title
    /// the row shows).
    var rows: [Row] {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        var matches = MeetingLanguages.search(q)
        if !q.isEmpty, let auto = MeetingLanguages.language(MeetingLanguages.auto),
            !matches.contains(auto), Self.autoTitle.range(of: q, options: .caseInsensitive) != nil
        {
            matches.append(auto)
        }
        return matches.map { language in
            let enabled = MeetingLanguages.isAvailable(language, physicalMemory: physicalMemory)
            return Row(
                code: language.code, title: Self.title(of: language),
                tag: language.verified ? nil : Self.betaTag, isEnabled: enabled,
                reason: enabled ? nil : Self.memoryReason, isSelected: language.code == shownSelection)
        }
    }

    /// The one line under a list that has greyed rows.
    var footnote: String? {
        MeetingLanguages.all.contains { !MeetingLanguages.isAvailable($0, physicalMemory: physicalMemory) }
            ? Self.memoryReason : nil
    }

    /// The code to store for a tap on `code`, or nil for a row that is greyed or not in the list.
    func select(_ code: String) -> String? {
        guard let language = MeetingLanguages.language(code),
            MeetingLanguages.isAvailable(language, physicalMemory: physicalMemory)
        else { return nil }
        return code
    }
}

/// A chip showing the meeting language that opens the list. `.popover` is the searchable
/// list (windows that can take the keyboard); `.menu` is the plain menu, for the capsule and
/// the call cards, whose panels never take the keyboard.
struct MeetingLanguagePicker: View {
    enum Style { case popover, menu }
    enum Look { case window, panel }

    @Binding var selection: String
    var physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory
    var style: Style = .popover
    var look: Look = .window

    @State private var open = false
    @State private var query = ""

    init(
        selection: Binding<String>, physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory,
        style: Style = .popover, look: Look = .window
    ) {
        _selection = selection
        self.physicalMemory = physicalMemory
        self.style = style
        self.look = look
    }

    private var model: MeetingLanguagePickerModel {
        MeetingLanguagePickerModel(selection: selection, physicalMemory: physicalMemory, query: query)
    }

    private var textColor: Color {
        look == .panel ? MeetingPopupStyle.ghostText : EmberTheme.soft
    }

    var body: some View {
        switch style {
        case .popover:
            Button {
                query = ""
                open = true
            } label: { chip }
                .buttonStyle(.plain)
                .popover(isPresented: $open, arrowEdge: .bottom) { list }
                .help("The language the meeting is spoken in")
                .accessibilityLabel("Meeting language: \(model.chipTitle)")
        case .menu:
            Menu {
                ForEach(MeetingLanguagePickerModel(selection: selection, physicalMemory: physicalMemory).rows) {
                    row in
                    Button {
                        if let code = model.select(row.code) { selection = code }
                    } label: {
                        Text(Self.label(row))
                    }
                    .disabled(!row.isEnabled)
                }
                if let note = model.footnote {
                    Divider()
                    Text(note)
                }
            } label: { chip }
                .menuStyle(.button)
                .buttonStyle(.plain)
                .menuIndicator(.hidden)
                .fixedSize()
                .help("The language the meeting is spoken in")
                .accessibilityLabel("Meeting language: \(model.chipTitle)")
        }
    }

    static func label(_ row: MeetingLanguagePickerModel.Row) -> String {
        row.tag.map { "\(row.title) (\($0))" } ?? row.title
    }

    private var chip: some View {
        HStack(spacing: 4) {
            Text(model.chipTitle)
                .font(.system(size: 12.5))
                .lineLimit(1)
                .fixedSize()
            Image(systemName: "chevron.down")
                .font(.system(size: 8, weight: .bold))
                .opacity(0.7)
        }
        .foregroundColor(textColor)
        .padding(.horizontal, 9)
        .padding(.vertical, 5)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(look == .panel ? MeetingPopupStyle.ghostHover : EmberTheme.line.opacity(0.5)))
        .contentShape(Rectangle())
    }

    private var list: some View {
        VStack(alignment: .leading, spacing: 6) {
            TextField("Search languages", text: $query)
                .textFieldStyle(.roundedBorder)
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(model.rows) { row in
                        rowView(row)
                    }
                    if model.rows.isEmpty {
                        Text("No language matches.")
                            .font(.system(size: 12.5))
                            .foregroundStyle(EmberTheme.mute)
                            .padding(8)
                    }
                }
            }
            .frame(height: 260)
            if let note = model.footnote {
                Text(note)
                    .font(.system(size: 11.5))
                    .foregroundStyle(EmberTheme.mute)
            }
        }
        .padding(10)
        .frame(width: 240)
    }

    private func rowView(_ row: MeetingLanguagePickerModel.Row) -> some View {
        Button {
            guard let code = model.select(row.code) else { return }
            selection = code
            open = false
        } label: {
            HStack(spacing: 6) {
                Image(systemName: "checkmark")
                    .font(.system(size: 10, weight: .bold))
                    .opacity(row.isSelected ? 1 : 0)
                    .frame(width: 12)
                Text(row.title).font(.system(size: 13))
                if let tag = row.tag {
                    Text(tag)
                        .font(.system(size: 10.5))
                        .foregroundStyle(EmberTheme.mute)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 6)
            .padding(.vertical, 5)
            .contentShape(Rectangle())
            .opacity(row.isEnabled ? 1 : 0.4)
        }
        .buttonStyle(.plain)
        .disabled(!row.isEnabled)
        .help(row.reason ?? "")
    }
}

/// The picker bound to the remembered meeting language (Notes, Settings): a pick is saved
/// with `store.pickMeetingLanguage`, so every start point and every call that starts by itself
/// uses it, and a Gemma language with no model installed opens the download sheet.
struct MeetingLanguageSettingPicker: View {
    @ObservedObject var store: NativeAppStore

    var body: some View {
        MeetingLanguagePicker(
            selection: Binding(
                get: { store.settings.meetingLanguage },
                set: { store.pickMeetingLanguage($0) }))
    }
}

/// "Transcribe in…": the same list as a menu, for one meeting.
struct MeetingLanguageMenu: View {
    var title: String
    var physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory
    var onPick: (String) -> Void

    var body: some View {
        let model = MeetingLanguagePickerModel(selection: "", physicalMemory: physicalMemory)
        Menu(title) {
            ForEach(model.rows) { row in
                Button(MeetingLanguagePicker.label(row)) {
                    if let code = model.select(row.code) { onPick(code) }
                }
                .disabled(!row.isEnabled)
            }
            if let note = model.footnote {
                Divider()
                Text(note)
            }
        }
        .menuStyle(.borderlessButton)
        .fixedSize()
        .help("Transcribe this meeting in another language, on this Mac")
    }
}
