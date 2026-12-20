import SwiftUI

/// The action items above a meeting's transcript: grouped by who took them on, each with its
/// kind, the task, the due text as spoken, and a "from 12:40" link that plays from that turn.
/// Every decision is in `NoteActionsState`; this only draws it.
struct NoteActionsView: View {
    var state: NoteActionsState
    /// Plays from this many seconds and scrolls the transcript to the turn (the same seek the
    /// transcript's time buttons use).
    var onSeek: (Double) -> Void = { _ in }
    /// "Find action items" and "Try again": the store decides between starting the job and
    /// asking for the language model; neither downloads anything.
    var onFind: () -> Void = {}

    var body: some View {
        switch state {
        case .hidden:
            EmptyView()
        case .finding:
            section(copy: nil) {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text("Finding action items…").foregroundStyle(EmberTheme.mute)
                }
            }
        case .waitingForModel(let line):
            section(copy: nil) {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text(line).foregroundStyle(EmberTheme.mute)
                }
            }
        case .failed(let message):
            section(copy: nil) {
                VStack(alignment: .leading, spacing: 8) {
                    Text(message)
                        .font(.system(size: 12.5))
                        .foregroundStyle(EmberTheme.warm)
                        .textSelection(.enabled)
                    Button("Try again", action: onFind)
                        .buttonStyle(PillButtonStyle(primary: false))
                        .help("Find the action items of this meeting again")
                }
            }
        case .ready(let groups):
            section(copy: NoteActionRows.plainText(groups)) {
                VStack(alignment: .leading, spacing: 14) {
                    ForEach(Array(groups.enumerated()), id: \.element.owner) { number, group in groupView(group, number: number) }
                }
            }
        case .empty:
            section(copy: nil) {
                Text(NoteActionRows.emptyText).foregroundStyle(EmberTheme.mute)
            }
        case .offer(let needsModel):
            section(copy: nil) {
                HStack(spacing: 12) {
                    Button("Find action items", action: onFind)
                        .buttonStyle(PillButtonStyle(primary: false))
                        .help(
                            needsModel
                                ? "Finding action items needs the language model on this Mac; you are asked before it downloads"
                                : "Find the tasks and follow-ups people took on in this meeting, on this Mac")
                    if needsModel {
                        Text("Needs the language model").foregroundStyle(EmberTheme.dim)
                            .font(.system(size: 12.5))
                    }
                }
            }
        case .stopped:
            section(copy: nil) {
                HStack(spacing: 12) {
                    Button("Find action items", action: onFind)
                        .buttonStyle(PillButtonStyle(primary: false))
                        .help("Go on finding the action items of this meeting, on this Mac")
                    Text(MeetingProcessingText.actionsStopped).font(.system(size: 12.5)).foregroundStyle(EmberTheme.mute)
                }
            }
        case .unavailable(let reason):
            section(copy: nil) {
                Text(reason)
                    .font(.system(size: 12.5))
                    .foregroundStyle(EmberTheme.dim)
            }
        }
    }

    private func section<Content: View>(copy: String?, @ViewBuilder _ content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Action items").font(.system(size: 14, weight: .semibold))
                Spacer()
                if let copy { CopyIconButton(text: copy, help: "Copy action items") }
            }
            content()
        }
        .padding(.top, 12)
        .padding(.bottom, 4)
    }

    private func groupView(_ group: NoteActionRows.Group, number: Int) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(group.title)
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundStyle(color(group.owner))
            ForEach(Array(group.items.enumerated()), id: \.offset) { index, row in
                rowView(row).id(NoteScrollID.action(group: number, index: index))
            }
        }
    }

    private func rowView(_ row: NoteActionRows.Row) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text(row.kindLabel)
                .font(.mono(11))
                .foregroundStyle(EmberTheme.dim)
                .frame(width: 66, alignment: .leading)
            VStack(alignment: .leading, spacing: 2) {
                Text(row.text)
                    .foregroundStyle(EmberTheme.soft)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                if let due = row.due, !due.isEmpty {
                    Text("Due: \(due)").font(.system(size: 12.5)).foregroundStyle(EmberTheme.mute)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            if let seconds = row.seekSeconds {
                Button { onSeek(seconds) } label: {
                    Text(row.timeLabel)
                        .font(.mono(12))
                        .foregroundStyle(EmberTheme.ember2)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("Play from here and show the line in the transcript")
                .accessibilityLabel(row.seekAccessibilityLabel ?? row.timeLabel)
            }
        }
    }

    private func color(_ owner: String) -> Color {
        switch owner {
        case "You": return NoteDetail.meColor
        case "Call": return NoteDetail.callColor
        default: return EmberTheme.ink
        }
    }
}
