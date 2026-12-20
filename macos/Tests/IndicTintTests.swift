import AppKit
import SwiftUI
import XCTest

@testable import PhononBar

/// While an Indic speech model hears a dictation (`asr_language` with engine "indic"), the
/// capsule and the live text card turn green; any other dictation keeps the amber look.
@MainActor
final class IndicTintTests: XCTestCase {
    /// Mean red and green of the pixels that are clearly lit (coloured, not the grey backdrop).
    private func lit(_ view: some View, size: CGSize, label: String) throws -> (red: Double, green: Double, count: Int) {
        let content = view.frame(width: size.width, height: size.height)
            .background(Color(red: 0.07, green: 0.066, blue: 0.063))
            .environment(\.colorScheme, .dark)
        let renderer = ImageRenderer(content: content)
        renderer.scale = 2
        let image = try XCTUnwrap(renderer.cgImage)
        let rep = NSBitmapImageRep(cgImage: image)
        if let dir = ProcessInfo.processInfo.environment["PHONON_RENDER_DIR"] {
            let name = "indic-\(Int(size.width))-\(label).png"
            try rep.representation(using: .png, properties: [:])?.write(
                to: URL(fileURLWithPath: dir).appendingPathComponent(name))
        }
        var red = 0.0
        var green = 0.0
        var count = 0
        for y in 0..<rep.pixelsHigh {
            for x in 0..<rep.pixelsWide {
                guard let c = rep.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) else { continue }
                let r = Double(c.redComponent)
                let g = Double(c.greenComponent)
                let b = Double(c.blueComponent)
                if max(r, g, b) > 0.12, max(r, g, b) - min(r, g, b) > 0.06 {
                    red += r
                    green += g
                    count += 1
                }
            }
        }
        return (count == 0 ? 0 : red / Double(count), count == 0 ? 0 : green / Double(count), count)
    }

    func testTheCapsuleTurnsGreenWhileAnIndicModelListens() throws {
        let at = Date(timeIntervalSinceReferenceDate: 100)
        func capsule(indic: Bool) throws -> (red: Double, green: Double, count: Int) {
            let pill = PillState()
            pill.ignite(now: at, still: false)
            pill.mode = .listening
            pill.level = 0.6
            pill.indic = indic
            return try lit(PillView(state: pill, fixedTime: at.addingTimeInterval(1)), size: CGSize(width: 120, height: 40), label: indic ? "on" : "off")
        }
        let normal = try capsule(indic: false)
        let indic = try capsule(indic: true)
        XCTAssertGreaterThan(normal.count, 20)
        XCTAssertGreaterThan(normal.red, normal.green, "the capsule is amber")
        XCTAssertGreaterThan(indic.green, indic.red, "the capsule is green for an Indic model")
    }

    func testTheLiveTextCardTurnsGreenWhileAnIndicModelListens() throws {
        func card(indic: Bool) throws -> (red: Double, green: Double, count: Int) {
            let state = LiveTextState()
            state.setTranscript("ami bhalo achi")
            state.indic = indic
            return try lit(LiveTextView(state: state, fixedTime: 1), size: CGSize(width: 520, height: 200), label: indic ? "on" : "off")
        }
        let normal = try card(indic: false)
        let indic = try card(indic: true)
        XCTAssertGreaterThan(normal.count, 20)
        XCTAssertGreaterThan(indic.green, indic.red)
        XCTAssertGreaterThan(indic.green, normal.green)
    }

    func testTheGreenStaysForTheNextDictation() {
        let state = LiveTextState()
        state.indic = true
        state.reset()
        XCTAssertTrue(state.indic)
        let pill = PillState()
        pill.indic = true
        pill.ignite(now: Date(), still: false)
        XCTAssertTrue(pill.indic)
    }

    func testTheRestingCapsuleShowsAGreenGradientWhileAnIndicLanguageIsChosen() throws {
        func resting(indic: Bool) throws -> (red: Double, green: Double, count: Int) {
            let pill = PillState()
            pill.mode = .idle
            pill.indic = indic
            return try lit(
                PillView(state: pill, fixedTime: Date(timeIntervalSinceReferenceDate: 100)),
                size: CGSize(width: 120, height: 40), label: indic ? "rest-on" : "rest-off")
        }
        let usual = try resting(indic: false)
        let indic = try resting(indic: true)
        XCTAssertEqual(usual.count, 0, "the usual resting capsule has no colour")
        XCTAssertGreaterThan(indic.count, 100)
        XCTAssertGreaterThan(indic.green, 2 * indic.red)
    }
}

@MainActor
final class LanguageNoteTests: XCTestCase {
    func testTheNoteSaysWhatIsHappening() {
        XCTAssertEqual(LiveLanguageNote(name: "Bangla", phase: .loading, progress: nil).text, "Loading Bangla…")
        XCTAssertEqual(
            LiveLanguageNote(name: "Bangla", phase: .downloading, progress: 0.426).text,
            "Downloading Bangla · 43%")
        XCTAssertFalse(LiveLanguageNote(name: "Bangla", phase: .loading, progress: nil).determinate)
        XCTAssertTrue(LiveLanguageNote(name: "Bangla", phase: .downloading, progress: 0.2).determinate)
        XCTAssertEqual(
            LiveLanguageNote(name: "Bangla", phase: .failed, progress: nil).text, "Couldn't download Bangla")
    }

    func testTheCardShowsTheNoteWithAGradientBar() throws {
        let state = LiveTextState()
        state.setTranscript("ami")
        state.indic = true
        state.languageNote = LiveLanguageNote(name: "Bangla", phase: .downloading, progress: 0.5)
        let view = LiveTextView(state: state, fixedTime: 1)
            .frame(width: 520, height: 170)
            .background(Color(red: 0.07, green: 0.066, blue: 0.063))
            .environment(\.colorScheme, .dark)
        let renderer = ImageRenderer(content: view)
        renderer.scale = 2
        let image = try XCTUnwrap(renderer.cgImage)
        if let dir = ProcessInfo.processInfo.environment["PHONON_RENDER_DIR"] {
            try NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])?.write(
                to: URL(fileURLWithPath: dir).appendingPathComponent("language-note.png"))
        }
        XCTAssertEqual(image.width, 1040)
    }
}
