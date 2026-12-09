import XCTest

@testable import PhononBar

/// The meeting language list is one source: `crates/phonon-gemma/data/languages.json`. The Rust
/// engine embeds it; the bar compiles a Swift copy of it (`macos/Sources/MeetingLanguageTable.swift`,
/// written by `scripts/gen_languages_swift.sh`). If the first test fails, the JSON changed:
/// run `scripts/gen_languages_swift.sh` and commit the regenerated table.
final class MeetingLanguageTests: XCTestCase {
    private struct Row: Decodable {
        let code: String
        let name: String
        let engine: String
        let verified: Bool
        let aliases: [String]?
    }

    private static let gib: UInt64 = 1024 * 1024 * 1024

    func test_swift_table_equals_the_rust_json() throws {
        // macos/Tests/MeetingLanguageTests.swift -> repo root is three levels up.
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let json = root.appendingPathComponent("crates/phonon-gemma/data/languages.json")
        let rows = try JSONDecoder().decode([Row].self, from: Data(contentsOf: json))
        XCTAssertEqual(MeetingLanguages.all.count, rows.count)
        for (language, row) in zip(MeetingLanguages.all, rows) {
            XCTAssertEqual(language.code, row.code)
            XCTAssertEqual(language.name, row.name, row.code)
            XCTAssertEqual(language.usesGemma, row.engine == "gemma", row.code)
            XCTAssertEqual(language.verified, row.verified, row.code)
            XCTAssertEqual(language.aliases, row.aliases ?? [], row.code)
        }
    }

    func test_english_first_auto_last() {
        XCTAssertEqual(MeetingLanguages.all.first?.code, MeetingLanguages.defaultCode)
        XCTAssertEqual(MeetingLanguages.defaultCode, "en")
        XCTAssertEqual(MeetingLanguages.all.first?.usesGemma, false)
        XCTAssertEqual(MeetingLanguages.all.last?.code, MeetingLanguages.auto)
        XCTAssertEqual(MeetingLanguages.auto, "auto")
        XCTAssertEqual(MeetingLanguages.all.last?.usesGemma, true)
        XCTAssertEqual(MeetingLanguages.language("auto")?.code, "auto")
        XCTAssertNil(MeetingLanguages.language("zz"))
        XCTAssertEqual(Set(MeetingLanguages.all.map(\.code)).count, MeetingLanguages.all.count)
    }

    func test_search_finds_bengali_by_bangla_alias_and_code() {
        XCTAssertEqual(MeetingLanguages.search("bangla").map(\.code), ["bn"])
        XCTAssertTrue(MeetingLanguages.search("bn").contains { $0.code == "bn" })
        XCTAssertTrue(MeetingLanguages.search("Bengali").contains { $0.code == "bn" })
    }

    func test_search_is_case_insensitive_and_keeps_order() {
        XCTAssertEqual(MeetingLanguages.search("ENGLISH").map(\.code), ["en"])
        let hits = MeetingLanguages.search("a").map(\.code)
        let order = MeetingLanguages.all.map(\.code).filter { hits.contains($0) }
        XCTAssertEqual(hits, order)
        XCTAssertTrue(MeetingLanguages.search("zzzzzz").isEmpty)
    }

    func test_an_empty_search_returns_everything() {
        XCTAssertEqual(MeetingLanguages.search(""), MeetingLanguages.all)
        XCTAssertEqual(MeetingLanguages.search("  "), MeetingLanguages.all)
    }

    func test_an_8gb_mac_has_only_english_available() {
        // An "8 GB" Mac reports 8.59e9 bytes.
        let eight: UInt64 = 8 * Self.gib
        let available = MeetingLanguages.all.filter { MeetingLanguages.isAvailable($0, physicalMemory: eight) }
        XCTAssertEqual(available.map(\.code), ["en"])
        XCTAssertTrue(MeetingLanguages.isAvailable(MeetingLanguages.all[0], physicalMemory: 0))
    }

    func test_a_16gb_mac_has_every_language_available() {
        // A "16 GB" Mac reports 17.18e9 bytes.
        let sixteen: UInt64 = 16 * Self.gib
        XCTAssertTrue(MeetingLanguages.all.allSatisfy { MeetingLanguages.isAvailable($0, physicalMemory: sixteen) })
        // The cut is 12 GiB: just under has no Gemma, exactly 12 GiB does.
        let bengali = MeetingLanguages.language("bn")!
        XCTAssertFalse(MeetingLanguages.isAvailable(bengali, physicalMemory: 12 * Self.gib - 1))
        XCTAssertTrue(MeetingLanguages.isAvailable(bengali, physicalMemory: 12 * Self.gib))
    }
}
