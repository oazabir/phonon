import XCTest

@testable import PhononBar

/// Fixtures the bar and the engine side (Rust, scripts/gemma_gate.py) read alike: both must give
/// the same numbers.
final class GemmaSharedFixturesTests: XCTestCase {
    private let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("fixtures")

    private func json(_ name: String) throws -> [String: Any] {
        let data = try Data(contentsOf: fixtures.appendingPathComponent(name))
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    /// fixtures/memory_counts.json: the kernel's counters (free_count holds the speculative
    /// pages) give the bytes the engine reads from the equivalent vm_stat text.
    func testReclaimableMemoryMatchesTheEnginesVmStatCount() throws {
        let fixture = try json("memory_counts.json")
        let kernel = try XCTUnwrap(fixture["kernel"] as? [String: UInt64])
        let page = try XCTUnwrap(fixture["page_size"] as? UInt64)
        let pages = MeetingCleanupMemory.reclaimablePages(
            freeIncludingSpeculative: kernel["free_count"]!, inactive: kernel["inactive_count"]!,
            purgeable: kernel["purgeable_count"]!)
        XCTAssertEqual(pages * page, fixture["expected_bytes"] as? UInt64)
        // adding the speculative pages again would count them twice
        XCTAssertNotEqual((pages + kernel["speculative_count"]!) * page, fixture["expected_bytes"] as? UInt64)
    }

    /// fixtures/meeting_dictation_ranges.json: the mic ranges scripts/gemma_gate.py's
    /// `mute_ranges` gives too.
    func testDictationSampleRangesMatchTheSharedFixture() throws {
        let fixture = try json("meeting_dictation_ranges.json")
        let metadataData = try JSONSerialization.data(withJSONObject: try XCTUnwrap(fixture["metadata"]))
        let metadata = try JSONDecoder().decode(MeetingMetadata.self, from: metadataData)
        let expected = try XCTUnwrap(fixture["expected_mic_ranges"] as? [[Int64]])
        XCTAssertEqual(metadata.dictationSampleRanges().map { [$0.lowerBound, $0.upperBound] }, expected)
        XCTAssertEqual(metadata.micSeconds(hostNs: 10_000_000_000), 7.5)
        XCTAssertEqual(metadata.micSeconds(hostNs: 9_000_000_000), 8.0)
        XCTAssertEqual(metadata.micSeconds(hostNs: 500_000_000), -0.5)
    }
}
