import CoreGraphics
import XCTest

@testable import PhononBar

final class SkipCorrectionKeyTests: XCTestCase {
    func testReturnAndKeypadEnterCount() {
        XCTAssertTrue(SkipCorrectionKey.isPlainEnter(keyCode: 36, flags: [], repeating: false))
        XCTAssertTrue(SkipCorrectionKey.isPlainEnter(keyCode: 76, flags: [], repeating: false))
    }

    func testOtherKeysAndModifiedEnterDoNot() {
        XCTAssertFalse(SkipCorrectionKey.isPlainEnter(keyCode: 49, flags: [], repeating: false))
        for flag: CGEventFlags in [.maskCommand, .maskControl, .maskAlternate, .maskShift] {
            XCTAssertFalse(SkipCorrectionKey.isPlainEnter(keyCode: 36, flags: flag, repeating: false))
        }
    }

    func testHeldEnterDoesNot() {
        XCTAssertFalse(SkipCorrectionKey.isPlainEnter(keyCode: 36, flags: [], repeating: true))
    }
}
