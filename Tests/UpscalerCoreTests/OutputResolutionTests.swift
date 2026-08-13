import XCTest

@testable import UpscalerCore

final class OutputResolutionTests: XCTestCase {
  func testParsesCommonResolutionForms() throws {
    XCTAssertEqual(try OutputResolution.parse("2160p"), .shortEdge(2160))
    XCTAssertEqual(try OutputResolution.parse("4K"), .shortEdge(2160))
    XCTAssertEqual(try OutputResolution.parse("2x"), .scale(2))
    XCTAssertEqual(try OutputResolution.parse("3840×2160"), .fit(width: 3840, height: 2160))
    XCTAssertEqual(try OutputResolution.parse("max"), .modelScale)
  }

  func test2160pProducesUHDForLandscape16By9() throws {
    let dimensions = try OutputResolution.shortEdge(2160).dimensions(
      sourceWidth: 1920,
      sourceHeight: 1080,
      maximumScale: 4
    )
    XCTAssertEqual(dimensions, PixelDimensions(width: 3840, height: 2160))
  }

  func testFitRotatesDisplayBoxForPortraitInput() throws {
    let dimensions = try OutputResolution.fit(width: 3840, height: 2160).dimensions(
      sourceWidth: 1080,
      sourceHeight: 1920,
      maximumScale: 4
    )
    XCTAssertEqual(dimensions, PixelDimensions(width: 2160, height: 3840))
  }

  func testFitPreservesNonWidescreenAspectRatio() throws {
    let dimensions = try OutputResolution.fit(width: 3840, height: 2160).dimensions(
      sourceWidth: 1440,
      sourceHeight: 1080,
      maximumScale: 4
    )
    XCTAssertEqual(dimensions, PixelDimensions(width: 2880, height: 2160))
  }

  func testRejectsResolutionBeyondModelScale() {
    XCTAssertThrowsError(
      try OutputResolution.shortEdge(4320).dimensions(
        sourceWidth: 1920,
        sourceHeight: 1080,
        maximumScale: 2
      )
    )
  }

  func testRejectsDownscalingRequest() {
    XCTAssertThrowsError(
      try OutputResolution.shortEdge(720).dimensions(
        sourceWidth: 1920,
        sourceHeight: 1080,
        maximumScale: 4
      )
    )
  }
}
