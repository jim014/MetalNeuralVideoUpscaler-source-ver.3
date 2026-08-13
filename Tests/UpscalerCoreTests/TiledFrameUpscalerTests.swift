import XCTest

@testable import UpscalerCore

final class TiledFrameUpscalerTests: XCTestCase {
  func testDestinationBoundariesCoverOutputWithoutGaps() {
    let sourceExtent = 1_919
    let destinationExtent = 3_840
    let sourceBoundaries = [0, 240, 480, 720, 960, 1_200, 1_440, 1_680, 1_919]

    let destinationBoundaries = sourceBoundaries.map {
      TiledFrameUpscaler.destinationBoundary(
        sourcePosition: $0,
        sourceExtent: sourceExtent,
        destinationExtent: destinationExtent
      )
    }

    XCTAssertEqual(destinationBoundaries.first, 0)
    XCTAssertEqual(destinationBoundaries.last, destinationExtent)
    XCTAssertEqual(destinationBoundaries, destinationBoundaries.sorted())
    for pair in zip(destinationBoundaries, destinationBoundaries.dropFirst()) {
      XCTAssertGreaterThan(pair.1, pair.0)
    }
  }

  func testHugeOverlapIsRejectedWithoutIntegerOverflow() {
    XCTAssertThrowsError(
      try TiledFrameUpscaler.validateOverlap(
        Int.max,
        tileWidth: 256,
        tileHeight: 256
      )
    )
  }

  func testParallelTileRegionsCoverDestinationExactlyOnce() {
    let outputWidth = 3_840
    let outputHeight = 2_160
    let regions = TiledFrameUpscaler.makeTileRegions(
      sourceWidth: 1_920,
      sourceHeight: 1_080,
      outputWidth: outputWidth,
      outputHeight: outputHeight,
      tileWidth: 256,
      tileHeight: 256,
      overlap: 8,
      scale: 4
    )

    XCTAssertEqual(regions.count, 40)
    XCTAssertTrue(regions.allSatisfy { $0.width > 0 && $0.height > 0 })
    XCTAssertTrue(
      regions.allSatisfy {
        $0.destinationX >= 0 && $0.destinationY >= 0
          && $0.destinationX + $0.width <= outputWidth
          && $0.destinationY + $0.height <= outputHeight
      }
    )
    XCTAssertEqual(
      regions.reduce(0) { $0 + $1.width * $1.height },
      outputWidth * outputHeight
    )

    for (index, lhs) in regions.enumerated() {
      for rhs in regions.dropFirst(index + 1) {
        let overlapWidth =
          min(lhs.destinationX + lhs.width, rhs.destinationX + rhs.width)
          - max(lhs.destinationX, rhs.destinationX)
        let overlapHeight =
          min(lhs.destinationY + lhs.height, rhs.destinationY + rhs.height)
          - max(lhs.destinationY, rhs.destinationY)
        XCTAssertFalse(overlapWidth > 0 && overlapHeight > 0)
      }
    }
  }

  func testMetalCompositionShaderCompiles() throws {
    do {
      _ = try MetalFrameProcessor()
    } catch UpscalerError.metalUnavailable(let message)
      where message.contains("사용할 수 있는 GPU가 없습니다")
    {
      throw XCTSkip("현재 테스트 환경에서 Metal GPU를 사용할 수 없습니다.")
    }
  }
}
