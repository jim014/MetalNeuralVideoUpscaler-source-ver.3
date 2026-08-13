import CoreVideo
import XCTest

@testable import UpscalerCore

final class PixelBufferFactoryTests: XCTestCase {
  func testCreatesMetalCompatibleIOSurfaceBackedBGRABuffer() throws {
    let buffer: CVPixelBuffer
    do {
      buffer = try PixelBufferFactory.makeBGRA(width: 64, height: 64)
    } catch UpscalerError.processing(let message) where message.contains("-6662") {
      throw XCTSkip("현재 테스트 샌드박스가 IOSurface 할당을 허용하지 않습니다.")
    }

    XCTAssertEqual(CVPixelBufferGetPixelFormatType(buffer), kCVPixelFormatType_32BGRA)
    XCTAssertEqual(CVPixelBufferGetWidth(buffer), 64)
    XCTAssertEqual(CVPixelBufferGetHeight(buffer), 64)
    XCTAssertNotNil(CVPixelBufferGetIOSurface(buffer))
  }
}
