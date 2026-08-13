import Foundation
import XCTest

@testable import UpscalerCore

final class UpscaleConfigurationTests: XCTestCase {
  func testDefaultConfigurationUsesHeterogeneousScheduler() {
    let configuration = UpscaleConfiguration(
      inputURL: URL(fileURLWithPath: "/tmp/input.mov"),
      outputURL: URL(fileURLWithPath: "/tmp/output.mp4"),
      modelURL: URL(fileURLWithPath: "/tmp/model.mlpackage")
    )

    XCTAssertEqual(configuration.computePolicy, .neural)
    XCTAssertEqual(configuration.tileScheduler, .aneGPUCPU)
    XCTAssertEqual(configuration.codec, .hevc)
    XCTAssertEqual(configuration.tileOverlap, 8)
    XCTAssertEqual(configuration.sharpen, 0.12, accuracy: 0.0001)
    XCTAssertTrue(configuration.copyAudio)
  }

  func testRejectsSameInputAndOutputPath() throws {
    let temporary = FileManager.default.temporaryDirectory
      .appendingPathComponent(UUID().uuidString)
      .appendingPathExtension("mov")
    let configuration = UpscaleConfiguration(
      inputURL: temporary,
      outputURL: temporary,
      modelURL: URL(fileURLWithPath: "/tmp/model.mlpackage"),
      overwrite: true
    )

    XCTAssertThrowsError(try configuration.validated()) { error in
      XCTAssertEqual(
        error as? UpscalerError,
        .invalidArguments("입력 파일과 출력 파일 경로는 달라야 합니다.")
      )
    }
  }

  func testRejectsOutOfRangeSharpening() throws {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let input = directory.appendingPathComponent("input.mov")
    let model = directory.appendingPathComponent("model.mlpackage", isDirectory: true)
    FileManager.default.createFile(atPath: input.path, contents: Data())
    try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)

    let configuration = UpscaleConfiguration(
      inputURL: input,
      outputURL: directory.appendingPathComponent("output.mp4"),
      modelURL: model,
      sharpen: 1.1
    )

    XCTAssertThrowsError(try configuration.validated()) { error in
      XCTAssertEqual(
        error as? UpscalerError,
        .invalidArguments("--sharpen은 0...1 범위여야 합니다.")
      )
    }
  }

  func testRejectsNonFiniteBitratesBeforeIntegerConversion() throws {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let input = directory.appendingPathComponent("input.mov")
    let model = directory.appendingPathComponent("model.mlpackage", isDirectory: true)
    FileManager.default.createFile(atPath: input.path, contents: Data())
    try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)

    for invalidBitrate in [Double.nan, Double.infinity, -Double.infinity] {
      let configuration = UpscaleConfiguration(
        inputURL: input,
        outputURL: directory.appendingPathComponent("output.mp4"),
        modelURL: model,
        bitrateMbps: invalidBitrate
      )

      XCTAssertThrowsError(try configuration.validated()) { error in
        XCTAssertEqual(
          error as? UpscalerError,
          .invalidArguments(
            "--bitrate는 유한한 0보다 큰 숫자이며 시스템 정수 범위 안이어야 합니다."
          )
        )
      }
    }
  }

  func testRejectsBitrateBeyondIntegerConversionRange() throws {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let input = directory.appendingPathComponent("input.mov")
    let model = directory.appendingPathComponent("model.mlpackage", isDirectory: true)
    FileManager.default.createFile(atPath: input.path, contents: Data())
    try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)

    let configuration = UpscaleConfiguration(
      inputURL: input,
      outputURL: directory.appendingPathComponent("output.mp4"),
      modelURL: model,
      bitrateMbps: Double(Int.max)
    )

    XCTAssertThrowsError(try configuration.validated())
  }
}
