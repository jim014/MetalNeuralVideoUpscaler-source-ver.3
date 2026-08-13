import AVFoundation
import Foundation

public enum OutputCodec: String, CaseIterable, Sendable {
  case hevc
  case h264

  var avCodec: AVVideoCodecType {
    switch self {
    case .hevc: return .hevc
    case .h264: return .h264
    }
  }
}

public struct UpscaleConfiguration: Sendable {
  public var inputURL: URL
  public var outputURL: URL
  public var modelURL: URL
  public var outputResolution: OutputResolution
  public var computePolicy: ComputePolicy
  public var tileScheduler: TileSchedulerPolicy
  public var codec: OutputCodec
  public var bitrateMbps: Double?
  public var tileOverlap: Int
  public var sharpen: Float
  public var copyAudio: Bool
  public var overwrite: Bool

  public init(
    inputURL: URL,
    outputURL: URL,
    modelURL: URL,
    outputResolution: OutputResolution = .modelScale,
    computePolicy: ComputePolicy = .neural,
    tileScheduler: TileSchedulerPolicy = .aneGPUCPU,
    codec: OutputCodec = .hevc,
    bitrateMbps: Double? = nil,
    tileOverlap: Int = 8,
    sharpen: Float = 0.12,
    copyAudio: Bool = true,
    overwrite: Bool = false
  ) {
    self.inputURL = inputURL
    self.outputURL = outputURL
    self.modelURL = modelURL
    self.outputResolution = outputResolution
    self.computePolicy = computePolicy
    self.tileScheduler = tileScheduler
    self.codec = codec
    self.bitrateMbps = bitrateMbps
    self.tileOverlap = tileOverlap
    self.sharpen = sharpen
    self.copyAudio = copyAudio
    self.overwrite = overwrite
  }

  public func validated() throws -> Self {
    let fileManager = FileManager.default
    guard inputURL.standardizedFileURL != outputURL.standardizedFileURL else {
      throw UpscalerError.invalidArguments("입력 파일과 출력 파일 경로는 달라야 합니다.")
    }
    guard fileManager.fileExists(atPath: inputURL.path) else {
      throw UpscalerError.inputNotFound(inputURL.path)
    }
    guard fileManager.fileExists(atPath: modelURL.path) else {
      throw UpscalerError.inputNotFound(modelURL.path)
    }
    if fileManager.fileExists(atPath: outputURL.path), !overwrite {
      throw UpscalerError.outputExists(outputURL.path)
    }
    guard tileOverlap >= 0 else {
      throw UpscalerError.invalidArguments("--overlap은 0 이상이어야 합니다.")
    }
    guard (0...1).contains(sharpen) else {
      throw UpscalerError.invalidArguments("--sharpen은 0...1 범위여야 합니다.")
    }
    if let bitrateMbps {
      let maximumConvertibleMbps = Double(Int.max / 1_000_000)
      guard bitrateMbps.isFinite,
        bitrateMbps > 0,
        bitrateMbps < maximumConvertibleMbps
      else {
        throw UpscalerError.invalidArguments(
          "--bitrate는 유한한 0보다 큰 숫자이며 시스템 정수 범위 안이어야 합니다."
        )
      }
    }
    return self
  }
}
