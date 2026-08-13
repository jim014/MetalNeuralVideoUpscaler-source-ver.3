import CoreML
import CoreVideo
import Foundation

public struct SuperResolutionModelInfo: Sendable, Equatable {
  public let inputName: String
  public let outputName: String
  public let tileWidth: Int
  public let tileHeight: Int
  public let outputTileWidth: Int
  public let outputTileHeight: Int
  public let scale: Int
}

/// Synchronous Core ML inference wrapper. Pixel work before and after inference
/// stays in IOSurface-backed CVPixelBuffers so Metal and Core ML can share them.
public final class CoreMLSuperResolution {
  private let model: MLModel
  private let outputBacking: CVPixelBuffer?
  public let info: SuperResolutionModelInfo

  public convenience init(modelURL: URL, computePolicy: ComputePolicy) throws {
    try self.init(
      preparedModelURL: Self.prepareModel(at: modelURL),
      computePolicy: computePolicy,
      allocateDefaultOutputBacking: true
    )
  }

  /// Compiles a source model once so heterogeneous workers can load the same
  /// compiled artifact without repeating the expensive conversion step.
  static func prepareModel(at modelURL: URL) throws -> URL {
    if modelURL.pathExtension.lowercased() == "mlmodelc" {
      return modelURL
    }
    do {
      return try MLModel.compileModel(at: modelURL)
    } catch {
      throw UpscalerError.unsupportedModel("컴파일 실패: \(error.localizedDescription)")
    }
  }

  init(
    preparedModelURL: URL,
    computePolicy: ComputePolicy,
    allocateDefaultOutputBacking: Bool
  ) throws {
    guard preparedModelURL.pathExtension.lowercased() == "mlmodelc" else {
      throw UpscalerError.unsupportedModel("컴파일된 .mlmodelc 경로가 필요합니다.")
    }

    let configuration = MLModelConfiguration()
    configuration.computeUnits = computePolicy.coreMLComputeUnits

    do {
      model = try MLModel(contentsOf: preparedModelURL, configuration: configuration)
    } catch {
      throw UpscalerError.unsupportedModel("로드 실패: \(error.localizedDescription)")
    }

    let description = model.modelDescription
    guard let input = description.inputDescriptionsByName.first(where: { $0.value.type == .image }),
      let inputConstraint = input.value.imageConstraint
    else {
      throw UpscalerError.unsupportedModel("CVPixelBuffer 이미지 입력이 필요합니다.")
    }
    guard
      let output = description.outputDescriptionsByName.first(where: { $0.value.type == .image }),
      let outputConstraint = output.value.imageConstraint
    else {
      throw UpscalerError.unsupportedModel("CVPixelBuffer 이미지 출력이 필요합니다.")
    }

    let inputWidth = inputConstraint.pixelsWide
    let inputHeight = inputConstraint.pixelsHigh
    let outputWidth = outputConstraint.pixelsWide
    let outputHeight = outputConstraint.pixelsHigh
    guard inputWidth > 0, inputHeight > 0, outputWidth > 0, outputHeight > 0 else {
      throw UpscalerError.unsupportedModel(
        "현재 구현은 고정 크기 이미지 입출력을 사용합니다. 변환 도구로 모델을 다시 생성하세요."
      )
    }
    guard outputWidth % inputWidth == 0,
      outputHeight % inputHeight == 0,
      outputWidth / inputWidth == outputHeight / inputHeight
    else {
      throw UpscalerError.unsupportedModel("입출력 배율은 동일한 정수여야 합니다.")
    }

    let resolvedInfo = SuperResolutionModelInfo(
      inputName: input.key,
      outputName: output.key,
      tileWidth: inputWidth,
      tileHeight: inputHeight,
      outputTileWidth: outputWidth,
      outputTileHeight: outputHeight,
      scale: outputWidth / inputWidth
    )
    info = resolvedInfo
    outputBacking =
      allocateDefaultOutputBacking
      ? try PixelBufferFactory.makeBGRA(
        width: resolvedInfo.outputTileWidth,
        height: resolvedInfo.outputTileHeight
      )
      : nil
  }

  public func predict(pixelBuffer: CVPixelBuffer) throws -> CVPixelBuffer {
    guard let outputBacking else {
      throw UpscalerError.processing("기본 Core ML 출력 backing이 생성되지 않았습니다.")
    }
    return try predict(pixelBuffer: pixelBuffer, outputBacking: outputBacking)
  }

  func predict(
    pixelBuffer: CVPixelBuffer,
    outputBacking: CVPixelBuffer
  ) throws -> CVPixelBuffer {
    guard CVPixelBufferGetWidth(outputBacking) == info.outputTileWidth,
      CVPixelBufferGetHeight(outputBacking) == info.outputTileHeight,
      CVPixelBufferGetPixelFormatType(outputBacking) == kCVPixelFormatType_32BGRA
    else {
      throw UpscalerError.processing("Core ML 출력 backing의 크기 또는 픽셀 형식이 잘못되었습니다.")
    }
    let provider: MLDictionaryFeatureProvider
    do {
      provider = try MLDictionaryFeatureProvider(dictionary: [
        info.inputName: MLFeatureValue(pixelBuffer: pixelBuffer)
      ])
    } catch {
      throw UpscalerError.processing("Core ML 입력 생성 실패: \(error.localizedDescription)")
    }

    do {
      let options = MLPredictionOptions()
      options.outputBackings = [info.outputName: outputBacking]
      let result = try model.prediction(from: provider, options: options)
      guard let output = result.featureValue(for: info.outputName)?.imageBufferValue else {
        throw UpscalerError.processing("Core ML 결과에 '\(info.outputName)' 이미지가 없습니다.")
      }
      return output
    } catch let error as UpscalerError {
      throw error
    } catch {
      throw UpscalerError.processing("Core ML 추론 실패: \(error.localizedDescription)")
    }
  }
}

enum PixelBufferFactory {
  static func makeBGRA(width: Int, height: Int) throws -> CVPixelBuffer {
    let attributes: [CFString: Any] = [
      kCVPixelBufferMetalCompatibilityKey: true,
      kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
      kCVPixelBufferCGImageCompatibilityKey: true,
      kCVPixelBufferCGBitmapContextCompatibilityKey: true,
    ]
    var buffer: CVPixelBuffer?
    let status = CVPixelBufferCreate(
      kCFAllocatorDefault,
      width,
      height,
      kCVPixelFormatType_32BGRA,
      attributes as CFDictionary,
      &buffer
    )
    guard status == kCVReturnSuccess, let buffer else {
      throw UpscalerError.processing("CVPixelBuffer 생성 실패 (상태 코드: \(status))")
    }
    return buffer
  }
}
