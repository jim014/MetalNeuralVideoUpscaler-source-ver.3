@preconcurrency import AVFoundation
import CoreMedia
import CoreVideo
import Foundation

public struct UpscaleProgress: Sendable {
  public let frame: Int
  public let presentationSeconds: Double
  public let durationSeconds: Double

  public var fractionCompleted: Double {
    guard durationSeconds.isFinite, durationSeconds > 0 else { return 0 }
    return min(max(presentationSeconds / durationSeconds, 0), 1)
  }
}

private final class AudioTransfer: @unchecked Sendable {
  let output: AVAssetReaderTrackOutput
  let input: AVAssetWriterInput
  let reader: AVAssetReader
  let writer: AVAssetWriter

  init(
    output: AVAssetReaderTrackOutput,
    input: AVAssetWriterInput,
    reader: AVAssetReader,
    writer: AVAssetWriter
  ) {
    self.output = output
    self.input = input
    self.reader = reader
    self.writer = writer
  }
}

private final class WriterCompletion: @unchecked Sendable {
  let writer: AVAssetWriter

  init(_ writer: AVAssetWriter) {
    self.writer = writer
  }
}

public final class VideoUpscaler {
  public let configuration: UpscaleConfiguration
  public private(set) var modelInfo: SuperResolutionModelInfo?
  public private(set) var metalDeviceName: String?
  public private(set) var outputDimensions: PixelDimensions?
  public private(set) var workerStatistics: [TileWorkerStatistics] = []

  public init(configuration: UpscaleConfiguration) {
    self.configuration = configuration
  }

  public func run(progress: (@Sendable (UpscaleProgress) -> Void)? = nil) async throws {
    let configuration = try configuration.validated()
    let fileManager = FileManager.default
    if configuration.overwrite, fileManager.fileExists(atPath: configuration.outputURL.path) {
      try fileManager.removeItem(at: configuration.outputURL)
    }

    let preparedModelURL = try CoreMLSuperResolution.prepareModel(at: configuration.modelURL)
    let descriptors = configuration.tileScheduler.workerDescriptors(
      serialPolicy: configuration.computePolicy
    )
    let workerModels = try descriptors.map { descriptor in
      (
        descriptor: descriptor,
        model: try CoreMLSuperResolution(
          preparedModelURL: preparedModelURL,
          computePolicy: descriptor.computePolicy,
          allocateDefaultOutputBacking: false
        )
      )
    }
    guard let resolvedModel = workerModels.first?.model else {
      throw UpscalerError.processing("Core ML 타일 작업자를 만들지 못했습니다.")
    }
    let workerMetals = try descriptors.map { _ in try MetalFrameProcessor() }
    let frameMetal = try MetalFrameProcessor()
    let frameUpscaler = try TiledFrameUpscaler(
      workerModels: workerModels,
      workerMetals: workerMetals,
      frameMetal: frameMetal,
      overlap: configuration.tileOverlap,
      sharpen: configuration.sharpen
    )
    modelInfo = resolvedModel.info
    metalDeviceName = frameMetal.device.name

    let asset = AVURLAsset(url: configuration.inputURL)
    let videoTracks = try await asset.loadTracks(withMediaType: .video)
    guard let videoTrack = videoTracks.first else {
      throw UpscalerError.noVideoTrack
    }

    let naturalSize = try await videoTrack.load(.naturalSize)
    let transform = try await videoTrack.load(.preferredTransform)
    let nominalFrameRate = try await videoTrack.load(.nominalFrameRate)
    let duration = try await asset.load(.duration)
    let sourceWidth = Int(abs(naturalSize.width).rounded())
    let sourceHeight = Int(abs(naturalSize.height).rounded())
    guard sourceWidth > 0, sourceHeight > 0 else {
      throw UpscalerError.mediaSetup("원본 영상 크기가 올바르지 않습니다: \(naturalSize)")
    }

    let resolvedDimensions = try configuration.outputResolution.dimensions(
      sourceWidth: sourceWidth,
      sourceHeight: sourceHeight,
      maximumScale: resolvedModel.info.scale
    )
    let outputWidth = resolvedDimensions.width
    let outputHeight = resolvedDimensions.height
    outputDimensions = resolvedDimensions
    let reader = try AVAssetReader(asset: asset)
    let writer: AVAssetWriter
    do {
      writer = try AVAssetWriter(
        outputURL: configuration.outputURL,
        fileType: Self.outputFileType(for: configuration.outputURL)
      )
    } catch {
      throw UpscalerError.mediaSetup("출력 컨테이너 생성 실패: \(error.localizedDescription)")
    }

    let videoOutput = AVAssetReaderTrackOutput(
      track: videoTrack,
      outputSettings: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        kCVPixelBufferMetalCompatibilityKey as String: true,
      ]
    )
    videoOutput.alwaysCopiesSampleData = false
    guard reader.canAdd(videoOutput) else {
      throw UpscalerError.mediaSetup("영상 디코더 출력을 추가할 수 없습니다.")
    }
    reader.add(videoOutput)

    let frameRate = nominalFrameRate > 0 ? Double(nominalFrameRate) : 30
    let bitrate = Self.videoBitrate(
      configuredMbps: configuration.bitrateMbps,
      width: outputWidth,
      height: outputHeight,
      frameRate: frameRate
    )
    let videoSettings: [String: Any] = [
      AVVideoCodecKey: configuration.codec.avCodec,
      AVVideoWidthKey: outputWidth,
      AVVideoHeightKey: outputHeight,
      AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: bitrate,
        AVVideoExpectedSourceFrameRateKey: Int(frameRate.rounded()),
        AVVideoMaxKeyFrameIntervalKey: max(1, Int(frameRate.rounded() * 2)),
        AVVideoAllowFrameReorderingKey: true,
      ],
      AVVideoColorPropertiesKey: [
        AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
        AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
        AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
      ],
    ]
    guard writer.canApply(outputSettings: videoSettings, forMediaType: .video) else {
      throw UpscalerError.mediaSetup(
        "선택한 코덱이 \(outputWidth)x\(outputHeight) 출력을 지원하지 않습니다. 코덱이나 배율을 바꾸세요."
      )
    }

    let videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
    videoInput.expectsMediaDataInRealTime = false
    videoInput.transform = transform
    guard writer.canAdd(videoInput) else {
      throw UpscalerError.mediaSetup("영상 인코더 입력을 추가할 수 없습니다.")
    }
    writer.add(videoInput)

    let adaptor = AVAssetWriterInputPixelBufferAdaptor(
      assetWriterInput: videoInput,
      sourcePixelBufferAttributes: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        kCVPixelBufferWidthKey as String: outputWidth,
        kCVPixelBufferHeightKey as String: outputHeight,
        kCVPixelBufferMetalCompatibilityKey as String: true,
        kCVPixelBufferIOSurfacePropertiesKey as String: [:],
      ]
    )

    let audioTransfer =
      configuration.copyAudio
      ? try await Self.makeAudioTransfer(asset: asset, reader: reader, writer: writer)
      : nil

    guard writer.startWriting() else {
      throw UpscalerError.mediaSetup(
        "인코더 시작 실패: \(writer.error?.localizedDescription ?? "알 수 없는 오류")")
    }
    guard reader.startReading() else {
      writer.cancelWriting()
      throw UpscalerError.mediaSetup(
        "디코더 시작 실패: \(reader.error?.localizedDescription ?? "알 수 없는 오류")")
    }
    writer.startSession(atSourceTime: .zero)

    let audioTask: Task<Void, Error>? = audioTransfer.map { transfer in
      Task.detached(priority: .utility) {
        try Self.copyAudio(transfer)
      }
    }

    do {
      guard let pool = adaptor.pixelBufferPool else {
        throw UpscalerError.mediaSetup("출력 CVPixelBufferPool이 생성되지 않았습니다.")
      }

      let durationSeconds = CMTimeGetSeconds(duration)
      var frameCount = 0
      while let sampleBuffer = videoOutput.copyNextSampleBuffer() {
        try autoreleasepool {
          try Self.waitUntilReady(videoInput, reader: reader, writer: writer)
          guard let sourceBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            throw UpscalerError.processing("디코딩된 프레임에 CVPixelBuffer가 없습니다.")
          }

          var outputBuffer: CVPixelBuffer?
          let poolStatus = CVPixelBufferPoolCreatePixelBuffer(
            kCFAllocatorDefault,
            pool,
            &outputBuffer
          )
          guard poolStatus == kCVReturnSuccess, let outputBuffer else {
            throw UpscalerError.processing("출력 프레임 할당 실패 (\(poolStatus))")
          }

          try frameUpscaler.upscale(source: sourceBuffer, into: outputBuffer)
          let timestamp = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
          guard adaptor.append(outputBuffer, withPresentationTime: timestamp) else {
            throw UpscalerError.processing(
              "프레임 인코딩 실패: \(writer.error?.localizedDescription ?? "알 수 없는 오류")"
            )
          }
          frameCount += 1
          progress?(
            UpscaleProgress(
              frame: frameCount,
              presentationSeconds: CMTimeGetSeconds(timestamp),
              durationSeconds: durationSeconds
            )
          )
        }
      }

      if reader.status == .failed {
        throw UpscalerError.processing(
          "영상 디코딩 실패: \(reader.error?.localizedDescription ?? "알 수 없는 오류")"
        )
      }
      videoInput.markAsFinished()
      if let audioTask {
        try await audioTask.value
      }
      try await Self.finishWriting(writer)
      workerStatistics = frameUpscaler.workerStatistics
    } catch {
      audioTask?.cancel()
      reader.cancelReading()
      writer.cancelWriting()
      try? fileManager.removeItem(at: configuration.outputURL)
      throw error
    }
  }

  private static func outputFileType(for url: URL) -> AVFileType {
    url.pathExtension.lowercased() == "mov" ? .mov : .mp4
  }

  private static func videoBitrate(
    configuredMbps: Double?,
    width: Int,
    height: Int,
    frameRate: Double
  ) -> Int {
    if let configuredMbps {
      return Int(configuredMbps * 1_000_000)
    }
    let estimated = Double(width) * Double(height) * frameRate * 0.09
    return Int(min(max(estimated, 8_000_000), 120_000_000))
  }

  private static func makeAudioTransfer(
    asset: AVAsset,
    reader: AVAssetReader,
    writer: AVAssetWriter
  ) async throws -> AudioTransfer? {
    guard let track = try await asset.loadTracks(withMediaType: .audio).first else {
      return nil
    }
    let descriptions = try await track.load(.formatDescriptions)
    let basicDescription = descriptions.first
      .flatMap { CMAudioFormatDescriptionGetStreamBasicDescription($0)?.pointee }
    let sampleRate = basicDescription?.mSampleRate ?? 48_000
    let channels = max(1, min(Int(basicDescription?.mChannelsPerFrame ?? 2), 8))

    let output = AVAssetReaderTrackOutput(
      track: track,
      outputSettings: [
        AVFormatIDKey: kAudioFormatLinearPCM,
        AVSampleRateKey: sampleRate,
        AVNumberOfChannelsKey: min(channels, 2),
        AVLinearPCMBitDepthKey: 16,
        AVLinearPCMIsBigEndianKey: false,
        AVLinearPCMIsFloatKey: false,
        AVLinearPCMIsNonInterleaved: false,
      ]
    )
    output.alwaysCopiesSampleData = false
    guard reader.canAdd(output) else {
      throw UpscalerError.mediaSetup("오디오 디코더 출력을 추가할 수 없습니다.")
    }
    reader.add(output)

    let input = AVAssetWriterInput(
      mediaType: .audio,
      outputSettings: [
        AVFormatIDKey: kAudioFormatMPEG4AAC,
        AVSampleRateKey: sampleRate,
        AVNumberOfChannelsKey: min(channels, 2),
        AVEncoderBitRateKey: 192_000,
      ]
    )
    input.expectsMediaDataInRealTime = false
    guard writer.canAdd(input) else {
      throw UpscalerError.mediaSetup("AAC 오디오 인코더 입력을 추가할 수 없습니다.")
    }
    writer.add(input)
    return AudioTransfer(output: output, input: input, reader: reader, writer: writer)
  }

  private static func copyAudio(_ transfer: AudioTransfer) throws {
    defer { transfer.input.markAsFinished() }
    while !Task.isCancelled, let sampleBuffer = transfer.output.copyNextSampleBuffer() {
      try waitUntilReady(transfer.input, reader: transfer.reader, writer: transfer.writer)
      guard transfer.input.append(sampleBuffer) else {
        throw UpscalerError.processing(
          "오디오 인코딩 실패: \(transfer.writer.error?.localizedDescription ?? "알 수 없는 오류")"
        )
      }
    }
    if Task.isCancelled {
      throw CancellationError()
    }
  }

  private static func waitUntilReady(
    _ input: AVAssetWriterInput,
    reader: AVAssetReader,
    writer: AVAssetWriter
  ) throws {
    while !input.isReadyForMoreMediaData {
      if Task.isCancelled {
        throw CancellationError()
      }
      if reader.status == .failed {
        throw UpscalerError.processing(reader.error?.localizedDescription ?? "디코더 오류")
      }
      if writer.status == .failed || writer.status == .cancelled {
        throw UpscalerError.processing(writer.error?.localizedDescription ?? "인코더 오류")
      }
      Thread.sleep(forTimeInterval: 0.002)
    }
  }

  private static func finishWriting(_ writer: AVAssetWriter) async throws {
    let completion = WriterCompletion(writer)
    try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
      completion.writer.finishWriting {
        if completion.writer.status == .completed {
          continuation.resume()
        } else {
          continuation.resume(
            throwing: UpscalerError.processing(
              "출력 파일 마무리 실패: "
                + "\(completion.writer.error?.localizedDescription ?? "알 수 없는 오류")"
            )
          )
        }
      }
    }
  }
}
