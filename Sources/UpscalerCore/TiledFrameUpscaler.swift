import CoreVideo
import Dispatch
import Foundation

struct TileRegion: Sendable, Equatable {
  let sourceX: Int
  let sourceY: Int
  let destinationX: Int
  let destinationY: Int
  let width: Int
  let height: Int
  let sourceOriginX: Float
  let sourceOriginY: Float
  let sourceStepX: Float
  let sourceStepY: Float
}

private final class TileJobQueue: @unchecked Sendable {
  private let lock = NSLock()
  private let jobs: [TileRegion]
  private var nextIndex = 0
  private var firstError: Error?

  init(jobs: [TileRegion]) {
    self.jobs = jobs
  }

  func next() -> TileRegion? {
    lock.lock()
    defer { lock.unlock() }
    guard firstError == nil, nextIndex < jobs.count else { return nil }
    defer { nextIndex += 1 }
    return jobs[nextIndex]
  }

  func fail(_ error: Error) {
    lock.lock()
    if firstError == nil {
      firstError = error
    }
    lock.unlock()
  }

  func resultError() -> Error? {
    lock.lock()
    defer { lock.unlock() }
    return firstError
  }
}

/// The source is read-only and workers write only to disjoint destination
/// rectangles. The wrapper documents that synchronization contract for Swift.
private final class ParallelFrameBuffers: @unchecked Sendable {
  let source: CVPixelBuffer
  let composed: CVPixelBuffer

  init(source: CVPixelBuffer, composed: CVPixelBuffer) {
    self.source = source
    self.composed = composed
  }
}

private final class WorkerRuntimeStatistics: @unchecked Sendable {
  private let lock = NSLock()
  private var tilesProcessed = 0
  private var processingSeconds = 0.0

  func record(seconds: Double) {
    lock.lock()
    tilesProcessed += 1
    processingSeconds += seconds
    lock.unlock()
  }

  func snapshot(name: String, computePolicy: ComputePolicy) -> TileWorkerStatistics {
    lock.lock()
    defer { lock.unlock() }
    return TileWorkerStatistics(
      name: name,
      computePolicy: computePolicy,
      tilesProcessed: tilesProcessed,
      processingSeconds: processingSeconds
    )
  }
}

private final class TileWorkerSlot {
  let input: CVPixelBuffer
  let output: CVPixelBuffer
  var pendingComposition: MetalCommandTicket?

  init(info: SuperResolutionModelInfo) throws {
    input = try PixelBufferFactory.makeBGRA(width: info.tileWidth, height: info.tileHeight)
    output = try PixelBufferFactory.makeBGRA(
      width: info.outputTileWidth,
      height: info.outputTileHeight
    )
  }
}

private final class TileWorker: @unchecked Sendable {
  let name: String
  let computePolicy: ComputePolicy
  let model: CoreMLSuperResolution
  let metal: MetalFrameProcessor
  private let slots: [TileWorkerSlot]
  private var nextSlotIndex = 0
  private let runtimeStatistics = WorkerRuntimeStatistics()

  init(
    name: String,
    computePolicy: ComputePolicy,
    model: CoreMLSuperResolution,
    metal: MetalFrameProcessor
  ) throws {
    self.name = name
    self.computePolicy = computePolicy
    self.model = model
    self.metal = metal
    slots = try (0..<2).map { _ in try TileWorkerSlot(info: model.info) }
  }

  func process(
    _ region: TileRegion,
    source: CVPixelBuffer,
    composed: CVPixelBuffer
  ) throws {
    let started = DispatchTime.now().uptimeNanoseconds
    defer {
      let finished = DispatchTime.now().uptimeNanoseconds
      let elapsed = Double(finished &- started) / 1_000_000_000
      runtimeStatistics.record(seconds: elapsed)
    }

    let slot = slots[nextSlotIndex]
    nextSlotIndex = (nextSlotIndex + 1) % slots.count
    if let pendingComposition = slot.pendingComposition {
      slot.pendingComposition = nil
      try pendingComposition.wait()
    }

    try metal.extractTile(
      from: source,
      into: slot.input,
      sourceX: region.sourceX,
      sourceY: region.sourceY
    )

    let prediction = try model.predict(
      pixelBuffer: slot.input,
      outputBacking: slot.output
    )
    guard CVPixelBufferGetWidth(prediction) == model.info.outputTileWidth,
      CVPixelBufferGetHeight(prediction) == model.info.outputTileHeight
    else {
      throw UpscalerError.processing(
        "\(name) 모델 출력 타일 크기가 계약과 다릅니다: "
          + "\(CVPixelBufferGetWidth(prediction))x\(CVPixelBufferGetHeight(prediction))"
      )
    }

    slot.pendingComposition = try metal.composeRegionAsync(
      from: prediction,
      into: composed,
      destinationX: region.destinationX,
      destinationY: region.destinationY,
      width: region.width,
      height: region.height,
      sourceOriginX: region.sourceOriginX,
      sourceOriginY: region.sourceOriginY,
      sourceStepX: region.sourceStepX,
      sourceStepY: region.sourceStepY
    )
  }

  func finishPendingCompositions() throws {
    for slot in slots {
      if let pendingComposition = slot.pendingComposition {
        slot.pendingComposition = nil
        try pendingComposition.wait()
      }
    }
  }

  func statistics() -> TileWorkerStatistics {
    runtimeStatistics.snapshot(name: name, computePolicy: computePolicy)
  }

  func flushTextureCache() {
    metal.flushTextureCache()
  }
}

/// Runs independent tiles on dedicated ANE/GPU/CPU Core ML model instances.
/// Each worker owns its input/output backing and Metal queue. The shared queue
/// naturally gives more tiles to the workers that finish sooner.
final class TiledFrameUpscaler {
  let info: SuperResolutionModelInfo
  let overlap: Int
  let sharpen: Float
  private let workers: [TileWorker]
  private let frameMetal: MetalFrameProcessor
  private var composedFrame: CVPixelBuffer?

  init(
    workerModels: [(descriptor: TileWorkerDescriptor, model: CoreMLSuperResolution)],
    workerMetals: [MetalFrameProcessor],
    frameMetal: MetalFrameProcessor,
    overlap: Int,
    sharpen: Float
  ) throws {
    guard let first = workerModels.first else {
      throw UpscalerError.processing("최소 한 개의 타일 작업자가 필요합니다.")
    }
    guard workerModels.count == workerMetals.count else {
      throw UpscalerError.processing("타일 작업자와 Metal 처리기 수가 일치하지 않습니다.")
    }

    let resolvedInfo = first.model.info
    for workerModel in workerModels.dropFirst() where workerModel.model.info != resolvedInfo {
      throw UpscalerError.unsupportedModel("이기종 작업자의 모델 입출력 계약이 서로 다릅니다.")
    }
    try Self.validateOverlap(
      overlap,
      tileWidth: resolvedInfo.tileWidth,
      tileHeight: resolvedInfo.tileHeight
    )

    info = resolvedInfo
    self.frameMetal = frameMetal
    self.overlap = overlap
    self.sharpen = sharpen
    workers = try zip(workerModels, workerMetals).map { pair in
      try TileWorker(
        name: pair.0.descriptor.name,
        computePolicy: pair.0.descriptor.computePolicy,
        model: pair.0.model,
        metal: pair.1
      )
    }
  }

  func upscale(source: CVPixelBuffer, into output: CVPixelBuffer) throws {
    let sourceWidth = CVPixelBufferGetWidth(source)
    let sourceHeight = CVPixelBufferGetHeight(source)
    let scale = info.scale
    let outputWidth = CVPixelBufferGetWidth(output)
    let outputHeight = CVPixelBufferGetHeight(output)
    guard sourceWidth > 0, sourceHeight > 0, scale > 0 else {
      throw UpscalerError.processing("원본 프레임 또는 모델 배율이 올바르지 않습니다.")
    }
    let maximumWidth = Double(sourceWidth) * Double(scale)
    let maximumHeight = Double(sourceHeight) * Double(scale)
    guard outputWidth > 0,
      outputHeight > 0,
      Double(outputWidth) <= maximumWidth,
      Double(outputHeight) <= maximumHeight
    else {
      let maximumDescription = String(format: "%.0fx%.0f", maximumWidth, maximumHeight)
      throw UpscalerError.processing(
        "출력 버퍼 크기가 잘못되었습니다: \(outputWidth)x\(outputHeight), "
          + "모델 최대 \(maximumDescription)"
      )
    }

    let composed = try reusableComposedFrame(width: outputWidth, height: outputHeight)
    let regions = Self.makeTileRegions(
      sourceWidth: sourceWidth,
      sourceHeight: sourceHeight,
      outputWidth: outputWidth,
      outputHeight: outputHeight,
      tileWidth: info.tileWidth,
      tileHeight: info.tileHeight,
      overlap: overlap,
      scale: scale
    )
    let jobQueue = TileJobQueue(jobs: regions)
    let frameBuffers = ParallelFrameBuffers(source: source, composed: composed)
    let group = DispatchGroup()

    for worker in workers {
      DispatchQueue.global(qos: .userInitiated).async(group: group) {
        var workerError: Error?
        do {
          while let region = jobQueue.next() {
            try autoreleasepool {
              try worker.process(
                region,
                source: frameBuffers.source,
                composed: frameBuffers.composed
              )
            }
          }
        } catch {
          workerError = error
        }
        do {
          try worker.finishPendingCompositions()
        } catch {
          if workerError == nil {
            workerError = error
          }
        }
        if let workerError {
          jobQueue.fail(
            UpscalerError.processing(
              "\(worker.name) 타일 작업자 실패: \(workerError.localizedDescription)"
            )
          )
        }
      }
    }

    group.wait()
    for worker in workers {
      worker.flushTextureCache()
    }
    if let error = jobQueue.resultError() {
      throw error
    }

    try frameMetal.finishFrame(assembled: composed, output: output, sharpen: sharpen)
  }

  var workerStatistics: [TileWorkerStatistics] {
    workers.map { $0.statistics() }
  }

  private func reusableComposedFrame(width: Int, height: Int) throws -> CVPixelBuffer {
    if let composedFrame,
      CVPixelBufferGetWidth(composedFrame) == width,
      CVPixelBufferGetHeight(composedFrame) == height
    {
      return composedFrame
    }

    let buffer = try PixelBufferFactory.makeBGRA(width: width, height: height)
    composedFrame = buffer
    return buffer
  }

  static func makeTileRegions(
    sourceWidth: Int,
    sourceHeight: Int,
    outputWidth: Int,
    outputHeight: Int,
    tileWidth: Int,
    tileHeight: Int,
    overlap: Int,
    scale: Int
  ) -> [TileRegion] {
    let coreTileWidth = tileWidth - overlap * 2
    let coreTileHeight = tileHeight - overlap * 2
    let maximumWidth = Double(sourceWidth) * Double(scale)
    let maximumHeight = Double(sourceHeight) * Double(scale)
    let sourceStepX = Float(maximumWidth / Double(outputWidth))
    let sourceStepY = Float(maximumHeight / Double(outputHeight))
    var regions: [TileRegion] = []

    var sourceY = 0
    while sourceY < sourceHeight {
      let copyHeight = min(coreTileHeight, sourceHeight - sourceY)
      var sourceX = 0
      while sourceX < sourceWidth {
        let copyWidth = min(coreTileWidth, sourceWidth - sourceX)
        let destinationX = destinationBoundary(
          sourcePosition: sourceX,
          sourceExtent: sourceWidth,
          destinationExtent: outputWidth
        )
        let destinationY = destinationBoundary(
          sourcePosition: sourceY,
          sourceExtent: sourceHeight,
          destinationExtent: outputHeight
        )
        let destinationEndX = destinationBoundary(
          sourcePosition: sourceX + copyWidth,
          sourceExtent: sourceWidth,
          destinationExtent: outputWidth
        )
        let destinationEndY = destinationBoundary(
          sourcePosition: sourceY + copyHeight,
          sourceExtent: sourceHeight,
          destinationExtent: outputHeight
        )

        regions.append(
          TileRegion(
            sourceX: sourceX - overlap,
            sourceY: sourceY - overlap,
            destinationX: destinationX,
            destinationY: destinationY,
            width: destinationEndX - destinationX,
            height: destinationEndY - destinationY,
            sourceOriginX: Float(overlap - sourceX) * Float(scale),
            sourceOriginY: Float(overlap - sourceY) * Float(scale),
            sourceStepX: sourceStepX,
            sourceStepY: sourceStepY
          )
        )
        sourceX += coreTileWidth
      }
      sourceY += coreTileHeight
    }
    return regions
  }

  static func destinationBoundary(
    sourcePosition: Int,
    sourceExtent: Int,
    destinationExtent: Int
  ) -> Int {
    Int(
      (Double(sourcePosition) * Double(destinationExtent) / Double(sourceExtent)).rounded()
    )
  }

  static func validateOverlap(_ overlap: Int, tileWidth: Int, tileHeight: Int) throws {
    guard tileWidth > 0, tileHeight > 0 else {
      throw UpscalerError.invalidArguments("모델 타일 크기는 0보다 커야 합니다.")
    }
    let maximumOverlap = (min(tileWidth, tileHeight) - 1) / 2
    guard overlap >= 0, overlap <= maximumOverlap else {
      throw UpscalerError.invalidArguments(
        "--overlap \(overlap)이 모델 타일 \(tileWidth)x\(tileHeight)에 비해 너무 큽니다."
      )
    }
  }
}
