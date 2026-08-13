import CoreVideo
import Foundation
import Metal

private struct ExtractParameters {
  var sourceOrigin: SIMD2<Int32>
}

private struct ComposeParameters {
  var sourceOrigin: SIMD2<Float>
  var sourceStep: SIMD2<Float>
  var destinationOrigin: SIMD2<UInt32>
  var copySize: SIMD2<UInt32>
}

final class MetalCommandTicket: @unchecked Sendable {
  private let commandBuffer: MTLCommandBuffer

  init(commandBuffer: MTLCommandBuffer) {
    self.commandBuffer = commandBuffer
  }

  func wait() throws {
    commandBuffer.waitUntilCompleted()
    if commandBuffer.status == .error {
      throw UpscalerError.processing(
        "Metal 실행 실패: \(commandBuffer.error?.localizedDescription ?? "알 수 없는 오류")"
      )
    }
  }
}

/// GPU-side CVPixelBuffer tile extraction, composition, and post-sharpening.
/// All buffers are IOSurface-backed; there is no CPU pixel copy in the hot path.
final class MetalFrameProcessor {
  let device: MTLDevice
  private let synchronousCommandQueue: MTLCommandQueue
  private let compositionCommandQueue: MTLCommandQueue
  private let textureCache: CVMetalTextureCache
  private let extractPipeline: MTLComputePipelineState
  private let composePipeline: MTLComputePipelineState
  private let sharpenPipeline: MTLComputePipelineState

  init() throws {
    guard let device = MTLCreateSystemDefaultDevice() else {
      throw UpscalerError.metalUnavailable("이 Mac에 사용할 수 있는 GPU가 없습니다.")
    }
    guard let synchronousCommandQueue = device.makeCommandQueue(),
      let compositionCommandQueue = device.makeCommandQueue()
    else {
      throw UpscalerError.metalUnavailable("명령 큐를 만들 수 없습니다.")
    }

    var cache: CVMetalTextureCache?
    let cacheStatus = CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
    guard cacheStatus == kCVReturnSuccess, let cache else {
      throw UpscalerError.metalUnavailable("CVMetalTextureCache 생성 실패 (\(cacheStatus))")
    }

    let library: MTLLibrary
    do {
      library = try device.makeLibrary(source: Self.shaderSource, options: nil)
    } catch {
      throw UpscalerError.metalUnavailable("셰이더 컴파일 실패: \(error.localizedDescription)")
    }

    func makePipeline(_ name: String) throws -> MTLComputePipelineState {
      guard let function = library.makeFunction(name: name) else {
        throw UpscalerError.metalUnavailable("Metal 함수 누락: \(name)")
      }
      do {
        return try device.makeComputePipelineState(function: function)
      } catch {
        throw UpscalerError.metalUnavailable("\(name) 파이프라인 생성 실패: \(error.localizedDescription)")
      }
    }

    self.device = device
    self.synchronousCommandQueue = synchronousCommandQueue
    self.compositionCommandQueue = compositionCommandQueue
    self.textureCache = cache
    extractPipeline = try makePipeline("extractTile")
    composePipeline = try makePipeline("composeRegion")
    sharpenPipeline = try makePipeline("sharpenFrame")
  }

  func extractTile(
    from source: CVPixelBuffer,
    into destination: CVPixelBuffer,
    sourceX: Int,
    sourceY: Int
  ) throws {
    guard let sourceX32 = Int32(exactly: sourceX),
      let sourceY32 = Int32(exactly: sourceY)
    else {
      throw UpscalerError.processing("타일 원점이 Metal Int32 좌표 범위를 벗어났습니다.")
    }
    let sourceTexture = try makeTexture(from: source, label: "디코더 원본 프레임")
    let destinationTexture = try makeTexture(from: destination, label: "Core ML 입력 타일")
    var parameters = ExtractParameters(sourceOrigin: SIMD2(sourceX32, sourceY32))
    _ = try encode(
      commandQueue: synchronousCommandQueue,
      pipeline: extractPipeline,
      source: sourceTexture,
      destination: destinationTexture,
      width: CVPixelBufferGetWidth(destination),
      height: CVPixelBufferGetHeight(destination),
      waitUntilCompleted: true
    ) { encoder in
      encoder.setBytes(&parameters, length: MemoryLayout<ExtractParameters>.stride, index: 0)
    }
  }

  func composeRegion(
    from source: CVPixelBuffer,
    into destination: CVPixelBuffer,
    destinationX: Int,
    destinationY: Int,
    width: Int,
    height: Int,
    sourceOriginX: Float,
    sourceOriginY: Float,
    sourceStepX: Float,
    sourceStepY: Float
  ) throws {
    try composeRegionAsync(
      from: source,
      into: destination,
      destinationX: destinationX,
      destinationY: destinationY,
      width: width,
      height: height,
      sourceOriginX: sourceOriginX,
      sourceOriginY: sourceOriginY,
      sourceStepX: sourceStepX,
      sourceStepY: sourceStepY
    ).wait()
  }

  func composeRegionAsync(
    from source: CVPixelBuffer,
    into destination: CVPixelBuffer,
    destinationX: Int,
    destinationY: Int,
    width: Int,
    height: Int,
    sourceOriginX: Float,
    sourceOriginY: Float,
    sourceStepX: Float,
    sourceStepY: Float
  ) throws -> MetalCommandTicket {
    guard width > 0,
      height > 0,
      let destinationX32 = UInt32(exactly: destinationX),
      let destinationY32 = UInt32(exactly: destinationY),
      let width32 = UInt32(exactly: width),
      let height32 = UInt32(exactly: height),
      sourceOriginX.isFinite,
      sourceOriginY.isFinite,
      sourceStepX.isFinite,
      sourceStepY.isFinite,
      sourceStepX > 0,
      sourceStepY > 0
    else {
      throw UpscalerError.processing("Metal 합성 영역 또는 리샘플링 좌표가 올바르지 않습니다.")
    }
    let sourceTexture = try makeTexture(from: source, label: "Core ML 출력 타일")
    let destinationTexture = try makeTexture(from: destination, label: "Metal 출력 크기 합성 프레임")
    var parameters = ComposeParameters(
      sourceOrigin: SIMD2(sourceOriginX, sourceOriginY),
      sourceStep: SIMD2(sourceStepX, sourceStepY),
      destinationOrigin: SIMD2(destinationX32, destinationY32),
      copySize: SIMD2(width32, height32)
    )
    return try encode(
      commandQueue: compositionCommandQueue,
      pipeline: composePipeline,
      source: sourceTexture,
      destination: destinationTexture,
      width: width,
      height: height,
      waitUntilCompleted: false
    ) { encoder in
      encoder.setBytes(&parameters, length: MemoryLayout<ComposeParameters>.stride, index: 0)
    }
  }

  func finishFrame(
    assembled: CVPixelBuffer,
    output: CVPixelBuffer,
    sharpen: Float
  ) throws {
    let sourceTexture = try makeTexture(from: assembled, label: "Metal 합성 프레임")
    let destinationTexture = try makeTexture(from: output, label: "인코더 출력 프레임")
    var amount = sharpen
    _ = try encode(
      commandQueue: synchronousCommandQueue,
      pipeline: sharpenPipeline,
      source: sourceTexture,
      destination: destinationTexture,
      width: CVPixelBufferGetWidth(output),
      height: CVPixelBufferGetHeight(output),
      waitUntilCompleted: true
    ) { encoder in
      encoder.setBytes(&amount, length: MemoryLayout<Float>.stride, index: 0)
    }
    CVMetalTextureCacheFlush(textureCache, 0)
  }

  func flushTextureCache() {
    CVMetalTextureCacheFlush(textureCache, 0)
  }

  private func makeTexture(from pixelBuffer: CVPixelBuffer, label: String) throws -> MTLTexture {
    let pixelFormat = CVPixelBufferGetPixelFormatType(pixelBuffer)
    guard pixelFormat == kCVPixelFormatType_32BGRA else {
      throw UpscalerError.processing(
        "\(label)은 Metal 경로가 요구하는 32BGRA가 아닙니다. 받은 FourCC: \(Self.fourCC(pixelFormat))"
      )
    }

    var metalTexture: CVMetalTexture?
    let status = CVMetalTextureCacheCreateTextureFromImage(
      kCFAllocatorDefault,
      textureCache,
      pixelBuffer,
      nil,
      .bgra8Unorm,
      CVPixelBufferGetWidth(pixelBuffer),
      CVPixelBufferGetHeight(pixelBuffer),
      0,
      &metalTexture
    )
    guard status == kCVReturnSuccess,
      let metalTexture,
      let texture = CVMetalTextureGetTexture(metalTexture)
    else {
      let isIOSurfaceBacked = CVPixelBufferGetIOSurface(pixelBuffer) != nil
      throw UpscalerError.processing(
        "\(label) CVPixelBuffer를 Metal 텍스처로 변환하지 못했습니다 "
          + "(상태: \(status), 크기: \(CVPixelBufferGetWidth(pixelBuffer))x\(CVPixelBufferGetHeight(pixelBuffer)), "
          + "FourCC: \(Self.fourCC(pixelFormat)), IOSurface: \(isIOSurfaceBacked))."
      )
    }
    return texture
  }

  private func encode(
    commandQueue: MTLCommandQueue,
    pipeline: MTLComputePipelineState,
    source: MTLTexture,
    destination: MTLTexture,
    width: Int,
    height: Int,
    waitUntilCompleted: Bool,
    parameters: (MTLComputeCommandEncoder) -> Void
  ) throws -> MetalCommandTicket {
    guard let commandBuffer = commandQueue.makeCommandBuffer(),
      let encoder = commandBuffer.makeComputeCommandEncoder()
    else {
      throw UpscalerError.metalUnavailable("Metal 명령 버퍼를 만들 수 없습니다.")
    }

    encoder.setComputePipelineState(pipeline)
    encoder.setTexture(source, index: 0)
    encoder.setTexture(destination, index: 1)
    parameters(encoder)

    let threadWidth = pipeline.threadExecutionWidth
    let threadHeight = max(1, pipeline.maxTotalThreadsPerThreadgroup / threadWidth)
    encoder.dispatchThreads(
      MTLSize(width: width, height: height, depth: 1),
      threadsPerThreadgroup: MTLSize(width: threadWidth, height: threadHeight, depth: 1)
    )
    encoder.endEncoding()
    commandBuffer.commit()
    let ticket = MetalCommandTicket(commandBuffer: commandBuffer)
    if waitUntilCompleted {
      try ticket.wait()
    }
    return ticket
  }

  private static func fourCC(_ value: OSType) -> String {
    let bytes: [UInt8] = [
      UInt8((value >> 24) & 0xff),
      UInt8((value >> 16) & 0xff),
      UInt8((value >> 8) & 0xff),
      UInt8(value & 0xff),
    ]
    return String(bytes: bytes, encoding: .ascii) ?? String(value)
  }

  private static let shaderSource = #"""
    #include <metal_stdlib>
    using namespace metal;

    struct ExtractParameters {
        int2 sourceOrigin;
    };

    struct ComposeParameters {
        float2 sourceOrigin;
        float2 sourceStep;
        uint2 destinationOrigin;
        uint2 copySize;
    };

    kernel void extractTile(
        texture2d<float, access::read> source [[texture(0)]],
        texture2d<float, access::write> destination [[texture(1)]],
        constant ExtractParameters &parameters [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= destination.get_width() || gid.y >= destination.get_height()) {
            return;
        }
        int2 maximum = int2(int(source.get_width()) - 1, int(source.get_height()) - 1);
        int2 sourcePosition = clamp(parameters.sourceOrigin + int2(gid), int2(0), maximum);
        destination.write(source.read(uint2(sourcePosition)), gid);
    }

    kernel void composeRegion(
        texture2d<float, access::sample> source [[texture(0)]],
        texture2d<float, access::write> destination [[texture(1)]],
        constant ComposeParameters &parameters [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= parameters.copySize.x || gid.y >= parameters.copySize.y) {
            return;
        }
        uint2 destinationPosition = parameters.destinationOrigin + gid;
        if (destinationPosition.x < destination.get_width() &&
            destinationPosition.y < destination.get_height()) {
            constexpr sampler linearSampler(
                coord::normalized, address::clamp_to_edge, filter::linear);
            float2 sourceCenter = parameters.sourceOrigin
                + (float2(destinationPosition) + 0.5f) * parameters.sourceStep;
            float2 sourceUV = sourceCenter
                / float2(source.get_width(), source.get_height());
            destination.write(source.sample(linearSampler, sourceUV), destinationPosition);
        }
    }

    kernel void sharpenFrame(
        texture2d<float, access::sample> source [[texture(0)]],
        texture2d<float, access::write> destination [[texture(1)]],
        constant float &amount [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= destination.get_width() || gid.y >= destination.get_height()) {
            return;
        }
        constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 outputSize = float2(destination.get_width(), destination.get_height());
        float2 uv = (float2(gid) + 0.5f) / outputSize;
        float2 outputTexel = 1.0f / outputSize;
        float4 center = source.sample(linearSampler, uv);
        float4 left = source.sample(linearSampler, uv - float2(outputTexel.x, 0.0f));
        float4 right = source.sample(linearSampler, uv + float2(outputTexel.x, 0.0f));
        float4 up = source.sample(linearSampler, uv - float2(0.0f, outputTexel.y));
        float4 down = source.sample(linearSampler, uv + float2(0.0f, outputTexel.y));
        float4 sharpened = center * (1.0f + 4.0f * amount) - (left + right + up + down) * amount;
        sharpened.a = center.a;
        destination.write(clamp(sharpened, 0.0f, 1.0f), gid);
    }
    """#
}
