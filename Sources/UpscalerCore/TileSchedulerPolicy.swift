import Foundation

/// Selects how independent image tiles are distributed across Core ML models.
public enum TileSchedulerPolicy: String, CaseIterable, Sendable {
  /// One model instance uses `UpscaleConfiguration.computePolicy`.
  case serial
  /// Two independent model instances prefer ANE and GPU respectively.
  case aneGPU = "ane-gpu"
  /// Three independent model instances prefer ANE, GPU, and CPU respectively.
  case aneGPUCPU = "ane-gpu-cpu"

  public init?(cliValue: String) {
    switch cliValue.lowercased() {
    case "serial", "single": self = .serial
    case "ane-gpu", "ane+gpu": self = .aneGPU
    case "ane-gpu-cpu", "ane+gpu+cpu", "hybrid", "heterogeneous": self = .aneGPUCPU
    default: return nil
    }
  }

  public var displayName: String {
    switch self {
    case .serial: return "단일 Core ML 작업자"
    case .aneGPU: return "ANE + GPU 타일 작업자"
    case .aneGPUCPU: return "ANE + GPU + CPU 타일 작업자"
    }
  }

  func workerDescriptors(serialPolicy: ComputePolicy) -> [TileWorkerDescriptor] {
    switch self {
    case .serial:
      return [TileWorkerDescriptor(name: "단일", computePolicy: serialPolicy)]
    case .aneGPU:
      return [
        TileWorkerDescriptor(name: "ANE", computePolicy: .neural),
        TileWorkerDescriptor(name: "GPU", computePolicy: .gpu),
      ]
    case .aneGPUCPU:
      return [
        TileWorkerDescriptor(name: "ANE", computePolicy: .neural),
        TileWorkerDescriptor(name: "GPU", computePolicy: .gpu),
        TileWorkerDescriptor(name: "CPU", computePolicy: .cpu),
      ]
    }
  }
}

struct TileWorkerDescriptor: Sendable, Equatable {
  let name: String
  let computePolicy: ComputePolicy
}

public struct TileWorkerStatistics: Sendable {
  public let name: String
  public let computePolicy: ComputePolicy
  public let tilesProcessed: Int
  public let processingSeconds: Double

  public var averageMillisecondsPerTile: Double {
    guard tilesProcessed > 0 else { return 0 }
    return processingSeconds * 1_000 / Double(tilesProcessed)
  }
}
