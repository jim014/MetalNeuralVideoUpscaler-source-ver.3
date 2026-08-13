import CoreML
import Foundation

public enum ComputePolicy: String, CaseIterable, Sendable, Equatable {
  /// Metal handles pixels; Core ML permits only CPU and Apple Neural Engine.
  case neural
  /// Core ML selects among CPU, GPU, and Apple Neural Engine.
  case all
  /// Core ML permits CPU and GPU. Neural Engine is disabled.
  case gpu
  /// Diagnostic fallback.
  case cpu

  /// Parses user-facing CLI names while preserving `gpu` as a legacy alias.
  public init?(cliValue: String) {
    switch cliValue.lowercased() {
    case "neural": self = .neural
    case "all": self = .all
    case "cpu-gpu", "cpu+gpu", "gpu": self = .gpu
    case "cpu": self = .cpu
    default: return nil
    }
  }

  public var coreMLComputeUnits: MLComputeUnits {
    switch self {
    case .neural:
      return .cpuAndNeuralEngine
    case .all:
      return .all
    case .gpu:
      return .cpuAndGPU
    case .cpu:
      return .cpuOnly
    }
  }

  public var displayName: String {
    switch self {
    case .neural: return "CPU + Neural Engine"
    case .all: return "CPU + GPU + Neural Engine (자동)"
    case .gpu: return "CPU + GPU"
    case .cpu: return "CPU"
    }
  }
}
