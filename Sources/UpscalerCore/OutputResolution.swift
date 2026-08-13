import Foundation

public struct PixelDimensions: Equatable, Sendable, CustomStringConvertible {
  public let width: Int
  public let height: Int

  public init(width: Int, height: Int) {
    self.width = width
    self.height = height
  }

  public var description: String { "\(width)x\(height)" }
}

/// The requested final resolution. Neural inference still runs at the model's
/// native scale; Metal resamples that result to these final dimensions.
public enum OutputResolution: Equatable, Sendable {
  /// Use the model's full output size (x4 for the bundled conversion recipe).
  case modelScale
  /// Scale both source dimensions while preserving aspect ratio.
  case scale(Double)
  /// Set the shorter display edge, preserving orientation and aspect ratio.
  case shortEdge(Int)
  /// Fit inside a box without cropping or stretching.
  case fit(width: Int, height: Int)

  public static func parse(_ rawValue: String) throws -> OutputResolution {
    let value = rawValue.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
    if value == "max" || value == "model" {
      return .modelScale
    }
    switch value {
    case "fhd": return .shortEdge(1080)
    case "qhd": return .shortEdge(1440)
    case "uhd", "4k": return .shortEdge(2160)
    case "8k": return .shortEdge(4320)
    default: break
    }
    if value.hasSuffix("p"), let edge = Int(value.dropLast()), edge > 0 {
      return .shortEdge(edge)
    }
    if value.hasSuffix("x"), let scale = Double(value.dropLast()), scale.isFinite, scale > 0 {
      return .scale(scale)
    }

    let separators = CharacterSet(charactersIn: "x×")
    let parts = value.components(separatedBy: separators)
    if parts.count == 2,
      let width = Int(parts[0]),
      let height = Int(parts[1]),
      width > 0,
      height > 0
    {
      return .fit(width: width, height: height)
    }
    throw UpscalerError.invalidArguments(
      "--resolution 형식이 올바르지 않습니다. 예: 2160p, 2x, 3840x2160, max"
    )
  }

  public func dimensions(
    sourceWidth: Int,
    sourceHeight: Int,
    maximumScale: Int
  ) throws -> PixelDimensions {
    guard sourceWidth > 0, sourceHeight > 0, maximumScale > 0 else {
      throw UpscalerError.invalidArguments("해상도 계산에 사용할 원본 또는 모델 크기가 올바르지 않습니다.")
    }

    let scale: Double
    switch self {
    case .modelScale:
      scale = Double(maximumScale)
    case .scale(let requestedScale):
      scale = requestedScale
    case .shortEdge(let edge):
      scale = Double(edge) / Double(min(sourceWidth, sourceHeight))
    case .fit(let requestedWidth, let requestedHeight):
      // Treat WIDTHxHEIGHT as a display box. Rotate the box for portrait input.
      let sourceIsLandscape = sourceWidth >= sourceHeight
      let longEdge = max(requestedWidth, requestedHeight)
      let shortEdge = min(requestedWidth, requestedHeight)
      let boxWidth = sourceIsLandscape ? longEdge : shortEdge
      let boxHeight = sourceIsLandscape ? shortEdge : longEdge
      scale = min(
        Double(boxWidth) / Double(sourceWidth),
        Double(boxHeight) / Double(sourceHeight)
      )
    }

    guard scale.isFinite, scale >= 1 else {
      throw UpscalerError.invalidArguments(
        "목표 해상도는 원본 \(sourceWidth)x\(sourceHeight)보다 작을 수 없습니다."
      )
    }
    guard scale <= Double(maximumScale) + 0.000_001 else {
      throw UpscalerError.invalidArguments(
        "목표 해상도는 현재 모델의 최대 x\(maximumScale) 출력을 초과할 수 없습니다."
      )
    }

    return PixelDimensions(
      width: Self.evenDimension(Double(sourceWidth) * scale),
      height: Self.evenDimension(Double(sourceHeight) * scale)
    )
  }

  public var displayName: String {
    switch self {
    case .modelScale:
      return "모델 최대 배율"
    case .scale(let scale):
      return String(format: "%.2gx", scale)
    case .shortEdge(let edge):
      return "\(edge)p"
    case .fit(let width, let height):
      return "\(width)x\(height) 이내"
    }
  }

  private static func evenDimension(_ value: Double) -> Int {
    max(2, Int((value / 2).rounded()) * 2)
  }
}
