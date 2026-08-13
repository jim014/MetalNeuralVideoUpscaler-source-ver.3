import Foundation

public enum UpscalerError: LocalizedError, Equatable {
  case invalidArguments(String)
  case inputNotFound(String)
  case outputExists(String)
  case noVideoTrack
  case unsupportedModel(String)
  case metalUnavailable(String)
  case mediaSetup(String)
  case processing(String)

  public var errorDescription: String? {
    switch self {
    case .invalidArguments(let message):
      return message
    case .inputNotFound(let path):
      return "입력 파일을 찾을 수 없습니다: \(path)"
    case .outputExists(let path):
      return "출력 파일이 이미 존재합니다: \(path) (--overwrite로 교체 가능)"
    case .noVideoTrack:
      return "입력 파일에 영상 트랙이 없습니다."
    case .unsupportedModel(let message):
      return "지원하지 않는 Core ML 모델입니다: \(message)"
    case .metalUnavailable(let message):
      return "Metal 초기화에 실패했습니다: \(message)"
    case .mediaSetup(let message):
      return "미디어 파이프라인 초기화에 실패했습니다: \(message)"
    case .processing(let message):
      return "영상 처리에 실패했습니다: \(message)"
    }
  }
}
