import Darwin
import Foundation
import UpscalerCore

private final class ProgressReporter: @unchecked Sendable {
  private let lock = NSLock()
  private let start: Date
  private var lastPrintedFrame = 0

  init(start: Date) {
    self.start = start
  }

  func report(_ progress: UpscaleProgress) {
    lock.lock()
    defer { lock.unlock() }
    guard progress.frame == 1 || progress.frame - lastPrintedFrame >= 10 else { return }
    lastPrintedFrame = progress.frame
    let elapsed = max(Date().timeIntervalSince(start), 0.001)
    let fps = Double(progress.frame) / elapsed
    let percent = progress.fractionCompleted * 100
    let line = String(
      format: "\r  진행: %6.2f%% | %d 프레임 | %.2f fps",
      percent,
      progress.frame,
      fps
    )
    FileHandle.standardError.write(Data(line.utf8))
  }
}

private struct CLIOptions {
  var configuration: UpscaleConfiguration

  static func parse(_ arguments: [String]) throws -> CLIOptions? {
    if arguments.contains("--help") || arguments.contains("-h") {
      return nil
    }

    var positionals: [String] = []
    var modelPath: String?
    var outputResolution: OutputResolution = .modelScale
    var computePolicy: ComputePolicy = .neural
    var tileScheduler: TileSchedulerPolicy = .aneGPUCPU
    var computeWasExplicit = false
    var schedulerWasExplicit = false
    var codec: OutputCodec = .hevc
    var bitrate: Double?
    var overlap = 8
    var sharpen: Float = 0.12
    var copyAudio = true
    var overwrite = false

    func value(after index: inout Int, option: String) throws -> String {
      index += 1
      guard index < arguments.count else {
        throw UpscalerError.invalidArguments("\(option) 뒤에 값이 필요합니다.")
      }
      return arguments[index]
    }

    var index = 0
    while index < arguments.count {
      let argument = arguments[index]
      switch argument {
      case "--model", "-m":
        modelPath = try value(after: &index, option: argument)
      case "--resolution", "-r":
        outputResolution = try OutputResolution.parse(try value(after: &index, option: argument))
      case "--compute":
        let raw = try value(after: &index, option: argument)
        guard let policy = ComputePolicy(cliValue: raw) else {
          throw UpscalerError.invalidArguments(
            "--compute는 neural, cpu-gpu, all, cpu 중 하나여야 합니다."
          )
        }
        computePolicy = policy
        computeWasExplicit = true
      case "--cpu-gpu-only":
        computePolicy = .gpu
        computeWasExplicit = true
      case "--scheduler":
        let raw = try value(after: &index, option: argument)
        guard let scheduler = TileSchedulerPolicy(cliValue: raw) else {
          throw UpscalerError.invalidArguments(
            "--scheduler는 ane-gpu-cpu, ane-gpu, serial 중 하나여야 합니다."
          )
        }
        tileScheduler = scheduler
        schedulerWasExplicit = true
      case "--codec":
        let raw = try value(after: &index, option: argument)
        guard let parsedCodec = OutputCodec(rawValue: raw) else {
          throw UpscalerError.invalidArguments("--codec은 hevc 또는 h264여야 합니다.")
        }
        codec = parsedCodec
      case "--bitrate":
        let raw = try value(after: &index, option: argument)
        guard let parsed = Double(raw) else {
          throw UpscalerError.invalidArguments("--bitrate는 Mbps 단위 숫자여야 합니다.")
        }
        bitrate = parsed
      case "--overlap":
        let raw = try value(after: &index, option: argument)
        guard let parsed = Int(raw) else {
          throw UpscalerError.invalidArguments("--overlap은 정수여야 합니다.")
        }
        overlap = parsed
      case "--sharpen":
        let raw = try value(after: &index, option: argument)
        guard let parsed = Float(raw) else {
          throw UpscalerError.invalidArguments("--sharpen은 0...1 범위의 숫자여야 합니다.")
        }
        sharpen = parsed
      case "--no-audio":
        copyAudio = false
      case "--overwrite", "-y":
        overwrite = true
      default:
        if argument.hasPrefix("-") {
          throw UpscalerError.invalidArguments("알 수 없는 옵션: \(argument)")
        }
        positionals.append(argument)
      }
      index += 1
    }

    guard positionals.count == 2 else {
      throw UpscalerError.invalidArguments("입력 영상과 출력 영상 경로가 필요합니다. --help로 사용법을 확인하세요.")
    }
    guard let modelPath else {
      throw UpscalerError.invalidArguments("--model <mlpackage|mlmodelc>이 필요합니다.")
    }
    if computeWasExplicit, !schedulerWasExplicit {
      tileScheduler = .serial
    }

    func fileURL(_ path: String) -> URL {
      URL(
        fileURLWithPath: path,
        relativeTo: URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
      )
      .standardizedFileURL
    }

    return CLIOptions(
      configuration: UpscaleConfiguration(
        inputURL: fileURL(positionals[0]),
        outputURL: fileURL(positionals[1]),
        modelURL: fileURL(modelPath),
        outputResolution: outputResolution,
        computePolicy: computePolicy,
        tileScheduler: tileScheduler,
        codec: codec,
        bitrateMbps: bitrate,
        tileOverlap: overlap,
        sharpen: sharpen,
        copyAudio: copyAudio,
        overwrite: overwrite
      )
    )
  }

  static let help = """
    Metal Neural Video Upscaler

    사용법:
      metal-neural-upscaler <입력.mov> <출력.mp4> --model <모델.mlpackage> [옵션]

    옵션:
      -m, --model PATH       고정 이미지 입출력 Core ML 초해상도 모델 (필수)
      -r, --resolution SIZE  max(기본), 1080p/1440p/4k/8k, 2x/3x/4x, WIDTHxHEIGHT
          --scheduler MODE   ane-gpu-cpu(기본), ane-gpu, serial
          --compute MODE     serial 작업자의 neural, cpu-gpu, all, cpu 설정
          --cpu-gpu-only     --scheduler serial --compute cpu-gpu 간편 옵션
          --codec CODEC      hevc(기본), h264
          --bitrate MBPS     출력 비트레이트. 생략하면 해상도/FPS로 자동 계산
          --overlap PIXELS   타일 겹침 크기 (기본 8)
          --sharpen AMOUNT   Metal 언샵 강도 0...1 (기본 0.12)
          --no-audio         오디오 트랙을 제외
      -y, --overwrite        기존 출력 파일 교체
      -h, --help             도움말

    예:
      metal-neural-upscaler input.mov output.mp4 \\
        --model Models/RealESRGANGeneralX4.mlpackage \\
        --resolution 2160p --scheduler ane-gpu-cpu --codec hevc --overlap 8

    참고:
      기본 스케줄러는 동일 모델을 ANE·GPU·CPU 설정으로 각각 로드하고 타일을 동적 분배합니다.
      --compute를 단독 지정하면 이전 버전과 호환되도록 serial 스케줄러가 선택됩니다.
      CPU 작업자가 병목이면 --scheduler ane-gpu로 비교 측정하세요.
    """
}

@main
private struct MetalNeuralUpscalerCommand {
  static func main() async {
    do {
      guard let options = try CLIOptions.parse(Array(CommandLine.arguments.dropFirst())) else {
        print(CLIOptions.help)
        return
      }

      let configuration = options.configuration
      try FileManager.default.createDirectory(
        at: configuration.outputURL.deletingLastPathComponent(),
        withIntermediateDirectories: true
      )

      print("Metal Neural Video Upscaler")
      print("  입력: \(configuration.inputURL.path)")
      print("  출력: \(configuration.outputURL.path)")
      print("  목표 해상도: \(configuration.outputResolution.displayName)")
      print("  타일 스케줄러: \(configuration.tileScheduler.displayName)")
      if configuration.tileScheduler == .serial {
        print("  Core ML: \(configuration.computePolicy.displayName)")
      }
      print("  코덱: \(configuration.codec.rawValue.uppercased())")

      let upscaler = VideoUpscaler(configuration: configuration)
      let start = Date()
      let reporter = ProgressReporter(start: start)
      try await upscaler.run { progress in
        reporter.report(progress)
      }
      FileHandle.standardError.write(Data("\n".utf8))

      if let info = upscaler.modelInfo {
        print(
          "  모델: \(info.tileWidth)x\(info.tileHeight) → \(info.outputTileWidth)x\(info.outputTileHeight) (x\(info.scale))"
        )
      }
      if let deviceName = upscaler.metalDeviceName {
        print("  Metal GPU: \(deviceName)")
      }
      if let dimensions = upscaler.outputDimensions {
        print("  출력 해상도: \(dimensions)")
      }
      let totalTiles = upscaler.workerStatistics.reduce(0) { $0 + $1.tilesProcessed }
      if totalTiles > 0 {
        print("  작업자 통계:")
        for statistics in upscaler.workerStatistics {
          let share = Double(statistics.tilesProcessed) * 100 / Double(totalTiles)
          print(
            String(
              format: "    %@: %d 타일 (%.1f%%), 평균 %.1f ms/타일",
              statistics.name,
              statistics.tilesProcessed,
              share,
              statistics.averageMillisecondsPerTile
            )
          )
        }
      }
      print(
        String(
          format: "완료 (%.1f초): %@", Date().timeIntervalSince(start), configuration.outputURL.path))
    } catch {
      FileHandle.standardError.write(Data("\n오류: \(error.localizedDescription)\n".utf8))
      exit(EXIT_FAILURE)
    }
  }
}
