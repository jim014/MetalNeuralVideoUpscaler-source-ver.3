// swift-tools-version: 5.10

import PackageDescription

let package = Package(
  name: "MetalNeuralUpscaler",
  platforms: [
    .macOS(.v14)
  ],
  products: [
    .library(name: "UpscalerCore", targets: ["UpscalerCore"]),
    .executable(name: "metal-neural-upscaler", targets: ["MetalNeuralUpscaler"]),
  ],
  targets: [
    .target(
      name: "UpscalerCore",
      linkerSettings: [
        .linkedFramework("AVFoundation"),
        .linkedFramework("CoreML"),
        .linkedFramework("Metal"),
        .linkedFramework("CoreVideo"),
      ]
    ),
    .executableTarget(
      name: "MetalNeuralUpscaler",
      dependencies: ["UpscalerCore"]
    ),
    .testTarget(
      name: "UpscalerCoreTests",
      dependencies: ["UpscalerCore"]
    ),
  ]
)
