import XCTest

@testable import UpscalerCore

final class TileSchedulerPolicyTests: XCTestCase {
  func testSchedulerAliases() {
    XCTAssertEqual(TileSchedulerPolicy(cliValue: "hybrid"), .aneGPUCPU)
    XCTAssertEqual(TileSchedulerPolicy(cliValue: "ane+gpu+cpu"), .aneGPUCPU)
    XCTAssertEqual(TileSchedulerPolicy(cliValue: "ane-gpu"), .aneGPU)
    XCTAssertEqual(TileSchedulerPolicy(cliValue: "single"), .serial)
    XCTAssertNil(TileSchedulerPolicy(cliValue: "all"))
  }

  func testHeterogeneousWorkersUseIndependentComputePolicies() {
    let descriptors = TileSchedulerPolicy.aneGPUCPU.workerDescriptors(serialPolicy: .all)
    XCTAssertEqual(descriptors.map(\.name), ["ANE", "GPU", "CPU"])
    XCTAssertEqual(descriptors.map(\.computePolicy), [.neural, .gpu, .cpu])
  }

  func testSerialWorkerPreservesSelectedComputePolicy() {
    XCTAssertEqual(
      TileSchedulerPolicy.serial.workerDescriptors(serialPolicy: .all),
      [TileWorkerDescriptor(name: "단일", computePolicy: .all)]
    )
  }
}
