import CoreML
import XCTest

@testable import UpscalerCore

final class ComputePolicyTests: XCTestCase {
  func testCPUGPUOnlyNamesDisableNeuralEngine() {
    for name in ["cpu-gpu", "cpu+gpu", "gpu"] {
      let policy = ComputePolicy(cliValue: name)
      XCTAssertEqual(policy, .gpu)
      XCTAssertEqual(policy?.coreMLComputeUnits, .cpuAndGPU)
    }
  }

  func testOtherComputeNames() {
    XCTAssertEqual(ComputePolicy(cliValue: "neural"), .neural)
    XCTAssertEqual(ComputePolicy(cliValue: "all"), .all)
    XCTAssertEqual(ComputePolicy(cliValue: "cpu"), .cpu)
    XCTAssertNil(ComputePolicy(cliValue: "ane-gpu"))
  }
}
