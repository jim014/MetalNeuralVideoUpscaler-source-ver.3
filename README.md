# Metal Neural Video Upscaler ver.3

## ver.3 변경 사항

- 같은 Core ML 모델을 ANE(`cpuAndNeuralEngine`), GPU(`cpuAndGPU`), CPU(`cpuOnly`) 설정으로 각각 한 번씩 로드합니다.
- 각 작업자는 독립된 입력 타일, Core ML 출력 backing, Metal 명령 큐를 소유하며 공유 타일 큐에서 다음 작업을 가져갑니다. 빠른 작업자가 더 많은 타일을 처리하는 work-stealing 방식입니다.
- 작업자마다 입출력 슬롯을 두 개 두고 Metal 합성 완료를 즉시 기다리지 않습니다. 이전 타일을 GPU가 합성하는 동안 다음 타일의 추출·Core ML 추론을 진행하고, 같은 슬롯을 다시 쓸 때만 완료를 확인합니다.
- 서로 겹치지 않는 최종 출력 영역에 병렬 합성하고, 모든 타일이 끝난 뒤 한 번만 최종 샤프닝·출력 복사를 수행합니다.
- `--scheduler ane-gpu-cpu|ane-gpu|serial`을 추가하고 작업자별 처리 타일 수·평균 시간을 종료 시 출력합니다.
- 모델은 최초 한 번만 컴파일한 뒤 각 작업자가 같은 `.mlmodelc`를 로드하므로 불필요한 중복 컴파일을 피합니다.

ver.2에서 적용한 안정성 개선도 유지됩니다.

- 전체 x4 프레임 대신 최종 출력 크기의 Metal 합성 버퍼를 사용하고 프레임 사이에 재사용합니다.
- 타일 결과를 최종 해상도로 직접 bilinear 리샘플링해 합성하여 4K 출력의 중간 버퍼 사용량을 줄였습니다.
- `nan`, `inf`, 정수 변환 범위를 넘는 비트레이트와 극단적인 타일 겹침 값이 런타임 크래시를 일으키지 않도록 검증합니다.

Apple Silicon Mac에서 영상 프레임을 AI로 업스케일하는 macOS CLI입니다. 영상 디코딩·인코딩은 AVFoundation, 픽셀 전처리·합성·샤프닝은 Metal을 사용하며, 독립적인 Core ML 타일 작업자가 ANE·GPU·CPU에 추론 작업을 동적으로 분배합니다.

기본 파이프라인은 다음과 같습니다.

```text
AVFoundation 하드웨어 디코더 (BGRA CVPixelBuffer)
  → Metal 타일 추출 (겹침 + 가장자리 clamp)
  → 공유 타일 큐
      ├─ Core ML ANE 작업자
      ├─ Core ML GPU 작업자
      └─ Core ML CPU 작업자
  → Metal 타일 합성 + 목표 해상도 리샘플링 + 언샵 필터
  → VideoToolbox 기반 HEVC/H.264 인코더 + AAC 오디오
```

Metal API 자체가 Apple Neural Engine을 직접 호출하는 것은 아닙니다. 기본 `ane-gpu-cpu` 스케줄러는 동일 모델을 `.cpuAndNeuralEngine`, `.cpuAndGPU`, `.cpuOnly` 구성으로 따로 로드합니다. Core ML에는 엄밀한 ANE-only/GPU-only 설정이 없으므로 미지원 연산은 CPU로 폴백할 수 있습니다. 픽셀 전처리·합성·샤프닝은 모든 모드에서 Metal GPU가 담당합니다.

## 요구 사항

- Apple Silicon Mac (Neural Engine 사용 시)
- macOS 14 이상
- Xcode 15.3 이상과 Command Line Tools
- 모델 변환 명령은 arm64 Python 3.9~3.14 지원

Xcode를 처음 설치했다면 한 번 라이선스에 동의해야 합니다.

```bash
sudo xcodebuild -license
```

## 1. Core ML 모델 만들기

변환 환경은 서로 다른 NumPy ABI가 섞이지 않도록 정확히 `NumPy 1.26.4`, `coremltools 8.3.0`, `PyTorch 2.5.0`으로 잠갔습니다. Python 3.14에서 명령을 실행할 수 있지만, coremltools가 아직 3.14 wheel을 제공하지 않으므로 실제 변환만 프로젝트 내부의 격리된 Python 3.9~3.12 런타임으로 자동 위임합니다.

기존 Python 환경에 패키지를 덮어쓰지 말고 다음 도구로 호환 환경을 한 번 만드세요. Apple Silicon Mac은 설치된 arm64 Python 중 지원되는 가장 최신 버전을 자동 선택합니다.

```bash
zsh tools/create_model_environment.zsh

python3.14 tools/convert_realesrgan.py --check-environment

python3.14 tools/convert_realesrgan.py \
  --output Models/RealESRGANGeneralX4.mlpackage \
  --tile 256
```

Python 3.14 변환기는 `work/coreml-model-env-compat`의 Python으로 자동 재실행되므로 별도의 `source` 명령이 필요 없습니다. 선택될 변환 런타임은 `zsh tools/create_model_environment.zsh --show-runtime`으로 미리 확인할 수 있습니다. 환경 생성 도구는 `pip check`와 중복 NumPy 배포본 검사를 모두 통과해야 완료되며, 같은 환경 경로가 이미 있으면 덮어쓰거나 삭제하지 않고 중단합니다.

변환기는 공식 `realesr-general-x4v3.pth` 가중치가 없으면 Real-ESRGAN GitHub 릴리스에서 내려받고, 고정 `256×256 → 1024×1024` FP16 ML Program으로 변환합니다. 타일 크기를 바꾸면 모델을 다시 변환해야 합니다.

## 2. 빌드

```bash
swift build -c release
```

실행 파일은 `.build/release/metal-neural-upscaler`에 생성됩니다.

## 3. 영상 업스케일

```bash
.build/release/metal-neural-upscaler \
  input.mov output.mp4 \
  --model Models/RealESRGANGeneralX4.mlpackage \
  --resolution 2160p \
  --scheduler ane-gpu-cpu \
  --codec hevc \
  --overlap 8 \
  --sharpen 0.12
```

주요 옵션:

- `--resolution 2160p`: 짧은 변을 2160으로 맞추고 화면비와 영상 방향을 유지합니다. `1080p`, `1440p`, `2160p`, `4320p`를 사용할 수 있으며 `4k`와 `8k` 별칭도 지원합니다.
- `--resolution 2x`: 원본의 2배 크기로 출력합니다. 소수 배율도 지원합니다(예: `1.5x`).
- `--resolution 3840x2160`: 화면비를 유지하면서 지정한 박스 안에 맞춥니다. 세로 영상이면 박스를 자동으로 회전합니다.
- `--resolution max`: 모델의 최대 배율을 사용합니다. 옵션을 생략했을 때의 기본값입니다.
- `--scheduler ane-gpu-cpu`: ANE·GPU·CPU 작업자가 타일을 동적 분배합니다. ver.3 기본값입니다.
- `--scheduler ane-gpu`: CPU 작업자를 제외합니다. CPU 작업자가 프레임 끝의 느린 작업으로 남거나 열 제한을 악화시키면 이 설정이 더 빠를 수 있습니다.
- `--scheduler serial`: ver.2와 같은 단일 모델·단일 타일 경로입니다.
- `--compute neural|cpu-gpu|all|cpu`: `serial` 작업자의 Core ML 설정입니다. `--compute`만 지정해도 이전 CLI와 호환되도록 자동으로 `serial`이 선택됩니다.
- `--cpu-gpu-only`: `--scheduler serial --compute cpu-gpu`와 같은 간편 옵션입니다.
- `--codec hevc|h264`: 기본은 고화질 대비 용량이 좋은 HEVC입니다.
- `--bitrate 40`: Mbps 단위로 비트레이트를 고정합니다. 생략하면 출력 해상도와 FPS로 계산합니다.
- `--overlap 8`: 타일 경계 이음새를 줄입니다. 커질수록 추론량이 증가합니다.
- `--sharpen 0...1`: Metal 언샵 필터 강도입니다. 0이면 실질적으로 복사만 수행합니다.
- `--no-audio`: 출력에서 오디오를 제외합니다.
- `--overwrite`: 기존 출력 파일을 교체합니다.

전체 사용법은 다음 명령으로 볼 수 있습니다.

```bash
.build/release/metal-neural-upscaler --help
```

## 설계 포인트

- CVPixelBuffer를 IOSurface/Metal 호환으로 만들어 디코더, Metal, Core ML 사이의 CPU 픽셀 복사를 없앴습니다.
- Core ML 출력도 `MLPredictionOptions.outputBackings`로 Metal 호환 IOSurface에 직접 기록해 텍스처 변환 실패를 방지합니다.
- 이기종 작업자마다 모델·입력 타일·출력 backing·Metal 명령 큐를 분리하여 서로의 버퍼를 덮어쓰지 않습니다.
- 작업자 내부의 이중 버퍼와 별도 Metal 합성 큐가 Core ML 추론과 이전 타일 합성을 겹칩니다. 프레임 끝에서는 모든 합성 명령을 기다리는 장벽을 통과한 뒤 최종 샤프닝을 수행합니다.
- 공유 큐는 고정 비율로 타일을 나누지 않습니다. 각 프레임에서 먼저 빈 작업자가 다음 타일을 가져가므로 실제 장치 속도에 따라 분배 비율이 자동으로 달라집니다.
- 고정 크기 모델을 겹치는 타일로 실행하므로 입력 영상의 가로·세로 크기는 자유롭습니다.
- 모델 타일 가장자리 중 겹친 부분은 버리고 중앙 영역만 합성해 경계 아티팩트를 완화합니다.
- 각 신경망 타일은 Metal이 요청된 최종 해상도로 바로 리샘플링해 합성합니다. 합성 버퍼는 프레임마다 다시 할당하지 않고 재사용하므로, 4K 출력에 불필요한 전체 x4 중간 프레임을 만들지 않습니다.
- 회전 메타데이터(`preferredTransform`)와 프레임 PTS를 보존합니다.
- 오디오는 원래 타임라인대로 읽어 AAC로 인코딩합니다.
- 출력 파일이 이미 있으면 기본적으로 중단하며, `--overwrite`를 명시한 경우에만 교체합니다.

## 현재 한계

- 기본 모델은 프레임 단위 모델이므로 장면에 따라 미세한 시간축 깜빡임이 생길 수 있습니다. 완전한 시간적 일관성이 필요하면 recurrent/temporal SR 모델로 교체해야 합니다.
- 기본 색 경로는 8-bit SDR Rec.709입니다. HDR/PQ/HLG 입력은 별도의 선형화, HDR 학습 모델, 색 메타데이터 보존 경로가 필요합니다.
- `--resolution max`의 x4 출력은 매우 큽니다. 예를 들어 1080p 입력은 7680×4320입니다. 일반적인 4K 출력에는 `--resolution 2160p`를 권장합니다.
- 원본보다 작은 목표나 모델 최대 배율을 넘는 목표는 받지 않습니다. 현재 x4 모델에서 더 큰 출력이 필요하면 더 높은 배율 모델이 필요합니다.
- ANE 실행 비율은 모델 연산 지원 여부와 OS 스케줄러에 따라 달라집니다. CLI는 허용 장치를 지정하지만 특정 연산을 ANE에 강제하지는 못합니다.

## 모델 교체 계약

다른 Core ML 모델도 다음 조건이면 코드 변경 없이 사용할 수 있습니다.

1. 입력 feature가 고정 크기 `Image` 하나일 것
2. 출력 feature가 고정 크기 `Image` 하나일 것
3. 출력의 가로·세로가 입력의 동일한 정수 배율일 것
4. macOS에서 출력 CVPixelBuffer가 32BGRA로 제공될 것

## 테스트

```bash
swift test
python3 -m py_compile tools/convert_realesrgan.py
zsh -n tools/create_model_environment.zsh
```

Real-ESRGAN 코드와 가중치의 저작권·라이선스는 `THIRD_PARTY_NOTICES.md`를 확인하세요.

## 참고

- [Apple Core ML `MLComputeUnits`](https://developer.apple.com/documentation/coreml/mlcomputeunits)
- [Apple Core ML](https://developer.apple.com/documentation/coreml)
- [Apple Metal](https://developer.apple.com/metal/)
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
