# Models

이 폴더에는 생성된 Core ML 모델을 둡니다. 모델 바이너리와 원본 가중치는 Git에 포함하지 않습니다.

```bash
zsh tools/create_model_environment.zsh
python3.14 tools/convert_realesrgan.py --check-environment
python3.14 tools/convert_realesrgan.py \
  --output Models/RealESRGANGeneralX4.mlpackage \
  --tile 256
```

Swift 런타임이 요구하는 모델 계약은 고정 크기 `Image` 입력 하나와, 동일한 정수 배율의 고정 크기 `Image` 출력 하나입니다.
