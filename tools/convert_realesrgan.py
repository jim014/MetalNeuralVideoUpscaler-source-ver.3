#!/usr/bin/env python3
"""Convert Real-ESRGAN General x4v3 to a fixed-tile Core ML image model.

The resulting mlpackage consumes one BGRA-compatible image and returns one
x4 image. The Swift runtime handles arbitrary video sizes by overlapping tiles.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import shutil
import sys
import urllib.request
from pathlib import Path

EXPECTED_VERSIONS = {
    "numpy": "1.26.4",
    "coremltools": "8.3.0",
    "torch": "2.5.0",
}

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
BRIDGE_ENVIRONMENT = PROJECT_DIRECTORY / "work" / "coreml-model-env-compat"
SUPPORTED_RUNTIME_MINIMUM = (3, 9)
SUPPORTED_RUNTIME_MAXIMUM = (3, 13)


def enter_coreml_compatible_runtime() -> None:
    """Re-exec Python 3.13/3.14 hosts in the isolated Core ML runtime."""
    current = sys.version_info[:2]
    if SUPPORTED_RUNTIME_MINIMUM <= current < SUPPORTED_RUNTIME_MAXIMUM:
        return

    if (3, 13) <= current <= (3, 14):
        configured_python = os.environ.get("COREML_CONVERTER_PYTHON")
        candidates = [
            Path(configured_python).expanduser() if configured_python else None,
            BRIDGE_ENVIRONMENT / "bin" / "python",
            PROJECT_DIRECTORY / "work" / "coreml-model-env-np1264" / "bin" / "python",
        ]
        for candidate in candidates:
            if candidate is not None and candidate.is_file() and os.access(candidate, os.X_OK):
                if os.environ.get("COREML_CONVERTER_REEXECUTED") == "1":
                    break
                environment = os.environ.copy()
                environment["COREML_CONVERTER_REEXECUTED"] = "1"
                print(
                    f"Python {platform.python_version()} 호스트에서 Core ML 호환 런타임으로 전환: {candidate}",
                    flush=True,
                )
                os.execve(
                    str(candidate),
                    [str(candidate), str(Path(__file__).resolve()), *sys.argv[1:]],
                    environment,
                )
        raise SystemExit(
            "Python 3.14 실행기는 지원하지만 coremltools에는 아직 3.14 wheel이 없습니다.\n"
            "먼저 zsh tools/create_model_environment.zsh를 실행해 호환 런타임을 만드세요."
        )

    raise SystemExit(
        f"Python 3.9~3.14가 필요합니다. 현재 버전: {platform.python_version()}"
    )


enter_coreml_compatible_runtime()


def installed_distributions(package_name: str) -> set[tuple[str, str]]:
    """Return every visible version/root pair for a package on sys.path."""
    normalized_name = package_name.lower().replace("-", "_")
    matches: set[tuple[str, str]] = set()
    for distribution in importlib.metadata.distributions():
        name = (distribution.metadata.get("Name") or "").lower().replace("-", "_")
        if name == normalized_name:
            root = str(Path(distribution.locate_file("")).resolve())
            matches.add((distribution.version.split("+")[0], root))
    return matches


def require_single_distribution(package_name: str) -> str:
    expected = EXPECTED_VERSIONS[package_name]
    distributions = installed_distributions(package_name)
    if not distributions:
        raise SystemExit(
            f"{package_name}가 설치되지 않았습니다. "
            "zsh tools/create_model_environment.zsh를 먼저 실행하세요."
        )
    if len(distributions) != 1:
        details = "\n".join(f"  - {version}: {root}" for version, root in sorted(distributions))
        raise SystemExit(
            f"{package_name} 배포본이 둘 이상 보입니다. 혼합 환경에서는 변환하지 않습니다:\n{details}\n"
            "새 가상환경을 만들려면 zsh tools/create_model_environment.zsh를 실행하세요."
        )
    installed, root = next(iter(distributions))
    if installed != expected:
        raise SystemExit(
            f"{package_name} 버전이 맞지 않습니다: {installed} ({root})\n"
            f"필요 버전: {expected}. 새 가상환경을 사용하세요."
        )
    return root


for dependency_name in EXPECTED_VERSIONS:
    require_single_distribution(dependency_name)

try:
    # Import NumPy first so coremltools and PyTorch bind to this one module.
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    import coremltools as ct
except ImportError as error:
    raise SystemExit(f"고정된 변환 의존성을 불러오지 못했습니다: {error}") from error


def verify_imported_versions() -> None:
    imported = {
        "numpy": np.__version__.split("+")[0],
        "coremltools": ct.__version__.split("+")[0],
        "torch": torch.__version__.split("+")[0],
    }
    mismatches = [
        f"{name}={version} (필요: {EXPECTED_VERSIONS[name]})"
        for name, version in imported.items()
        if version != EXPECTED_VERSIONS[name]
    ]
    if mismatches:
        raise SystemExit("가져온 모듈 버전이 잠금 파일과 다릅니다: " + ", ".join(mismatches))

    print("변환 환경 확인:")
    print(f"  Python: {platform.python_version()} ({platform.machine()})")
    print(f"  NumPy: {np.__version__} — {Path(np.__file__).resolve()}")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  coremltools: {ct.__version__}")


MODEL_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.2.5.0/realesr-general-x4v3.pth"
)


class SRVGGNetCompact(nn.Module):
    """Architecture used by the official realesr-general-x4v3 weights."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_conv: int = 32,
        upscale: int = 4,
    ) -> None:
        super().__init__()
        self.upscale = upscale
        layers: list[nn.Module] = [
            nn.Conv2d(num_in_ch, num_feat, 3, 1, 1),
            nn.PReLU(num_parameters=num_feat),
        ]
        for _ in range(num_conv):
            layers.extend(
                [
                    nn.Conv2d(num_feat, num_feat, 3, 1, 1),
                    nn.PReLU(num_parameters=num_feat),
                ]
            )
        layers.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(layers)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        result = image
        for layer in self.body:
            result = layer(result)
        result = self.upsampler(result)
        return result + F.interpolate(image, scale_factor=self.upscale, mode="nearest")


class ImageOutputWrapper(nn.Module):
    """Core ML ImageType output uses byte-range RGB values."""

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.network(image), 0.0, 1.0) * 255.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Models/RealESRGANGeneralX4.mlpackage"),
        help="생성할 .mlpackage 경로",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("Models/realesr-general-x4v3.pth"),
        help="공식 .pth 가중치 경로. 없으면 자동 다운로드",
    )
    parser.add_argument(
        "--tile",
        type=int,
        default=256,
        help="고정 입력 타일 한 변 크기 (기본 256)",
    )
    parser.add_argument("--overwrite", action="store_true", help="기존 출력 모델 교체")
    parser.add_argument(
        "--check-environment",
        action="store_true",
        help="고정 버전과 중복 NumPy 설치 여부만 검사하고 종료",
    )
    return parser.parse_args()


def download_weights(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"가중치 다운로드: {MODEL_URL}")

    def report(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            percent = min(blocks * block_size / total * 100, 100)
            print(f"\r  {percent:6.2f}%", end="", flush=True)

    urllib.request.urlretrieve(MODEL_URL, destination, reporthook=report)
    print()


def load_network(weights_path: Path) -> nn.Module:
    network = SRVGGNetCompact().eval()
    try:
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(weights_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise RuntimeError("가중치 파일 형식이 딕셔너리가 아닙니다.")
    state = checkpoint.get("params_ema") or checkpoint.get("params") or checkpoint
    network.load_state_dict(state, strict=True)
    return ImageOutputWrapper(network).eval()


def main() -> int:
    args = parse_args()
    verify_imported_versions()
    if args.check_environment:
        print("환경 검증 완료: 단일 NumPy 배포본을 사용합니다.")
        return 0
    if args.tile < 32 or args.tile % 4 != 0:
        raise SystemExit("--tile은 32 이상이며 4의 배수여야 합니다.")
    if args.output.suffix != ".mlpackage":
        raise SystemExit("--output은 .mlpackage 확장자를 사용해야 합니다.")
    if args.output.exists():
        if not args.overwrite:
            raise SystemExit(f"출력이 이미 존재합니다: {args.output} (--overwrite로 교체)")
        if args.output.is_dir():
            shutil.rmtree(args.output)
        else:
            args.output.unlink()

    if not args.weights.exists():
        download_weights(args.weights)

    print("PyTorch 모델 로드 및 추적 중…")
    network = load_network(args.weights)
    example = torch.zeros(1, 3, args.tile, args.tile, dtype=torch.float32)
    with torch.inference_mode():
        traced = torch.jit.trace(network, example, strict=True)

    print("Core ML FP16 ML Program으로 변환 중…")
    coreml_model = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
        inputs=[
            ct.ImageType(
                name="image",
                shape=example.shape,
                scale=1.0 / 255.0,
                bias=[0.0, 0.0, 0.0],
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=[ct.ImageType(name="upscaled", color_layout=ct.colorlayout.RGB)],
    )
    coreml_model.short_description = "Real-ESRGAN General x4v3, fixed-tile FP16 video upscaler"
    coreml_model.author = "Xintao Wang (model); local Core ML conversion"
    coreml_model.license = "BSD-3-Clause; see THIRD_PARTY_NOTICES.md"
    coreml_model.user_defined_metadata["com.example.upscaler.scale"] = "4"
    coreml_model.user_defined_metadata["com.example.upscaler.tile"] = str(args.tile)
    coreml_model.user_defined_metadata["com.example.upscaler.numpy"] = np.__version__
    coreml_model.user_defined_metadata["com.example.upscaler.torch"] = torch.__version__
    coreml_model.user_defined_metadata["com.example.upscaler.coremltools"] = ct.__version__
    args.output.parent.mkdir(parents=True, exist_ok=True)
    coreml_model.save(str(args.output))
    print(f"완료: {args.output}")
    print(f"계약: {args.tile}x{args.tile} BGRA/RGB 이미지 → {args.tile * 4}x{args.tile * 4} 이미지")
    return 0


if __name__ == "__main__":
    sys.exit(main())
