#!/bin/zsh
set -euo pipefail

script_directory=${0:A:h}
project_directory=${script_directory:h}
environment_directory="${project_directory}/work/coreml-model-env-compat"
requirements_file="${script_directory}/requirements.txt"
converter="${script_directory}/convert_realesrgan.py"
host_architecture="$(uname -m)"

candidate_commands=()
if [[ -n "${COREML_CONVERTER_PYTHON:-}" ]]; then
  candidate_commands+=("${COREML_CONVERTER_PYTHON}")
fi
candidate_commands+=(python3.12 python3.11 python3.10 python3.9 /usr/bin/python3)

python_command=""
python_minor_version=""
for candidate in "${candidate_commands[@]}"; do
  if [[ "${candidate}" == /* ]]; then
    candidate_path="${candidate}"
  else
    candidate_path="$(command -v "${candidate}" 2>/dev/null || true)"
  fi
  [[ -x "${candidate_path}" ]] || continue

  candidate_version="$("${candidate_path}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
  case "${candidate_version}" in
    3.9|3.10|3.11|3.12) ;;
    *) continue ;;
  esac

  candidate_architecture="$("${candidate_path}" -c 'import platform; print(platform.machine())' 2>/dev/null || true)"
  if [[ "${host_architecture}" == "arm64" && "${candidate_architecture}" != "arm64" ]]; then
    continue
  fi

  python_command="${candidate_path}"
  python_minor_version="${candidate_version}"
  break
done

if [[ -z "${python_command}" ]]; then
  print -u2 "Python 3.14는 실행기로 지원하지만 coremltools 변환용 Python 3.9~3.12가 별도로 필요합니다."
  print -u2 "arm64 Python 3.12 설치 후 다시 실행하거나 COREML_CONVERTER_PYTHON 경로를 지정하세요."
  exit 2
fi

if [[ "${1:-}" == "--show-runtime" ]]; then
  print "${python_command} (Python ${python_minor_version}, ${host_architecture})"
  exit 0
fi

if [[ -e "${environment_directory}" ]]; then
  print -u2 "환경 경로가 이미 존재합니다: ${environment_directory}"
  print -u2 "기존 환경을 재사용하거나, 직접 다른 곳으로 옮긴 뒤 다시 실행하세요."
  exit 2
fi

print "Core ML 변환 런타임: ${python_command} (Python ${python_minor_version})"
"${python_command}" -m venv "${environment_directory}"
"${environment_directory}/bin/python" -m pip install --upgrade pip
"${environment_directory}/bin/python" -m pip install --no-cache-dir -r "${requirements_file}"
"${environment_directory}/bin/python" -m pip check
"${environment_directory}/bin/python" "${converter}" --check-environment

print ""
print "Python 3.14 호환 브리지 환경 생성 완료."
print "직접 활성화하려면: source ${environment_directory}/bin/activate"
