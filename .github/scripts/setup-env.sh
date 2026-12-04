#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

"$PYTHON" - <<'PY'
import os
import sys
import sysconfig
from pathlib import Path

assert f"{sys.version_info.major}.{sys.version_info.minor}" == os.environ["PYTHON_VERSION"], sys.version
assert Path(sysconfig.get_path("include"), "Python.h").is_file()
PY

: "${AICC_INSTALLER_URL:=${RESOURCE_SERVER_URL:+${RESOURCE_SERVER_URL%/}/ai_cc/Nightly/hcu_llvm_installer.sh}}"
: "${AICC_INSTALLER_URL:?Set AICC_INSTALLER_URL or RESOURCE_SERVER_URL}"
curl -fsSL --retry 3 --retry-delay 2 \
  -o "${CI_WORK_DIR}/hcu_llvm_installer.sh" \
  "${AICC_INSTALLER_URL}"
bash "${CI_WORK_DIR}/hcu_llvm_installer.sh" --major "${AICC_MAJOR_VERSION}" --dtk-dir "${DTK_ROOT}"
test -f "${DTK_ROOT}/hcu_llvm.info"
cat "${DTK_ROOT}/hcu_llvm.info"

printf 'torch==%s\nnumpy==%s\n' "${TORCH_VERSION}" "${NUMPY_VERSION}" > "${CI_WORK_DIR}/constraints.txt"
cat "${CI_WORK_DIR}/constraints.txt"

"$PYTHON" -m pip install --force-reinstall --no-deps --constraint "${CI_WORK_DIR}/constraints.txt" --index-url "${PIP_INDEX_URL}" "torch==${TORCH_VERSION}"
"$PYTHON" -m pip install --upgrade --constraint "${CI_WORK_DIR}/constraints.txt" \
  --extra-index-url https://mirrors.aliyun.com/pypi/simple/ \
  --trusted-host mirrors.aliyun.com \
  "torch==${TORCH_VERSION}" \
  "numpy==${NUMPY_VERSION}" \
  pytest \
  build \
  wheel \
  "setuptools>=77.0.3,<82" \
  "setuptools_scm>=8" \
  ciupload \
  safetensors \
  jinja2 \
  tqdm \
  tabulate \
  filelock

# Resolve the HCU triton package against the selected Torch and DTK tags
# instead of pinning public versions or letting pip backtrack across incompatible builds.
"$PYTHON" .github/scripts/install-hcu-dsl.py \
  --package triton \
  --dtk-ver "${DTK_VER}" \
  --torch-version "${TORCH_VERSION}" \
  --index-url "${PIP_INDEX_URL}" \
  --constraint "${CI_WORK_DIR}/constraints.txt" \
  --extra-index-url https://mirrors.aliyun.com/pypi/simple/ \
  --trusted-host mirrors.aliyun.com

"$PYTHON" -m pip show torch triton numpy
"$PYTHON" - <<'PY'
import os
from importlib.metadata import version
import numpy
import torch
import triton

expected_torch = os.environ["TORCH_VERSION"]
actual_torch = torch.__version__.split("+", 1)[0]
assert actual_torch == expected_torch, (actual_torch, expected_torch)
assert torch.version.hip, "Expected an HCU/HIP Torch build"
# Vendor build tags are recorded in wheel metadata, not always in torch.__version__.
torch_package_version = version("torch")
assert torch_package_version.split("+", 1)[0] == expected_torch, (torch_package_version, expected_torch)
assert numpy.__version__ == os.environ["NUMPY_VERSION"], numpy.__version__
expected_dtk_tag = f"dtk{os.environ['DTK_VER']}"
assert expected_dtk_tag in torch_package_version, (torch_package_version, expected_dtk_tag)
print(f"Verified Torch: {torch_package_version} (HIP {torch.version.hip}); Triton: {triton.__version__}; NumPy: {numpy.__version__}")
PY
