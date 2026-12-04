#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "${GITHUB_WORKSPACE:?}"
export PYTHON="${PYTHON:-python3}"
: "${PYPI_URL:?}" "${PYPI_PASSWORD:?Missing PYPI_PASSWORD secret}"
dtk_version_file=/opt/dtk/.info/rocm_version
if [[ ! -r "$dtk_version_file" ]]; then
  echo "Cannot read the DTK version from $dtk_version_file" >&2
  exit 1
fi
installed_dtk_ver=$(tr -d '[:space:].' < "$dtk_version_file")
if [[ "$installed_dtk_ver" != "${DTK_VER:?Missing expected DTK version}" ]]; then
  echo "DTK in the publish image is '$installed_dtk_ver'; expected '$DTK_VER'" >&2
  exit 1
fi
export DEVPI_URL="${PYPI_URL%/}/"
export devpi_nightly_password="${PYPI_PASSWORD}"
export PIP_INDEX_URL="${PYPI_URL%/}/nightly/dtk${DTK_VER}/+simple/"
export PIP_TRUSTED_HOST
PIP_TRUSTED_HOST=$("$PYTHON" -c 'import os,urllib.parse; print(urllib.parse.urlparse(os.environ["PYPI_URL"]).hostname)')
"$PYTHON" -m pip install ciupload
nightly_help=$(CIUpload NIGHTLY --help)
if [[ "$nightly_help" != *--dtk_version* ]]; then
  echo "Installed CIUpload does not support NIGHTLY --dtk_version" >&2
  exit 1
fi
"$PYTHON" - <<'PY'
from pathlib import Path
import os
import shutil

dtk_version = os.environ["DTK_VER"]
wheels = sorted(Path("output").glob("*.whl"))
if len(wheels) != 1:
    raise SystemExit(f"Expected one wheel for DTK {dtk_version}, found {len(wheels)}")
wheel = wheels[0]
if f"+dtk{dtk_version}." not in wheel.name:
    raise SystemExit(f"Unexpected DTK tag in {wheel.name}")
destination = Path("publish_wheels") / f"dtk{dtk_version}"
destination.mkdir(parents=True, exist_ok=True)
shutil.copy2(wheel, destination / wheel.name)
print(f"Publish wheel: {wheel}")
PY

for wheel in "publish_wheels/dtk${DTK_VER}"/*.whl; do
  CIUpload NIGHTLY \
    --devpi_url "${DEVPI_URL}" \
    --password "${devpi_nightly_password}" \
    --dtk_version "${installed_dtk_ver}" \
    --record \
    -f "${wheel}"
done
