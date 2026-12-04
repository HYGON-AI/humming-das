#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

shopt -s nullglob
wheels=("${WHEEL_OUTPUT}"/*.whl)
if [[ "${#wheels[@]}" -ne 1 ]]; then
  echo "ERROR: Expected exactly one repaired wheel in ${WHEEL_OUTPUT}, found ${#wheels[@]}" >&2
  exit 1
fi

"$PYTHON" -m pip install --no-deps --force-reinstall "${wheels[0]}"

cd /tmp
"$PYTHON" -m pytest "${GITHUB_WORKSPACE}/tests" -v --tb=short \
  --junitxml="${WHEEL_OUTPUT}/humming_test.xml"
