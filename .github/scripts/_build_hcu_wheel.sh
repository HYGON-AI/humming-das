#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Build entry point for Humming HCU wheels.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

out_dir="dist"
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --out-dir)
      if [[ "$#" -lt 2 || -z "$2" ]]; then
        echo "ERROR: --out-dir requires a directory" >&2
        exit 2
      fi
      out_dir="$2"
      shift 2
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

command -v hipcc >/dev/null 2>&1 || { echo "ERROR: hipcc not found in PATH" >&2; exit 1; }
"$PYTHON" - <<'PY'
import torch

if not getattr(torch.version, "hip", None):
    raise SystemExit("ERROR: Torch is not an HCU/HIP build")
PY

rm -rf -- humming/_native
mkdir -p "$out_dir"
staging_dir=$(mktemp -d "${CI_WORK_DIR}/wheel-build.XXXXXX")
trap 'rm -rf -- "$staging_dir"' EXIT

"$PYTHON" tools/build_native.py --hip-target gfx936 --hip-target gfx938

# Suppress setuptools_scm local +g... tag so CIUpload REPAIR can append +dtk... cleanly.
SETUPTOOLS_SCM_LOCAL_SCHEME=no-local-version "$PYTHON" -m build --wheel --no-isolation --outdir "$staging_dir"

shopt -s nullglob
wheels=("$staging_dir"/*.whl)
if [[ "${#wheels[@]}" -ne 1 ]]; then
  echo "ERROR: Expected exactly one wheel, found ${#wheels[@]}" >&2
  exit 1
fi

"$PYTHON" -m wheel tags --remove --platform-tag linux_x86_64 "${wheels[0]}"
wheels=("$staging_dir"/*.whl)
if [[ "${#wheels[@]}" -ne 1 ]]; then
  echo "ERROR: Expected exactly one tagged wheel, found ${#wheels[@]}" >&2
  exit 1
fi

"$PYTHON" - "${wheels[0]}" <<'PY'
import sys
import zipfile

wheel_path = sys.argv[1]
with zipfile.ZipFile(wheel_path) as zf:
    names = zf.namelist()
    for arch in ("gfx936", "gfx938"):
        prefix = f"humming/_native/{arch}/"
        so_files = [n for n in names if n.startswith(prefix) and n.endswith(".so")]
        if not so_files:
            raise SystemExit(f"ERROR: Missing native .so artifacts under {prefix} in {wheel_path}")
        print(f"Verified {len(so_files)} native .so files for {arch}")
PY

cp -- "${wheels[0]}" "$out_dir/"
echo "Wheel output: ${out_dir}/$(basename "${wheels[0]}")"
