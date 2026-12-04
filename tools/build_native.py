#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Command-line wrapper for building Humming's native artifacts."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["HUMMING_DISABLE_PARALLEL_BUILD"] = "1"

from humming.build import build_native  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--hip-target", choices=("gfx936", "gfx938"), action="append", default=[])
    args = parser.parse_args()
    build_native(args.output_dir, tuple(args.hip_target))


if __name__ == "__main__":
    main()
