#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Install HCU-tagged DSL packages (triton, tilelang) matching DTK and Torch."""

from __future__ import annotations

import argparse
import subprocess
import sys


def parse_index_versions(output: str) -> list[str]:
    """Parse ``Available versions: ...`` from ``pip index versions`` output."""
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("Available versions:"):
            raw = stripped.split(":", 1)[1]
            return [v.strip() for v in raw.split(",") if v.strip()]
    return []


def filter_hcu_versions(
    versions: list[str],
    dtk_ver: str,
    torch_version: str,
) -> list[str]:
    """Return versions whose local tag contains both DTK and Torch tags."""
    required_tags = {
        f"dtk{dtk_ver}",
        "torch" + torch_version.replace(".", ""),
    }
    matched: list[str] = []
    for version in versions:
        _, sep, local = version.partition("+")
        if not sep:
            continue
        tags = set(local.split("."))
        if required_tags.issubset(tags):
            matched.append(version)
    return matched


def install_package(
    package: str,
    dtk_ver: str,
    torch_version: str,
    index_url: str,
    constraint: str,
    extra_index_urls: list[str] | None = None,
    trusted_hosts: list[str] | None = None,
) -> None:
    """Query available versions and install the newest compatible HCU build."""
    # Avoid --json: DTK2604 containers ship pip 23.0.1 where --json does not exist.
    output = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "pip",
            "index",
            "versions",
            package,
            "--index-url",
            index_url,
        ],
        text=True,
    )
    versions = parse_index_versions(output)
    candidates = filter_hcu_versions(versions, dtk_ver, torch_version)
    if not candidates:
        raise SystemExit(
            f"ERROR: No HCU {package} match for dtk{dtk_ver}/torch{torch_version}; "
            f"available versions: {versions}"
        )

    extra_args: list[str] = []
    for url in extra_index_urls or []:
        extra_args.extend(["--extra-index-url", url])
    for host in trusted_hosts or []:
        extra_args.extend(["--trusted-host", host])

    for version in candidates:
        print(f"Trying HCU {package}: {version}", flush=True)
        install = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--constraint",
                constraint,
                "--index-url",
                index_url,
                f"{package}=={version}",
                *extra_args,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        print(install.stdout, end="", flush=True)
        if install.returncode == 0:
            print(f"Selected HCU {package}: {version}", flush=True)
            return
        if "ERROR: ResolutionImpossible:" not in install.stdout:
            raise SystemExit(install.returncode)

    raise SystemExit(
        f"ERROR: No HCU {package} matching dtk{dtk_ver}/torch{torch_version} "
        "satisfies the constraints"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, help="Package name (e.g. triton, tilelang)")
    parser.add_argument("--dtk-ver", required=True, help="Compact DTK version (e.g. 2604, 2610)")
    parser.add_argument("--torch-version", required=True, help="Torch version (e.g. 2.11.0)")
    parser.add_argument("--index-url", required=True, help="Primary PEP 503 index URL")
    parser.add_argument("--constraint", required=True, help="Path to pip constraints file")
    parser.add_argument(
        "--extra-index-url",
        action="append",
        default=[],
        help="Optional extra index URL (repeatable)",
    )
    parser.add_argument(
        "--trusted-host",
        action="append",
        default=[],
        help="Optional trusted host (repeatable)",
    )
    args = parser.parse_args(argv)

    install_package(
        package=args.package,
        dtk_ver=args.dtk_ver,
        torch_version=args.torch_version,
        index_url=args.index_url,
        constraint=args.constraint,
        extra_index_urls=args.extra_index_url,
        trusted_hosts=args.trusted_host,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
