# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Setuptools build hook materializing derived HCU tuning manifest & Default Pool into wheels."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


def _load_standalone_config_compiler(root: Path | None = None):
    """Load ``build_defaults_and_manifest`` without importing ``humming/__init__.py`` or ``torch``."""
    root = Path(__file__).resolve().parent if root is None else Path(root).resolve()
    created_stubs: list[str] = []
    for pkg_name, pkg_dir in (
        ("humming", root / "humming"),
        ("humming.tune", root / "humming" / "tune"),
    ):
        if pkg_name not in sys.modules:
            stub = types.ModuleType(pkg_name)
            stub.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
            sys.modules[pkg_name] = stub
            created_stubs.append(pkg_name)

    try:
        for mod_name, mod_path in (
            ("humming.tune.hcu_registry", root / "humming" / "tune" / "hcu_registry.py"),
            ("humming.tune.hcu_config", root / "humming" / "tune" / "hcu_config.py"),
        ):
            if mod_name not in sys.modules:
                spec = importlib.util.spec_from_file_location(mod_name, mod_path)
                if spec is None or spec.loader is None:
                    raise RuntimeError(f"Unable to load module spec for {mod_path}")
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
        return sys.modules["humming.tune.hcu_config"].build_defaults_and_manifest
    except Exception:
        for stub_name in reversed(created_stubs):
            sys.modules.pop(stub_name, None)
        raise


class build_py(_build_py):
    """Compile humming/tune/configs/{base,models} into build_lib defaults/ + manifest.json."""

    def run(self) -> None:
        super().run()
        root = Path(__file__).resolve().parent
        src_cfg = root / "humming" / "tune" / "configs"
        out_cfg = Path(self.build_lib).resolve() / "humming" / "tune" / "configs"
        if not src_cfg.is_dir():
            raise RuntimeError(f"Missing HCU tuning config directory: {src_cfg}")
        build_fn = _load_standalone_config_compiler(root)
        built = build_fn(src_cfg, write=True, output_root=out_cfg)
        if not built["ok"]:
            details = "; ".join([*built["errors"], *(str(c) for c in built["conflicts"])])
            raise RuntimeError(f"Failed to compile HCU tuning Default Pool / Manifest: {details}")
        manifest_fp = out_cfg / "manifest.json"
        default_fps = list((out_cfg / "defaults").glob("*.json"))
        if not manifest_fp.is_file() or not default_fps:
            raise RuntimeError(
                f"Wheel HCU config materialization incomplete under {out_cfg} "
                f"(manifest={manifest_fp.is_file()}, defaults={len(default_fps)})"
            )


if __name__ == "__main__":
    setup(cmdclass={"build_py": build_py})
