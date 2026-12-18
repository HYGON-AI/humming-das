# Humming Model-Oriented HCU Tuning Configs (Schema v1)

This directory stores official, hardware-calibrated HCU GEMM & MoE schedule policies organized by **model** and **hardware target** (`<arch>_<num_cu>cu.json`).

## Directory Structure

```text
humming/tune/configs/
├── base/
│   ├── gfx936_80cu.json              # Cross-model foundational shape policies (80 CU)
│   └── gfx938_64cu.json              # Cross-model foundational shape policies (64 CU)
└── models/
    ├── x3/
    │   ├── gfx936_80cu.json
    │   └── gfx938_64cu.json
    ├── deepseek-v4.1-flash/
    │   ├── gfx936_80cu.json
    │   └── gfx938_64cu.json
    ├── glm-5/
    │   ├── gfx936_80cu.json
    │   └── gfx938_64cu.json
    └── step5/
        ├── gfx936_80cu.json          # Includes inline variants.skew
        └── gfx938_64cu.json          # Includes inline variants.skew
```

> **Zero Merge-Conflict Guarantee**: Derived files (`manifest.json` and `defaults/<arch>_<cu>cu.json`) are **NOT checked into Git**. Source/editable installs compile the Default Pool and Manifest lazily once in memory (`O(1)` lookup, zero disk writes), while wheel builds (`python -m build --wheel`) materialize them inside `build/lib/humming/tune/configs/` automatically.

## 5-Layer Runtime Resolution

1. **`HUMMING_TUNE_CONFIG`** (`meta.kind = "patch"` sparse hotfix overlay atop `HUMMING_TUNE_MODEL`, or `meta.kind = "model"` standalone/variant override)
2. **`HUMMING_TUNE_MODEL=<model>@<variant>`** (inline `variants.<variant>` sparse `(Dispatch Key, M-interval)` override, e.g. `step5@skew`)
3. **`HUMMING_TUNE_MODEL=<model>`** (top-level `policies`, plus optional single-level `extends` parent top-level `policies`)
4. **Default Pool** (deterministic union of `base/` + all non-conflicting top-level `models/*/policies`; inline `variants` are excluded)
5. **In-Code Analytical Heuristics** (`Gfx936Heuristics` / `Gfx938Heuristics`)

## Governance Rules

- **Aliases**: `meta.aliases` supports exact aliases and strict decimal version-suffix wildcards `<prefix>.*` where `*` matches a single decimal segment `^\d+$` (e.g. `glm-5.*` matches `glm-5.1` and `glm-5.12`, rejecting broad patterns like `glm*` or `glm-5.3-instruct`). `meta.aliases` and `extends` must match identically across all target files of the same model.
- **Global-Before-Arch Resolution**: Model selectors resolve globally across all models (`EXACT > ALIAS > VERSION_WILDCARD`) before checking target architecture availability, preventing silent fallback to a parent wildcard when a child model lacks a target file.
- **Single-Level `extends`**: Child configs inherit parent top-level `policies` only (`depth <= 1`) and never inherit parent `variants`.
- **Verification**: Run `humming-tune doctor` and `humming-tune validate humming/tune/configs --strict --check-source-drift` before opening a PR.
