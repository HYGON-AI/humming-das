# Humming Agent Skills

This directory hosts workspace-level agent skills for onboarding models, auto-tuning HCU kernels, benchmarking 1-GPU and 8-GPU deployments, auditing intermediate activations, and governing Humming tuning policies across Hygon HCU (`gfx936` / `gfx938`) and future targets.

## Available Skills

| Skill | Path | Purpose |
| --- | --- | --- |
| `humming-autotune` | [`.agent/skills/humming-autotune/SKILL.md`](skills/humming-autotune/SKILL.md) | Unified model onboarding (`plan`), Anytime safety-gated HCU auto-tuning (`run`), 1-GPU & 8-GPU performance/activation benchmarking (`bench`), 8-section integration reporting (`report`), intermediate activation audit & user-authorized kernel escalation, and long-term config governance (`doctor`, `migrate`, `capabilities`). |

## Authoring & Anti-Rot Contract

- Keep `SKILL.md` concise (~130 lines) as an intent router and put detailed specifications under `references/`.
- Discover live targets, operator families, schedules, and CLI flags dynamically via `humming-tune capabilities --json` rather than hardcoding static enums.
- All `humming-tune` commands, `HUMMING_*` environment variables, JSON blocks, and relative links in `.agent/skills/**` are continuously validated in CI by `tests/test_hcu_autotune.py`.
