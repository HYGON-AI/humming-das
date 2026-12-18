# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Shape overrides loaded only for the isolated HCU tuning deployment."""

from functools import lru_cache
import json
import logging
import os
from pathlib import Path


_DEPRECATION_WARNED: set[str] = set()


@lru_cache(maxsize=8)
def _load_policy(filename: str):
    return json.loads(Path(filename).read_text()) if filename else {}


def _active_policy_filename() -> str:
    # Legacy HUMMING_WORKLOAD_POLICY is strictly isolated when modern HUMMING_TUNE_CONFIG/MODEL is active.
    if os.getenv('HUMMING_TUNE_CONFIG', '').strip() or os.getenv('HUMMING_TUNE_MODEL', '').strip():
        return ''
    filename = os.getenv('HUMMING_WORKLOAD_POLICY', '').strip()
    if filename and filename not in _DEPRECATION_WARNED:
        _DEPRECATION_WARNED.add(filename)
        logging.getLogger(__name__).warning(
            'HUMMING_WORKLOAD_POLICY is deprecated; migrate to HUMMING_TUNE_CONFIG / HUMMING_TUNE_MODEL.'
        )
    return filename


def policy():
    filename = _active_policy_filename()
    return _load_policy(filename) if filename else {}


def schedule(kind, arch, mode, experts, n, k, rows, valid_m, cu):
    data = policy()
    if (arch, cu) != (data.get('arch'), data.get('cu')):
        return None
    policies = data.get(kind)
    if not isinstance(policies, dict):
        return None

    if kind == 'dense':
        values = (n,k,rows)
    elif mode == 'grouped_contiguous':
        values = (mode,experts,n,k,rows)
    elif mode == 'grouped_masked':
        values = (mode,experts,n,k,rows // experts)
    else:
        return None
    selected = policies.get(':'.join(map(str, values)))
    return tuple(selected) if selected else None


def can_enable_linear(n, k):
    return f'{n}:{k}' in policy().get('linear',{})


@lru_cache(maxsize=64)
def log_linear(n, k):
    logging.getLogger(__name__).info('Humming W8A8 linear active N=%d K=%d', n, k)


@lru_cache(maxsize=4096)
def _use_linear_for_file(filename: str, m: int, n: int, k: int) -> bool:
    if not filename:
        return False
    measured = _load_policy(filename).get('linear', {}).get(f'{n}:{k}', {})
    if not measured:
        return False
    best = min(map(int, measured), key=lambda size: abs(size - m) / max(size, m))
    # Only interpolate within the observed range and the same small/large-M regime.
    if (m <= 128) != (best <= 128) or not best / 2 <= m <= 2 * best:
        return False
    selected = measured[str(best)]
    if selected:
        log_linear(n, k)
    return selected


def use_linear(m, n, k):
    return _use_linear_for_file(_active_policy_filename(), m, n, k)
