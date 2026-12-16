# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Shape overrides loaded only for the isolated HCU tuning deployment."""

from functools import lru_cache
import json
import logging
import os
from pathlib import Path


@lru_cache(maxsize=1)
def policy():
    filename = os.getenv('HUMMING_WORKLOAD_POLICY')
    return json.loads(Path(filename).read_text()) if filename else {}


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
def use_linear(m, n, k):
    measured = policy().get('linear',{}).get(f'{n}:{k}',{})
    if not measured:
        return False
    best = min(map(int,measured), key=lambda size: abs(size-m)/max(size,m))
    # Only interpolate within the observed range and the same small/large-M regime.
    if (m <= 128) != (best <= 128) or not best/2 <= m <= 2*best:
        return False
    selected = measured[str(best)]
    if selected:
        log_linear(n, k)
    return selected
