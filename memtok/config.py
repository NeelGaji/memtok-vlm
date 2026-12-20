"""YAML configs with single inheritance (`inherit: base.yaml`) and ${ENV} expansion."""
import copy
import os
import re
from pathlib import Path

import yaml

from memtok import paths

_ENV = re.compile(r"\$\{(\w+)\}")


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _expand(x):
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_expand(v) for v in x]
    if isinstance(x, str):
        def rep(m):
            name = m.group(1)
            if name == "MEMTOK_ROOT":
                return str(paths.root())
            return os.environ.get(name, m.group(0))
        return _ENV.sub(rep, x)
    return x


def load_config(path) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = paths.REPO / path
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        base = load_config(path.parent / parent)
        cfg = _merge(base, cfg)
    return _expand(cfg)
