from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("config must be a mapping")
    return cfg


def require(cfg: Dict[str, Any], key: str, typ: type) -> Any:
    if key not in cfg:
        raise KeyError(key)
    v = cfg[key]
    if not isinstance(v, typ):
        raise TypeError(f"{key} must be {typ.__name__}")
    return v

