"""
msda_config.py - YAML-driven configuration for the MSDA-UPGMA portable reuse path.

Reads config/experiment.yaml (canonical experiment constants) and config/paths.yaml
(per-infrastructure path + device profiles) so new/portable code reads configuration
instead of hardcoding it. The frozen as-ran CRESCO8/3090 scripts keep their hardcoded
values as the provenance record; this module does not change them.

Requires PyYAML (declared in requirements.txt); functions raise a clear ImportError if
it is absent rather than silently mis-parsing. Named msda_config (not "config") to avoid
collisions on sys.path.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

try:
    import yaml as _yaml
    _HAS_YAML = True
except Exception:
    _yaml = None
    _HAS_YAML = False

_INFRA_ENV = "MSDA_INFRA"
_DEVICE_TO_PROFILE = {"xpu": "cresco8", "cuda": "workstation_3090", "mps": "local", "cpu": "local"}


def has_yaml() -> bool:
    return _HAS_YAML


@lru_cache(maxsize=1)
def config_dir() -> Path:
    """Locate the bundle's config/ directory (robust to scripts/ reorganisation)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "config"
        if (cand / "experiment.yaml").exists():
            return cand
    raise FileNotFoundError(f"config/ directory (with experiment.yaml) not found above {here}")


def load(name: str) -> dict:
    if not _HAS_YAML:
        raise ImportError("PyYAML is required to read config/*.yaml (pip install pyyaml).")
    fname = name if name.endswith((".yaml", ".yml")) else name + ".yaml"
    path = config_dir() / fname
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        return _yaml.safe_load(fh) or {}


def experiment() -> dict:
    """Canonical experiment configuration (config/experiment.yaml)."""
    return load("experiment")


def paths() -> dict:
    """Infrastructure path/device profiles (config/paths.yaml)."""
    return load("paths")


def active_profile_name() -> str:
    """Resolve the active infrastructure profile: $MSDA_INFRA, else the file's
    'active' field, else auto-detect from the available device."""
    env = os.environ.get(_INFRA_ENV)
    if env:
        return env
    name = paths().get("active", "auto")
    if name != "auto":
        return name
    try:
        import device_utils
        dev = device_utils.get_device().type
    except Exception:
        dev = "cpu"
    return _DEVICE_TO_PROFILE.get(dev, "local")


def profile(name: str | None = None) -> dict:
    """Return the active (or named) profile dict, with its name under 'name'."""
    profs = paths().get("profiles", {})
    name = name or active_profile_name()
    if name not in profs:
        name = "local"
    return {"name": name, **(profs.get(name) or {})}