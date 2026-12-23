"""
bundle_paths.py - config-driven path resolution for the portable reuse path.

ADDITIVE: lets a reader run the pipeline on their own machine WITHOUT editing source.
The frozen as-ran scripts keep their machine paths, written as placeholders such as
<CRESCO8_ROOT> (see README.md), as the provenance record; this module never edits or
removes them.

Data-root resolution order:
  1. $MSDA_DATA_ROOT
  2. paths.local.{yaml,yml,json} next to this module (gitignored; see *.example)
  3. the active profile's data_root in config/paths.yaml (via msda_config; needs PyYAML)
  4. (no silent fallback) -> data_root() raises a clear remap message.

Heavy inputs (DINOv3 embeddings, NMI/INP staircases) are NOT shipped with the bundle;
the embeddings are deposited on Zenodo (see README.md). This
module only resolves WHERE they live once a reader provides them.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ENV = "MSDA_DATA_ROOT"
_CONFIG_NAMES = ("paths.local.yaml", "paths.local.yml", "paths.local.json")


def _from_config_file():
    """Read data_root from a local config file. Accepts JSON or simple 'key: value'
    lines, so no hard PyYAML dependency is introduced."""
    for name in _CONFIG_NAMES:
        p = _HERE / name
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        try:
            data = json.loads(text)
        except Exception:
            data = {}
            for line in text.splitlines():
                line = line.split("#", 1)[0].strip()
                if ":" in line:
                    k, v = line.split(":", 1)
                    data[k.strip()] = v.strip().strip("\"'")
        root = data.get("data_root")
        if root:
            return Path(root).expanduser()
    return None


def _from_profile_config():
    """Active profile's data_root in config/paths.yaml (optional; needs msda_config+PyYAML)."""
    try:
        import msda_config
        dr = msda_config.profile().get("data_root")
        return Path(dr).expanduser() if dr else None
    except Exception:
        return None


def data_root(must_exist: bool = False) -> Path:
    env = os.environ.get(_ENV)
    root = Path(env).expanduser() if env else _from_config_file()
    if root is None:
        root = _from_profile_config()
    if root is None:
        raise RuntimeError(
            f"Data root not configured. Either: set ${_ENV}; or copy paths.local.yaml.example "
            f"to {_HERE / 'paths.local.yaml'} with 'data_root: /path/to/data'; or select a "
            f"profile with a non-null data_root in config/paths.yaml (e.g. $MSDA_INFRA=cresco8). "
            f"Heavy inputs (embeddings) are on Zenodo — see README.md."
        )
    if must_exist and not root.exists():
        raise FileNotFoundError(f"{_ENV} resolves to a missing path: {root}")
    return root


def _sub(name: str, must_exist: bool) -> Path:
    p = data_root() / name
    if must_exist and not p.exists():
        raise FileNotFoundError(f"missing '{name}/' under data root: {p}")
    return p


def embeddings_dir(must_exist: bool = False) -> Path:
    return _sub("embeddings", must_exist)


def results_dir(must_exist: bool = False) -> Path:
    return _sub("results", must_exist)


def staircases_dir(must_exist: bool = False) -> Path:
    return _sub("staircases", must_exist)