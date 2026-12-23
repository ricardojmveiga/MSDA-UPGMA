"""
bundle_lib.py - path resolution + loaders for the MSDA-UPGMA regression suite.

All lookups are glob-based and relative to the bundle root, so the suite keeps
working if scripts/ is reorganised. (The reorg *invariant* - each shared library
co-located with its importers - is asserted separately in test_integrity.py.)
"""
from __future__ import annotations
import json
import re
from pathlib import Path

BUNDLE = Path(__file__).resolve().parents[1]          # MSDA-UPGMA/
TESTS_DIR = Path(__file__).resolve().parent

# directories that are NOT part of the runnable bundle (never resolve into them)
_EXCLUDE = ("_dev_archive", "figures_archive", "__pycache__")


def find(*globs, exclude=_EXCLUDE):
    """Return sorted unique bundle files matching any glob, skipping archive dirs."""
    out = []
    for g in globs:
        for p in BUNDLE.glob(g):
            if not any(x in p.parts for x in exclude):
                out.append(p)
    return sorted(set(out))


def find_one(*globs, exclude=_EXCLUDE):
    hits = find(*globs, exclude=exclude)
    assert hits, f"bundle file not found for: {globs}"
    return hits[0]


def load_json(*globs):
    return json.loads(find_one(*globs).read_text(encoding="utf-8"))


def scripts_python_dir():
    """Directory holding the canonical MSDA module (robust to reorg)."""
    return find_one("scripts/**/msda_v10_canonical.py").parent


def k5000_result_files():
    """The five canonical Tab. 2 files (DINOv3-7B, CLS, average, K_micro=5000)."""
    return find("scripts/**/v10_results/v10_7b_cls_average_K5000_seed*.json")


# shared libraries whose importers MUST stay co-located with them
# (they import via sys.path.insert(0, str(Path(__file__).parent)))
SHARED_LIBS = (
    "msda_v10_data_driven",
    "msda_v9_full_spacing_total_prominence",
    "hadak_v7_xi_staircase",
    "generate_staircase_lean",
    # additive portable-reuse layer (opt-in; it does not change the frozen scripts)
    "device_utils",
    "bundle_paths",
    "msda_config",
)


def importers_of(module_stem):
    """Live (non-archive) .py files under scripts/ that import `module_stem`."""
    pat = re.compile(rf"(?m)^\s*(?:from\s+{re.escape(module_stem)}\s+import|"
                     rf"import\s+{re.escape(module_stem)})\b")
    hits = []
    for py in find("scripts/**/*.py"):
        if py.stem == module_stem:
            continue
        if pat.search(py.read_text(encoding="utf-8", errors="ignore")):
            hits.append(py)
    return hits