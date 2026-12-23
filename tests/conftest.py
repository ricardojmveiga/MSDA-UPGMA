"""
conftest.py - sys.path setup + shared fixtures for the MSDA-UPGMA suite.

Run from anywhere:  pytest MSDA-UPGMA/tests
The canonical project environment is conda `gradientai` (numpy/scipy/sklearn +
KDEpy for the ISJ stage). See tests/README.md.
"""
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))          # bundle_lib, manuscript_truth

import bundle_lib as B  # noqa: E402

# make the canonical MSDA module importable (its directory, wherever it lives now)
try:
    _spd = str(B.scripts_python_dir())
    if _spd not in sys.path:
        sys.path.insert(0, _spd)
except AssertionError:
    pass


@pytest.fixture(scope="session")
def bundle():
    return B.BUNDLE


@pytest.fixture(scope="session")
def msda():
    """The canonical MSDA implementation module (import-safe off-cluster).

    Needs scipy + scikit-learn (gaussian_filter1d, KMeans); skip cleanly in a
    minimal env so the data/reproduction suites still run on numpy + stdlib alone.
    """
    pytest.importorskip("scipy", reason="scipy required for the MSDA module")
    pytest.importorskip("sklearn", reason="scikit-learn required for the MSDA module")
    import msda_v10_canonical as M
    return M


@pytest.fixture(scope="session")
def k5000():
    """The 5 canonical Tab. 2 result dicts (K_micro=5000, seeds 42/123/456/789/2024)."""
    files = B.k5000_result_files()
    assert len(files) == 5, f"expected 5 K5000 seed files, found {len(files)}: {files}"
    import json
    return [json.loads(p.read_text(encoding="utf-8")) for p in files]


@pytest.fixture(scope="session")
def taxonomy_rows():
    import csv
    p = B.find_one("metadata/species_order_mapping_dual_taxonomy.csv")
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))