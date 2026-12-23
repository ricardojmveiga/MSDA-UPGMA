"""
test_algorithm.py - the MSDA-UPGMA *algorithm* behaves as the manuscript specifies.

All domain values come from manuscript_truth (config/manuscript_truth.yaml) or are computed
from the function signatures - no inline magic numbers. Synthetic-data shapes (cluster
centres, jitter, point counts) are test fixtures, not domain constants.

MSDA's end-to-end K-discovery needs CRESCO8-only staircases, so these tests exercise the
PRIMITIVES on synthetic inputs + assert the shipped hyper-parameters match Algorithm 1.
"""
import inspect
import re

import numpy as np
import pytest

import bundle_lib as B
import manuscript_truth as T


# --------------------------------------------------------------------------- #
# 1. Canonical hyper-parameters match the manuscript algorithm spec
# --------------------------------------------------------------------------- #
def test_canonical_constants(msda):
    assert msda.DEFAULT_N_SIGMA == T.ALGORITHM["n_sigma"]
    assert list(msda.DEFAULT_SIGMAS) == list(T.ALGORITHM["smoothing_scales"])
    assert msda.DEFAULT_GO_THRESHOLD == T.ALGORITHM["go_threshold_pct"]


def test_compute_m_isj_default_n_sigma(msda):
    default = inspect.signature(msda.compute_m_isj).parameters["n_sigma"].default
    assert default == T.ALGORITHM["n_sigma"]


def test_data_driven_constants_in_source():
    """Read constants from source (no import - see test_integrity for the import side-effect)."""
    src = B.find_one("scripts/**/msda_v10_data_driven.py").read_text(encoding="utf-8")
    assert re.search(rf"(?m)^\s*N_SIGMA\s*=\s*{T.ALGORITHM['n_sigma']}\b", src)
    assert re.search(rf"(?m)^\s*RANKME_SPECIES\s*=\s*{T.DATASET['erank_fishes']}\b", src)
    scales = r"\s*,\s*".join(re.escape(str(float(s))) for s in T.ALGORITHM["smoothing_scales"])
    assert re.search(rf"\bSIGMAS\s*=\s*\[\s*{scales}\s*\]", src)


# --------------------------------------------------------------------------- #
# 2. Elbow-on-inertia level discovery
# --------------------------------------------------------------------------- #
def _three_clusters(seed):
    rng = np.random.RandomState(seed)
    return np.concatenate([rng.normal(c, 0.05, 20) for c in (1.0, 5.0, 9.0)])


def test_elbow_discovers_expected_level_count(msda):
    L_star, diag = msda.discover_L_elbow(_three_clusters(0))
    assert L_star == T.ALGORITHM["L_star"]
    assert diag["method"] == "elbow"


def test_elbow_returns_interior_level(msda):
    """L* = Ls[argmax(d2)+1] over Ls=L_min..L_max, so the elbow is an INTERIOR point and
    lies in [L_min+1, L_max-1] by construction (bounds read from the signature, not hardcoded)."""
    params = inspect.signature(msda.discover_L_elbow).parameters
    lo, hi = params["L_min"].default + 1, params["L_max"].default - 1
    rng = np.random.RandomState(1)
    positions = np.concatenate([rng.normal(c, 0.05, 20) for c in (1.0, 9.0)])
    L = msda.discover_L_elbow(positions)[0]
    assert lo <= L <= hi


# --------------------------------------------------------------------------- #
# 3. ISJ adaptive bandwidth window  m = exp(n_sigma * h_ISJ)
# --------------------------------------------------------------------------- #
def test_isj_bandwidth_window(msda):
    if not getattr(msda, "HAS_KDEPY", False):
        pytest.skip("KDEpy not installed (declared dep; needed for the ISJ stage)")
    n_sigma = T.ALGORITHM["n_sigma"]
    h_isj, m, diag = msda.compute_m_isj(_three_clusters(2), n_sigma=n_sigma)
    assert h_isj is not None and h_isj > 0
    assert np.isclose(m, np.exp(n_sigma * h_isj))
    assert diag["n_sigma"] == n_sigma


def test_isj_requires_min_three_points(msda):
    if not getattr(msda, "HAS_KDEPY", False):
        pytest.skip("KDEpy not installed")
    _, m, diag = msda.compute_m_isj(np.array([1.0, 2.0]), n_sigma=T.ALGORITHM["n_sigma"])
    assert m is None and diag["method"] == "failed"


# --------------------------------------------------------------------------- #
# 4. OC-UPGMA = cosine distance + average (UPGMA) linkage
# --------------------------------------------------------------------------- #
def test_upgma_recovers_known_structure():
    """Algorithm 2: cosine pdist + average linkage, cut at K, recovers K groups."""
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.RandomState(3)
    n_groups, per, dim = 3, 10, 8
    centroids = np.vstack([rng.normal(np.eye(dim)[g] * 5, 0.01, (per, dim)) for g in range(n_groups)])
    truth = np.repeat(range(n_groups), per)

    Z = linkage(pdist(centroids, T.ALGORITHM["distance_metric"]), method=T.ALGORITHM["linkage"])
    labels = fcluster(Z, t=n_groups, criterion="maxclust")
    assert adjusted_rand_score(truth, labels) == 1.0


def test_shipped_oc_upgma_uses_average_linkage_and_cosine():
    """The shipped OC-UPGMA evaluators must specify the manuscript metric + linkage + maxclust cut."""
    scripts = B.find("scripts/**/*oc_upgma*.py")
    assert scripts, "no OC-UPGMA evaluation scripts found"
    linkage_method = T.ALGORITHM["linkage"]
    distance = T.ALGORITHM["distance_metric"]
    checked = 0
    for p in scripts:
        src = p.read_text(encoding="utf-8", errors="ignore")
        if "linkage(" not in src:
            continue
        checked += 1
        assert f'method="{linkage_method}"' in src or f"method='{linkage_method}'" in src, f"{p.name}: not UPGMA"
        assert distance in src, f"{p.name}: {distance} distance not referenced"
        assert "fcluster(" in src and "maxclust" in src, f"{p.name}: no maxclust cut"
    assert checked >= 1, "no OC-UPGMA script actually calls linkage()"