"""
test_integrity.py - bundle structure, data shapes, the reorg invariant, known issues.

Domain values come from manuscript_truth (config/manuscript_truth.yaml) or are computed
(e.g. the distance-matrix shape from n_species) - no inline magic numbers.

test_shared_libs_colocated_with_importers is the REGRESSION GATE for any scripts/ reorg:
the shared libraries import siblings via sys.path.insert(0, Path(__file__).parent), so each
must stay in the same directory as every file that imports it (HPC-only /afs-anchored
importers are layout-independent and exempt).
"""
import importlib

import pytest

import bundle_lib as B
import manuscript_truth as T


# --------------------------------------------------------------------------- #
# Taxonomy ground-truth counts (dual-taxonomy CSV)
# --------------------------------------------------------------------------- #
def _nunique(rows, col):
    return len({r[col] for r in rows})


def test_taxonomy_unique_counts(taxonomy_rows):
    D = T.DATASET
    assert _nunique(taxonomy_rows, "Species") == D["n_species"]
    assert _nunique(taxonomy_rows, "Genus") == D["n_genera"]
    assert _nunique(taxonomy_rows, "Family_Updated") == D["n_families"]
    assert _nunique(taxonomy_rows, "Family_Original") == D["n_families_premerge"]
    assert _nunique(taxonomy_rows, "Order_BetancurR2017") == D["n_orders_betancur"]
    assert _nunique(taxonomy_rows, "Order_ECoF2026") == D["n_orders_ecof"]
    assert len(taxonomy_rows) == D["n_species"]


def test_species_order_list_length():
    import json
    names = json.loads(B.find_one("metadata/complete_species_order_2540.json").read_text(encoding="utf-8"))
    n = T.DATASET["n_species"]
    assert len(names) == n and len(set(names)) == n


# --------------------------------------------------------------------------- #
# Cached distance matrix (phylogenetic - VPD/coherence metrics, NOT the MSDA input)
# --------------------------------------------------------------------------- #
def test_distance_matrix_shape_and_symmetry():
    np = pytest.importorskip("numpy")
    M = np.load(B.find_one("metadata/complete_distance_matrix_2540.npy"))
    n = T.DATASET["n_species"]
    assert M.shape == (n, n)               # shape computed from n_species, not hardcoded
    assert M.dtype == np.float32
    assert np.allclose(np.diag(M), 0.0)
    assert np.allclose(M, M.T)
    assert not np.isnan(M).any() and not np.isinf(M).any()


# --------------------------------------------------------------------------- #
# Canonical reproduction artifacts are present
# --------------------------------------------------------------------------- #
def test_canonical_files_present():
    assert len(B.k5000_result_files()) == len(T.DATASET["seeds"])
    assert B.find("results/**/J4_falsification_table.json")
    assert B.find("results/**/J1_whitening_ablation.json")
    assert B.find("scripts/**/msda_v10_canonical.py")


def test_canonical_module_has_pipeline_functions(msda):
    for fn in ("discover_L_elbow", "compute_m_isj", "run_msda_v10"):
        assert callable(getattr(msda, fn, None)), f"missing {fn}"


# --------------------------------------------------------------------------- #
# REORG INVARIANT: each shared library co-located with all of its importers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("lib", B.SHARED_LIBS)
def test_shared_libs_colocated_with_importers(lib):
    libfiles = B.find(f"scripts/**/{lib}.py")
    if not libfiles:
        pytest.skip(f"{lib}.py not present in this bundle")
    libdirs = {p.parent for p in libfiles}
    assert len(libdirs) == 1, f"{lib}: multiple live copies in {libdirs}"
    libdir = libdirs.pop()

    broken, hpc_only = [], []
    for imp in B.importers_of(lib):
        if imp.parent == libdir:
            continue
        src = imp.read_text(encoding="utf-8", errors="ignore")
        if ("/afs/" in src or "<CRESCO8_ROOT>" in src) and "sys.path" in src:
            hpc_only.append(str(imp.relative_to(B.BUNDLE)))   # absolute HPC anchor, layout-independent
        else:
            broken.append(str(imp.relative_to(B.BUNDLE)))
    if hpc_only:
        print(f"\n[info] {lib}: {len(hpc_only)} HPC-only (/afs-anchored) cross-dir importer(s): {hpc_only}")
    assert not broken, (
        f"{lib} lives in {libdir.relative_to(B.BUNDLE)} but these relative-import importers are "
        f"elsewhere (sibling sys.path import will break): {broken}"
    )


# --------------------------------------------------------------------------- #
# Formerly-xfail issues, now resolved
# --------------------------------------------------------------------------- #
def test_data_driven_import_is_side_effect_free():
    """msda_v10_data_driven must import off-cluster without crashing - the /afs OUTPUT_DIR
    makedirs is now guarded (was a KNOWN DEFECT, fixed). Regression for the import-time crash."""
    pytest.importorskip("scipy")     # the module imports scipy.ndimage
    pytest.importorskip("sklearn")   # and sklearn.cluster.KMeans
    mod = importlib.import_module("msda_v10_data_driven")
    assert mod.N_SIGMA == T.ALGORITHM["n_sigma"]
    assert mod.RANKME_SPECIES == T.DATASET["erank_fishes"]
