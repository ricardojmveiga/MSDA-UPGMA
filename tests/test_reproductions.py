"""
test_reproductions.py - bundle artifacts reproduce the numbers reported in the paper.

All expected values + tolerances come from manuscript_truth (config/manuscript_truth.yaml);
no inline magic numbers. Level keys are driven by T.LEVELS.
"""
from statistics import mean

import pytest

import bundle_lib as B
import manuscript_truth as T

LV = T.LEVELS   # (order, family, genus, species)


# --------------------------------------------------------------------------- #
# Tab. 2 - MSDA-UPGMA* (oracle K), 5-seed mean over the K_micro=5000 files
# --------------------------------------------------------------------------- #
def _mean_metric(k5000, level, metric):
    return mean(d["oracle_evaluation"][level][metric] for d in k5000)


@pytest.mark.parametrize("level", LV)
def test_table2_nmi_reproduces(k5000, level):
    got = _mean_metric(k5000, level, "nmi")
    want = T.TABLE_II["MSDA_UPGMA_oracle"]["NMI"][level]
    assert abs(got - want) <= T.TOL["nmi"], f"{level} NMI: bundle {got:.4f} vs manuscript {want}"


@pytest.mark.parametrize("level", LV)
def test_table2_ari_reproduces(k5000, level):
    got = _mean_metric(k5000, level, "ari")
    want = T.TABLE_II["MSDA_UPGMA_oracle"]["ARI"][level]
    assert abs(got - want) <= T.TOL["ari"], f"{level} ARI: bundle {got:.4f} vs manuscript {want}"


@pytest.mark.parametrize("level", LV)
def test_oracle_K_matches(k5000, level):
    want = T.ORACLE_K[level]
    for d in k5000:
        ev = d["oracle_evaluation"][level]
        assert ev["K"] == want
        assert ev["n_unique_true"] == want


def test_k5000_config_is_canonical(k5000):
    seeds = set()
    for d in k5000:
        c = d["config"]
        assert c["k_micro"] == T.ALGORITHM["k_micro_fishes"]
        assert c["model"] == T.BACKBONE["model_tag"] and c["feature"] == T.BACKBONE["feature"]
        assert c["linkage_method"] == T.ALGORITHM["linkage"]
        seeds.add(c["seed"])
    assert seeds == set(T.DATASET["seeds"])


def test_nmi_equals_v_measure(k5000):
    for d in k5000:
        for lv in LV:
            ev = d["oracle_evaluation"][lv]
            assert abs(ev["nmi"] - ev["v_measure"]) < 1e-9   # float-equality epsilon


# --------------------------------------------------------------------------- #
# J4 - ceiling-break (falsification) portfolio: ALL fail
# --------------------------------------------------------------------------- #
def test_j4_falsification_portfolio_all_fail():
    d = B.load_json("results/**/J4_falsification_table.json")
    recs = d["records"]
    assert recs
    assert all(r["verdict"] == "FAIL" for r in recs), "a falsification mechanism did not FAIL"
    deltas = [r["measured_delta_nmi"] for r in recs if r["measured_delta_nmi"] is not None]
    assert deltas and all(x <= 0.0 for x in deltas)


def test_recursive_msda_fails_gate():
    r = B.load_json("results/**/Ensemble_Fishes_session/**/recursive_msda_fish_oracle_aggregate_v1.json")
    R = T.RECURSIVE
    assert r["n_images"] == T.DATASET["n_images_fishes"]
    assert r["oracle_K_species"] == T.ORACLE_K["species"]
    assert r["K_hat_total"] == R["k_hat_total"]      # outside its gate -> FAIL
    assert r["verdict"] == "FAIL"
    assert abs(r["metrics"]["NMI"] - R["nmi"]) <= T.TOL["recursive_nmi"]


# --------------------------------------------------------------------------- #
# J1 - whitening ablation: whitening HURTS (no rescue)
# --------------------------------------------------------------------------- #
def test_j1_whitening_does_not_help():
    j = B.load_json("results/**/J1_whitening_ablation.json")
    fb = j["fish"]["dinov3_7b"]
    raw_sp = mean(s["metrics"]["species"]["nmi"] for s in fb["raw"])
    wht_sp = mean(s["metrics"]["species"]["nmi"] for s in fb["whitened"])
    raw_fa = mean(s["metrics"]["family"]["nmi"] for s in fb["raw"])
    wht_fa = mean(s["metrics"]["family"]["nmi"] for s in fb["whitened"])
    # raw species NMI corroborates Tab. 2 species
    assert abs(raw_sp - T.TABLE_II["MSDA_UPGMA_oracle"]["NMI"]["species"]) <= T.TOL["nmi_repro"]
    assert raw_sp > wht_sp and raw_fa > wht_fa     # whitening degrades both

