"""
test_config.py - the YAML config layer loads and AGREES with the values reported in the paper.

Cross-checks config/experiment.yaml against config/manuscript_truth.yaml (via manuscript_truth)
so the run config and the paper's reported values cannot drift. No inline magic numbers - both
sides are referenced by name. PyYAML-gated.
"""
import pytest

import manuscript_truth as T

yaml = pytest.importorskip("yaml")   # PyYAML required for the config layer
import msda_config  # noqa: E402


def test_experiment_loads():
    exp = msda_config.experiment()
    assert {"seed", "seeds", "backbone", "msda", "datasets", "default_dataset"} <= set(exp)
    assert exp["default_dataset"] in exp["datasets"]


def test_experiment_matches_manuscript_truth():
    exp = msda_config.experiment()
    # shared run params
    assert exp["seed"] == T.DATASET["seed_canonical"]
    assert tuple(exp["seeds"]) == tuple(T.DATASET["seeds"])
    assert exp["backbone"]["embedding_dim"] == T.BACKBONE["embedding_dim"]
    assert exp["backbone"]["input_resolution"] == T.BACKBONE["input_resolution"]
    assert exp["backbone"]["feature"] == T.BACKBONE["feature"]
    m = exp["msda"]
    assert m["distance"] == T.ALGORITHM["distance_metric"]
    assert m["linkage"] == T.ALGORITHM["linkage"]
    assert m["n_sigma"] == T.ALGORITHM["n_sigma"]
    assert tuple(m["smoothing_scales"]) == tuple(T.ALGORITHM["smoothing_scales"])
    assert m["L_star"] == T.ALGORITHM["L_star"]
    # Fishes dataset block
    fish = exp["datasets"]["fishes"]
    assert fish["oracle_K"] == T.ORACLE_K
    assert tuple(fish["levels"]) == T.LEVELS
    assert fish["k_micro"] == T.ALGORITHM["k_micro_fishes"]
    assert fish["erank"] == T.DATASET["erank_fishes"]


def test_paths_profiles_present():
    profs = msda_config.paths()["profiles"]
    assert {"cresco8", "workstation_3090", "local"} <= set(profs)
    assert profs["cresco8"]["device"] == "xpu"
    assert profs["workstation_3090"]["device"] == "cuda"
    assert profs["cresco8"]["data_root"].startswith("<CRESCO8_ROOT>")
    assert profs["workstation_3090"]["data_root"].startswith("<DATA_ROOT>")
    assert profs["local"]["data_root"] is None


def test_profile_resolution_and_env_override(monkeypatch):
    monkeypatch.setenv("MSDA_INFRA", "cresco8")
    assert msda_config.active_profile_name() == "cresco8"
    assert msda_config.profile()["name"] == "cresco8"
    monkeypatch.setenv("MSDA_INFRA", "does-not-exist")
    assert msda_config.profile()["name"] == "local"        # unknown profile -> local


def test_config_dir_found():
    d = msda_config.config_dir()
    assert (d / "experiment.yaml").exists() and (d / "paths.yaml").exists()