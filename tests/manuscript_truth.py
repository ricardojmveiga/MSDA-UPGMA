"""
manuscript_truth.py - loads config/manuscript_truth.yaml as the frozen test ORACLE.

The canonical numbers live in the YAML (its comments name the tables), NOT as
inline literals here or in the tests. This module just exposes them as named constants so
tests reference names (and compute derived quantities), never magic numbers.

Separate from config/experiment.yaml (the RUN config): test_config.py asserts the two
agree, so the run config cannot drift from the paper. Requires PyYAML.
"""
from pathlib import Path

import yaml


def _find_oracle_yaml() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "config" / "manuscript_truth.yaml"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"config/manuscript_truth.yaml not found above {here}")


_Y = yaml.safe_load(_find_oracle_yaml().read_text(encoding="utf-8"))

LEVELS_BY_DATASET = {k: tuple(v) for k, v in _Y["levels"].items()}
DEFAULT_DATASET = _Y["default_dataset"]
LEVELS = LEVELS_BY_DATASET[DEFAULT_DATASET]   # Fishes ranks (the in-bundle reproduction set)
DATASET = _Y["dataset"]
BACKBONE = _Y["backbone"]
ORACLE_K = _Y["oracle_K"]
TABLE_II = _Y["table_2"]
ALGORITHM = _Y["algorithm"]
AUTOK_CANONICAL = _Y["autok_canonical"]
OPERATING_CRITERION_1 = _Y["operating_criterion_1"]
CONJECTURE_1 = _Y["conjecture_1"]
RECURSIVE = _Y["recursive"]
TOL = _Y["tolerances"]