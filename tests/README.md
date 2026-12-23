# Regression tests

The tests check that the result files in this repository reproduce the values reported in the paper, and that the shipped OC-UPGMA and MSDA code matches the specification in the paper. They need only the files in this repository, not the embeddings.

## How to run

From the repository root:

```bash
python -m pip install numpy scipy scikit-learn pandas pyyaml pytest
python -m pytest -q
```

Alternatives: `bash tests/run_tests.sh` (current Python), `python tests/run_tests.py --setup` (creates a local virtual environment first), or `bash tests/run_on_mac.sh` on macOS. Tests that need `KDEpy` (ISJ bandwidth) or `torch` (device layer) are skipped when the package is missing.

## What is tested

| File | Scope |
|---|---|
| `test_algorithm.py` | MSDA constants and primitives (elbow level count, ISJ window `m = exp(n_sigma * h_ISJ)`); OC-UPGMA uses cosine distance, average linkage and a `maxclust` cut, and recovers a known structure on synthetic data. |
| `test_reproductions.py` | Tab. 2, MSDA-UPGMA with oracle K: NMI and ARI as the 5-seed mean of the K_micro = 5,000 files; oracle K per level; run configuration; ceiling-break portfolio (every record fails, measured ΔNMI ≤ 0); recursive-MSDA control; whitening ablation. |
| `test_integrity.py` | Taxonomy counts (2,540 species, 982 genera, 252 / 255 families, 68 / 62 orders); phylogenetic distance matrix shape and symmetry; presence of the reproduction files; each shared library sits in the same folder as the scripts that import it. |
| `test_config.py` | `config/experiment.yaml` agrees with `config/manuscript_truth.yaml`; path profiles resolve. |
| `test_portable.py` | Portable path and device layer (`bundle_paths.py`, `device_utils.py`). |

`manuscript_truth.py` loads `config/manuscript_truth.yaml`, which holds the reference values. A mismatch between a result file and that file is a finding: do not edit a value to make a test pass.
