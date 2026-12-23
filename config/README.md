# `config/` - YAML configuration for the portable reuse path

These files centralise the paths and constants that the frozen as-ran scripts hardcode, so
**new/portable code reads configuration instead of hardcoding it**. The frozen CRESCO8 and
RTX-3090 scripts are the provenance record; editing these YAMLs does not change them and only
configures the portable layer (`scripts/python/msda_config.py`, `bundle_paths.py`,
`run_pipeline_portable.py`).

Requires **PyYAML** (in `requirements.txt`). The test suite skips the config checks if PyYAML
is absent.

## Files

| File | What it holds |
|---|---|
| `experiment.yaml` | **RUN config**: seeds, backbone (DINOv3-7B, 4096-d, 512px), the dataset-INDEPENDENT MSDA/OC-UPGMA hyper-parameters (cosine, average linkage, `n_sigma=5`, `Σ`, `L*=3`), and a **per-dataset** `datasets:` map. Taxonomic ranks are **not** fixed: `fishes` has 4 ranks (order…species, oracle K `68/252/982/2540`, `k_micro=5000`). |
| `manuscript_truth.yaml` | **Test ORACLE**: every canonical number from the paper (Tab. 2 NMI/ARI, oracle K, algorithm spec, auto-K, recursive control, dataset constants, tolerances), with the table named in the comments. Loaded by `tests/manuscript_truth.py`; `tests/test_config.py` asserts `experiment.yaml` **agrees** with it, so the run config cannot drift from the paper. |
| `paths.yaml` | Per-infrastructure **profiles** (`cresco8` → Intel XPU + `<CRESCO8_ROOT>`; `workstation_3090` → CUDA + `<DATA_ROOT>`; `local` → set `$MSDA_DATA_ROOT`). Documents the as-ran roots in one place, written as placeholders. |

> **No magic numbers.** Domain constants live in these YAMLs (or are computed in code); tests and
> the portable runner reference them by name. `experiment.yaml` (what to run) and
> `manuscript_truth.yaml` (what the paper reported) are kept separate and cross-checked.

## How paths resolve (`bundle_paths.data_root()`)

1. `$MSDA_DATA_ROOT` (highest priority)
2. `scripts/python/paths.local.yaml` (gitignored machine override; copy `paths.local.yaml.example`)
3. the **active profile** in `paths.yaml` (`$MSDA_INFRA`, else the `active:` field, else auto-detect
   by device: `xpu→cresco8`, `cuda→workstation_3090`, `cpu→local`)
4. otherwise a clear "not configured" error

## Usage

```bash
# pick an infrastructure profile explicitly …
export MSDA_INFRA=workstation_3090
# … or just point at your data (overrides any profile):
export MSDA_DATA_ROOT=/path/to/your/MSDA_data

python3 scripts/python/run_pipeline_portable.py     # device + config auto-resolved
```

```python
import msda_config
exp  = msda_config.experiment()      # dict of canonical constants
prof = msda_config.profile()         # active {name, device, data_root, subdirs}
K    = exp["oracle_K"]["genus"]      # 982 - read from config, never hardcoded
```