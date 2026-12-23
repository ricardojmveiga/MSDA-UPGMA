"""
test_portable.py - gates the additive portable device/path layer (device_utils, bundle_paths).

torch-dependent checks skip cleanly in a numpy-only env, matching the conftest discipline
(scipy/sklearn importorskip). bundle_paths checks need no heavy deps and always run.
"""
import pytest

import bundle_lib as B


# --------------------------------------------------------------------------- #
# bundle_paths: config-driven data root (no torch needed)
# --------------------------------------------------------------------------- #
def test_bundle_paths_env_resolves(monkeypatch, tmp_path):
    import bundle_paths
    monkeypatch.setenv("MSDA_DATA_ROOT", str(tmp_path))
    assert bundle_paths.data_root() == tmp_path
    assert bundle_paths.embeddings_dir() == tmp_path / "embeddings"
    assert bundle_paths.staircases_dir() == tmp_path / "staircases"


def test_bundle_paths_unset_raises_clearly(monkeypatch):
    import bundle_paths
    monkeypatch.delenv("MSDA_DATA_ROOT", raising=False)
    # force the 'local' profile (data_root: null) so the "nothing configured" case is
    # deterministic on any host - without this, a CUDA/XPU box auto-selects a profile
    # whose data_root is set and would not raise.
    monkeypatch.setenv("MSDA_INFRA", "local")
    # only meaningful if no real paths.local.* config is present in the bundle
    spd = B.scripts_python_dir()
    if any((spd / n).exists() for n in ("paths.local.yaml", "paths.local.yml", "paths.local.json")):
        pytest.skip("a local paths.local.* config is present")
    with pytest.raises(RuntimeError):
        bundle_paths.data_root()


def test_paths_example_shipped_and_real_config_gitignored():
    spd = B.scripts_python_dir()
    assert (spd / "paths.local.yaml.example").exists(), "example config must ship"
    # the real (machine-specific) config must NOT be committed
    assert not any((spd / n).exists() for n in ("paths.local.yaml", "paths.local.yml", "paths.local.json")), \
        "paths.local.* is machine-specific and must stay gitignored"


# --------------------------------------------------------------------------- #
# device_utils: device policy (needs torch -> skip in numpy-only env)
# --------------------------------------------------------------------------- #
def test_get_device_never_raises_and_prefer_honored():
    pytest.importorskip("torch")
    import torch
    import device_utils
    d = device_utils.get_device()                       # must not raise on CPU-only host
    assert isinstance(d, torch.device)
    assert device_utils.get_device(prefer="cpu").type == "cpu"


def test_autocast_dtype_portable():
    pytest.importorskip("torch")
    import torch
    import device_utils
    assert device_utils.autocast_dtype(torch.device("cpu")) == torch.float32
    assert device_utils.autocast_dtype(torch.device("cuda")) == torch.bfloat16   # bf16 on CUDA/XPU
    assert device_utils.autocast_dtype(torch.device("xpu")) == torch.bfloat16
    assert device_utils.autocast_dtype(torch.device("mps")) == torch.float16      # fp16 on Apple MPS


def test_maybe_ipex_is_noop_without_ipex():
    pytest.importorskip("torch")
    import torch
    import device_utils
    if device_utils.has_ipex():
        pytest.skip("IPEX installed; the no-op branch is not exercised here")
    sentinel = object()
    assert device_utils.maybe_ipex_optimize(sentinel, torch.device("cpu")) is sentinel


def test_synchronize_empty_cache_cpu_noop():
    pytest.importorskip("torch")
    import torch
    import device_utils
    # must be safe no-ops on CPU (no exception)
    device_utils.synchronize(torch.device("cpu"))
    device_utils.empty_cache(torch.device("cpu"))


def test_device_report_has_expected_keys():
    pytest.importorskip("torch")
    import torch
    import device_utils
    rep = device_utils.device_report(torch.device("cpu"))
    assert {"device", "type", "name", "torch", "has_ipex"} <= set(rep)
    assert rep["type"] == "cpu"