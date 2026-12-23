#!/usr/bin/env python3
"""
COMPLETE DINOv3 Feature Extraction Pipeline v2.5 (CHECKPOINT + TDP AUTOTUNE)

Extracts 4+1 complementary representations per image:
1. CLS token - global semantic features
2. Gram768 - patch-space texture (768D projection)
3. Gram2048 - patch-space texture (2048D projection)
4. Mean Pooled - deterministic patch aggregation (DINOv3 paper recommendation)
5. Spatial Pyramid Pooling (optional) - region-aware features (grid_size² × embed_dim)

v2.5 NEW FEATURES:
1. Periodic intra-shard checkpointing (save every N batches to .checkpoint.npz)
2. SIGUSR1/SIGTERM signal handling for graceful shutdown before SLURM wall time
3. Resume from checkpoint on restart (skips already-processed images)
4. Exit code 42 = "checkpointed successfully, needs resume" (not a failure)
5. --checkpoint-interval CLI arg (default: 50 batches, 0=disabled)
6. Atomic checkpoint writes via tmp file + rename

v2.4 FEATURES:
1. TDP-based dynamic batch sizing via xpu-smi power monitoring
2. Binary search warmup to find optimal batch size for target TDP (default: 90% = 540W)
3. Config options: target_tdp_pct, tdp_autotune_warmup_batches, max_tdp_watts
4. Falls back to memory-based autotune if xpu-smi unavailable

v2.3 FIXES:
1. Projection matrices cached per-process (was re-created every microbatch call - major perf fix)
2. Preflight autotune now probes the full projection path (was missing peak memory)
3. Runtime OOM guard wraps main extraction loop (graceful degradation)
4. merge_shard_dirs() auto-discovers extra features (SPP merge was broken)
5. Metadata only written by rank 0 (was overwritten by all ranks in shard mode)
6. NaN/Inf guard after forward pass (fail-fast on 7B/HPLUS numerical issues)
7. Token count mismatch is now a hard error (was silent warning)
8. SPP grid divisibility assertion added
9. Telemetry sampled every 10 batches (was every 100)
10. Projection matrix hash stored in metadata for reproducibility verification
11. Preprocessing provenance (resize_backend, resample, normalization) in metadata
12. PIL-resize determinism probe (rank 0 only, once per run)

v2.2 FIXES:
1. Removed non-reproducible AttentionPooling class (had random init without seed)
2. Replaced with deterministic mean pooling: patch_tokens.mean(dim=1)
3. All features are now 100% reproducible across GPUs and runs

CRITICAL: Uses CORRECT Gram formula from DINOv3 paper (Oquab et al., 2025):
    G = X · X^T  where X is L2-normalized patch features (P × d)
    Result: (num_patches × num_patches) = (1024 × 1024)

Previous INCORRECT version used:
    G = X^T · X  which gives (embed_dim × embed_dim) - WRONG!

Reference: https://arxiv.org/abs/2508.10104 (Equation 2)

PyTorch 2.9: Native XPU support (no IPEX needed)
Reference: https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html

Author: Ricardo Veiga (ENEA/CRESCO8)
"""

import os
import sys
import json
import argparse
import hashlib
import math
import time
import random
import signal
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import traceback

# =============================================================================
# v2.5: Checkpoint Management (SIGUSR1/SIGTERM graceful shutdown)
# =============================================================================

# Global flag set by signal handler - checked at end of each batch
_CHECKPOINT_REQUESTED = False
_CHECKPOINT_RANK = 0  # Set at runtime for logging


def _checkpoint_signal_handler(signum, frame):
    """Handle SIGUSR1 (SLURM pre-wall-time warning) and SIGTERM."""
    global _CHECKPOINT_REQUESTED
    sig_name = {signal.SIGUSR1: 'SIGUSR1', signal.SIGTERM: 'SIGTERM'}.get(signum, f'SIG{signum}')
    print(f"\n[Rank {_CHECKPOINT_RANK}] Received {sig_name} — will checkpoint at end of current batch",
          flush=True)
    _CHECKPOINT_REQUESTED = True


def save_checkpoint(save_dir, all_cls, all_gram768, all_gram2048, all_mean_pooled,
                    all_spp, all_paths, batch_idx, spp_enabled, rank=0):
    """Save accumulated extraction results to checkpoint file (atomic write)."""
    save_dir = Path(save_dir)
    ckpt_path = save_dir / '.checkpoint.npz'
    tmp_path = save_dir / '.checkpoint.tmp.npz'
    paths_path = save_dir / '.checkpoint_paths.json'
    paths_tmp = save_dir / '.checkpoint_paths.tmp.json'

    t0 = time.time()
    arrays = {
        'batch_idx': np.array([batch_idx], dtype=np.int64),
    }
    if all_cls:
        arrays['cls'] = np.concatenate(all_cls, axis=0)
    if all_gram768:
        arrays['gram768'] = np.concatenate(all_gram768, axis=0)
    if all_gram2048:
        arrays['gram2048'] = np.concatenate(all_gram2048, axis=0)
    if all_mean_pooled:
        arrays['mean_pooled'] = np.concatenate(all_mean_pooled, axis=0)
    if spp_enabled and all_spp:
        arrays['spp'] = np.concatenate(all_spp, axis=0)

    np.savez(tmp_path, **arrays)

    with open(paths_tmp, 'w') as f:
        json.dump(all_paths, f)

    # Atomic rename (prevents corrupted checkpoint on crash during write)
    tmp_path.rename(ckpt_path)
    paths_tmp.rename(paths_path)

    elapsed = time.time() - t0
    n_images = len(all_paths)
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)
    print(f"[Rank {rank}] Checkpoint saved: {n_images} images, batch {batch_idx}, "
          f"{size_mb:.1f}MB in {elapsed:.1f}s", flush=True)


def load_checkpoint(save_dir, rank=0):
    """Load checkpoint if it exists. Returns (arrays_dict, paths_list, last_batch_idx) or None."""
    save_dir = Path(save_dir)
    ckpt_path = save_dir / '.checkpoint.npz'
    paths_path = save_dir / '.checkpoint_paths.json'

    if not ckpt_path.exists() or not paths_path.exists():
        return None

    t0 = time.time()
    data = dict(np.load(ckpt_path))
    with open(paths_path) as f:
        paths = json.load(f)

    last_batch_idx = int(data['batch_idx'][0])
    elapsed = time.time() - t0
    print(f"[Rank {rank}] Checkpoint loaded: {len(paths)} images, batch {last_batch_idx}, "
          f"{elapsed:.1f}s", flush=True)

    return data, paths, last_batch_idx


def cleanup_checkpoint(save_dir):
    """Remove checkpoint files after successful extraction."""
    save_dir = Path(save_dir)
    for f in [save_dir / '.checkpoint.npz', save_dir / '.checkpoint_paths.json']:
        if f.exists():
            f.unlink()


# =============================================================================
# XPU Autotune Helpers (Preflight + Runtime Fallback)
# =============================================================================

def _xpu_cleanup(device: torch.device):
    """Best-effort XPU memory cleanup."""
    try:
        if device.type == "xpu":
            torch.xpu.synchronize(device)
            torch.xpu.empty_cache()
    except Exception:
        pass


def _xpu_mem_stats(device: torch.device) -> dict:
    """Returns memory stats if available on XPU."""
    stats = {}
    if device.type != "xpu":
        return stats
    try:
        stats["allocated_gb"] = float(torch.xpu.memory_allocated(device)) / (1024**3)
    except Exception:
        pass
    try:
        stats["reserved_gb"] = float(torch.xpu.memory_reserved(device)) / (1024**3)
    except Exception:
        pass
    try:
        stats["max_allocated_gb"] = float(torch.xpu.max_memory_allocated(device)) / (1024**3)
    except Exception:
        pass
    try:
        stats["max_reserved_gb"] = float(torch.xpu.max_memory_reserved(device)) / (1024**3)
    except Exception:
        pass
    return stats


# =============================================================================
# Inline XPU Telemetry Monitor
# =============================================================================

import subprocess
from dataclasses import dataclass, asdict

@dataclass
class XpuSample:
    """Single telemetry sample from XPU."""
    ts: float
    host: str
    rank: int
    local_dev: int
    power_w: float
    freq_mhz: float
    mem_util_pct: float
    mem_used_mib: float
    torch_alloc_gb: float
    torch_reserved_gb: float
    torch_max_alloc_gb: float
    torch_max_reserved_gb: float


class InlineXpuMonitor:
    """
    Inline sampler for Intel xpu-smi + torch.xpu allocator stats.
    Writes JSONL (one record per sample) - lightweight, ~30s interval.
    """
    def __init__(self, out_jsonl: str, rank: int, local_dev: int, interval_s: int = 30):
        self.out_jsonl = out_jsonl
        self.rank = rank
        self.local_dev = local_dev
        self.interval_s = interval_s
        self._last = 0.0
        self.host = os.uname().nodename
        self._enabled = True
        self._smi_warned = False

        # Ensure directory exists
        try:
            os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
        except Exception:
            self._enabled = False

    def _xpu_smi_dump_one(self) -> tuple:
        """Query xpu-smi for power, freq, mem util, mem used."""
        if not self._enabled:
            return (None, None, None, None)
        cmd = ["xpu-smi", "dump", "-d", str(self.local_dev), "-m", "1,2,5,18", "-i", "1", "-n", "1"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if p.returncode != 0 or not p.stdout:
                if not self._smi_warned and p.stderr:
                    print(f"[TELEMETRY][rank {self.rank}] xpu-smi stderr: {p.stderr.strip()[:200]}")
                    self._smi_warned = True
                return (None, None, None, None)

            lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
            data = None
            for ln in reversed(lines):
                if ln.startswith("Timestamp") or ln.startswith("Error") or ln.startswith("+"):
                    continue
                if "," in ln:
                    parts = ln.split(",")
                    if len(parts) >= 2 and parts[1].strip().isdigit():
                        data = ln
                        break
            if not data:
                return (None, None, None, None)

            parts = [x.strip() for x in data.split(",")]
            power = float(parts[2]) if len(parts) > 2 and parts[2] != "N/A" else None
            freq = float(parts[3]) if len(parts) > 3 and parts[3] != "N/A" else None
            memu = float(parts[4]) if len(parts) > 4 and parts[4] != "N/A" else None
            mem = float(parts[5]) if len(parts) > 5 and parts[5] != "N/A" else None
            return (power, freq, memu, mem)
        except Exception:
            return (None, None, None, None)

    def _torch_xpu_stats(self) -> tuple:
        """Get torch.xpu memory stats (device-specific)."""
        try:
            if not hasattr(torch, "xpu") or not torch.xpu.is_available():
                return (None, None, None, None)
            dev = torch.device(f"xpu:{self.local_dev}")
            alloc = torch.xpu.memory_allocated(dev) / (1024**3)
            resv = torch.xpu.memory_reserved(dev) / (1024**3)
            maxa = torch.xpu.max_memory_allocated(dev) / (1024**3)
            maxr = torch.xpu.max_memory_reserved(dev) / (1024**3)
            return (alloc, resv, maxa, maxr)
        except Exception:
            return (None, None, None, None)

    def maybe_sample(self, force: bool = False):
        """Sample if interval elapsed (or force=True). Thread-safe append to JSONL."""
        if not self._enabled:
            return
        now = time.time()
        if (not force) and (now - self._last < self.interval_s):
            return
        self._last = now

        power, freq, memu, mem = self._xpu_smi_dump_one()
        alloc, resv, maxa, maxr = self._torch_xpu_stats()

        rec = XpuSample(
            ts=now, host=self.host, rank=self.rank, local_dev=self.local_dev,
            power_w=power, freq_mhz=freq, mem_util_pct=memu, mem_used_mib=mem,
            torch_alloc_gb=alloc, torch_reserved_gb=resv,
            torch_max_alloc_gb=maxa, torch_max_reserved_gb=maxr,
        )

        try:
            with open(self.out_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec)) + "\n")
        except Exception:
            pass


def summarize_telemetry(output_dir: str, out_json: str):
    """Aggregate all telemetry_rank*.jsonl into a single summary (rank 0 only)."""
    import glob
    files = sorted(glob.glob(os.path.join(output_dir, "telemetry_rank*.jsonl")))
    if not files:
        return

    agg = {"per_rank": {}, "notes": "Power/Freq/HBM via xpu-smi; alloc/reserved via torch.xpu"}

    for fp in files:
        try:
            rank = int(fp.split("rank")[-1].split(".")[0])
        except ValueError:
            continue
        samples = []
        try:
            with open(fp, "r", encoding="utf-8") as f:
                for ln in f:
                    try:
                        samples.append(json.loads(ln))
                    except Exception:
                        pass
        except Exception:
            continue
        if not samples:
            continue

        def avg(key):
            vals = [s[key] for s in samples if s.get(key) is not None]
            return round(sum(vals) / len(vals), 2) if vals else None

        def maxval(key):
            vals = [s[key] for s in samples if s.get(key) is not None]
            return round(max(vals), 2) if vals else None

        agg["per_rank"][rank] = {
            "n_samples": len(samples),
            "avg_power_w": avg("power_w"),
            "avg_freq_mhz": avg("freq_mhz"),
            "avg_mem_util_pct": avg("mem_util_pct"),
            "avg_mem_used_mib": avg("mem_used_mib"),
            "avg_torch_alloc_gb": avg("torch_alloc_gb"),
            "max_torch_alloc_gb": maxval("torch_max_alloc_gb"),
            "max_torch_reserved_gb": maxval("torch_max_reserved_gb"),
            "last": samples[-1] if samples else None,
        }

    # Classify run based on averages
    all_power = [v["avg_power_w"] for v in agg["per_rank"].values() if v.get("avg_power_w")]
    all_mem = [v["avg_mem_util_pct"] for v in agg["per_rank"].values() if v.get("avg_mem_util_pct")]
    avg_power = sum(all_power) / len(all_power) if all_power else None
    avg_mem = sum(all_mem) / len(all_mem) if all_mem else None

    if avg_power and avg_power >= 420:
        classification = "compute_bound"
    elif avg_mem and avg_mem >= 70 and avg_power and avg_power < 380:
        classification = "memory_bound"
    elif avg_power:
        classification = "balanced"
    else:
        classification = "unknown"

    agg["summary"] = {
        "total_ranks": len(agg["per_rank"]),
        "avg_power_w": round(avg_power, 1) if avg_power else None,
        "avg_mem_util_pct": round(avg_mem, 1) if avg_mem else None,
        "classification": classification,
    }

    try:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(agg, f, indent=2)
    except Exception:
        pass


# =============================================================================
# TDP-Based Dynamic Batch Sizing (v2.4)
# =============================================================================

def query_xpu_power(device_id: int, timeout: float = 10.0, debug: bool = False) -> Optional[float]:
    """Query current power consumption (Watts) from xpu-smi for a specific device.

    Args:
        device_id: XPU device index (0-3 in COMPOSITE mode)
        timeout: Timeout in seconds for xpu-smi command
        debug: If True, print debug info on failure

    Returns:
        Power in Watts, or None if unavailable
    """
    # Build environment with Level Zero paths explicitly set
    env = os.environ.copy()

    # Ensure Level Zero can find the GPU
    # ONEAPI_DEVICE_SELECTOR may restrict which device xpu-smi sees
    # Remove it temporarily for xpu-smi to see all devices
    xpu_smi_env = {k: v for k, v in env.items() if k != 'ONEAPI_DEVICE_SELECTOR'}

    cmd = ["xpu-smi", "dump", "-d", str(device_id), "-m", "1,2,5,18", "-i", "1", "-n", "1"]
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=xpu_smi_env,  # Use env without ONEAPI_DEVICE_SELECTOR
        )

        if debug and p.returncode != 0:
            print(f"[TDP-DEBUG] xpu-smi returncode={p.returncode}")
            if p.stderr:
                print(f"[TDP-DEBUG] stderr: {p.stderr[:200]}")

        if p.returncode != 0 or not p.stdout:
            return None

        lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
        for ln in reversed(lines):
            if ln.startswith("Timestamp") or ln.startswith("Error") or ln.startswith("+"):
                continue
            if "," in ln:
                parts = [x.strip() for x in ln.split(",")]
                if len(parts) >= 3 and parts[1].isdigit():
                    power_str = parts[2]
                    if power_str != "N/A":
                        return float(power_str)

        if debug:
            print(f"[TDP-DEBUG] xpu-smi output parsing failed. Lines: {lines[:5]}")
        return None
    except subprocess.TimeoutExpired:
        if debug:
            print(f"[TDP-DEBUG] xpu-smi timed out after {timeout}s")
        return None
    except Exception as e:
        if debug:
            print(f"[TDP-DEBUG] xpu-smi exception: {e}")
        return None


def measure_batch_power(
    model: torch.nn.Module,
    processor,
    device: torch.device,
    sample_paths: List[str],
    batch_size: int,
    resolution: int,
    num_warmup: int = 2,
    num_measure: int = 3,
    rank: int = 0,
    gram_dims: List[int] = None,
    gram_microbatch_size: int = 1,
    patch_size: int = 16,
    seed: int = 42,
) -> Optional[float]:
    """Run the FULL extraction pipeline and measure power consumption.

    Mirrors the actual extraction loop: forward pass → CLS extraction →
    Gram computation (in micro-batches) → mean pooling. This is critical
    because at high resolutions (768px), the Gram matrix computation
    (bmm on 2304×2304 + random projection through 2.6M-dim matrix)
    dominates GPU load, not the forward pass.

    Args:
        model: DINOv3 model
        processor: Image processor
        device: XPU device
        sample_paths: Paths to sample images for testing
        batch_size: Forward pass batch size to test
        resolution: Image resolution
        num_warmup: Number of warmup iterations (not measured)
        num_measure: Number of measurement iterations
        rank: Process rank (for logging)
        gram_dims: Gram descriptor target dimensions (e.g., [768, 2048]).
                   If empty or None, Gram computation is skipped.
        gram_microbatch_size: Micro-batch size for Gram computation
                              (matches config, typically 1-2 for 768px)
        patch_size: Model patch size (for computing grid)
        seed: Random seed for Gram projection reproducibility

    Returns:
        Average power in Watts during measurement, or None if failed
    """
    if len(sample_paths) < batch_size:
        return None

    local_dev = device.index if device.index is not None else 0
    if gram_dims is None:
        gram_dims = []

    # Load sample batch
    try:
        tensors = []
        for path in sample_paths[:batch_size]:
            img = Image.open(path).convert("RGB")
            tensors.append(processor(img))

        pixel_values = torch.stack(tensors).to(device)
    except Exception as e:
        if rank == 0:
            print(f"[TDP-AUTOTUNE] Failed to load sample batch: {e}")
        return None

    def _run_full_pipeline():
        """Run the full extraction pipeline matching the real extraction loop."""
        with torch.no_grad():
            with torch.amp.autocast(device_type='xpu', dtype=torch.bfloat16):
                outputs = model(pixel_values)
            hs = outputs.last_hidden_state.float()
            num_registers = getattr(model.config, 'num_register_tokens', 0)
            patch_tokens = hs[:, 1 + num_registers:, :]

            # CLS token
            _ = F.normalize(hs[:, 0, :], p=2, dim=1)

            # Gram computation in micro-batches (matching real pipeline)
            if gram_dims:
                effective_mb = min(gram_microbatch_size, patch_tokens.shape[0])
                for mb_start in range(0, patch_tokens.shape[0], effective_mb):
                    mb_end = min(mb_start + effective_mb, patch_tokens.shape[0])
                    patch_mb = patch_tokens[mb_start:mb_end]
                    for dim in gram_dims:
                        _ = compute_gram_descriptor_corrected(patch_mb, dim, random_seed=seed)

            # Mean pooling
            _ = F.normalize(patch_tokens.mean(dim=1), p=2, dim=1)

    # Warmup: run full pipeline to warm caches and build projection matrix
    try:
        for _ in range(num_warmup):
            _run_full_pipeline()
            torch.xpu.synchronize(device)
    except Exception as e:
        if rank == 0:
            print(f"[TDP-AUTOTUNE] Warmup failed at batch_size={batch_size}: {e}")
        return None

    # Measurement phase: sample power DURING computation, not after sync.
    # The GPU finishes fast; if we sync first, xpu-smi reads idle power.
    # Strategy: launch pipeline, immediately query power (GPU still working),
    # then sync. Repeat and average.
    power_readings = []
    try:
        for i in range(num_measure):
            # Launch pipeline (GPU starts working asynchronously)
            _run_full_pipeline()

            # Read power NOW while GPU is still executing kernels
            # (don't sync first - that waits for completion = idle power)
            power = query_xpu_power(local_dev)
            if power is not None:
                power_readings.append(power)

            # Now sync to ensure GPU is done before next iteration
            torch.xpu.synchronize(device)
            time.sleep(0.1)
    except Exception as e:
        if rank == 0:
            print(f"[TDP-AUTOTUNE] Measurement failed at batch_size={batch_size}: {e}")
        return None

    if not power_readings:
        return None

    return sum(power_readings) / len(power_readings)


def tdp_autotune_batch_size(
    *,
    model_name: str,
    model: torch.nn.Module,
    processor,
    device: torch.device,
    sample_paths: List[str],
    resolution: int,
    init_batch_size: int,
    min_batch_size: int = 1,
    max_batch_size: int = 64,
    target_tdp_pct: float = 0.90,
    max_tdp_watts: float = 600.0,
    max_iterations: int = 6,
    rank: int = 0,
    gram_dims: List[int] = None,
    gram_microbatch_size: int = 1,
    patch_size: int = 16,
    seed: int = 42,
) -> Tuple[int, dict]:
    """Binary search for optimal batch size to hit target TDP.

    Measures the FULL extraction pipeline (forward + Gram + pool) at each
    candidate batch size. The Gram computation is done in micro-batches
    matching the config, so the power reading is representative.

    Args:
        model_name: Model name for logging
        model: DINOv3 model
        processor: Image processor
        device: XPU device
        sample_paths: Paths to sample images for testing
        resolution: Image resolution
        init_batch_size: Initial batch size from config
        min_batch_size: Minimum allowed batch size
        max_batch_size: Maximum allowed batch size
        target_tdp_pct: Target TDP percentage (0.90 = 90%)
        max_tdp_watts: Maximum TDP in Watts (600W for Intel DC GPU Max 1550)
        max_iterations: Maximum binary search iterations
        rank: Process rank (for logging)
        gram_dims: Gram descriptor dimensions from config (e.g., [768, 2048])
        gram_microbatch_size: Gram micro-batch size from config
        patch_size: Model patch size from config
        seed: Random seed from config

    Returns:
        (optimal_batch_size, info_dict)
    """
    target_power = target_tdp_pct * max_tdp_watts  # e.g., 540W for 90% of 600W
    tolerance = 0.05 * max_tdp_watts  # 5% tolerance band (30W)

    info = {
        "model": model_name,
        "target_tdp_pct": target_tdp_pct,
        "target_power_w": target_power,
        "max_tdp_watts": max_tdp_watts,
        "init_batch_size": init_batch_size,
        "final_batch_size": init_batch_size,
        "iterations": [],
        "success": False,
        "fallback_reason": None,
    }

    if len(sample_paths) < min_batch_size:
        info["fallback_reason"] = "insufficient_samples"
        info["final_batch_size"] = init_batch_size
        if rank == 0:
            print(f"[TDP-AUTOTUNE][{model_name}] Insufficient samples, using config batch_size={init_batch_size}")
        return init_batch_size, info

    # Test xpu-smi availability
    xpu_device_id = device.index if device.index is not None else 0
    if rank == 0:
        print(f"[TDP-AUTOTUNE][{model_name}] Testing xpu-smi for device_id={xpu_device_id}")
    test_power = query_xpu_power(xpu_device_id, debug=True)  # Enable debug to diagnose failures
    if test_power is None:
        info["fallback_reason"] = "xpu_smi_unavailable"
        info["final_batch_size"] = init_batch_size
        if rank == 0:
            print(f"[TDP-AUTOTUNE][{model_name}] xpu-smi unavailable for device {xpu_device_id}, using config batch_size={init_batch_size}")
        return init_batch_size, info

    if rank == 0:
        print(f"[TDP-AUTOTUNE][{model_name}] Starting TDP autotune: target={target_power:.0f}W ({target_tdp_pct*100:.0f}% of {max_tdp_watts:.0f}W)")

    # Binary search for optimal batch size
    low = min_batch_size
    high = min(max_batch_size, len(sample_paths))
    best_bs = init_batch_size
    best_power = None
    best_diff = float('inf')

    for iteration in range(max_iterations):
        # Test current midpoint
        test_bs = (low + high) // 2
        if test_bs < min_batch_size:
            test_bs = min_batch_size

        if rank == 0:
            print(f"[TDP-AUTOTUNE][{model_name}] Iteration {iteration+1}: testing batch_size={test_bs} (range [{low}, {high}])")

        _xpu_cleanup(device)
        power = measure_batch_power(
            model=model,
            processor=processor,
            device=device,
            sample_paths=sample_paths,
            batch_size=test_bs,
            resolution=resolution,
            rank=rank,
            gram_dims=gram_dims,
            gram_microbatch_size=gram_microbatch_size,
            patch_size=patch_size,
            seed=seed,
        )

        iter_info = {
            "iteration": iteration + 1,
            "batch_size": test_bs,
            "power_w": power,
            "low": low,
            "high": high,
        }
        info["iterations"].append(iter_info)

        if power is None:
            # OOM or measurement failure - reduce high bound
            if rank == 0:
                print(f"[TDP-AUTOTUNE][{model_name}] batch_size={test_bs} failed (OOM?), reducing upper bound")
            high = test_bs - 1
            if high < low:
                break
            continue

        diff = abs(power - target_power)
        if rank == 0:
            print(f"[TDP-AUTOTUNE][{model_name}] batch_size={test_bs} -> {power:.1f}W (target: {target_power:.0f}W, diff: {diff:.1f}W)")

        # Track best result
        if diff < best_diff:
            best_diff = diff
            best_bs = test_bs
            best_power = power

        # Check if within tolerance
        if diff <= tolerance:
            info["success"] = True
            info["final_batch_size"] = test_bs
            info["final_power_w"] = power
            if rank == 0:
                print(f"[TDP-AUTOTUNE][{model_name}] SUCCESS: batch_size={test_bs} achieves {power:.1f}W (within {tolerance:.0f}W of target)")
            return test_bs, info

        # Binary search direction
        if power < target_power:
            # Under target - increase batch size
            low = test_bs + 1
        else:
            # Over target - decrease batch size
            high = test_bs - 1

        if low > high:
            break

    # Use best found result
    info["final_batch_size"] = best_bs
    info["final_power_w"] = best_power
    info["success"] = best_power is not None

    if rank == 0:
        if best_power:
            print(f"[TDP-AUTOTUNE][{model_name}] Best: batch_size={best_bs} -> {best_power:.1f}W (target: {target_power:.0f}W)")
        else:
            print(f"[TDP-AUTOTUNE][{model_name}] Using fallback batch_size={best_bs}")

    return best_bs, info


def _is_probable_oom(exc: BaseException) -> bool:
    """Detect probable OOM from exception message (XPU-aware)."""
    msg = str(exc).lower()

    # Typical OOM strings
    oom_markers = [
        "out of memory",
        "cannot allocate",
        "insufficient memory",
        "memory exhausted",
        "allocation failed",
        "not enough memory",
        "std::bad_alloc",
    ]

    # Level Zero / oneAPI-ish failure signatures that often mean OOM
    ze_markers = [
        "ze_result_error_out_of_device_memory",
        "ze_result_error_out_of_host_memory",
        "ze_result_error_unknown",
        "level zero",
        "ze_result",
        "sycl",
        "pi_error",
    ]

    # Sometimes kernels fail with generic "runtime error" but include alloc hints
    generic_alloc_markers = [
        "alloc",
        "malloc",
        "reserve",
        "new[]",
    ]

    if any(m in msg for m in oom_markers):
        return True
    if any(m in msg for m in ze_markers) and any(m in msg for m in generic_alloc_markers + oom_markers):
        return True

    return False


@torch.no_grad()
def _probe_one_step(
    *,
    model,
    processor,
    device: torch.device,
    paths: list,
    resolution: int,
    num_register_tokens: int,
    forward_bs: int,
    gram_mb: int,
    gram_dims: list,
    seed: int,
):
    """
    Executes a tiny forward + patch slicing + FULL gram descriptor path for a few images.
    v2.3: Now probes the actual projection path (peak memory), not just G = P @ P^T.
    Raises on failure.
    """
    bs = min(forward_bs, len(paths))
    imgs = []
    for p in paths[:bs]:
        im = Image.open(p).convert("RGB")
        imgs.append(im)

    # Use the same processor as main extraction
    pixel_values = torch.stack([processor(img) for img in imgs]).to(device)

    outputs = model(pixel_values=pixel_values)
    x = outputs.last_hidden_state  # (B, 1 + R + N, D)

    # Slice: discard CLS and register tokens
    patch_tokens = x[:, 1 + num_register_tokens:, :].float()
    patch_tokens = F.normalize(patch_tokens, dim=-1)

    # v2.3: Run the FULL gram descriptor computation including the random projection
    # This is the actual peak memory path (projection matrix can be massive at 768px)
    B, N, D = patch_tokens.shape
    m = min(gram_mb, B)
    for start in range(0, B, m):
        P = patch_tokens[start:start+m]
        for target_dim in gram_dims:
            _desc = compute_gram_descriptor_corrected(P, target_dim, random_seed=seed)
            # Force materialization
            _ = _desc[0, 0].item()

    return True


def preflight_autotune_batches(
    *,
    model_name: str,
    device: torch.device,
    model: torch.nn.Module,
    processor,
    sample_paths: list,
    resolution: int,
    num_register_tokens: int,
    init_forward_bs: int,
    init_gram_mb: int,
    gram_dims: list,
    seed: int,
    min_forward_bs: int = 1,
    min_gram_mb: int = 1,
    max_steps: int = 8,
    priority: str = "gram_then_forward",
    rank: int = 0,
) -> tuple:
    """
    Preflight: try (forward_bs, gram_mb) and reduce deterministically on failure.
    Returns: (forward_bs, gram_microbatch, info_dict)
    """
    forward_bs = max(min_forward_bs, int(init_forward_bs))
    gram_mb = max(min_gram_mb, int(init_gram_mb))
    gram_mb = min(gram_mb, forward_bs)

    # XPU safety clamp: never allow gram_mb > 2 initially
    if device.type == "xpu":
        gram_mb = min(gram_mb, 2)

    info = {
        "model": model_name,
        "init_forward_bs": init_forward_bs,
        "init_gram_mb": init_gram_mb,
        "final_forward_bs": None,
        "final_gram_mb": None,
        "reductions": [],
        "priority": priority,
        "success": False,
    }

    # Ensure we have enough samples
    if len(sample_paths) == 0:
        info["success"] = True
        info["final_forward_bs"] = forward_bs
        info["final_gram_mb"] = gram_mb
        return forward_bs, gram_mb, info

    if rank == 0:
        print(
            f"[AUTOTUNE][{model_name}] Preflight start: forward_bs={forward_bs}, gram_mb={gram_mb}, "
            f"samples={min(len(sample_paths), forward_bs)}"
        )

    for step in range(max_steps):
        try:
            _xpu_cleanup(device)
            _probe_one_step(
                model=model,
                processor=processor,
                device=device,
                paths=sample_paths,
                resolution=resolution,
                num_register_tokens=num_register_tokens,
                forward_bs=forward_bs,
                gram_mb=gram_mb,
                gram_dims=gram_dims,
                seed=seed,
            )
            info["success"] = True
            info["final_forward_bs"] = forward_bs
            info["final_gram_mb"] = gram_mb
            if rank == 0:
                ms = _xpu_mem_stats(device)
                print(f"[AUTOTUNE][{model_name}] Preflight SUCCESS: forward_bs={forward_bs}, gram_mb={gram_mb}")
                if ms:
                    print(f"[AUTOTUNE][{model_name}] XPU mem stats: {ms}")
            return forward_bs, gram_mb, info

        except Exception as e:
            oomish = _is_probable_oom(e)
            info["reductions"].append({
                "step": step,
                "forward_bs": forward_bs,
                "gram_mb": gram_mb,
                "exc": repr(e),
                "oom_like": oomish,
            })

            if rank == 0:
                ms = _xpu_mem_stats(device)
                print(
                    f"[AUTOTUNE][{model_name}] Preflight FAIL(step={step}) "
                    f"forward_bs={forward_bs}, gram_mb={gram_mb}, oom_like={oomish}, exc={e}"
                )
                if ms:
                    print(f"[AUTOTUNE][{model_name}] XPU mem stats on FAIL: {ms}")

            _xpu_cleanup(device)
            time.sleep(0.25)

            # Deterministic reduction policy
            reduced = False

            def reduce_gram():
                nonlocal gram_mb, reduced
                if gram_mb > min_gram_mb:
                    gram_mb = max(min_gram_mb, gram_mb // 2)
                    gram_mb = min(gram_mb, forward_bs)
                    reduced = True

            def reduce_forward():
                nonlocal forward_bs, gram_mb, reduced
                if forward_bs > min_forward_bs:
                    forward_bs = max(min_forward_bs, forward_bs // 2)
                    gram_mb = min(gram_mb, forward_bs)
                    reduced = True

            if priority == "gram_then_forward":
                reduce_gram()
                if not reduced:
                    reduce_forward()
            else:
                reduce_forward()
                if not reduced:
                    reduce_gram()

            if not reduced:
                break

            if rank == 0:
                print(f"[AUTOTUNE][{model_name}] Reduced to forward_bs={forward_bs}, gram_mb={gram_mb}")

    # If we reach here, preflight failed even at minima
    info["final_forward_bs"] = forward_bs
    info["final_gram_mb"] = gram_mb
    if rank == 0:
        print(
            f"[AUTOTUNE][{model_name}] Preflight FAILED after {max_steps} steps. "
            f"Last tried: forward_bs={forward_bs}, gram_mb={gram_mb}"
        )
    return forward_bs, gram_mb, info


def run_with_oom_fallback(
    *,
    fn,  # callable that runs forward+gram and returns results
    model_name: str,
    device: torch.device,
    batch_index: int,
    forward_bs: int,
    gram_mb: int,
    min_forward_bs: int = 1,
    min_gram_mb: int = 1,
    max_retries: int = 2,
    priority: str = "gram_then_forward",
    rank: int = 0,
):
    """
    Runtime OOM guard: execute fn(forward_bs, gram_mb) with fallback on failure.
    Returns: (result, new_forward_bs, new_gram_mb, error_or_none)
    """
    cur_forward = forward_bs
    cur_gram = min(gram_mb, cur_forward)

    for attempt in range(max_retries + 1):
        try:
            return fn(cur_forward, cur_gram), cur_forward, cur_gram, None

        except Exception as e:
            oomish = _is_probable_oom(e)
            if rank == 0:
                ms = _xpu_mem_stats(device)
                print(
                    f"[OOM-GUARD][{model_name}] FAIL batch={batch_index} attempt={attempt} "
                    f"forward_bs={cur_forward} gram_mb={cur_gram} oom_like={oomish} exc={e}"
                )
                if ms:
                    print(f"[OOM-GUARD][{model_name}] XPU mem stats on FAIL: {ms}")

            _xpu_cleanup(device)
            time.sleep(0.15)

            if attempt >= max_retries:
                return None, cur_forward, cur_gram, e

            reduced = False

            def reduce_gram():
                nonlocal cur_gram, reduced
                if cur_gram > min_gram_mb:
                    cur_gram = max(min_gram_mb, cur_gram // 2)
                    cur_gram = min(cur_gram, cur_forward)
                    reduced = True

            def reduce_forward():
                nonlocal cur_forward, cur_gram, reduced
                if cur_forward > min_forward_bs:
                    cur_forward = max(min_forward_bs, cur_forward // 2)
                    cur_gram = min(cur_gram, cur_forward)
                    reduced = True

            if priority == "gram_then_forward":
                reduce_gram()
                if not reduced:
                    reduce_forward()
            else:
                reduce_forward()
                if not reduced:
                    reduce_gram()

            if rank == 0:
                print(
                    f"[OOM-GUARD][{model_name}] REDUCE batch={batch_index} attempt={attempt} "
                    f"→ forward_bs={cur_forward}, gram_mb={cur_gram}"
                )


# =============================================================================
# Configuration Loading
# =============================================================================

def load_config(config_path: str) -> dict:
    """Load pipeline configuration from JSON file."""
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path) as f:
        return json.load(f)


def get_model_configs(cfg: dict) -> dict:
    """Build MODEL_CONFIGS dict from centralized config."""
    return {
        key: {
            'hf_name': val['hf_name'],
            'embed_dim': val['embed_dim'],
            'patch_size': val['patch_size'],
            'dtype': val.get('dtype', 'float32'),
        }
        for key, val in cfg['models'].items()
    }


# =============================================================================
# GPU Discovery and Dynamic Batch Size
# =============================================================================

def discover_gpu_info(device) -> dict:
    """Discover GPU properties at runtime."""
    info = {
        'gpu_mode': os.environ.get('ZE_FLAT_DEVICE_HIERARCHY', 'unknown'),
        'vram_total_mb': 0,
        'device_name': 'unknown',
    }
    try:
        if hasattr(torch.xpu, 'get_device_properties'):
            props = torch.xpu.get_device_properties(device)
            info['vram_total_mb'] = props.total_memory // (1024 * 1024)
            info['device_name'] = props.name
    except Exception as e:
        print(f"[WARNING] GPU discovery failed: {e}")
    return info


def compute_batch_size(vram_mb: int, embed_dim: int, num_params: int,
                       dtype: str, resolution: int, patch_size: int,
                       safety_margin: float = 0.2, num_registers: int = 4) -> int:
    """Compute max batch size from available VRAM. Fully dynamic.

    Accounts for the dominant memory costs in Vision Transformers:
    1. Model weights
    2. Input tensors
    3. Attention matrices (O(heads × seq²) - DOMINANT COST!)
    4. Gram matrix computation workspace
    5. Output features

    The attention score matrix scales quadratically with sequence length,
    which is the primary constraint on batch size for high-resolution ViTs.

    References:
    - https://arxiv.org/pdf/2405.15780 (Sequence Length Scaling in ViTs)
    - https://github.com/facebookresearch/dinov2/issues/553 (ViT memory usage, applicable to DINOv3)

    Args:
        vram_mb: Available VRAM in MB
        embed_dim: Model embedding dimension
        num_params: Number of model parameters
        dtype: Data type ('float32' or 'bfloat16')
        resolution: Input image resolution
        patch_size: ViT patch size
        safety_margin: VRAM utilization factor (default 0.2 = 20% margin)
        num_registers: Number of register tokens (DINOv3 uses 4)

    Returns:
        Recommended batch size (power of 2, capped at 512)
    """
    if vram_mb <= 0:
        print("[WARNING] VRAM detection returned 0, using conservative batch_size=32")
        return 32

    bytes_per_elem = 2 if dtype == 'bfloat16' else 4

    # 1. Model weights memory
    model_mem_mb = (num_params * bytes_per_elem) / (1024 * 1024)

    # 2. Sequence length: patches + CLS token + register tokens
    n_patches = (resolution // patch_size) ** 2
    seq_len = n_patches + 1 + num_registers  # +1 for CLS, +4 for registers

    # 3. Number of attention heads (standard ViT scaling by embed_dim)
    # ViT-S(384): 6, ViT-B(768): 12, ViT-L(1024): 16, ViT-H(1280): 16, ViT-g(1536): 16
    if embed_dim >= 1024:
        num_heads = 16
    elif embed_dim >= 768:
        num_heads = 12
    else:
        num_heads = 6

    # 4. Per-sample memory breakdown:
    # a) Input tensor: C × H × W
    input_mem = 3 * resolution * resolution * bytes_per_elem

    # b) Patch embeddings: seq_len × embed_dim
    patch_mem = seq_len * embed_dim * bytes_per_elem

    # c) ATTENTION SCORES - DOMINANT COST!
    #    Shape: (batch, heads, seq, seq) - quadratic in sequence length
    #    During forward: Q, K, V projections + attention scores + output
    #    Peak memory ≈ 4× (Q + K + scores + weighted output workspace)
    attention_mem = 4 * num_heads * seq_len * seq_len * bytes_per_elem

    # d) Gram matrix workspace: n_patches × n_patches correlation matrix
    gram_mem = n_patches * n_patches * bytes_per_elem

    # e) Output features: seq_len × embed_dim
    output_mem = seq_len * embed_dim * bytes_per_elem

    per_sample_mb = (input_mem + patch_mem + attention_mem + gram_mem + output_mem) / (1024 * 1024)

    # Available VRAM after model and overhead
    overhead_mb = 4096  # 4 GB for PyTorch/IPEX runtime, memory fragmentation
    available_mb = vram_mb - model_mem_mb - overhead_mb

    if available_mb <= 0:
        print(f"[WARNING] Insufficient VRAM ({vram_mb} MB total, {model_mem_mb:.0f} MB model)")
        return 8  # Conservative fallback

    # Apply safety margin
    utilization_factor = 1.0 - safety_margin
    batch_size = int(available_mb / per_sample_mb * utilization_factor)

    # Round down to nearest power of 2 for GPU efficiency
    if batch_size >= 2:
        batch_size = 2 ** int(math.log2(batch_size))

    # Cap at 512 to avoid extreme memory fragmentation and ensure stable extraction
    batch_size = min(batch_size, 512)

    if batch_size > 0:
        print(f"[VRAM] Model: {model_mem_mb:.0f} MB, Per-sample: {per_sample_mb:.1f} MB "
              f"(attn: {attention_mem/(1024*1024):.1f} MB), Available: {available_mb:.0f} MB")

    return max(batch_size, 1)


# =============================================================================
# Reproducibility Settings (Strict Determinism)
# =============================================================================

def set_deterministic_mode(seed: int):
    """
    Set global seeds and deterministic flags for strict reproducibility.

    This ensures byte-identical results across:
    - Different runs on the same hardware
    - Different GPUs (same architecture)

    Note: Cross-architecture reproducibility (e.g., XPU vs CUDA) is not guaranteed
    due to different floating-point implementations.
    """
    # Python random
    random.seed(seed)

    # NumPy random
    np.random.seed(seed)

    # PyTorch random (CPU)
    torch.manual_seed(seed)

    # PyTorch random (all GPUs)
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        torch.xpu.manual_seed(seed)
        torch.xpu.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Enable deterministic algorithms
    torch.use_deterministic_algorithms(True, warn_only=True)

    # Disable benchmark mode (trades performance for reproducibility)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # Set environment variable for deterministic operations
    os.environ['PYTHONHASHSEED'] = str(seed)

# =============================================================================
# CORRECTED Gram Matrix Computation (v2.3: cached projections)
# =============================================================================

# Module-level cache for random projection matrices.
# Key: (n_upper_tri, target_dim, device_str, proj_dtype_str, random_seed)
# v2.3: avoids re-creating the projection matrix on every microbatch call,
# which was the single biggest performance bottleneck and memory churn source.
_PROJECTION_CACHE: Dict[tuple, torch.Tensor] = {}


def _get_projection_hash(projection: torch.Tensor) -> str:
    """Compute a cheap hash of a projection matrix for reproducibility verification."""
    # Use first+last 1024 bytes of raw data for a fast fingerprint
    # Convert to float32 first since numpy doesn't support bfloat16
    proj_cpu = projection.detach().cpu()
    if proj_cpu.dtype == torch.bfloat16:
        proj_cpu = proj_cpu.to(torch.float32)
    raw = proj_cpu.numpy().tobytes()
    sample = raw[:1024] + raw[-1024:] if len(raw) > 2048 else raw
    return hashlib.sha256(sample).hexdigest()[:16]


def get_projection_info() -> Dict[str, str]:
    """Return hash info for all cached projection matrices (for metadata)."""
    info = {}
    for key, proj in _PROJECTION_CACHE.items():
        n_upper_tri, target_dim, dev_str, dtype_str, seed = key
        label = f"gram{target_dim}_proj_{n_upper_tri}_{dtype_str}_seed{seed}"
        info[label] = _get_projection_hash(proj)
    return info


def compute_gram_descriptor_corrected(
    patch_tokens: torch.Tensor,
    target_dim: int,
    random_seed: int = 42
) -> torch.Tensor:
    """
    CORRECTED: Compute PATCH-SPACE Gram matrix descriptor.

    Formula from DINOv3 paper (Equation 2):
        G = X · X^T  where X is L2-normalized patch features

    This captures patch-to-patch similarity (which patches are similar),
    NOT embedding dimension correlations.

    v2.3: Projection matrices are cached per-process to avoid re-creation
    on every microbatch call (major performance + memory improvement).

    Args:
        patch_tokens: (batch, num_patches, embed_dim)
                     Example: (32, 1024, 768) for Base model
        target_dim: Target output dimension (768 or 2048)
        random_seed: Seed for reproducible random projection

    Returns:
        gram_descriptor: (batch, target_dim) - L2-normalized descriptor
    """
    batch_size, num_patches, embed_dim = patch_tokens.shape

    # Step 1: L2-normalize patch tokens (as per DINOv3 paper)
    # Each patch vector is normalized to unit length
    patch_tokens_norm = F.normalize(patch_tokens, p=2, dim=-1)

    # Step 2: Compute PATCH-SPACE Gram matrix
    # G = X · X^T  where X is (batch, num_patches, embed_dim)
    # Result: G is (batch, num_patches, num_patches)
    # Each G[i,j] = dot product of patch i and patch j (similarity)
    gram = torch.bmm(patch_tokens_norm, patch_tokens_norm.transpose(1, 2))
    # Shape: (batch, n_patches, n_patches) where n_patches = (resolution/patch_size)²

    # Step 3: Extract upper triangular elements (excluding diagonal)
    # Diagonal is always 1.0 after L2 normalization (self-similarity)
    # Upper triangular contains all unique pairwise similarities
    indices = torch.triu_indices(num_patches, num_patches, offset=1,
                                  device=patch_tokens.device)
    gram_vec = gram[:, indices[0], indices[1]]
    # Shape: (batch, num_patches * (num_patches - 1) / 2)
    # For 1024 patches: 1024 * 1023 / 2 = 523,776 elements

    n_upper_tri = gram_vec.shape[1]

    # Step 4: Random projection to target dimension
    # Use deterministic seed for reproducibility across runs
    if n_upper_tri > target_dim:
        # v2.3: Use bfloat16 for large projections, cache per-process
        proj_dtype = torch.bfloat16 if n_upper_tri > 1_000_000 else patch_tokens.dtype
        cache_key = (n_upper_tri, target_dim, str(patch_tokens.device),
                     str(proj_dtype), random_seed)

        if cache_key not in _PROJECTION_CACHE:
            # Create random projection matrix (same across all batches/runs)
            generator = torch.Generator(device=patch_tokens.device)
            generator.manual_seed(random_seed)

            projection = torch.randn(
                n_upper_tri, target_dim,
                device=patch_tokens.device,
                dtype=proj_dtype,
                generator=generator
            )
            # Normalize columns for variance preservation
            projection = projection / projection.norm(dim=0, keepdim=True)
            _PROJECTION_CACHE[cache_key] = projection

        projection = _PROJECTION_CACHE[cache_key]

        # Cast gram_vec to match projection dtype for matmul, then back to float32
        gram_descriptor = (gram_vec.to(proj_dtype) @ projection).float()  # (batch, target_dim)
    else:
        # Pad with zeros if fewer elements than target (unlikely for 1024 patches)
        gram_descriptor = F.pad(gram_vec, (0, target_dim - n_upper_tri))

    # Step 5: L2-normalize final descriptor
    gram_descriptor = F.normalize(gram_descriptor, p=2, dim=1)

    return gram_descriptor


def get_spatial_pyramid(
    patch_tokens: torch.Tensor,
    grid_size: int = 2
) -> torch.Tensor:
    """
    Spatial Pyramid Pooling: splits the patch grid into grid_size × grid_size
    regions and mean-pools each region, preserving WHERE features are in the image.

    Args:
        patch_tokens: (batch, num_patches, embed_dim)
                     num_patches must be a perfect square (e.g., 1024 for 32×32)
        grid_size: Number of spatial divisions per axis (default 2 → 4 quadrants)

    Returns:
        spatial_features: (batch, grid_size * grid_size * embed_dim)
                         L2-normalized per region then concatenated
                         e.g., (batch, 4 * 4096) = (batch, 16384) for 7B with grid_size=2
    """
    B, N, D = patch_tokens.shape
    H = W = int(N ** 0.5)
    assert H * W == N, f"num_patches {N} is not a perfect square (H={H}, W={W})"
    # v2.3: Hard-fail if grid doesn't divide evenly (silently dropping border patches is wrong)
    assert H % grid_size == 0 and W % grid_size == 0, (
        f"SPP grid_size={grid_size} does not evenly divide patch grid {H}x{W}. "
        f"Use a resolution where (resolution // patch_size) is divisible by grid_size."
    )

    # Reshape to 2D spatial grid
    spatial_grid = patch_tokens.view(B, H, W, D)

    h_step = H // grid_size
    w_step = W // grid_size

    regions = []
    for i in range(grid_size):
        for j in range(grid_size):
            quadrant = spatial_grid[:, i * h_step:(i + 1) * h_step,
                                       j * w_step:(j + 1) * w_step, :]
            # Mean pool this quadrant → (B, D)
            quadrant_mean = quadrant.mean(dim=(1, 2))
            # L2-normalize each region
            quadrant_mean = F.normalize(quadrant_mean, p=2, dim=1)
            regions.append(quadrant_mean)

    # Concatenate all regions: (B, grid_size² × D)
    return torch.cat(regions, dim=1)


# =============================================================================
# Dataset and Data Loading
# =============================================================================

class SimpleImageProcessor:
    """Simple image processor that avoids torchvision dependency."""

    def __init__(self, size: int = 512):
        self.size = size
        # ImageNet mean/std for normalization
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        """Process a PIL image to a normalized tensor."""
        # Resize with LANCZOS resampling (high quality)
        image = image.resize((self.size, self.size), Image.Resampling.LANCZOS)

        # Convert to numpy array and normalize to [0, 1]
        img_array = np.array(image, dtype=np.float32) / 255.0

        # Normalize with ImageNet mean/std
        img_array = (img_array - self.mean) / self.std

        # Convert to CHW format (channels first)
        img_tensor = torch.from_numpy(img_array.transpose(2, 0, 1))

        return img_tensor


class ImageDataset(Dataset):
    """Dataset for loading images with paths.

    Supports: JPEG, PNG, TIFF, BMP, WebP, and other PIL-supported formats.
    Corrupted or unreadable images return zero tensors and are logged.
    """

    def __init__(self, image_paths: List[Path], processor: SimpleImageProcessor,
                 corruption_log: Path = None):
        self.image_paths = image_paths
        self.processor = processor
        self.corruption_log = corruption_log
        self._corrupt_count = 0

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            image = Image.open(path).convert('RGB')
            pixel_values = self.processor(image)
            return pixel_values, str(path)
        except Exception as e:
            self._corrupt_count += 1
            msg = f"[CORRUPT] {path}: {e}"
            print(msg)
            # Log to external file (thread-safe append)
            if self.corruption_log is not None:
                try:
                    with open(self.corruption_log, 'a') as f:
                        f.write(f"{path}\t{e}\n")
                except Exception:
                    pass  # Don't crash if log write fails
            # Return zeros for failed images (will be filtered later)
            return torch.zeros(3, self.processor.size, self.processor.size), str(path)


def get_image_paths(manifest_path: Path, image_dir: Path) -> List[Path]:
    """Load image paths from manifest CSV or scan directory."""
    import pandas as pd

    if manifest_path.exists():
        df = pd.read_csv(manifest_path)
        if 'image_path' in df.columns:
            return [Path(p) for p in df['image_path'].tolist()]
        elif 'filepath' in df.columns:
            return [Path(p) for p in df['filepath'].tolist()]

    # Fallback: scan image directory
    print(f"Manifest not found at {manifest_path}, scanning {image_dir}...")
    supported_exts = ['*.jpg', '*.jpeg', '*.png', '*.tiff', '*.tif', '*.bmp', '*.webp',
                      '*.JPG', '*.JPEG', '*.PNG', '*.TIFF', '*.TIF', '*.BMP', '*.WEBP']
    image_paths = []
    for species_dir in sorted(image_dir.iterdir()):
        if species_dir.is_dir():
            for ext in supported_exts:
                image_paths.extend(species_dir.glob(ext))

    print(f"Found {len(image_paths)} images")
    return sorted(image_paths)


# =============================================================================
# Main Extraction Function
# =============================================================================

def extract_all_features(
    model_key: str,
    output_dir: Path,
    cfg: dict,
    batch_size: int = 32,
    resolution: int = 512,
    rank: int = 0,
    world_size: int = 1,
    device: torch.device = None,
    shard_id: int = 0,
    num_shards: int = 1,
    gpu_info: dict = None,
    gram_microbatch_size: int = None,
    autotune_info: dict = None,
):
    """
    Extract ALL feature representations from DINOv3:
    - CLS tokens (global semantic)
    - Gram768 (patch-space texture, CORRECTED)
    - Gram2048 (patch-space texture, CORRECTED)
    - Mean Pooled (deterministic patch aggregation - DINOv3 paper recommendation)

    DETERMINISTIC: All features are 100% reproducible (no random initialization).
    """
    from transformers import AutoModel

    model_cfg = cfg['models'][model_key]
    model_name = model_cfg['hf_name']
    embed_dim = model_cfg['embed_dim']
    patch_size = model_cfg['patch_size']
    model_dtype_str = model_cfg.get('dtype', 'float32')

    # CRITICAL: Validate resolution is divisible by patch_size
    if resolution % patch_size != 0:
        raise ValueError(
            f"Resolution {resolution} is NOT divisible by patch_size {patch_size}! "
            f"Use {(resolution // patch_size) * patch_size} or {((resolution // patch_size) + 1) * patch_size} instead."
        )

    # Compute n_patches dynamically (not hardcoded)
    grid_size = resolution // patch_size
    n_patches = grid_size * grid_size

    if rank == 0:
        print("=" * 70)
        print(f"COMPLETE FEATURE EXTRACTION (CORRECTED GRAM)")
        print("=" * 70)
        print(f"Model: DINOv3-{model_key.upper()}")
        print(f"HuggingFace: {model_name}")
        print(f"Embedding dimension: {embed_dim}")
        print(f"Patch size: {patch_size}×{patch_size}")
        print(f"Resolution: {resolution}×{resolution}")
        print(f"Grid size: {grid_size}×{grid_size} = {n_patches} patches")
        print(f"")
        print(f"Features to extract:")
        print(f"  1. CLS token: ({embed_dim},)")
        gram_dims = cfg['extraction']['gram_dims']
        print(f"  2. Gram{gram_dims[0]}:   ({gram_dims[0]},)  [CORRECTED: P @ P^T]")
        print(f"  3. Gram{gram_dims[1]}:  ({gram_dims[1]},) [CORRECTED: P @ P^T]")
        print(f"  4. Mean Pooled: ({embed_dim},) [DETERMINISTIC: patch_tokens.mean(dim=1)]")
        print(f"")
        print(f"Gram matrix info:")
        print(f"  - Shape: ({n_patches}, {n_patches})")
        print(f"  - Upper triangular elements: {n_patches * (n_patches - 1) // 2:,}")
        print("=" * 70)

    # Set device (XPU required)
    if device is None:
        if hasattr(torch, 'xpu') and torch.xpu.is_available():
            device = torch.device(f'xpu:{rank % 8}')
        else:
            raise RuntimeError("XPU device required but not available!")

    if rank == 0:
        print(f"Using device: {device}")

    # Initialize inline XPU telemetry monitor
    local_rank = rank % 4  # COMPOSITE mode: 4 GPUs per node
    telemetry_path = str(output_dir / f"telemetry_rank{rank}.jsonl")
    xpu_monitor = InlineXpuMonitor(telemetry_path, rank=rank, local_dev=local_rank, interval_s=30)

    # Load DINOv3 model - CRITICAL: Load to CPU first, then move to XPU!
    if rank == 0:
        print(f"\nLoading model from HuggingFace to CPU...")

    # Step 1: Load model to CPU RAM first
    hf_cache = cfg['paths']['hf_cache']

    # HARDCODED SAFETY: DINOv3-7B MUST use BFloat16, NOT Float16.
    # Float16 causes numerical overflow/NaN in the 7B model's attention layers.
    # The config should specify "bfloat16" for the 7B model.
    if model_key == '7b' and model_dtype_str not in ('bfloat16', 'float32'):
        raise ValueError(
            f"DINOv3-7B requires bfloat16 or float32 precision. "
            f"Got '{model_dtype_str}'. Float16 causes NaN — do NOT use float16 for 7B."
        )

    torch_dtype = torch.bfloat16 if model_dtype_str == 'bfloat16' else torch.float32
    model = AutoModel.from_pretrained(
        model_name,
        cache_dir=str(hf_cache),
        torch_dtype=torch_dtype,
    )
    model.eval()

    if rank == 0:
        print(f"Moving model to {device}...")

    # Step 2: Move to XPU device - SERIALIZED to avoid Level Zero race condition
    # Critical fix: Intel Level Zero driver has race conditions when multiple processes
    # initialize XPU simultaneously. Stagger XPU init across ranks to prevent segfaults.
    # See: https://github.com/intel/compute-runtime/issues/857
    if world_size > 1:
        # NOTE: time module imported globally at top of file (line 53)
        # Stagger XPU initialization: per-model > global > default (10s)
        model_cfg = cfg['models'].get(model_key, {})
        stagger_delay = model_cfg.get('stagger_seconds',
                                      cfg.get('slurm', {}).get('stagger_delay_seconds', 10))
        if rank == 0:
            print(f"[Rank {rank}] XPU initialization stagger: {stagger_delay}s per rank")
        time.sleep(rank * stagger_delay)
        model = model.to(device)
        if rank == 0:
            print(f"[Rank {rank}] XPU initialization complete (stagger: {stagger_delay}s per rank)")
    else:
        model = model.to(device)

    # First telemetry sample after model loaded to XPU
    xpu_monitor.maybe_sample(force=True)

    # PyTorch 2.9: Native XPU support - no IPEX optimization needed
    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"Model loaded: {n_params:.1f}M parameters")
        if model_dtype_str == 'bfloat16':
            print(f"Using BFloat16 precision for {model_key} model (native PyTorch 2.9 XPU)")

    # Cross-validate config against model's actual config
    if hasattr(model.config, 'patch_size') and model.config.patch_size != patch_size:
        raise ValueError(
            f"Config patch_size ({patch_size}) != model.config.patch_size ({model.config.patch_size})!"
        )
    if hasattr(model.config, 'hidden_size') and model.config.hidden_size != embed_dim:
        raise ValueError(
            f"Config embed_dim ({embed_dim}) != model.config.hidden_size ({model.config.hidden_size})!"
        )

    # =========================================================================
    # v2.3: DINOv3 MODEL IDENTITY & CONFIG SANITY (rank 0, one-time)
    # =========================================================================
    # Defends against silent checkpoint swaps (wrong model variant, teacher vs student)
    # by logging the model's actual identity, not just our config assumptions.
    if rank == 0:
        print(f"\n[MODEL IDENTITY CHECK]")
        print(f"  Model class: {model.__class__.__name__}")
        print(f"  Config class: {model.config.__class__.__name__}")
        print(f"  hidden_size: {getattr(model.config, 'hidden_size', 'N/A')}")
        print(f"  patch_size: {getattr(model.config, 'patch_size', 'N/A')}")
        print(f"  num_register_tokens: {getattr(model.config, 'num_register_tokens', 'N/A')}")
        print(f"  num_attention_heads: {getattr(model.config, 'num_attention_heads', 'N/A')}")
        print(f"  num_hidden_layers: {getattr(model.config, 'num_hidden_layers', 'N/A')}")
        print(f"  image_size (training): {getattr(model.config, 'image_size', 'N/A')}")

        # Log HF model revision if available (commit hash for exact reproducibility)
        hf_revision = getattr(model.config, '_commit_hash', None)
        if hf_revision:
            print(f"  HF revision: {hf_revision}")
        else:
            print(f"  HF revision: not available (offline mode)")

        # Validate num_register_tokens matches DINOv3 expectation (4)
        actual_registers = getattr(model.config, 'num_register_tokens', None)
        if actual_registers is None:
            print(f"  [WARN] num_register_tokens not in model.config — assuming 0")
        elif actual_registers != 4:
            print(f"  [WARN] Unexpected num_register_tokens={actual_registers} (DINOv3 standard is 4)")

    # v2.3: Dynamic resolution probe - detect positional interpolation
    if rank == 0:
        model_image_size = getattr(model.config, 'image_size', None)
        if model_image_size and model_image_size != resolution:
            print(f"  INFO: model.config.image_size={model_image_size}, extraction resolution={resolution}")
            print(f"  Positional embedding interpolation will be used.")
        # Preflight divisibility checks
        assert resolution % patch_size == 0, (
            f"resolution {resolution} not divisible by patch_size {patch_size}"
        )
        grid_hw = resolution // patch_size
        n_patches_expected = grid_hw * grid_hw
        spp_cfg = cfg['extraction'].get('spatial_pyramid', {})
        if spp_cfg.get('enabled', False):
            spp_gs = spp_cfg.get('grid_size', 2)
            assert grid_hw % spp_gs == 0, (
                f"patch grid {grid_hw}x{grid_hw} not divisible by spp_grid_size={spp_gs}"
            )
        print(f"  Geometry: {resolution}px / {patch_size}px = {grid_hw}x{grid_hw} = {n_patches_expected} patches")

    # NOTE: AttentionPooling was REMOVED (non-reproducible due to random init)
    # Now using deterministic mean pooling: patch_tokens.mean(dim=1)
    if rank == 0:
        print(f"Using deterministic mean pooling (no learnable parameters)")

    # Create simple image processor (avoids torchvision dependency issues)
    processor = SimpleImageProcessor(size=resolution)

    # v2.3: PIL-resize determinism probe (rank 0 only, once per run)
    # Catches subtle nondeterminism in preprocessing before extraction begins
    if rank == 0:
        manifest_path_probe = Path(cfg['paths']['manifest'])
        image_dir_probe = Path(cfg['paths']['image_dir'])
        probe_paths = get_image_paths(manifest_path_probe, image_dir_probe)
        if probe_paths:
            probe_image_path = probe_paths[0]
            try:
                probe_img = Image.open(probe_image_path).convert('RGB')
                t1 = processor(probe_img)
                t2 = processor(probe_img)
                max_diff = (t1 - t2).abs().max().item()
                if max_diff != 0.0:
                    print(f"  [WARN] PIL preprocessing nondeterminism detected: max_abs_diff={max_diff:.2e}")
                else:
                    print(f"  PIL preprocessing determinism verified (max_abs_diff=0.0)")
            except Exception as e:
                print(f"  [WARN] PIL determinism probe failed: {e}")

    # Get image paths
    manifest_path = Path(cfg['paths']['manifest'])
    image_dir = Path(cfg['paths']['image_dir'])
    all_image_paths = get_image_paths(manifest_path, image_dir)
    total_images = len(all_image_paths)

    # Write extraction metadata (rank 0, shard 0 only, before sharding begins)
    # v2.3: Only rank 0 writes to prevent race conditions in multi-rank shard mode
    # Records runtime-discovered values for downstream validation phases
    if shard_id == 0 and rank == 0:
        # Resolve dataset/author/experiment from config (with defaults)
        meta_cfg = cfg.get('metadata', {})
        dataset_name = meta_cfg.get('dataset', '') or Path(cfg['paths']['image_dir']).parent.name
        author = meta_cfg.get('author', '')
        experiment = meta_cfg.get('experiment', '') or f"{dataset_name}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Determine actual GPUs per node (4 in COMPOSITE mode, use env var if set)
        gpus_per_node_actual = int(os.environ.get('GPUS_PER_NODE', 4))  # Default 4 for COMPOSITE

        ext_metadata = {
            'dataset': dataset_name,
            'author': author,
            'experiment': experiment,
            'total_images': total_images,
            'model': model_key,
            'num_shards': num_shards,  # Job-level sharding (usually 1)
            'world_size': world_size,  # Actual number of MPI ranks = number of rank files
            'resolution': resolution,
            'batch_size_used': batch_size,
            'manifest_path': str(manifest_path),
            'gpu_nodes_allocated': int(os.environ.get('SLURM_NNODES', 1)),
            'node_list': os.environ.get('SLURM_NODELIST', 'unknown'),
            'gpus_per_node': gpus_per_node_actual,
            'gpu_mode': gpu_info.get('gpu_mode', 'unknown') if gpu_info else 'unknown',
            'vram_per_gpu_mb': gpu_info.get('vram_total_mb', 0) if gpu_info else 0,
            'device_name': gpu_info.get('device_name', 'unknown') if gpu_info else 'unknown',
            'embed_dim': embed_dim,
            'patch_size': patch_size,
            'dtype': model_dtype_str,
            'seed': cfg['extraction']['seed'],
            'gram_dims': cfg['extraction']['gram_dims'],
            'num_register_tokens': getattr(model.config, 'num_register_tokens', 0),
            'grid_hw': resolution // patch_size,
            'n_patches_expected': (resolution // patch_size) ** 2,
            'expected_seq_len': 1 + getattr(model.config, 'num_register_tokens', 0) + (resolution // patch_size) ** 2,
            'spp_enabled': cfg['extraction'].get('spatial_pyramid', {}).get('enabled', False),
            'spp_grid_size': cfg['extraction'].get('spatial_pyramid', {}).get('grid_size', 2) if cfg['extraction'].get('spatial_pyramid', {}).get('enabled', False) else None,
            'pipeline_version': 'v2.5',
            'timestamp': datetime.now().isoformat(),
            # v2.3: Preprocessing provenance for reproducibility
            'preprocessing': {
                'resize_backend': 'PIL',
                'resize_resample': 'LANCZOS',
                'input_resolution': resolution,
                'normalization_mean': [0.485, 0.456, 0.406],
                'normalization_std': [0.229, 0.224, 0.225],
                'expected_tokens': 1 + getattr(model.config, 'num_register_tokens', 0) + (resolution // patch_size) ** 2,
            },
        }
        # Ensure output directory exists before writing metadata
        output_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = output_dir / 'extraction_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(ext_metadata, f, indent=2)
        print(f"Extraction metadata written: {metadata_path}")

    # Job-level sharding: split dataset across nodes/jobs
    if num_shards > 1:
        shard_images = all_image_paths[shard_id::num_shards]
        if rank == 0:
            print(f"\nJob-level sharding: shard {shard_id}/{num_shards}")
            print(f"  Total dataset: {total_images:,} images")
            print(f"  This shard: {len(shard_images):,} images")
    else:
        shard_images = all_image_paths

    # Distribute shard's images across GPUs within the job
    images_per_rank = len(shard_images) // world_size
    start_idx = rank * images_per_rank
    end_idx = start_idx + images_per_rank if rank < world_size - 1 else len(shard_images)
    rank_images = shard_images[start_idx:end_idx]

    if rank == 0:
        print(f"\nTotal images in dataset: {total_images:,}")
        print(f"Images in this shard: {len(shard_images):,}")
        print(f"Images per GPU: ~{images_per_rank:,}")
        print(f"Resolution: {resolution}×{resolution}")

    print(f"[Rank {rank}] Processing images {start_idx:,} to {end_idx:,} ({len(rank_images):,} images)")

    # =========================================================================
    # TDP-BASED BATCH AUTOTUNE (v2.4)
    # =========================================================================
    # If enabled, use xpu-smi power monitoring to find optimal batch size for target TDP
    tdp_autotune_enabled = cfg['extraction'].get('tdp_autotune', False)
    tdp_autotune_info = None

    if tdp_autotune_enabled and len(rank_images) > 0:
        target_tdp_pct = cfg['extraction'].get('target_tdp_pct', 0.90)
        max_tdp_watts = cfg['extraction'].get('max_tdp_watts', 600.0)
        max_batch_search = cfg['extraction'].get('tdp_max_batch_search', 64)

        if rank == 0:
            print(f"\n[TDP-AUTOTUNE] Enabled: targeting {target_tdp_pct*100:.0f}% TDP ({target_tdp_pct * max_tdp_watts:.0f}W of {max_tdp_watts:.0f}W)")

        # Use subset of images for TDP probing
        probe_count = min(max_batch_search * 2, len(rank_images))
        probe_paths = rank_images[:probe_count]

        # Get Gram config for representative TDP measurement
        gram_dims_cfg = cfg['extraction'].get('gram_dims', [768, 2048])
        model_gram_mb = cfg['models'].get(model_key, {}).get(
            'gram_microbatch_size', cfg['extraction'].get('gram_microbatch_size', 1))

        batch_size, tdp_autotune_info = tdp_autotune_batch_size(
            model_name=model_key,
            model=model,
            processor=processor,
            device=device,
            sample_paths=probe_paths,
            resolution=resolution,
            init_batch_size=batch_size,
            min_batch_size=1,
            max_batch_size=max_batch_search,
            target_tdp_pct=target_tdp_pct,
            max_tdp_watts=max_tdp_watts,
            max_iterations=cfg['extraction'].get('tdp_autotune_iterations', 6),
            rank=rank,
            gram_dims=gram_dims_cfg,
            gram_microbatch_size=model_gram_mb,
            patch_size=patch_size,
            seed=cfg['extraction']['seed'],
        )

        if rank == 0:
            if tdp_autotune_info.get('success'):
                power = tdp_autotune_info.get('final_power_w', 0)
                print(f"[TDP-AUTOTUNE] SUCCESS: batch_size={batch_size} achieves ~{power:.0f}W")
            else:
                reason = tdp_autotune_info.get('fallback_reason', 'unknown')
                print(f"[TDP-AUTOTUNE] Fallback: using batch_size={batch_size} (reason: {reason})")

    # =========================================================================
    # PREFLIGHT AUTOTUNE (memory-based, if enabled)
    # =========================================================================
    # Probe with small sample to find safe batch/gram parameters before main loop
    autotune_enabled = cfg['extraction'].get('autotune', False)

    if autotune_enabled and len(rank_images) > 0:
        probe_k = min(int(cfg['extraction'].get('autotune_probe_samples', 4)), len(rank_images))
        probe_paths = rank_images[:probe_k]

        # Get initial gram_microbatch_size if not passed (from config)
        if gram_microbatch_size is None:
            model_cfg_for_gram = cfg['models'].get(model_key, {})
            init_gram_mb = model_cfg_for_gram.get('gram_microbatch_size',
                                                  cfg['extraction'].get('gram_microbatch_size', 1))
        else:
            init_gram_mb = gram_microbatch_size

        batch_size, gram_microbatch_size, autotune_info = preflight_autotune_batches(
            model_name=model_key,
            device=device,
            model=model,
            processor=processor,
            sample_paths=probe_paths,
            resolution=resolution,
            num_register_tokens=model.config.num_register_tokens,
            init_forward_bs=batch_size,
            init_gram_mb=init_gram_mb,
            gram_dims=cfg['extraction']['gram_dims'],
            seed=cfg['extraction']['seed'],
            min_forward_bs=int(cfg['extraction'].get('autotune_min_forward_batch', 1)),
            min_gram_mb=int(cfg['extraction'].get('autotune_min_gram_microbatch', 1)),
            max_steps=int(cfg['extraction'].get('autotune_max_reductions', 8)),
            priority=cfg['extraction'].get('autotune_priority', 'gram_then_forward'),
            rank=rank,
        )

        if rank == 0:
            if autotune_info.get('reductions'):
                print(f"[AUTOTUNE] Parameters reduced {len(autotune_info['reductions'])} times to avoid OOM")
            print(f"[AUTOTUNE] Final: forward_bs={batch_size}, gram_mb={gram_microbatch_size}")
    else:
        autotune_info = None
        if gram_microbatch_size is None:
            model_cfg_for_gram = cfg['models'].get(model_key, {})
            gram_microbatch_size = model_cfg_for_gram.get('gram_microbatch_size',
                                                          cfg['extraction'].get('gram_microbatch_size', 1))

    # Create dataloader
    num_workers = cfg['extraction'].get('num_workers', 4)
    prefetch_factor = cfg['extraction'].get('prefetch_factor', 2)
    corruption_log = output_dir / f"corrupted_images_shard{shard_id}.log"
    dataset = ImageDataset(rank_images, processor, corruption_log=corruption_log)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=prefetch_factor,
    )

    # Storage for embeddings
    all_cls = []
    all_gram768 = []
    all_gram2048 = []
    all_mean_pooled = []
    all_spp = []
    all_paths = []

    # v2.5: Compute save directory early (needed for checkpoint loading)
    _output_dir_path = Path(output_dir)
    if num_shards > 1:
        save_dir = _output_dir_path / f"shard_{shard_id}"
    else:
        save_dir = _output_dir_path
    save_dir.mkdir(parents=True, exist_ok=True)

    # v2.5: Checkpoint resume logic
    checkpoint_interval = int(cfg['extraction'].get('checkpoint_interval_batches', 50))
    _resume_batch_offset = 0
    _original_rank_images_count = len(rank_images)

    if checkpoint_interval > 0:
        ckpt_data = load_checkpoint(save_dir, rank=rank)
        if ckpt_data is not None:
            data, loaded_paths, last_batch_idx = ckpt_data
            # Restore accumulated lists from checkpoint arrays
            if 'cls' in data and data['cls'].size > 0:
                all_cls = [data['cls']]
            if 'gram768' in data and data['gram768'].size > 0:
                all_gram768 = [data['gram768']]
            if 'gram2048' in data and data['gram2048'].size > 0:
                all_gram2048 = [data['gram2048']]
            if 'mean_pooled' in data and data['mean_pooled'].size > 0:
                all_mean_pooled = [data['mean_pooled']]
            if 'spp' in data and data['spp'].size > 0:
                all_spp = [data['spp']]
            all_paths = loaded_paths
            skip_images = len(loaded_paths)

            # Trim rank_images to skip already-processed images
            rank_images = rank_images[skip_images:]
            _resume_batch_offset = last_batch_idx + 1

            print(f"[Rank {rank}] RESUMING: skipping {skip_images} already-processed images, "
                  f"{len(rank_images)} remaining, continuing from batch {_resume_batch_offset}")

            # Recreate dataset and dataloader with trimmed images
            dataset = ImageDataset(rank_images, processor, corruption_log=corruption_log)
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                prefetch_factor=prefetch_factor,
            )

    # v2.2: Spatial Pyramid Pooling config
    spp_cfg = cfg['extraction'].get('spatial_pyramid', {})
    spp_enabled = spp_cfg.get('enabled', False)
    spp_grid_size = spp_cfg.get('grid_size', 2)
    if spp_enabled and rank == 0:
        spp_dim = spp_grid_size * spp_grid_size * embed_dim
        print(f"  5. SPP:         ({spp_dim},) [grid_size={spp_grid_size}, {spp_grid_size}² × {embed_dim}]")

    # Extraction loop
    start_time = time.time()
    use_autocast = model_dtype_str == 'bfloat16' and hasattr(torch, 'xpu') and torch.xpu.is_available()
    gram_dims = cfg['extraction']['gram_dims']
    seed = cfg['extraction']['seed']

    # Read gram_microbatch_size: passed parameter > per-model > global > default(1)
    model_cfg = cfg['models'].get(model_key, {})
    if gram_microbatch_size is None:
        gram_microbatch_size = model_cfg.get('gram_microbatch_size',
                                             cfg['extraction'].get('gram_microbatch_size', 1))

    if rank == 0:
        print(f"\n[BATCH STRATEGY]")
        print(f"  Forward batch size: {batch_size}")
        print(f"  Gram micro-batch size: {gram_microbatch_size}")
        if autotune_info:
            print(f"  Autotune: {'SUCCESS' if autotune_info.get('success') else 'FAILED'}")
            if autotune_info.get('reductions'):
                print(f"  Autotune reductions: {len(autotune_info['reductions'])}")
        print(f"  Memory optimization: Gram computed in micro-batches to avoid OOM")

    # v2.3: I/O throughput counters (dataloader wait vs compute)
    _t_io_total = 0.0      # Time waiting for dataloader
    _t_compute_total = 0.0  # Time in forward + gram + pooling
    _t_batch_start = time.time()  # Track dataloader wait from loop entry
    _io_stall_count = 0     # Batches where dataloader wait > 2s

    with torch.no_grad():
        for batch_idx, (pixel_values, paths) in enumerate(tqdm(
            dataloader,
            desc=f"[Rank {rank}] Extracting",
            disable=(rank != 0)
        )):
            # Measure dataloader wait time
            _t_io_end = time.time()
            _t_io_batch = _t_io_end - _t_batch_start
            _t_io_total += _t_io_batch
            if _t_io_batch > 2.0:
                _io_stall_count += 1

            _t_compute_start = time.time()

            pixel_values = pixel_values.to(device)
            if model_dtype_str == 'bfloat16':
                pixel_values = pixel_values.to(torch.bfloat16)

            # ============================================================
            # v2.3: Inner extraction wrapped in OOM guard callable
            # ============================================================
            def _extract_batch(cur_forward_bs, cur_gram_mb):
                """Forward + gram + pooling for one batch. Used by OOM guard."""
                nonlocal pixel_values, batch_idx

                # Forward pass through DINOv3
                # NOTE: output_hidden_states=False (default) saves significant VRAM
                # by not storing all intermediate layer outputs. We only need last_hidden_state.
                if use_autocast:
                    with torch.amp.autocast(device_type='xpu', dtype=torch.bfloat16):
                        outputs = model(pixel_values)
                else:
                    outputs = model(pixel_values)

                # v2.3: NaN/Inf guard - fail fast on numerical issues (critical for 7B/HPLUS)
                if batch_idx == 0 or batch_idx % 500 == 0:
                    if not torch.isfinite(outputs.last_hidden_state).all():
                        nan_count = torch.isnan(outputs.last_hidden_state).sum().item()
                        inf_count = torch.isinf(outputs.last_hidden_state).sum().item()
                        raise RuntimeError(
                            f"[Rank {rank}] Non-finite values in model output at batch {batch_idx}: "
                            f"NaN={nan_count}, Inf={inf_count}. "
                            f"Check model dtype (current: {model_dtype_str}) — "
                            f"7B/HPLUS MUST use bfloat16, NOT float16."
                        )

                # 1. Extract CLS token (position 0)
                cls_token = outputs.last_hidden_state[:, 0, :]
                cls_token = F.normalize(cls_token.float(), p=2, dim=1)

                # 2. Extract patch tokens - SKIP registers (indices 1-4)
                # DINOv3 token structure: [CLS, reg1, reg2, reg3, reg4, patch1, patch2, ...]
                num_registers = model.config.num_register_tokens  # Should be 4
                patch_tokens = outputs.last_hidden_state[:, 1 + num_registers:, :].float()

                # v2.3: Token count HARD-FAIL (was silent warning - continuing silently poisons dataset)
                if batch_idx == 0:
                    actual_patches = patch_tokens.shape[1]
                    if rank == 0:
                        print(f"\n[VERIFICATION] Token structure:")
                        print(f"  - Total tokens: {outputs.last_hidden_state.shape[1]}")
                        print(f"  - CLS token: index 0")
                        print(f"  - Register tokens: indices 1-{num_registers} (DISCARDED)")
                        print(f"  - Patch tokens: indices {1+num_registers}+ ({actual_patches} patches)")
                        print(f"  - Expected patches: {n_patches}")

                        # v2.3: Token-norm probe - confirms DINOv3 layout [CLS, REG..., PATCH...]
                        # If the model ever changed token ordering, norms will look anomalous
                        assert num_registers == 4, (
                            f"Unexpected register token count for DINOv3: got {num_registers}, expected 4"
                        )
                        hs = outputs.last_hidden_state[0].float()  # first image in batch
                        n_probe = min(1 + num_registers + 2, hs.shape[0])  # CLS + regs + 2 patches
                        norms = [hs[i].norm().item() for i in range(n_probe)]
                        labels = ['CLS'] + [f'REG{i}' for i in range(num_registers)] + [f'PATCH{i}' for i in range(n_probe - 1 - num_registers)]
                        print(f"  - Token norms [{model_name}] (first image): {' | '.join(f'{l}={n:.2f}' for l, n in zip(labels, norms))}")

                    if actual_patches != n_patches:
                        raise RuntimeError(
                            f"Patch count mismatch! Got {actual_patches}, expected {n_patches}. "
                            f"Check resolution ({resolution}) / patch_size ({patch_size}) / model config."
                        )

                # 3. Compute CORRECTED Gram descriptors (P @ P^T) - MICRO-BATCHED
                current_batch_size = patch_tokens.shape[0]
                gram768_list = []
                gram2048_list = []

                effective_gram_mb = min(cur_gram_mb, current_batch_size)
                for mb_start in range(0, current_batch_size, effective_gram_mb):
                    mb_end = min(mb_start + effective_gram_mb, current_batch_size)
                    patch_mb = patch_tokens[mb_start:mb_end]

                    gram768_mb = compute_gram_descriptor_corrected(patch_mb, gram_dims[0], random_seed=seed)
                    gram2048_mb = compute_gram_descriptor_corrected(patch_mb, gram_dims[1], random_seed=seed)

                    gram768_list.append(gram768_mb.cpu().numpy())
                    gram2048_list.append(gram2048_mb.cpu().numpy())

                gram768 = np.concatenate(gram768_list, axis=0)
                gram2048 = np.concatenate(gram2048_list, axis=0)

                # 4. Compute mean pooled (DETERMINISTIC - DINOv3 paper recommendation)
                mean_pooled = patch_tokens.mean(dim=1)  # (batch, embed_dim)
                mean_pooled = F.normalize(mean_pooled, p=2, dim=1)

                # 5. Spatial Pyramid Pooling (v2.2+ - optional)
                spp_result = None
                if spp_enabled:
                    spp_result = get_spatial_pyramid(patch_tokens, grid_size=spp_grid_size)

                return cls_token, gram768, gram2048, mean_pooled, spp_result

            # v2.3: Execute with runtime OOM guard
            result, batch_size, gram_microbatch_size, oom_err = run_with_oom_fallback(
                fn=_extract_batch,
                model_name=model_key,
                device=device,
                batch_index=batch_idx,
                forward_bs=batch_size,
                gram_mb=gram_microbatch_size,
                min_forward_bs=int(cfg['extraction'].get('autotune_min_forward_batch', 1)),
                min_gram_mb=int(cfg['extraction'].get('autotune_min_gram_microbatch', 1)),
                max_retries=2,
                priority=cfg['extraction'].get('autotune_priority', 'gram_then_forward'),
                rank=rank,
            )

            if oom_err is not None:
                raise RuntimeError(
                    f"[Rank {rank}] Unrecoverable error at batch {batch_idx} after OOM fallback: {oom_err}"
                )

            cls_token, gram768, gram2048, mean_pooled, spp_result = result

            all_cls.append(cls_token.cpu().numpy())
            all_gram768.append(gram768)
            all_gram2048.append(gram2048)
            all_mean_pooled.append(mean_pooled.cpu().numpy())

            if spp_result is not None:
                all_spp.append(spp_result.cpu().numpy())

            # Store paths
            all_paths.extend(paths)

            # v2.3: Accumulate compute time and reset dataloader timer
            _t_compute_total += time.time() - _t_compute_start
            _t_batch_start = time.time()

            # Progress update + telemetry (v2.3: every 10 batches, time-gated anyway)
            if batch_idx % 10 == 0:
                xpu_monitor.maybe_sample()
                if rank == 0 and batch_idx % 100 == 0:
                    elapsed = time.time() - start_time
                    processed = (batch_idx + 1) * batch_size
                    rate = processed / elapsed if elapsed > 0 else 0
                    remaining = (len(rank_images) - processed) / rate if rate > 0 else 0
                    print(f"  Progress: {processed:,}/{len(rank_images):,} "
                          f"({rate:.1f} img/s, ETA: {remaining/60:.1f} min)")

            # v2.5: Periodic checkpoint save
            global_batch_idx = batch_idx + _resume_batch_offset
            if checkpoint_interval > 0 and (batch_idx + 1) % checkpoint_interval == 0:
                save_checkpoint(save_dir, all_cls, all_gram768, all_gram2048,
                                all_mean_pooled, all_spp, all_paths,
                                global_batch_idx, spp_enabled, rank=rank)

            # v2.5: Signal-triggered checkpoint (SIGUSR1 from SLURM pre-wall-time)
            if _CHECKPOINT_REQUESTED:
                save_checkpoint(save_dir, all_cls, all_gram768, all_gram2048,
                                all_mean_pooled, all_spp, all_paths,
                                global_batch_idx, spp_enabled, rank=rank)
                print(f"[Rank {rank}] Signal checkpoint saved at batch {global_batch_idx} "
                      f"({len(all_paths)} images). Exiting with code 42.", flush=True)
                sys.exit(42)  # Special exit code: "checkpointed, needs resume"

    # Final telemetry sample before saving
    xpu_monitor.maybe_sample(force=True)

    # v2.3: I/O vs compute summary
    _t_wall = time.time() - start_time
    _t_other = max(0.0, _t_wall - _t_io_total - _t_compute_total)
    print(f"\n[Rank {rank}] I/O vs Compute breakdown:")
    print(f"  Wall time:       {_t_wall:.1f}s")
    print(f"  Dataloader wait: {_t_io_total:.1f}s ({100*_t_io_total/_t_wall:.1f}%)")
    print(f"  Compute (fwd+gram+pool): {_t_compute_total:.1f}s ({100*_t_compute_total/_t_wall:.1f}%)")
    print(f"  Other (overhead): {_t_other:.1f}s ({100*_t_other/_t_wall:.1f}%)")
    print(f"  Dataloader stalls (>2s): {_io_stall_count}")
    if _t_io_total > _t_compute_total and _t_io_total > 0.3 * _t_wall:
        print(f"  WARNING: I/O-bound — dataloader wait dominates. Consider more workers or faster storage.")

    # Concatenate results
    cls_embeddings = np.concatenate(all_cls, axis=0)
    gram768 = np.concatenate(all_gram768, axis=0)
    gram2048 = np.concatenate(all_gram2048, axis=0)
    mean_pooled = np.concatenate(all_mean_pooled, axis=0)
    spp_embeddings = np.concatenate(all_spp, axis=0) if spp_enabled else None

    elapsed_total = time.time() - start_time
    print(f"[Rank {rank}] Extraction complete: {len(cls_embeddings):,} images in {elapsed_total/60:.1f} min")

    # =========================================================================
    # v2.3: Rank-local shape + length audit (item 5)
    # Assert all features have consistent first dimension and expected second dim
    # =========================================================================
    n_images_rank = len(all_paths)
    features_to_audit = {
        'cls_embeddings': (cls_embeddings, embed_dim),
        'gram768': (gram768, gram_dims[0]),
        'gram2048': (gram2048, gram_dims[1]),
        'mean_pooled': (mean_pooled, embed_dim),
    }
    if spp_embeddings is not None:
        features_to_audit['spatial_pyramid'] = (spp_embeddings, spp_grid_size * spp_grid_size * embed_dim)

    for feat_name, (feat_arr, expected_dim) in features_to_audit.items():
        if feat_arr.shape[0] != n_images_rank:
            raise RuntimeError(
                f"[Rank {rank}] PRE-SAVE AUDIT FAILED: {feat_name}.shape[0]={feat_arr.shape[0]} "
                f"!= len(paths)={n_images_rank}. Data corruption detected."
            )
        if feat_arr.shape[1] != expected_dim:
            raise RuntimeError(
                f"[Rank {rank}] PRE-SAVE AUDIT FAILED: {feat_name}.shape[1]={feat_arr.shape[1]} "
                f"!= expected {expected_dim}. Feature dimension mismatch."
            )

    print(f"[Rank {rank}] Pre-save audit PASSED: {n_images_rank} images, "
          f"{len(features_to_audit)} features all consistent.")

    # Save results
    output_dir = Path(output_dir)
    # save_dir already computed early in function (v2.5 checkpoint support)

    # File suffix for multi-GPU within a single shard (rank-level parallelism)
    if world_size > 1:
        rank_suffix = f"_rank{rank}"
    else:
        rank_suffix = ""

    np.save(save_dir / f"cls_embeddings{rank_suffix}.npy", cls_embeddings)
    np.save(save_dir / f"gram768{rank_suffix}.npy", gram768)
    np.save(save_dir / f"gram2048{rank_suffix}.npy", gram2048)
    np.save(save_dir / f"mean_pooled{rank_suffix}.npy", mean_pooled)
    if spp_embeddings is not None:
        np.save(save_dir / f"spatial_pyramid{rank_suffix}.npy", spp_embeddings)

    with open(save_dir / f"paths{rank_suffix}.json", 'w') as f:
        json.dump(all_paths, f)

    # Save metadata - v2.3: only rank 0 writes (prevents overwrites in shard mode)
    if rank == 0 or (world_size == 1):
        # v2.3: include projection matrix hashes for reproducibility verification
        proj_hashes = get_projection_info()

        metadata = {
            'model': model_name,
            'model_key': model_key,
            'embed_dim': embed_dim,
            'n_patches': n_patches,
            'resolution': resolution,
            'total_images': total_images,
            'extraction_type': 'COMPLETE_FEATURES_CORRECTED',
            'pipeline_version': 'v2.5',
            'features_extracted': {
                'cls_embeddings': f'({embed_dim},) - Global semantic (CLS token)',
                'gram768': '(768,) - Patch-space texture (P @ P^T, CORRECTED)',
                'gram2048': '(2048,) - Patch-space texture (P @ P^T, CORRECTED)',
                'mean_pooled': f'({embed_dim},) - Deterministic patch aggregation (mean)',
                **(
                    {'spatial_pyramid': f'({spp_grid_size * spp_grid_size * embed_dim},) - SPP grid_size={spp_grid_size}'}
                    if spp_enabled else {}
                ),
            },
            'spatial_pyramid_enabled': spp_enabled,
            'gram_formula': 'G = X @ X^T (patch-space, L2-normalized)',
            'gram_upper_tri_elements': n_patches * (n_patches - 1) // 2,
            'projection_hashes': proj_hashes,
            'reproducibility': '100% deterministic (no random initialization)',
            'extraction_time_seconds': elapsed_total,
            'extraction_date': time.strftime('%Y-%m-%d %H:%M:%S'),
            'world_size': world_size,
            'shard_id': shard_id,
            'num_shards': num_shards,
            'reference': 'DINOv3 (Oquab et al., 2025) - arXiv:2508.10104',
            # v2.3: Preprocessing provenance for reproducibility
            'preprocessing': {
                'resize_backend': 'PIL',
                'resize_resample': 'LANCZOS',
                'input_resolution': resolution,
                'normalization_mean': [0.485, 0.456, 0.406],
                'normalization_std': [0.229, 0.224, 0.225],
            },
        }

        with open(save_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

    # v2.5: Clean up checkpoint files after successful save
    cleanup_checkpoint(save_dir)

    # Write completion marker - v2.3: only rank 0 writes to avoid race
    if rank == 0 or (world_size == 1):
        (save_dir / '.extraction_complete').write_text(
            f"shard={shard_id} images={len(cls_embeddings)} model={model_key}\n"
        )

    print(f"\n{'='*70}")
    print(f"SAVED ALL FEATURES TO: {save_dir}")
    print(f"{'='*70}")
    print(f"  - cls_embeddings: {cls_embeddings.shape}")
    print(f"  - gram768:        {gram768.shape}")
    print(f"  - gram2048:       {gram2048.shape}")
    print(f"  - mean_pooled:    {mean_pooled.shape}")
    print(f"{'='*70}")

    # Aggregate telemetry (rank 0 only, after all ranks would have written)
    if rank == 0:
        summarize_telemetry(str(output_dir), str(output_dir / "telemetry_summary.json"))
        print(f"  - telemetry_summary.json written")


def validate_rank_file(path: Path) -> tuple:
    """Validate a rank file for data integrity.

    Returns:
        (is_valid, error_message, num_samples)
    """
    try:
        arr = np.load(path)

        # Check for NaN
        nan_count = np.isnan(arr).sum()
        if nan_count > 0:
            return False, f"Contains {nan_count} NaN values", len(arr)

        # Check for Inf
        inf_count = np.isinf(arr).sum()
        if inf_count > 0:
            return False, f"Contains {inf_count} Inf values", len(arr)

        # Check for all zeros (corrupt)
        if np.all(arr == 0):
            return False, "All values are zero (likely corrupt)", len(arr)

        # Check for reasonable values (no extreme outliers)
        max_abs = np.abs(arr).max()
        if max_abs > 1e6:
            return False, f"Extreme values detected (max={max_abs:.2e})", len(arr)

        return True, None, len(arr)

    except Exception as e:
        return False, f"Failed to load: {e}", 0


def merge_shard_dirs(output_dir: Path, num_shards: int, cleanup: bool = False):
    """Merge per-shard subdirectory files into single files in output_dir.

    Expects structure: output_dir/shard_0/cls_embeddings.npy, shard_1/..., etc.

    Args:
        output_dir: Parent directory containing shard_X subdirectories
        num_shards: Number of shards to merge
        cleanup: If True, delete shard directories after successful merge
    """
    output_dir = Path(output_dir)
    print(f"\nMerging {num_shards} shard directories...")

    # v2.3: Auto-discover features from shard_0 (handles SPP and future additions)
    base_features = ['cls_embeddings', 'gram768', 'gram2048', 'mean_pooled']
    shard_0_dir = output_dir / "shard_0"
    extra_features = []
    if shard_0_dir.exists():
        for f in sorted(shard_0_dir.glob("*.npy")):
            feat = f.stem
            if feat not in base_features and not feat.startswith("paths"):
                extra_features.append(feat)
    all_features = base_features + extra_features
    if extra_features:
        print(f"  Auto-discovered extra features: {extra_features}")

    # Validate all shard directories and files
    missing = []
    corrupt = []
    total_samples = 0

    print("\n[VALIDATION] Checking shard integrity...")
    for shard_id in range(num_shards):
        shard_dir = output_dir / f"shard_{shard_id}"
        if not shard_dir.exists():
            missing.append(f"shard_{shard_id}/ (directory)")
            continue

        for feature_name in all_features:
            path = shard_dir / f"{feature_name}.npy"
            if not path.exists():
                missing.append(f"shard_{shard_id}/{feature_name}.npy")
            else:
                is_valid, error, num_samples = validate_rank_file(path)
                if not is_valid:
                    corrupt.append(f"shard_{shard_id}/{feature_name}: {error}")
                elif feature_name == 'cls_embeddings':
                    total_samples += num_samples

    if missing:
        print(f"\n  ERROR: Missing {len(missing)} files/directories. Cannot merge.")
        for m in missing[:10]:
            print(f"    - {m}")
        if len(missing) > 10:
            print(f"    ... and {len(missing) - 10} more")
        return False

    if corrupt:
        print(f"\n  ERROR: Found {len(corrupt)} corrupt files. Cannot merge.")
        for c in corrupt[:10]:
            print(f"    - {c}")
        if len(corrupt) > 10:
            print(f"    ... and {len(corrupt) - 10} more")
        return False

    print(f"  All {num_shards} shards validated ({num_shards * len(all_features)} feature files)")
    print(f"  Total samples to merge: {total_samples:,}")

    # Merge each feature type
    print("\n[MERGE] Concatenating shard files...")
    for feature_name in all_features:
        parts = []
        for shard_id in range(num_shards):
            path = output_dir / f"shard_{shard_id}" / f"{feature_name}.npy"
            parts.append(np.load(path))

        merged = np.concatenate(parts, axis=0)
        np.save(output_dir / f"{feature_name}.npy", merged)
        print(f"  Merged {feature_name}: {merged.shape}")

    # Merge paths
    paths_all = []
    for shard_id in range(num_shards):
        path = output_dir / f"shard_{shard_id}" / "paths.json"
        if path.exists():
            with open(path) as f:
                paths_all.extend(json.load(f))

    if paths_all:
        with open(output_dir / "paths.json", 'w') as f:
            json.dump(paths_all, f)
        print(f"  Merged paths: {len(paths_all)} entries")

    # Copy shard metadata from shard_0 (do NOT overwrite extraction_metadata.json)
    metadata_src = output_dir / "shard_0" / "metadata.json"
    if metadata_src.exists():
        import shutil
        shutil.copy2(metadata_src, output_dir / "shard_metadata.json")
        print(f"  Copied shard metadata from shard_0")

    print("Merge complete!")

    if cleanup:
        import shutil
        print("\nCleaning up shard directories...")
        for shard_id in range(num_shards):
            shard_dir = output_dir / f"shard_{shard_id}"
            if shard_dir.exists():
                shutil.rmtree(shard_dir)
        print(f"  Removed {num_shards} shard directories")
    else:
        print("\n[INFO] Shard directories preserved. Use --cleanup to remove after validation.")

    return True


def merge_rank_files(output_dir: Path, world_size: int, cleanup: bool = False):
    """Merge per-rank files into single files (legacy flat-file format).

    Args:
        output_dir: Directory containing rank files
        world_size: Number of ranks to merge
        cleanup: If True, delete rank files after successful merge
    """
    output_dir = Path(output_dir)

    # Auto-detect: if shard directories exist, delegate to merge_shard_dirs
    shard_dir_0 = output_dir / "shard_0"
    if shard_dir_0.exists():
        print("Detected shard subdirectories, using shard-based merge...")
        return merge_shard_dirs(output_dir, world_size, cleanup)

    print(f"\nMerging {world_size} rank files...")

    # Auto-discover features from rank 0 files (handles SPP and future additions)
    base_features = ['cls_embeddings', 'gram768', 'gram2048', 'mean_pooled']
    extra_features = []
    for f in sorted(output_dir.glob("*_rank0.npy")):
        feat = f.stem.replace("_rank0", "")
        if feat not in base_features:
            extra_features.append(feat)
    all_features = base_features + extra_features
    if extra_features:
        print(f"  Auto-discovered extra features: {extra_features}")

    # Validate all rank files
    missing = []
    corrupt = []
    total_samples = 0

    print("\n[VALIDATION] Checking data integrity...")
    for feature_name in all_features:
        for rank in range(world_size):
            path = output_dir / f"{feature_name}_rank{rank}.npy"
            if not path.exists():
                missing.append(f"{feature_name}_rank{rank}")
            else:
                is_valid, error, num_samples = validate_rank_file(path)
                if not is_valid:
                    corrupt.append(f"{feature_name}_rank{rank}: {error}")
                elif feature_name == 'cls_embeddings':
                    total_samples += num_samples

    if missing:
        print(f"\n  ERROR: Missing {len(missing)} rank files. Cannot merge.")
        print(f"  Missing: {missing[:10]}{'...' if len(missing) > 10 else ''}")
        return False

    if corrupt:
        print(f"\n  ERROR: Found {len(corrupt)} corrupt rank files. Cannot merge.")
        for c in corrupt[:10]:
            print(f"    - {c}")
        return False

    print(f"  All {world_size * len(all_features)} rank files validated successfully")
    print(f"  Total samples to merge: {total_samples:,}")

    # Merge each feature type
    print("\n[MERGE] Concatenating rank files...")
    for feature_name in all_features:
        parts = []
        for rank in range(world_size):
            path = output_dir / f"{feature_name}_rank{rank}.npy"
            parts.append(np.load(path))

        merged = np.concatenate(parts, axis=0)
        np.save(output_dir / f"{feature_name}.npy", merged)
        print(f"  Merged {feature_name}: {merged.shape}")

    # Merge paths
    paths_all = []
    for rank in range(world_size):
        path = output_dir / f"paths_rank{rank}.json"
        if path.exists():
            with open(path) as f:
                paths_all.extend(json.load(f))

    if paths_all:
        with open(output_dir / "paths.json", 'w') as f:
            json.dump(paths_all, f)
        print(f"  Merged paths: {len(paths_all)} entries")

    print("Merge complete!")

    if cleanup:
        print("\nCleaning up rank files...")
        removed = 0
        for feature_name in all_features:
            for rank in range(world_size):
                path = output_dir / f"{feature_name}_rank{rank}.npy"
                if path.exists():
                    path.unlink()
                    removed += 1
        for rank in range(world_size):
            path = output_dir / f"paths_rank{rank}.json"
            if path.exists():
                path.unlink()
                removed += 1
        print(f"  Removed {removed} rank files")
    else:
        print("\n[INFO] Rank files preserved. Use --cleanup to remove after validation.")

    return True


def main():
    # Determine default config path
    script_dir = Path(__file__).resolve().parent
    default_config = str(script_dir / '..' / 'extraction_config.json')

    parser = argparse.ArgumentParser(
        description='Complete DINOv3 Feature Extraction (CORRECTED Gram)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Single GPU:
    python extract_dinov3_complete.py --model base --output /path/to/output

  Multi-GPU with mpirun:
    mpirun -n 8 python extract_dinov3_complete.py --model large --output /path/to/output

  Merge only (after distributed extraction):
    python extract_dinov3_complete.py --model base --output /path/to/output --merge-only
        """
    )
    parser.add_argument('--config', type=str, default=default_config,
                        help='Path to extraction_config.json')
    parser.add_argument('--model', type=str, required=True,
                        help='DINOv3 model variant')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory for embeddings')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size per GPU (default: auto-detect from VRAM)')
    parser.add_argument('--resolution', type=int, default=None,
                        help='Input image resolution (default: from config)')
    parser.add_argument('--merge-only', action='store_true',
                        help='Only merge existing rank files')
    parser.add_argument('--shard-id', type=int, default=0,
                        help='Job-level shard ID (0 to num-shards-1) for multi-node dataset splitting')
    parser.add_argument('--num-shards', type=int, default=1,
                        help='Total number of job-level shards for multi-node dataset splitting')
    parser.add_argument('--retry-attempt', type=int, default=1,
                        help='Retry attempt number (1=first try, increases safety margin on retries)')
    parser.add_argument('--no-merge', action='store_true',
                        help='Skip barrier and merge (for multi-node DDP to avoid segfaults)')
    parser.add_argument('--spp', action='store_true',
                        help='Enable Spatial Pyramid Pooling (overrides config)')
    parser.add_argument('--cleanup', action='store_true',
                        help='Delete rank files after merge (only with --merge-only)')
    parser.add_argument('--world-size', type=int, default=None,
                        help='World size for --merge-only (default: auto-detect from env)')
    parser.add_argument('--checkpoint-interval', type=int, default=None,
                        help='Save checkpoint every N batches (default: from config or 50, 0=disabled)')

    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)

    # Validate model choice against config
    available_models = list(cfg['models'].keys())
    if args.model not in available_models:
        print(f"ERROR: Model '{args.model}' not in config. Available: {available_models}")
        sys.exit(1)

    # Resolve resolution from config if not overridden
    resolution = args.resolution or cfg['extraction']['resolution']

    # CLI --spp overrides config spatial_pyramid.enabled
    if args.spp:
        cfg.setdefault('extraction', {}).setdefault('spatial_pyramid', {})['enabled'] = True
        cfg['extraction']['spatial_pyramid'].setdefault('grid_size', 2)

    # v2.5: Resolve checkpoint interval (CLI > config > default 50)
    checkpoint_interval = args.checkpoint_interval
    if checkpoint_interval is None:
        checkpoint_interval = int(cfg['extraction'].get('checkpoint_interval_batches', 50))
    # Write resolved value back to cfg so extract_all_features() can read it
    cfg.setdefault('extraction', {})['checkpoint_interval_batches'] = checkpoint_interval

    # v2.5: Register signal handlers for graceful checkpoint on SLURM wall time
    signal.signal(signal.SIGUSR1, _checkpoint_signal_handler)
    signal.signal(signal.SIGTERM, _checkpoint_signal_handler)

    # Check for distributed environment
    rank = int(os.environ.get('RANK', os.environ.get('PMI_RANK', '0')))
    world_size = args.world_size or int(os.environ.get('WORLD_SIZE', os.environ.get('PMI_SIZE', '1')))

    # v2.5: Set global rank for signal handler logging
    global _CHECKPOINT_RANK
    _CHECKPOINT_RANK = rank

    if args.merge_only:
        # For merge-only, detect world_size from existing files if not specified
        if args.world_size is None:
            output_dir = Path(args.output)
            # Try shard directories first (v2.1 format)
            shard_dirs = sorted(output_dir.glob("shard_*"))
            if shard_dirs:
                world_size = len(shard_dirs)
                print(f"Auto-detected world_size={world_size} from shard directories")
            else:
                # Fall back to rank files (legacy format)
                rank_files = list(output_dir.glob("cls_embeddings_rank*.npy"))
                if rank_files:
                    world_size = len(rank_files)
                    print(f"Auto-detected world_size={world_size} from rank files")
                else:
                    print("ERROR: No shard directories or rank files found and --world-size not specified")
                    return
        output_path = Path(args.output)
        merge_success = merge_rank_files(output_path, world_size, cleanup=args.cleanup)

        # Create top-level .extraction_complete marker after successful merge
        if merge_success:
            marker_path = output_path / '.extraction_complete'
            # Count total images from merged cls_embeddings
            cls_path = output_path / 'cls_embeddings.npy'
            total_images = 0
            if cls_path.exists():
                cls_data = np.load(cls_path, mmap_mode='r')
                total_images = cls_data.shape[0]

            from datetime import datetime
            marker_content = {
                'merged_at': datetime.now().isoformat(),
                'shards': world_size,
                'total_images': total_images,
                'model': args.model,
                'config': args.config,
            }
            with open(marker_path, 'w') as f:
                json.dump(marker_content, f, indent=2)
            print(f"\n✓ Created .extraction_complete marker: {total_images:,} images from {world_size} shards")
        else:
            print("\n✗ Merge failed - no .extraction_complete marker created")
            sys.exit(1)
        return

    # Initialize distributed if needed
    # PyTorch 2.9: Try CCL backend first (Intel), fall back to gloo
    if world_size > 1:
        try:
            import torch.distributed as dist

            # Try to import oneccl bindings (may still be available for transition)
            backend = 'gloo'  # Default fallback
            try:
                import oneccl_bindings_for_pytorch
                backend = 'ccl'
            except ImportError:
                pass  # Use gloo

            dist.init_process_group(
                backend=backend,
                init_method='env://',
                rank=rank,
                world_size=world_size,
            )

            if rank == 0:
                print(f"Distributed initialized: {world_size} GPUs with {backend.upper()} backend")
        except Exception as e:
            print(f"Warning: Could not initialize distributed ({e})")
            print("Running in single-GPU mode")
            world_size = 1
            rank = 0

    # Set XPU device (REQUIRED - no CPU fallback)
    if not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
        print("ERROR: XPU not available! Check PyTorch/IPEX installation.")
        print(f"  torch version: {torch.__version__}")
        print(f"  hasattr(torch, 'xpu'): {hasattr(torch, 'xpu')}")
        if hasattr(torch, 'xpu'):
            print(f"  torch.xpu.is_available(): {torch.xpu.is_available()}")
        sys.exit(1)

    xpu_device_count = torch.xpu.device_count()
    torch.xpu.set_device(rank % xpu_device_count)
    device = torch.device(f'xpu:{rank % xpu_device_count}')

    # Discover GPU info
    gpu_info = discover_gpu_info(device)
    if rank == 0:
        print(f"GPU: {gpu_info['device_name']}, VRAM: {gpu_info['vram_total_mb']} MB, Mode: {gpu_info['gpu_mode']}")

    # Compute batch size: CLI > per-model config > auto-compute
    model_cfg = cfg['models'][args.model]

    if args.batch_size is not None:
        # CLI argument takes precedence
        batch_size = args.batch_size
    elif 'batch_size' in model_cfg:
        # Use per-model configured batch size
        batch_size = model_cfg['batch_size']
        if rank == 0:
            print(f"Using configured batch size: {batch_size} (from config models.{args.model}.batch_size)")
    else:
        # Auto-compute from VRAM
        # Estimate num_params from embed_dim (rough heuristic)
        embed_dim = model_cfg['embed_dim']
        # Approximate parameter count based on known models
        approx_params = {384: 86e6, 768: 87e6, 1024: 304e6, 1280: 632e6, 4096: 7000e6}
        num_params = approx_params.get(embed_dim, embed_dim * 200000)

        # Adaptive safety margin: increases on retry attempts to avoid persistent OOM
        base_margin = cfg['extraction'].get('vram_safety_margin', 0.2)
        margin_step = cfg['extraction'].get('vram_safety_margin_step', 0.05)
        effective_margin = base_margin + (args.retry_attempt - 1) * margin_step
        effective_margin = min(effective_margin, 0.5)  # Cap at 50% (use at least 50% of VRAM)

        batch_size = compute_batch_size(
            vram_mb=gpu_info['vram_total_mb'],
            embed_dim=embed_dim,
            num_params=int(num_params),
            dtype=model_cfg.get('dtype', 'float32'),
            resolution=resolution,
            patch_size=model_cfg['patch_size'],
            safety_margin=effective_margin,
        )
        if rank == 0:
            if args.retry_attempt > 1:
                print(f"Retry attempt {args.retry_attempt}: increased safety margin to {effective_margin:.1%} (utilization: {(1-effective_margin)*100:.0f}%)")
            print(f"Dynamic batch size: {batch_size} (computed from {gpu_info['vram_total_mb']} MB VRAM)")

    # Set global seeds and deterministic mode (strict reproducibility)
    seed = cfg['extraction']['seed']
    set_deterministic_mode(seed)
    if rank == 0:
        print(f"Deterministic mode enabled (seed={seed})")

    # Run extraction
    extract_all_features(
        model_key=args.model,
        output_dir=Path(args.output),
        cfg=cfg,
        batch_size=batch_size,
        resolution=resolution,
        rank=rank,
        world_size=world_size,
        device=device,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        gpu_info=gpu_info,
    )

    # Merge on rank 0 (skip if --no-merge to avoid barrier segfaults in multi-node)
    if world_size > 1 and not args.no_merge:
        import torch.distributed as dist
        try:
            dist.barrier()
            if rank == 0:
                merge_rank_files(Path(args.output), world_size)
        except Exception as e:
            print(f"[Rank {rank}] Warning: barrier/merge failed: {e}")
        finally:
            try:
                dist.destroy_process_group()
            except:
                pass
    elif world_size > 1 and args.no_merge:
        # Skip barrier (known to cause segfaults with Gloo in multi-node)
        # User should run merge separately with --merge-only
        if rank == 0:
            print("\n[INFO] Skipping merge (--no-merge). Run with --merge-only after validating rank files.")

        # CRITICAL: Staggered cleanup to avoid Level Zero race condition during shutdown
        # Multiple processes on same node exiting simultaneously causes segfaults
        import gc
        import torch.distributed as dist

        # Compute local_rank (rank within node) for staggered cleanup
        gpus_per_node = 4  # COMPOSITE mode
        local_rank = rank % gpus_per_node

        # Stagger cleanup: each local_rank waits before cleanup
        cleanup_delay = local_rank * 2.0  # 2 seconds between ranks on same node
        time.sleep(cleanup_delay)

        # Explicit XPU cleanup before Python shutdown
        try:
            device = torch.device(f"xpu:{local_rank}")
            torch.xpu.synchronize(device)
            torch.xpu.empty_cache()
        except Exception:
            pass

        # Force garbage collection
        gc.collect()

        # Destroy process group
        try:
            dist.destroy_process_group()
        except Exception:
            pass

        # CRITICAL WORKAROUND: Use os._exit(0) to skip Python atexit handlers
        # The Level Zero driver crashes during normal Python shutdown when multiple
        # processes on the same node exit simultaneously. os._exit() bypasses this.
        os._exit(0)


if __name__ == '__main__':
    main()
