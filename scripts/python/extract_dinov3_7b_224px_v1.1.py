#!/usr/bin/env python3
"""
DINOv3-7B CLS Embedding Extraction at 224x224px - Resolution Control Experiment v1.1
=====================================================================================
v1.1: Added TDP-based dynamic batch sizing via xpu-smi power monitoring (from v2.5).
      Binary search warmup to find optimal batch size for target TDP (default: 90% = 540W).

Extracts CLS tokens from DINOv3-7B at 224x224px input resolution.

Purpose: Resolution confound control for the paper.
  - DINOv3-7B standard run: 512x512px (1024 patches per image)
  - This run: 224x224px (196 patches per image)
  - BioCLIP-2 comparison: 224x224px
  - Controlling resolution isolates model capacity from input detail

Geometry at 224px:
  - patch_size = 16 -> 224/16 = 14 patches per side
  - n_patches = 14x14 = 196 (vs 32x32 = 1024 at 512px)
  - token layout: [CLS, REG0-REG3, PATCH0...PATCH195] = 201 tokens
  - CLS index: 0; register tokens: indices 1-4; patches: 5-200

Architecture:
  - Model: facebook/dinov3-vit7b16-pretrain-lvd1689m
  - Embedding dim: 4096
  - Output: last_hidden_state[:, 0, :] -> (N, 4096)
  - L2-normalize in float32 BEFORE saving
  - torch.amp.autocast(device_type='xpu', dtype=torch.bfloat16)

Multi-GPU strategy: 4 independent processes, one per XPU device.
  Each rank processes a contiguous slice of the full image list,
  writes its own partial .npy file, then rank 0 merges all slices
  into the final cls_embeddings_224px.npy.

  MPI launch: mpirun -n 4 python3 -u extract_dinov3_7b_224px_v1.py
  Per-rank device: set via ONEAPI_DEVICE_SELECTOR="level_zero:$rank"
  Rank discovery: os.environ["PMI_RANK"] or "OMPI_COMM_WORLD_RANK"

Checkpointing: every CHECKPOINT_EVERY images, each rank saves a partial
  .npy file so the job can resume after an interrupted run.

Path alignment: uses the canonical paths.json from the 512px extraction
  to guarantee image ordering is byte-identical across all backbone runs.

Output directory:
  <CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/
  224px_resolution_control/

  cls_embeddings_224px.npy   (391,374 x 4096, float32, L2-normalized)
  paths.json                  (image path list for alignment verification)
  extraction_metadata.json    (run provenance)
  rank_N_partial.npy          (per-rank intermediate, deleted after merge)
  rank_N_checkpoint.json      (checkpoint progress, deleted after merge)
  corrupted_rank_N.log        (images that failed to load)

Seed: 42 (no stochastic operations, included for reproducibility records)

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

# ============================================================================
# CRITICAL: Set HF_HUB_OFFLINE BEFORE any transformers import.
# GPU nodes have no internet access. Without this, transformers attempts
# a network request that hangs for 30-60s before falling back to cache.
# ============================================================================
import os
os.environ["HF_HUB_OFFLINE"] = "1"
# HF_HOME is set by the SLURM script, but set a default here for safety
if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = "<CRESCO8_ROOT>/PFS/ltmp/huggingface_cache"

import json
import subprocess
import time
import sys
import random
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from datetime import datetime
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Tuple

# ============================================================================
# CONFIGURATION - all paths use full AFS paths
# ============================================================================

MODEL_ID = "facebook/dinov3-vit7b16-pretrain-lvd1689m"
EMBEDDING_DIM = 4096
INPUT_SIZE = 224          # 224 / patch_size=16 = 14 patches per side (196 total)
SEED = 42
NUM_WORKERS = 12          # Sweet spot for AFS filesystem DataLoader
CHECKPOINT_EVERY = 1000   # Batches between checkpoint saves (per rank)

# Canonical path order from the validated 512px extraction.
# Using the same path list ensures downstream alignment without a re-sort.
PATHS_JSON = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
    "/00_embeddings/dinov3_7b_ssl_v2.3_512px/paths.json"
)

# Image directory - must match what paths.json points to
IMAGE_BASE = "<CRESCO8_ROOT>/PFS/ltmp/ensemble_dataset_rjmv/images"

OUTPUT_BASE = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
    "/224px_resolution_control"
)

EXPECTED_TOTAL = 391_374

# ============================================================================
# REPRODUCIBILITY
# ============================================================================

def set_seed(seed: int):
    """Set all seeds for reproducibility records (no stochastic ops in extraction)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed(seed)
        torch.xpu.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

# ============================================================================
# MPI RANK DISCOVERY
# ============================================================================

def get_rank_and_world_size():
    """Discover MPI rank and world size from environment variables.

    Intel MPI sets PMI_RANK / PMI_SIZE.
    OpenMPI sets OMPI_COMM_WORLD_RANK / OMPI_COMM_WORLD_SIZE.
    Falls back to rank=0 / world_size=1 for single-process runs.
    """
    for rank_var, size_var in [
        ("PMI_RANK", "PMI_SIZE"),
        ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),
        ("MPI_LOCALRANKID", "MPI_LOCALNRANKS"),
        ("SLURM_PROCID", "SLURM_NTASKS"),
    ]:
        if rank_var in os.environ and size_var in os.environ:
            return int(os.environ[rank_var]), int(os.environ[size_var])
    return 0, 1

# ============================================================================
# IMAGE PROCESSOR
# ============================================================================

class SimpleImageProcessor:
    """PIL-based image processor with ImageNet normalization.

    Avoids torchvision dependency. Uses LANCZOS resampling for
    high-quality downscaling from high-resolution fish images.
    """

    def __init__(self, size: int = 224):
        self.size = size
        # ImageNet normalization (same as DINOv3 training)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        image = image.resize((self.size, self.size), Image.Resampling.LANCZOS)
        arr = np.array(image, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(arr.transpose(2, 0, 1))  # CHW


# ============================================================================
# DATASET
# ============================================================================

class FishDataset(Dataset):
    """Loads fish images in canonical path order.

    Returns (tensor, original_index) so each embedding can be placed at
    the correct position in the pre-allocated output array regardless of
    DataLoader drop_last or batch padding behaviour.
    """

    def __init__(
        self,
        paths: List[str],
        start_idx: int,
        processor: SimpleImageProcessor,
        corruption_log: Optional[str] = None,
    ):
        """
        Args:
            paths: List of absolute image paths for this rank's slice.
            start_idx: Offset of paths[0] in the full 391,374-image list.
            processor: Image pre-processing callable.
            corruption_log: Path to append corrupted image lines to.
        """
        self.paths = paths
        self.start_idx = start_idx
        self.processor = processor
        self.corruption_log = corruption_log

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, local_idx: int):
        global_idx = self.start_idx + local_idx
        path = self.paths[local_idx]
        try:
            img = Image.open(path).convert("RGB")
            # Guard against degenerate images (can occur in the ensemble dataset)
            if min(img.size) < 10:
                img = img.resize((self.processor.size, self.processor.size), Image.LANCZOS)
            tensor = self.processor(img)
            return tensor, global_idx
        except Exception as exc:
            print(f"[CORRUPT] idx={global_idx} path={path}: {exc}", flush=True)
            if self.corruption_log:
                try:
                    with open(self.corruption_log, "a") as fh:
                        fh.write(f"{global_idx}\t{path}\t{exc}\n")
                except Exception:
                    pass
            # Return zero vector; will be flagged in validation
            return torch.zeros(3, self.processor.size, self.processor.size), global_idx


# ============================================================================
# CHECKPOINT HELPERS
# ============================================================================

def load_checkpoint(rank: int, output_dir: str):
    """Load checkpoint for this rank. Returns last completed global index or -1."""
    ckpt_path = os.path.join(output_dir, f"rank_{rank}_checkpoint.json")
    if os.path.exists(ckpt_path):
        try:
            with open(ckpt_path) as fh:
                ckpt = json.load(fh)
            last_idx = int(ckpt.get("last_completed_idx", -1))
            print(f"[Rank {rank}] Checkpoint found: last_completed_idx={last_idx}", flush=True)
            return last_idx
        except Exception as exc:
            print(f"[Rank {rank}] Checkpoint load failed ({exc}), starting fresh.", flush=True)
    return -1


def save_checkpoint(rank: int, output_dir: str, last_idx: int, partial_npy: str):
    """Save checkpoint atomically (write tmp then rename)."""
    ckpt = {
        "rank": rank,
        "last_completed_idx": last_idx,
        "partial_npy": partial_npy,
        "timestamp": datetime.now().isoformat(),
    }
    tmp = os.path.join(output_dir, f"rank_{rank}_checkpoint.tmp.json")
    dst = os.path.join(output_dir, f"rank_{rank}_checkpoint.json")
    with open(tmp, "w") as fh:
        json.dump(ckpt, fh, indent=2)
    os.rename(tmp, dst)


# ============================================================================
# TDP-BASED DYNAMIC BATCH SIZING (from v2.5, adapted for CLS-only)
# ============================================================================

def query_xpu_power(device_id: int, timeout: float = 10.0, debug: bool = False) -> Optional[float]:
    """Query current power consumption (Watts) from xpu-smi for a specific device.

    Args:
        device_id: XPU device index (0-3 in COMPOSITE mode)
        timeout: Timeout in seconds for xpu-smi command
        debug: If True, print debug info on failure

    Returns:
        Power in Watts, or None if unavailable
    """
    env = os.environ.copy()
    # Remove ONEAPI_DEVICE_SELECTOR so xpu-smi can see all devices
    xpu_smi_env = {k: v for k, v in env.items() if k != 'ONEAPI_DEVICE_SELECTOR'}

    cmd = ["xpu-smi", "dump", "-d", str(device_id), "-m", "1,2,5,18", "-i", "1", "-n", "1"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=xpu_smi_env)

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


def measure_batch_power_cls(
    model: torch.nn.Module,
    processor,
    device: torch.device,
    sample_paths: List[str],
    batch_size: int,
    num_warmup: int = 2,
    num_measure: int = 3,
    rank: int = 0,
) -> Optional[float]:
    """Run the CLS extraction pipeline and measure power consumption.

    Simplified from v2.5: CLS-only (no Gram, no mean pooling).

    Returns:
        Average power in Watts during measurement, or None if failed
    """
    if len(sample_paths) < batch_size:
        return None

    local_dev = device.index if device.index is not None else 0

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

    def _run_cls_pipeline():
        """Run CLS extraction matching the real extraction loop."""
        with torch.no_grad():
            with torch.amp.autocast(device_type='xpu', dtype=torch.bfloat16):
                outputs = model(pixel_values=pixel_values)
            cls_raw = outputs.last_hidden_state[:, 0, :]
            cls_f32 = cls_raw.float()
            _ = F.normalize(cls_f32, p=2, dim=1)

    # Warmup
    try:
        for _ in range(num_warmup):
            _run_cls_pipeline()
            torch.xpu.synchronize(device)
    except Exception as e:
        if rank == 0:
            print(f"[TDP-AUTOTUNE] Warmup failed at batch_size={batch_size}: {e}")
        return None

    # Measurement: sample power DURING computation, not after sync
    power_readings = []
    try:
        for _ in range(num_measure):
            _run_cls_pipeline()
            # Read power NOW while GPU is still executing kernels
            power = query_xpu_power(local_dev)
            if power is not None:
                power_readings.append(power)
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
    model: torch.nn.Module,
    processor,
    device: torch.device,
    sample_paths: List[str],
    init_batch_size: int = 16,
    min_batch_size: int = 1,
    max_batch_size: int = 128,
    target_tdp_pct: float = 0.90,
    max_tdp_watts: float = 600.0,
    max_iterations: int = 6,
    rank: int = 0,
) -> Tuple[int, dict]:
    """Binary search for optimal batch size to hit target TDP.

    CLS-only variant (no Gram computation). For DINOv3-7B at 224px,
    the expected optimal batch size is higher than 512px due to shorter
    attention sequences (196 vs 1024 patches).

    Args:
        model: DINOv3 model (already on device)
        processor: Image processor
        device: XPU device
        sample_paths: Paths to sample images for testing
        init_batch_size: Initial/fallback batch size
        min_batch_size: Minimum allowed batch size
        max_batch_size: Maximum allowed batch size
        target_tdp_pct: Target TDP percentage (0.90 = 90%)
        max_tdp_watts: Maximum TDP in Watts (600W for Intel DC GPU Max 1550)
        max_iterations: Maximum binary search iterations
        rank: Process rank (for logging)

    Returns:
        (optimal_batch_size, info_dict)
    """
    target_power = target_tdp_pct * max_tdp_watts  # e.g., 540W
    tolerance = 0.05 * max_tdp_watts  # 30W tolerance band

    info = {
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
        if rank == 0:
            print(f"[TDP-AUTOTUNE] Insufficient samples, using batch_size={init_batch_size}")
        return init_batch_size, info

    # Test xpu-smi availability
    xpu_device_id = device.index if device.index is not None else 0
    if rank == 0:
        print(f"[TDP-AUTOTUNE] Testing xpu-smi for device_id={xpu_device_id}")
    test_power = query_xpu_power(xpu_device_id, debug=True)
    if test_power is None:
        info["fallback_reason"] = "xpu_smi_unavailable"
        if rank == 0:
            print(f"[TDP-AUTOTUNE] xpu-smi unavailable, using fallback batch_size={init_batch_size}")
        return init_batch_size, info

    if rank == 0:
        print(
            f"[TDP-AUTOTUNE] Starting: target={target_power:.0f}W "
            f"({target_tdp_pct*100:.0f}% of {max_tdp_watts:.0f}W)"
        )

    low = min_batch_size
    high = min(max_batch_size, len(sample_paths))
    best_bs = init_batch_size
    best_power = None
    best_diff = float('inf')

    for iteration in range(max_iterations):
        test_bs = (low + high) // 2
        if test_bs < min_batch_size:
            test_bs = min_batch_size

        if rank == 0:
            print(f"[TDP-AUTOTUNE] Iter {iteration+1}: batch_size={test_bs} (range [{low}, {high}])")

        # Clear GPU memory before testing new batch size
        torch.xpu.empty_cache()

        power = measure_batch_power_cls(
            model=model,
            processor=processor,
            device=device,
            sample_paths=sample_paths,
            batch_size=test_bs,
            rank=rank,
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
            if rank == 0:
                print(f"[TDP-AUTOTUNE] batch_size={test_bs} failed (OOM?), reducing upper bound")
            high = test_bs - 1
            if high < low:
                break
            continue

        diff = abs(power - target_power)
        if rank == 0:
            print(
                f"[TDP-AUTOTUNE] batch_size={test_bs} -> {power:.1f}W "
                f"(target: {target_power:.0f}W, diff: {diff:.1f}W)"
            )

        if diff < best_diff:
            best_diff = diff
            best_bs = test_bs
            best_power = power

        if diff <= tolerance:
            info["success"] = True
            info["final_batch_size"] = test_bs
            info["final_power_w"] = power
            if rank == 0:
                print(
                    f"[TDP-AUTOTUNE] SUCCESS: batch_size={test_bs} achieves {power:.1f}W "
                    f"(within {tolerance:.0f}W of target)"
                )
            return test_bs, info

        if power < target_power:
            low = test_bs + 1
        else:
            high = test_bs - 1

        if low > high:
            break

    info["final_batch_size"] = best_bs
    info["final_power_w"] = best_power
    info["success"] = best_power is not None

    if rank == 0:
        if best_power:
            print(f"[TDP-AUTOTUNE] Best: batch_size={best_bs} -> {best_power:.1f}W")
        else:
            print(f"[TDP-AUTOTUNE] Using fallback batch_size={best_bs}")

    return best_bs, info


# ============================================================================
# PER-RANK EXTRACTION
# ============================================================================

def extract_rank(rank: int, world_size: int, all_paths: List[str], device: torch.device):
    """Run CLS extraction for this rank's slice of the dataset.

    Writes:
      rank_{rank}_partial.npy  - (n_rank_images, 4096) float32 L2-normalized
      rank_{rank}_checkpoint.json - progress checkpoint
    """
    output_dir = OUTPUT_BASE
    os.makedirs(output_dir, exist_ok=True)

    N = len(all_paths)
    images_per_rank = N // world_size
    start = rank * images_per_rank
    end   = start + images_per_rank if rank < world_size - 1 else N
    rank_paths = all_paths[start:end]
    n_rank = len(rank_paths)

    partial_npy = os.path.join(output_dir, f"rank_{rank}_partial.npy")
    corruption_log = os.path.join(output_dir, f"corrupted_rank_{rank}.log")

    print(f"[Rank {rank}] Device: {device}", flush=True)
    print(f"[Rank {rank}] Processing indices {start}..{end-1} ({n_rank} images)", flush=True)

    # -----------------------------------------------------------------------
    # Check for existing partial output (allows resume without checkpoint)
    # -----------------------------------------------------------------------
    last_done_idx = load_checkpoint(rank, output_dir)
    # last_done_idx is a global index; convert to local offset
    resume_from_local = 0
    if last_done_idx >= start:
        resume_from_local = last_done_idx - start + 1
        print(f"[Rank {rank}] Resuming from local offset {resume_from_local}", flush=True)

    # -----------------------------------------------------------------------
    # Allocate or load partial embedding array
    # -----------------------------------------------------------------------
    if os.path.exists(partial_npy) and resume_from_local > 0:
        embeddings = np.load(partial_npy)
        if embeddings.shape != (n_rank, EMBEDDING_DIM):
            print(
                f"[Rank {rank}] WARNING: partial_npy shape {embeddings.shape} "
                f"does not match expected ({n_rank}, {EMBEDDING_DIM}). Resetting.",
                flush=True,
            )
            embeddings = np.zeros((n_rank, EMBEDDING_DIM), dtype=np.float32)
            resume_from_local = 0
    else:
        embeddings = np.zeros((n_rank, EMBEDDING_DIM), dtype=np.float32)
        resume_from_local = 0

    # -----------------------------------------------------------------------
    # Load model (CPU first, then move to XPU - avoids Level Zero race)
    # -----------------------------------------------------------------------
    hf_home = os.environ.get("HF_HOME", "<CRESCO8_ROOT>/PFS/ltmp/huggingface_cache")
    print(f"[Rank {rank}] Loading DINOv3-7B (bfloat16) from HF cache...", flush=True)
    t_load = time.time()

    from transformers import AutoModel
    model = AutoModel.from_pretrained(
        MODEL_ID,
        cache_dir=str(hf_home),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    model.eval()

    # Stagger XPU initialization to prevent Level Zero race conditions.
    # 60s between ranks is conservative but safe; model loading itself
    # takes ~2-4 min so ranks are already spread out in practice.
    stagger_s = rank * 60
    if world_size > 1 and stagger_s > 0:
        print(f"[Rank {rank}] XPU stagger: waiting {stagger_s}s before moving to {device}...", flush=True)
        time.sleep(stagger_s)

    model = model.to(device)

    # Validate model config
    actual_embed = getattr(model.config, "hidden_size", None)
    actual_patch = getattr(model.config, "patch_size", None)
    actual_regs  = getattr(model.config, "num_register_tokens", None)
    print(
        f"[Rank {rank}] Model loaded in {time.time()-t_load:.1f}s "
        f"(hidden_size={actual_embed}, patch_size={actual_patch}, "
        f"num_register_tokens={actual_regs})",
        flush=True,
    )
    assert actual_embed == EMBEDDING_DIM, (
        f"Rank {rank}: expected hidden_size={EMBEDDING_DIM}, got {actual_embed}. Wrong model?"
    )
    assert actual_patch == 16, (
        f"Rank {rank}: expected patch_size=16, got {actual_patch}."
    )

    # Geometry check: 224px / 16px = 14 patches per side = 196 patches total
    expected_n_patches = (INPUT_SIZE // actual_patch) ** 2
    print(
        f"[Rank {rank}] Geometry: {INPUT_SIZE}px / {actual_patch}px = "
        f"{INPUT_SIZE // actual_patch}x{INPUT_SIZE // actual_patch} = "
        f"{expected_n_patches} patches per image",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # DataLoader
    # -----------------------------------------------------------------------
    processor = SimpleImageProcessor(size=INPUT_SIZE)
    remaining_paths = rank_paths[resume_from_local:]
    remaining_start = start + resume_from_local

    # TDP-based dynamic batch sizing (v1.1).
    # Binary search for optimal batch size targeting 90% TDP (540W of 600W max).
    # At 224px with 196 patches (vs 1024 at 512px), optimal batch size will be
    # significantly higher than the 512px extraction (which used ~3).
    init_batch_size = 16  # fallback if TDP autotune fails
    batch_size, tdp_info = tdp_autotune_batch_size(
        model=model,
        processor=processor,
        device=device,
        sample_paths=rank_paths[:min(64, len(rank_paths))],
        init_batch_size=init_batch_size,
        min_batch_size=1,
        max_batch_size=128,
        target_tdp_pct=0.90,
        max_tdp_watts=600.0,
        max_iterations=6,
        rank=rank,
    )
    print(
        f"[Rank {rank}] TDP autotune result: batch_size={batch_size} "
        f"(success={tdp_info.get('success')}, power={tdp_info.get('final_power_w', 'N/A')}W)",
        flush=True,
    )

    # Save TDP info for provenance
    tdp_log = os.path.join(output_dir, f"rank_{rank}_tdp_autotune.json")
    with open(tdp_log, "w") as fh:
        json.dump(tdp_info, fh, indent=2)

    dataset = FishDataset(remaining_paths, remaining_start, processor, corruption_log)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        prefetch_factor=2,
        drop_last=False,
    )

    # -----------------------------------------------------------------------
    # Extraction loop
    # -----------------------------------------------------------------------
    print(
        f"[Rank {rank}] Starting extraction: "
        f"{len(remaining_paths)} images, batch_size={batch_size}",
        flush=True,
    )
    t0 = time.time()
    processed_this_session = 0
    n_batches = len(loader)

    with torch.no_grad():
        for batch_idx, (pixel_values, global_indices) in enumerate(loader):
            pixel_values = pixel_values.to(device)

            with torch.amp.autocast(device_type="xpu", dtype=torch.bfloat16):
                outputs = model(pixel_values=pixel_values)

            # CLS token: position 0 in last_hidden_state
            # Token layout: [CLS, REG0..REG3, PATCH0..PATCH195]
            cls_raw = outputs.last_hidden_state[:, 0, :]  # (B, 4096) bfloat16

            # Cast to float32 BEFORE L2 normalization
            cls_f32 = cls_raw.float()
            cls_normed = F.normalize(cls_f32, p=2, dim=1)  # (B, 4096) float32

            # NaN/Inf guard
            has_bad = (torch.isnan(cls_normed) | torch.isinf(cls_normed)).any()
            if has_bad:
                print(
                    f"[Rank {rank}] WARNING: NaN/Inf detected at batch {batch_idx}, "
                    "replacing with zeros",
                    flush=True,
                )
                cls_normed = torch.where(
                    torch.isfinite(cls_normed),
                    cls_normed,
                    torch.zeros_like(cls_normed),
                )

            # Place into pre-allocated array at correct local positions
            cpu_emb = cls_normed.cpu().numpy()
            for i, gidx in enumerate(global_indices.tolist()):
                local_idx = gidx - start
                embeddings[local_idx] = cpu_emb[i]

            processed_this_session += len(global_indices)

            # Progress log every 250 batches
            if batch_idx % 250 == 0 or batch_idx == n_batches - 1:
                elapsed = time.time() - t0
                total_done = resume_from_local + processed_this_session
                rate = processed_this_session / elapsed if elapsed > 0 else 0.0
                remaining = n_rank - total_done
                eta = remaining / rate if rate > 0 else 0.0
                print(
                    f"[Rank {rank}] batch {batch_idx}/{n_batches} | "
                    f"{total_done}/{n_rank} done | "
                    f"{rate:.1f} img/s | ETA {eta/60:.1f} min",
                    flush=True,
                )

            # Checkpoint: save partial array every CHECKPOINT_EVERY batches
            if (batch_idx + 1) % CHECKPOINT_EVERY == 0:
                np.save(partial_npy, embeddings)
                last_completed = start + resume_from_local + processed_this_session - 1
                save_checkpoint(rank, output_dir, last_completed, partial_npy)
                print(
                    f"[Rank {rank}] Checkpoint: saved {total_done}/{n_rank} embeddings",
                    flush=True,
                )

    # -----------------------------------------------------------------------
    # Save final partial result for this rank
    # -----------------------------------------------------------------------
    np.save(partial_npy, embeddings)
    elapsed_total = time.time() - t0
    norms = np.linalg.norm(embeddings, axis=1)
    n_zero = int(np.sum(norms < 1e-6))
    print(
        f"[Rank {rank}] DONE: {n_rank} embeddings saved to {partial_npy}",
        flush=True,
    )
    print(
        f"[Rank {rank}] L2 norms: mean={norms.mean():.4f}, std={norms.std():.6f}, "
        f"zero_vectors={n_zero} ({n_zero/n_rank*100:.2f}%)",
        flush=True,
    )
    print(f"[Rank {rank}] Total time: {elapsed_total/60:.1f} min", flush=True)


# ============================================================================
# MERGE (rank 0 only, called after all ranks complete)
# ============================================================================

def merge_and_validate(world_size: int, all_paths: List[str]):
    """Concatenate per-rank partial arrays into the final output file.

    Validates:
    - Shape: (391,374, 4096)
    - dtype: float32
    - L2 norms: mean ≈ 1.0, std ≈ 0.0 (all vectors normalized)
    - Zero vectors: < 1% (corrupt-image tolerance)
    """
    output_dir = OUTPUT_BASE
    N = len(all_paths)
    final_path = os.path.join(output_dir, "cls_embeddings_224px.npy")

    print("\n" + "=" * 60, flush=True)
    print("[Rank 0] Merging per-rank partial arrays...", flush=True)

    merged = np.zeros((N, EMBEDDING_DIM), dtype=np.float32)

    images_per_rank = N // world_size
    for r in range(world_size):
        start = r * images_per_rank
        end   = start + images_per_rank if r < world_size - 1 else N
        partial_npy = os.path.join(output_dir, f"rank_{r}_partial.npy")

        if not os.path.exists(partial_npy):
            raise FileNotFoundError(
                f"[Rank 0] Missing partial file for rank {r}: {partial_npy}"
            )

        arr = np.load(partial_npy)
        expected_shape = (end - start, EMBEDDING_DIM)
        if arr.shape != expected_shape:
            raise ValueError(
                f"[Rank 0] Rank {r} partial shape {arr.shape} != expected {expected_shape}"
            )

        merged[start:end] = arr
        print(f"[Rank 0]   rank {r}: {arr.shape} -> rows {start}..{end-1}", flush=True)

    # -----------------------------------------------------------------------
    # Save final array
    # -----------------------------------------------------------------------
    np.save(final_path, merged)
    print(f"\n[Rank 0] Saved: {final_path}", flush=True)
    print(f"[Rank 0] Shape: {merged.shape}", flush=True)

    # -----------------------------------------------------------------------
    # Validation
    # -----------------------------------------------------------------------
    norms = np.linalg.norm(merged, axis=1)
    n_zero = int(np.sum(norms < 1e-6))
    n_near_one = int(np.sum(np.abs(norms - 1.0) < 0.01))

    print(f"[Rank 0] L2 norm stats:", flush=True)
    print(f"  mean:   {norms.mean():.6f}", flush=True)
    print(f"  std:    {norms.std():.6f}", flush=True)
    print(f"  min:    {norms.min():.6f}", flush=True)
    print(f"  max:    {norms.max():.6f}", flush=True)
    print(f"  near-1: {n_near_one}/{N} ({n_near_one/N*100:.2f}%)", flush=True)
    print(f"  zero:   {n_zero}/{N} ({n_zero/N*100:.2f}%)", flush=True)

    assert merged.shape == (N, EMBEDDING_DIM), (
        f"Shape mismatch: {merged.shape} != ({N}, {EMBEDDING_DIM})"
    )
    assert merged.dtype == np.float32, f"dtype={merged.dtype}, expected float32"
    assert n_zero < N * 0.01, f"Too many zero vectors: {n_zero}/{N}"
    assert n_near_one > N * 0.99, (
        f"Too few well-normalized vectors: {n_near_one}/{N}"
    )

    print("[Rank 0] Validation PASSED", flush=True)
    return final_path


# ============================================================================
# WRITE METADATA AND PATHS (rank 0 only)
# ============================================================================

def write_metadata(world_size: int, all_paths: List[str]):
    output_dir = OUTPUT_BASE

    # Save canonical path order (mirrors 512px extraction format)
    paths_out = os.path.join(output_dir, "paths.json")
    with open(paths_out, "w") as fh:
        json.dump(all_paths, fh)
    print(f"[Rank 0] paths.json written: {paths_out}", flush=True)

    # Geometry
    patch_size = 16
    grid_hw = INPUT_SIZE // patch_size
    n_patches = grid_hw * grid_hw

    metadata = {
        "experiment": "resolution_control_224px",
        "description": (
            "DINOv3-7B CLS embeddings at 224x224px for the resolution confound control. "
            "Same model and image set as dinov3_7b_ssl_v2.3_512px, "
            "different input resolution to match BioCLIP-2 (224px)."
        ),
        "model": MODEL_ID,
        "embedding_dim": EMBEDDING_DIM,
        "input_resolution": INPUT_SIZE,
        "patch_size": patch_size,
        "grid_hw": grid_hw,
        "n_patches_per_image": n_patches,
        "token_layout": (
            f"[CLS, REG0..REG3, PATCH0..PATCH{n_patches-1}] "
            f"= {1 + 4 + n_patches} tokens total"
        ),
        "cls_index": 0,
        "total_images": len(all_paths),
        "expected_total": EXPECTED_TOTAL,
        "dtype": "float32",
        "normalization": "L2 (cast to float32 first, then F.normalize)",
        "seed": SEED,
        "num_workers": NUM_WORKERS,
        "torch_dtype_inference": "bfloat16",
        "autocast": "torch.amp.autocast(device_type='xpu', dtype=torch.bfloat16)",
        "world_size": world_size,
        "paths_source": PATHS_JSON,
        "image_base": IMAGE_BASE,
        "preprocessing": {
            "resize": f"{INPUT_SIZE}x{INPUT_SIZE}",
            "resampling": "LANCZOS",
            "normalization_mean": [0.485, 0.456, 0.406],
            "normalization_std": [0.229, 0.224, 0.225],
        },
        "pipeline_version": "v1.1_tdp",
        "timestamp": datetime.now().isoformat(),
        "node": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "unknown"),
        "slurm_nodelist": os.environ.get("SLURM_NODELIST", "unknown"),
    }

    meta_path = os.path.join(output_dir, "extraction_metadata.json")
    with open(meta_path, "w") as fh:
        json.dump(metadata, fh, indent=2)
    print(f"[Rank 0] extraction_metadata.json written: {meta_path}", flush=True)


# ============================================================================
# CLEANUP (rank 0 only, called after successful merge)
# ============================================================================

def cleanup_partial_files(world_size: int):
    """Remove per-rank partial and checkpoint files after successful merge."""
    output_dir = OUTPUT_BASE
    for r in range(world_size):
        for fname in [
            f"rank_{r}_partial.npy",
            f"rank_{r}_checkpoint.json",
            f"rank_{r}_checkpoint.tmp.json",
        ]:
            fpath = os.path.join(output_dir, fname)
            if os.path.exists(fpath):
                os.remove(fpath)
    print("[Rank 0] Cleanup: per-rank partial and checkpoint files removed.", flush=True)


# ============================================================================
# MAIN
# ============================================================================

def main():
    rank, world_size = get_rank_and_world_size()

    if rank == 0:
        print("=" * 70, flush=True)
        print("DINOv3-7B CLS Extraction — 224x224px Resolution Control", flush=True)
        print(f"Model:       {MODEL_ID}", flush=True)
        print(f"Input size:  {INPUT_SIZE}x{INPUT_SIZE}px", flush=True)
        print(f"Embed dim:   {EMBEDDING_DIM}", flush=True)
        print(f"World size:  {world_size}", flush=True)
        print(f"Rank:        {rank}", flush=True)
        print(f"Date:        {datetime.now().isoformat()}", flush=True)
        print(f"Output dir:  {OUTPUT_BASE}", flush=True)
        print("=" * 70, flush=True)

    set_seed(SEED)

    # Ensure output directory exists (all ranks, idempotent)
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    # -----------------------------------------------------------------------
    # Discover XPU device for this rank
    # -----------------------------------------------------------------------
    # In the SLURM job, ONEAPI_DEVICE_SELECTOR="level_zero:<rank>" is set
    # per process so each rank sees exactly one GPU as device 0.
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise RuntimeError(
            f"[Rank {rank}] XPU not available. "
            f"torch version: {torch.__version__}. "
            "Check ONEAPI_DEVICE_SELECTOR and LD_LIBRARY_PATH."
        )

    n_xpu = torch.xpu.device_count()
    print(
        f"[Rank {rank}] XPU devices visible: {n_xpu} "
        f"(ONEAPI_DEVICE_SELECTOR={os.environ.get('ONEAPI_DEVICE_SELECTOR', 'not set')})",
        flush=True,
    )

    # Each process sees its assigned GPU as device 0 via ONEAPI_DEVICE_SELECTOR
    device = torch.device("xpu:0")

    # -----------------------------------------------------------------------
    # Load canonical path list (rank 0, broadcast via file - all ranks read)
    # -----------------------------------------------------------------------
    print(f"[Rank {rank}] Loading canonical path list from {PATHS_JSON}...", flush=True)
    with open(PATHS_JSON) as fh:
        all_paths = json.load(fh)

    N = len(all_paths)
    if rank == 0:
        print(f"[Rank 0] Total images: {N}", flush=True)
        if N != EXPECTED_TOTAL:
            print(
                f"[Rank 0] WARNING: expected {EXPECTED_TOTAL} images, got {N}. "
                "Proceeding anyway.",
                flush=True,
            )

    # Paths in paths.json are absolute AFS paths. Validate the first one exists.
    if rank == 0:
        first_path = all_paths[0]
        if not os.path.exists(first_path):
            # Try to provide a helpful error message
            print(
                f"[Rank 0] WARNING: first path not found: {first_path}",
                flush=True,
            )
            print(
                f"[Rank 0] Check that {IMAGE_BASE} is mounted on compute nodes.",
                flush=True,
            )

    # -----------------------------------------------------------------------
    # Per-rank extraction
    # -----------------------------------------------------------------------
    t_rank_start = time.time()
    extract_rank(rank, world_size, all_paths, device)
    t_rank_done = time.time()

    print(
        f"[Rank {rank}] Extraction complete in {(t_rank_done-t_rank_start)/60:.1f} min. "
        "Waiting for other ranks...",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Synchronisation barrier: all ranks must finish before rank 0 merges.
    # We use a simple file-based barrier: each rank writes a done sentinel,
    # rank 0 polls until all sentinels are present.
    # -----------------------------------------------------------------------
    sentinel = os.path.join(OUTPUT_BASE, f"rank_{rank}_done.sentinel")
    with open(sentinel, "w") as fh:
        fh.write(f"{datetime.now().isoformat()}\n")

    if rank == 0:
        print("[Rank 0] Waiting for all ranks to finish...", flush=True)
        timeout_s = 3600  # 1 hour timeout for stragglers
        t_wait = time.time()
        while True:
            all_done = all(
                os.path.exists(os.path.join(OUTPUT_BASE, f"rank_{r}_done.sentinel"))
                for r in range(world_size)
            )
            if all_done:
                break
            if time.time() - t_wait > timeout_s:
                missing = [
                    r for r in range(world_size)
                    if not os.path.exists(
                        os.path.join(OUTPUT_BASE, f"rank_{r}_done.sentinel")
                    )
                ]
                raise TimeoutError(
                    f"[Rank 0] Timed out waiting for ranks: {missing}"
                )
            time.sleep(10)

        print("[Rank 0] All ranks done. Merging...", flush=True)

        # Merge, validate, write metadata, cleanup
        merge_and_validate(world_size, all_paths)
        write_metadata(world_size, all_paths)
        cleanup_partial_files(world_size)

        # Remove sentinel files
        for r in range(world_size):
            s = os.path.join(OUTPUT_BASE, f"rank_{r}_done.sentinel")
            if os.path.exists(s):
                os.remove(s)

        print("\n" + "=" * 70, flush=True)
        print("[Rank 0] EXTRACTION COMPLETE", flush=True)
        print(
            f"[Rank 0] Final output: {os.path.join(OUTPUT_BASE, 'cls_embeddings_224px.npy')}",
            flush=True,
        )
        print("=" * 70, flush=True)

    print(f"[Rank {rank}] Exiting.", flush=True)


if __name__ == "__main__":
    main()
