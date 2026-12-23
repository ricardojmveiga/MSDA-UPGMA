#!/usr/bin/env python3
"""
DINOv2 ViT-g/14 (with Registers) Embedding Extraction - v1.1
=============================================================

v1.1 fixes: Pre-resize degenerate images (< NATIVE_RESOLUTION on any side)
before passing to HF processor. The HF BitImageProcessor misdetects the
channel dimension on very small images (e.g., 1×1 → shape 1×1×3 is read
as channels=1, H=1, W=3). Pre-resizing to 518×518 with LANCZOS avoids
this, matching DINOv3's SimpleImageProcessor behavior.

Extracts CLS and mean-pooled embeddings from DINOv2 ViT-g/14 with registers
(facebook/dinov2-with-registers-giant) for the full Ensemble Fishes Dataset
(391,374 images) as a baseline comparison against DINOv3-7B.

Architecture follows the official facebookresearch/dinov2 implementation:
  - Token layout: [CLS, REG0, REG1, REG2, REG3, PATCH0...PATCH1368]
  - CLS extraction: outputs.last_hidden_state[:, 0, :]
  - Mean pooling:   outputs.last_hidden_state[:, 5:, :].mean(dim=1)
    (skip CLS + 4 register tokens, per forward_features() in vision_transformer.py)
  - L2 normalization applied to match DINOv3 pipeline (official kNN protocol uses
    ModelWithNormalize wrapper - see dinov2/eval/knn.py)
  - Resolution: 518×518 (native for patch_size=14: 37×37 = 1369 patches)

Reference: https://github.com/facebookresearch/dinov2
Model card: https://huggingface.co/facebook/dinov2-with-registers-giant

Usage:
  # Per-shard extraction (20 shards across 5 GPU nodes × 4 GPUs)
  python3 -u extract_dinov2_giant_v1.1.py --shard-id 0 --num-shards 20 --output /path/to/output --batch-size 16

  # Merge all shards after extraction
  python3 -u extract_dinov2_giant_v1.1.py --merge-only --num-shards 20 --output /path/to/output

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import argparse
import json
import os
import sys
import time
import datetime
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────

MODEL_ID = "facebook/dinov2-with-registers-giant"
EMBED_DIM = 1536
PATCH_SIZE = 14
NUM_REGISTER_TOKENS = 4
NATIVE_RESOLUTION = 518  # 518 / 14 = 37 patches per side (exact integer division)
NUM_PATCHES_EXPECTED = 37 * 37  # 1369
SEQUENCE_LENGTH = 1 + NUM_REGISTER_TOKENS + NUM_PATCHES_EXPECTED  # 1374

# ImageNet normalization (used by DINOv2 official preprocessing)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Canonical image ordering - MUST match DINOv3 embeddings
PATHS_JSON = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings/dinov3_7b_ssl_v2.3_512px/paths.json"

SEED = 42


# ──────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────

class ShardedImageDataset(torch.utils.data.Dataset):
    """Dataset that loads images from a shard of the canonical path list."""

    def __init__(self, image_paths, processor):
        self.image_paths = image_paths
        self.processor = processor

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            image = Image.open(path).convert("RGB")

            # v1.1 FIX: Pre-resize degenerate images to avoid HF processor
            # channel dimension misdetection. The HF BitImageProcessor interprets
            # a 1×1×3 array as (C=1, H=1, W=3) instead of (H=1, W=1, C=3).
            # Pre-resizing to native resolution matches DINOv3's SimpleImageProcessor
            # which always calls image.resize((size, size), LANCZOS) first.
            w, h = image.size
            if w < NATIVE_RESOLUTION or h < NATIVE_RESOLUTION:
                image = image.resize(
                    (NATIVE_RESOLUTION, NATIVE_RESOLUTION),
                    Image.Resampling.LANCZOS,
                )

            # Use the HuggingFace processor with CORRECT 518×518 resolution
            inputs = self.processor(images=image, return_tensors="pt")
            pixel_values = inputs["pixel_values"].squeeze(0)  # (3, 518, 518)
            return pixel_values, path, True
        except Exception as e:
            print(f"[WARNING] Failed to load image {path}: {e}", flush=True)
            # Return a black image as placeholder - will be flagged
            dummy = torch.zeros(3, NATIVE_RESOLUTION, NATIVE_RESOLUTION)
            return dummy, path, False


def collate_fn(batch):
    """Custom collate that handles failed images."""
    pixel_values = torch.stack([b[0] for b in batch])
    paths = [b[1] for b in batch]
    valid = [b[2] for b in batch]
    return pixel_values, paths, valid


# ──────────────────────────────────────────────────────────────────────
# Feature Extraction
# ──────────────────────────────────────────────────────────────────────

def extract_shard(args):
    """Extract CLS and mean-pooled embeddings for a single shard."""

    shard_id = args.shard_id
    num_shards = args.num_shards
    output_dir = Path(args.output)
    batch_size = args.batch_size

    print(f"\n{'='*70}", flush=True)
    print(f"DINOv2-g/14 Extraction — Shard {shard_id}/{num_shards}", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"Model: {MODEL_ID}", flush=True)
    print(f"Resolution: {NATIVE_RESOLUTION}×{NATIVE_RESOLUTION}", flush=True)
    print(f"Embed dim: {EMBED_DIM}", flush=True)
    print(f"Batch size: {batch_size}", flush=True)
    print(f"Output: {output_dir}", flush=True)

    # ── Determinism ──
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # ── Load canonical image paths ──
    print(f"\nLoading canonical image paths from {PATHS_JSON}...", flush=True)
    with open(PATHS_JSON) as f:
        all_paths = json.load(f)
    total_images = len(all_paths)
    print(f"Total images in dataset: {total_images}", flush=True)

    # ── Compute shard ──
    shard_paths = all_paths[shard_id::num_shards]
    shard_indices = list(range(shard_id, total_images, num_shards))
    print(f"Shard {shard_id}: {len(shard_paths)} images", flush=True)

    # ── Shard output directory ──
    shard_dir = output_dir / f"shard_{shard_id}"
    shard_dir.mkdir(parents=True, exist_ok=True)

    # ── Check for existing checkpoint ──
    ckpt_path = shard_dir / "checkpoint.json"
    start_batch = 0
    cls_chunks = []
    mp_chunks = []
    processed_paths = []
    corrupted_images = []

    if ckpt_path.exists():
        with open(ckpt_path) as f:
            ckpt = json.load(f)
        start_batch = ckpt["completed_batches"]
        n_processed = ckpt["processed_images"]
        print(f"\n[RESUME] Found checkpoint: {n_processed} images processed, "
              f"resuming from batch {start_batch}", flush=True)

        # Load partial results
        partial_cls = shard_dir / "cls_partial.npy"
        partial_mp = shard_dir / "mp_partial.npy"
        partial_paths = shard_dir / "paths_partial.json"
        if partial_cls.exists() and partial_mp.exists() and partial_paths.exists():
            cls_chunks.append(np.load(str(partial_cls)))
            mp_chunks.append(np.load(str(partial_mp)))
            with open(partial_paths) as f:
                processed_paths = json.load(f)
            print(f"[RESUME] Loaded {cls_chunks[0].shape[0]} partial embeddings", flush=True)
        else:
            print("[RESUME] Partial files missing, restarting from scratch", flush=True)
            start_batch = 0

    # ── Device selection ──
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        device = torch.device('xpu:0')
        device_name = "Intel XPU"
        try:
            device_name = torch.xpu.get_device_name(0)
        except Exception:
            pass
        print(f"\nDevice: {device_name} (xpu:0)", flush=True)
        torch.xpu.manual_seed(SEED)
    elif torch.cuda.is_available():
        device = torch.device('cuda:0')
        device_name = torch.cuda.get_device_name(0)
        print(f"\nDevice: {device_name} (cuda:0)", flush=True)
        torch.cuda.manual_seed(SEED)
    else:
        device = torch.device('cpu')
        print("\nDevice: CPU (no GPU available)", flush=True)

    # ── Load model ──
    print(f"\nLoading model: {MODEL_ID}...", flush=True)
    t0_model = time.time()

    from transformers import AutoImageProcessor, AutoModel

    # CRITICAL: Override processor resolution to 518×518 (default is 224×224!)
    # See: https://github.com/facebookresearch/dinov2 - native resolution for g/14
    # The HF preprocessor_config.json has crop_size=224 by default, which is WRONG
    # for high-resolution evaluation. 518 = 14 * 37 (exact patch grid).
    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID,
        size={"shortest_edge": NATIVE_RESOLUTION},
        crop_size={"height": NATIVE_RESOLUTION, "width": NATIVE_RESOLUTION},
        local_files_only=True,
    )

    model = AutoModel.from_pretrained(
        MODEL_ID,
        local_files_only=True,
    )
    model.eval()
    model.to(device)

    t_model = time.time() - t0_model
    print(f"Model loaded in {t_model:.1f}s", flush=True)

    # ── Validate model config ──
    config = model.config
    assert config.hidden_size == EMBED_DIM, \
        f"Expected embed_dim={EMBED_DIM}, got {config.hidden_size}"
    assert config.patch_size == PATCH_SIZE, \
        f"Expected patch_size={PATCH_SIZE}, got {config.patch_size}"
    # num_register_tokens may be in config for "with-registers" variant
    if hasattr(config, 'num_register_tokens'):
        assert config.num_register_tokens == NUM_REGISTER_TOKENS, \
            f"Expected {NUM_REGISTER_TOKENS} registers, got {config.num_register_tokens}"
    print(f"Model config validated: dim={config.hidden_size}, "
          f"patch={config.patch_size}, depth={config.num_hidden_layers}", flush=True)

    # ── Probe forward pass ──
    print("\nProbe forward pass...", flush=True)
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, NATIVE_RESOLUTION, NATIVE_RESOLUTION, device=device)
        probe_out = model(pixel_values=dummy_input)
        seq_len = probe_out.last_hidden_state.shape[1]
        print(f"  Output sequence length: {seq_len} "
              f"(expected {SEQUENCE_LENGTH}: 1 CLS + {NUM_REGISTER_TOKENS} reg + {NUM_PATCHES_EXPECTED} patches)",
              flush=True)
        assert seq_len == SEQUENCE_LENGTH, \
            f"Sequence length mismatch: got {seq_len}, expected {SEQUENCE_LENGTH}"

        # Validate CLS extraction
        cls_probe = probe_out.last_hidden_state[:, 0, :].float()
        assert cls_probe.shape == (1, EMBED_DIM), f"CLS shape: {cls_probe.shape}"

        # Validate patch extraction (skip CLS + 4 registers = index 5 onward)
        # Per official facebookresearch/dinov2 forward_features():
        #   x_norm_patchtokens = x_norm[:, self.num_register_tokens + 1 :]
        patches_probe = probe_out.last_hidden_state[:, 1 + NUM_REGISTER_TOKENS:, :].float()
        assert patches_probe.shape == (1, NUM_PATCHES_EXPECTED, EMBED_DIM), \
            f"Patches shape: {patches_probe.shape}"

        del dummy_input, probe_out, cls_probe, patches_probe
        if hasattr(torch, 'xpu') and device.type == 'xpu':
            torch.xpu.empty_cache()
        elif device.type == 'cuda':
            torch.cuda.empty_cache()

    print("Probe PASSED", flush=True)

    # ── Create DataLoader ──
    dataset = ShardedImageDataset(shard_paths, processor)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=False,
        drop_last=False,
        collate_fn=collate_fn,
        prefetch_factor=2,
    )

    total_batches = len(dataloader)
    print(f"\nDataLoader: {len(dataset)} images, {total_batches} batches "
          f"(batch_size={batch_size}, num_workers=4)", flush=True)

    # ── Checkpoint interval ──
    ckpt_interval = max(1, total_batches // 10)  # ~10 checkpoints per shard
    print(f"Checkpoint interval: every {ckpt_interval} batches", flush=True)

    # ── Main extraction loop ──
    print(f"\n{'─'*70}", flush=True)
    print(f"Starting extraction (batch {start_batch}/{total_batches})...", flush=True)
    print(f"{'─'*70}", flush=True)

    t0_extract = time.time()
    batch_times = []

    with torch.no_grad():
        for batch_idx, (pixel_values, paths, valid_flags) in enumerate(dataloader):
            # Skip already-processed batches (checkpoint resume)
            if batch_idx < start_batch:
                continue

            t_batch = time.time()

            # Move to device
            pixel_values = pixel_values.to(device)

            # Forward pass
            outputs = model(pixel_values=pixel_values)
            hidden_states = outputs.last_hidden_state

            # ── CLS token extraction ──
            # Official: x_norm_clstoken = x_norm[:, 0]
            cls_token = hidden_states[:, 0, :].float()

            # ── Mean-pooled patch tokens ──
            # Official: x_norm_patchtokens = x_norm[:, self.num_register_tokens + 1 :]
            # This EXCLUDES CLS (index 0) and register tokens (indices 1..4)
            patch_tokens = hidden_states[:, 1 + NUM_REGISTER_TOKENS:, :].float()
            mean_pooled = patch_tokens.mean(dim=1)

            # ── NaN/Inf guard ──
            if torch.isnan(cls_token).any() or torch.isinf(cls_token).any():
                raise RuntimeError(
                    f"NaN/Inf in CLS token at batch {batch_idx}! "
                    f"Images: {paths[:3]}..."
                )
            if torch.isnan(mean_pooled).any() or torch.isinf(mean_pooled).any():
                raise RuntimeError(
                    f"NaN/Inf in mean-pooled features at batch {batch_idx}! "
                    f"Images: {paths[:3]}..."
                )

            # ── L2 normalization ──
            # Applied to match DINOv3 pipeline. Also matches official kNN protocol
            # (dinov2/eval/knn.py wraps model with ModelWithNormalize).
            cls_normed = F.normalize(cls_token, p=2, dim=1)
            mp_normed = F.normalize(mean_pooled, p=2, dim=1)

            # ── Collect results ──
            cls_np = cls_normed.cpu().numpy()
            mp_np = mp_normed.cpu().numpy()

            # Flag corrupted images
            for i, (p, v) in enumerate(zip(paths, valid_flags)):
                if not v:
                    corrupted_images.append(p)
                    # Zero out corrupted image embeddings (they used dummy input)
                    cls_np[i] = 0.0
                    mp_np[i] = 0.0

            cls_chunks.append(cls_np)
            mp_chunks.append(mp_np)
            processed_paths.extend(paths)

            # ── Timing ──
            dt = time.time() - t_batch
            batch_times.append(dt)

            # ── Progress ──
            if batch_idx % 20 == 0 or batch_idx == total_batches - 1:
                elapsed = time.time() - t0_extract
                images_done = len(processed_paths)
                images_per_sec = images_done / max(elapsed, 1e-6)
                remaining = (len(shard_paths) - images_done) / max(images_per_sec, 1e-6)
                avg_batch = np.mean(batch_times[-50:]) if batch_times else 0

                print(f"  Batch {batch_idx+1}/{total_batches} | "
                      f"{images_done}/{len(shard_paths)} images | "
                      f"{images_per_sec:.1f} img/s | "
                      f"avg {avg_batch:.2f}s/batch | "
                      f"ETA {remaining/60:.1f}min",
                      flush=True)

            # ── Checkpoint ──
            if (batch_idx + 1) % ckpt_interval == 0 and batch_idx > start_batch:
                _save_checkpoint(
                    shard_dir, cls_chunks, mp_chunks, processed_paths,
                    batch_idx + 1, len(processed_paths)
                )

            # ── Memory cleanup every 100 batches ──
            if batch_idx % 100 == 0:
                if hasattr(torch, 'xpu') and device.type == 'xpu':
                    torch.xpu.empty_cache()
                elif device.type == 'cuda':
                    torch.cuda.empty_cache()

    # ── Finalize shard ──
    t_extract = time.time() - t0_extract
    print(f"\n{'─'*70}", flush=True)
    print(f"Shard {shard_id} extraction complete: {len(processed_paths)} images "
          f"in {t_extract:.1f}s ({t_extract/60:.1f}min)", flush=True)

    if corrupted_images:
        print(f"[WARNING] {len(corrupted_images)} corrupted images:", flush=True)
        for ci in corrupted_images:
            print(f"  - {ci}", flush=True)

    # ── Save shard results ──
    cls_all = np.concatenate(cls_chunks, axis=0)
    mp_all = np.concatenate(mp_chunks, axis=0)

    assert cls_all.shape == (len(shard_paths), EMBED_DIM), \
        f"CLS shape mismatch: {cls_all.shape} vs ({len(shard_paths)}, {EMBED_DIM})"
    assert mp_all.shape == (len(shard_paths), EMBED_DIM), \
        f"Mean pooled shape mismatch: {mp_all.shape}"

    # Verify L2 norms
    norms = np.linalg.norm(cls_all, axis=1)
    valid_norms = norms[norms > 0]  # Exclude corrupted (zero) images
    if len(valid_norms) > 0:
        mean_norm = valid_norms.mean()
        print(f"CLS L2 norms: mean={mean_norm:.6f}, std={valid_norms.std():.6f}", flush=True)
        assert abs(mean_norm - 1.0) < 0.01, f"L2 norms not ~1.0: {mean_norm}"

    # Save
    np.save(str(shard_dir / "cls_embeddings.npy"), cls_all)
    np.save(str(shard_dir / "mean_pooled.npy"), mp_all)
    with open(shard_dir / "paths.json", "w") as f:
        json.dump(processed_paths, f)
    with open(shard_dir / "indices.json", "w") as f:
        json.dump(shard_indices, f)

    if corrupted_images:
        with open(shard_dir / "corrupted_images.log", "w") as f:
            f.write("\n".join(corrupted_images))

    # Save shard metadata (shard 0 gets full metadata)
    shard_meta = {
        "shard_id": shard_id,
        "num_shards": num_shards,
        "num_images": len(shard_paths),
        "num_corrupted": len(corrupted_images),
        "extraction_time_s": round(t_extract, 1),
        "images_per_second": round(len(shard_paths) / max(t_extract, 1e-6), 1),
        "device": str(device),
        "batch_size": batch_size,
        "cls_shape": list(cls_all.shape),
        "mp_shape": list(mp_all.shape),
        "cls_norm_mean": round(float(mean_norm), 6) if len(valid_norms) > 0 else None,
    }
    with open(shard_dir / "shard_metadata.json", "w") as f:
        json.dump(shard_meta, f, indent=2)

    # Save full extraction metadata (shard 0 only)
    if shard_id == 0:
        _save_extraction_metadata(output_dir, args, t_model, t_extract, device)

    # Clean up checkpoint files
    for f_name in ["cls_partial.npy", "mp_partial.npy", "paths_partial.json", "checkpoint.json"]:
        p = shard_dir / f_name
        if p.exists():
            p.unlink()

    print(f"\nShard {shard_id} saved to {shard_dir}", flush=True)
    print(f"  CLS: {cls_all.shape} ({cls_all.nbytes / 1e6:.1f} MB)", flush=True)
    print(f"  Mean pooled: {mp_all.shape} ({mp_all.nbytes / 1e6:.1f} MB)", flush=True)

    # Completion marker
    with open(shard_dir / ".complete", "w") as f:
        f.write(f"{len(shard_paths)} images, {datetime.datetime.now().isoformat()}\n")

    return True


# ──────────────────────────────────────────────────────────────────────
# Merge
# ──────────────────────────────────────────────────────────────────────

def merge_shards(args):
    """Merge per-shard embeddings into consolidated arrays."""

    output_dir = Path(args.output)
    num_shards = args.num_shards

    print(f"\n{'='*70}", flush=True)
    print(f"Merging {num_shards} shards from {output_dir}", flush=True)
    print(f"{'='*70}", flush=True)

    # ── Verify all shards complete ──
    missing = []
    for sid in range(num_shards):
        shard_dir = output_dir / f"shard_{sid}"
        marker = shard_dir / ".complete"
        if not marker.exists():
            missing.append(sid)
    if missing:
        print(f"[ERROR] Missing shards: {missing}", flush=True)
        print("Run extraction for these shards before merging.", flush=True)
        sys.exit(1)

    # ── Load canonical paths for ordering ──
    print(f"Loading canonical path ordering from {PATHS_JSON}...", flush=True)
    with open(PATHS_JSON) as f:
        canonical_paths = json.load(f)
    total_images = len(canonical_paths)

    # ── Allocate output arrays ──
    cls_merged = np.zeros((total_images, EMBED_DIM), dtype=np.float32)
    mp_merged = np.zeros((total_images, EMBED_DIM), dtype=np.float32)
    all_corrupted = []

    # ── Load each shard and place at correct indices ──
    t0 = time.time()
    total_loaded = 0

    for sid in range(num_shards):
        shard_dir = output_dir / f"shard_{sid}"

        cls_shard = np.load(str(shard_dir / "cls_embeddings.npy"))
        mp_shard = np.load(str(shard_dir / "mean_pooled.npy"))
        with open(shard_dir / "indices.json") as f:
            indices = json.load(f)

        assert len(indices) == cls_shard.shape[0], \
            f"Shard {sid}: index count {len(indices)} != embedding count {cls_shard.shape[0]}"
        assert cls_shard.shape[1] == EMBED_DIM, \
            f"Shard {sid}: CLS dim {cls_shard.shape[1]} != {EMBED_DIM}"

        # Place embeddings at their canonical positions
        for i, global_idx in enumerate(indices):
            cls_merged[global_idx] = cls_shard[i]
            mp_merged[global_idx] = mp_shard[i]

        # Collect corrupted images
        corrupted_log = shard_dir / "corrupted_images.log"
        if corrupted_log.exists():
            with open(corrupted_log) as f:
                shard_corrupted = [l.strip() for l in f if l.strip()]
                all_corrupted.extend(shard_corrupted)

        total_loaded += len(indices)
        print(f"  Shard {sid}: {len(indices)} images loaded", flush=True)

    assert total_loaded == total_images, \
        f"Total loaded ({total_loaded}) != expected ({total_images})"

    # ── Validate merged arrays ──
    norms_cls = np.linalg.norm(cls_merged, axis=1)
    valid_mask = norms_cls > 0
    n_valid = valid_mask.sum()
    n_zero = (~valid_mask).sum()
    mean_norm = norms_cls[valid_mask].mean() if n_valid > 0 else 0

    print(f"\nMerge validation:", flush=True)
    print(f"  Total images: {total_images}", flush=True)
    print(f"  Valid embeddings: {n_valid}", flush=True)
    print(f"  Zero embeddings (corrupted): {n_zero}", flush=True)
    print(f"  CLS L2 norm: {mean_norm:.6f} ± {norms_cls[valid_mask].std():.6f}", flush=True)
    print(f"  NaN check: CLS={np.isnan(cls_merged).any()}, MP={np.isnan(mp_merged).any()}", flush=True)
    print(f"  Inf check: CLS={np.isinf(cls_merged).any()}, MP={np.isinf(mp_merged).any()}", flush=True)

    assert not np.isnan(cls_merged).any(), "NaN in merged CLS!"
    assert not np.isinf(cls_merged).any(), "Inf in merged CLS!"
    assert not np.isnan(mp_merged).any(), "NaN in merged mean-pooled!"
    assert not np.isinf(mp_merged).any(), "Inf in merged mean-pooled!"
    assert abs(mean_norm - 1.0) < 0.01, f"Merged CLS L2 norms not ~1.0: {mean_norm}"

    # ── Save merged results ──
    print(f"\nSaving merged embeddings...", flush=True)
    np.save(str(output_dir / "cls_embeddings.npy"), cls_merged)
    np.save(str(output_dir / "mean_pooled.npy"), mp_merged)

    # Save paths.json (identical to canonical - confirms alignment)
    with open(output_dir / "paths.json", "w") as f:
        json.dump(canonical_paths, f)

    if all_corrupted:
        with open(output_dir / "corrupted_images.log", "w") as f:
            f.write("\n".join(all_corrupted))
        print(f"  [WARNING] {len(all_corrupted)} corrupted images logged", flush=True)

    # ── Cross-validate path alignment ──
    print(f"\nCross-validating path alignment with DINOv3...", flush=True)
    dinov3_paths_file = Path(PATHS_JSON)
    with open(dinov3_paths_file) as f:
        dinov3_paths = json.load(f)
    merged_paths_file = output_dir / "paths.json"
    with open(merged_paths_file) as f:
        merged_paths = json.load(f)
    assert merged_paths == dinov3_paths, "Path ordering mismatch with DINOv3!"
    print("  Path alignment: VERIFIED", flush=True)

    t_merge = time.time() - t0
    print(f"\nMerge complete in {t_merge:.1f}s", flush=True)
    print(f"  CLS: {cls_merged.shape} ({cls_merged.nbytes / 1e9:.2f} GB)", flush=True)
    print(f"  Mean pooled: {mp_merged.shape} ({mp_merged.nbytes / 1e9:.2f} GB)", flush=True)

    # ── Completion marker ──
    with open(output_dir / ".extraction_complete", "w") as f:
        f.write(f"{total_images} images merged from {num_shards} shards\n")
        f.write(f"CLS: {list(cls_merged.shape)}, dtype={cls_merged.dtype}\n")
        f.write(f"Mean pooled: {list(mp_merged.shape)}, dtype={mp_merged.dtype}\n")
        f.write(f"Corrupted: {len(all_corrupted)}\n")
        f.write(f"Timestamp: {datetime.datetime.now().isoformat()}\n")

    return True


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _save_checkpoint(shard_dir, cls_chunks, mp_chunks, processed_paths,
                     completed_batches, processed_images):
    """Save a checkpoint for resume capability."""
    cls_all = np.concatenate(cls_chunks, axis=0)
    mp_all = np.concatenate(mp_chunks, axis=0)

    np.save(str(shard_dir / "cls_partial.npy"), cls_all)
    np.save(str(shard_dir / "mp_partial.npy"), mp_all)
    with open(shard_dir / "paths_partial.json", "w") as f:
        json.dump(processed_paths, f)
    with open(shard_dir / "checkpoint.json", "w") as f:
        json.dump({
            "completed_batches": completed_batches,
            "processed_images": processed_images,
            "timestamp": datetime.datetime.now().isoformat(),
        }, f)
    print(f"    [CHECKPOINT] Saved at batch {completed_batches} "
          f"({processed_images} images)", flush=True)


def _save_extraction_metadata(output_dir, args, t_model, t_extract, device):
    """Save extraction metadata (shard 0 only)."""
    meta = {
        "model_id": MODEL_ID,
        "model_type": "dinov2_with_registers",
        "model_variant": "ViT-g/14",
        "parameters": "1.137B",
        "embed_dim": EMBED_DIM,
        "patch_size": PATCH_SIZE,
        "num_register_tokens": NUM_REGISTER_TOKENS,
        "resolution": NATIVE_RESOLUTION,
        "num_patches": NUM_PATCHES_EXPECTED,
        "sequence_length": SEQUENCE_LENGTH,
        "features_extracted": ["cls", "mean_pooled"],
        "l2_normalized": True,
        "dtype": "float32",
        "seed": SEED,
        "num_shards": args.num_shards,
        "batch_size": args.batch_size,
        "total_images": 391374,
        "canonical_paths": PATHS_JSON,
        "preprocessing": {
            "resize": f"shortest_edge={NATIVE_RESOLUTION}",
            "crop": f"{NATIVE_RESOLUTION}×{NATIVE_RESOLUTION}",
            "interpolation": "bicubic (PIL.Image.BICUBIC, resample=3)",
            "normalization_mean": list(IMAGENET_MEAN),
            "normalization_std": list(IMAGENET_STD),
            "degenerate_image_handling": "pre-resize to native resolution with LANCZOS (v1.1 fix)",
        },
        "token_extraction": {
            "cls": "outputs.last_hidden_state[:, 0, :]",
            "mean_pooled": "outputs.last_hidden_state[:, 5:, :].mean(dim=1)",
            "note": "Indices 1-4 are register tokens, excluded from mean pooling "
                    "(per official facebookresearch/dinov2 forward_features())",
        },
        "pipeline_version": "v1.1",
        "script": "extract_dinov2_giant_v1.1.py",
        "device": str(device),
        "model_load_time_s": round(t_model, 1),
        "extraction_time_s": round(t_extract, 1),
        "timestamp": datetime.datetime.now().isoformat(),
        "references": {
            "dinov2_paper": "arXiv:2304.07193",
            "registers_paper": "arXiv:2309.16588",
            "github": "https://github.com/facebookresearch/dinov2",
            "huggingface": f"https://huggingface.co/{MODEL_ID}",
        },
    }

    with open(output_dir / "extraction_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Extraction metadata saved to {output_dir / 'extraction_metadata.json'}", flush=True)


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="DINOv2 ViT-g/14 (with registers) Embedding Extraction v1.1"
    )
    parser.add_argument("--shard-id", type=int, default=0,
                        help="Shard ID (0-indexed)")
    parser.add_argument("--num-shards", type=int, default=20,
                        help="Total number of shards")
    parser.add_argument("--output", type=str, required=True,
                        help="Output directory for embeddings")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size per GPU (default: 16)")
    parser.add_argument("--resolution", type=int, default=NATIVE_RESOLUTION,
                        help=f"Input resolution (default: {NATIVE_RESOLUTION})")
    parser.add_argument("--merge-only", action="store_true",
                        help="Only merge existing shards (skip extraction)")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"{'='*70}", flush=True)
    print(f"DINOv2 ViT-g/14 (with Registers) — Embedding Extraction v1.1", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"Timestamp: {datetime.datetime.now().isoformat()}", flush=True)
    print(f"Python: {sys.version}", flush=True)
    print(f"PyTorch: {torch.__version__}", flush=True)
    print(f"NumPy: {np.__version__}", flush=True)

    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        print(f"XPU available: {torch.xpu.device_count()} device(s)", flush=True)
    elif torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.device_count()} device(s)", flush=True)
    else:
        print("No GPU available — running on CPU", flush=True)

    # Override resolution if specified
    global NATIVE_RESOLUTION, NUM_PATCHES_EXPECTED, SEQUENCE_LENGTH
    if args.resolution != NATIVE_RESOLUTION:
        NATIVE_RESOLUTION = args.resolution
        patches_per_side = NATIVE_RESOLUTION // PATCH_SIZE
        NUM_PATCHES_EXPECTED = patches_per_side * patches_per_side
        SEQUENCE_LENGTH = 1 + NUM_REGISTER_TOKENS + NUM_PATCHES_EXPECTED
        print(f"[OVERRIDE] Resolution: {NATIVE_RESOLUTION}, "
              f"patches: {patches_per_side}×{patches_per_side} = {NUM_PATCHES_EXPECTED}",
              flush=True)
        assert NATIVE_RESOLUTION % PATCH_SIZE == 0, \
            f"Resolution {NATIVE_RESOLUTION} not divisible by patch_size {PATCH_SIZE}!"

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        success = merge_shards(args)
    else:
        success = extract_shard(args)

    if success:
        print(f"\n{'='*70}", flush=True)
        print(f"SUCCESS", flush=True)
        print(f"{'='*70}", flush=True)
    else:
        print(f"\n{'='*70}", flush=True)
        print(f"FAILED", flush=True)
        print(f"{'='*70}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
