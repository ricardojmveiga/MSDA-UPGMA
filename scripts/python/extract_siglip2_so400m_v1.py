#!/usr/bin/env python3
"""
SigLIP-2 So400m Embedding Extraction
======================================

Extracts attention-pooled embeddings (1152-dim) from google/siglip2-so400m-patch14-384
for all 391,374 fish images, maintaining path order consistency with DINOv3-7B.

SigLIP-2 uses attention MAP pooling (no CLS token). The vision encoder's pooled
output is a 1152-dim vector. We L2-normalize and store as float32.

Model: google/siglip2-so400m-patch14-384
  - Architecture: SoViT-400M (27 layers, 16 heads)
  - Embedding dim: 1152
  - Input: 384×384, patch_size=14 (27×27 = 729 patches)
  - Normalization: [0.5, 0.5, 0.5] (NOT ImageNet)

Output:
  siglip2_so400m/cls_embeddings.npy  (391,374 × 1152, float32, L2-normalized)
  siglip2_so400m/paths.json          (path order for alignment verification)

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = "<CRESCO8_ROOT>/PFS/ltmp/huggingface_cache"

import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from datetime import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_ID = "google/siglip2-so400m-patch14-384"
EMBEDDING_DIM = 1152
INPUT_SIZE = 384
BATCH_SIZE = 64
NUM_WORKERS = 12
CHECKPOINT_EVERY = 10_000

BASE = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
IMAGE_DIR = "<HPC_STORE>/Ensemble Dataset Ricardo Veiga/training_data/images"
PATHS_JSON = f"{BASE}/dinov3_7b_ssl_v2.3_512px/paths.json"

OUTPUT_DIR = f"{BASE}/siglip2_so400m"
CHECKPOINT_DIR = f"{OUTPUT_DIR}/checkpoints"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================================
# DATASET
# ============================================================================

class FishDataset(torch.utils.data.Dataset):
    """Fish image dataset with canonical path ordering from DINOv3 paths.json."""

    def __init__(self, paths, image_dir, processor):
        self.paths = paths
        self.image_dir = image_dir
        self.processor = processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        rel_path = self.paths[idx]
        img_path = os.path.join(self.image_dir, rel_path)

        try:
            img = Image.open(img_path).convert("RGB")
            # Pre-resize degenerate images (< 10px in any dim)
            if min(img.size) < 10:
                img = img.resize((INPUT_SIZE, INPUT_SIZE), Image.LANCZOS)
            inputs = self.processor(images=img, return_tensors="pt")
            pixel_values = inputs["pixel_values"].squeeze(0)
            return pixel_values, idx
        except Exception as e:
            print(f"  WARNING: Failed to load image {idx}: {rel_path}: {e}", flush=True)
            # Return zeros for failed images
            return torch.zeros(3, INPUT_SIZE, INPUT_SIZE), idx


# ============================================================================
# EXTRACTION
# ============================================================================

def extract_embeddings():
    print("=" * 60)
    print("SigLIP-2 So400m Embedding Extraction")
    print(f"Model: {MODEL_ID}")
    print(f"Date: {datetime.now().isoformat()}")
    print("=" * 60, flush=True)

    # Load canonical path order
    print("\nLoading canonical path order...", flush=True)
    with open(PATHS_JSON, "r") as f:
        paths = json.load(f)
    N = len(paths)
    print(f"  Total images: {N}", flush=True)

    # Check for existing checkpoint
    checkpoint_file = os.path.join(CHECKPOINT_DIR, "progress.json")
    start_idx = 0
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, "r") as f:
            progress = json.load(f)
        start_idx = progress.get("last_completed", 0)
        print(f"  Resuming from checkpoint: {start_idx}/{N}", flush=True)

    # Load model and processor
    print("\nLoading SigLIP-2 model...", flush=True)
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_ID, local_files_only=True)

    device = torch.device("xpu:0" if torch.xpu.is_available() else "cpu")
    print(f"  Device: {device}", flush=True)

    model = model.to(device)
    model.eval()

    # Initialize or load embeddings array
    emb_path = os.path.join(OUTPUT_DIR, "cls_embeddings_partial.npy")
    if os.path.exists(emb_path) and start_idx > 0:
        embeddings = np.load(emb_path, mmap_mode="r+")
        print(f"  Loaded partial embeddings: {embeddings.shape}", flush=True)
    else:
        embeddings = np.zeros((N, EMBEDDING_DIM), dtype=np.float32)

    # Create dataset and dataloader
    dataset = FishDataset(paths, IMAGE_DIR, processor)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )

    # Extract
    print(f"\nExtracting embeddings (batch_size={BATCH_SIZE})...", flush=True)
    t0 = time.time()
    processed = 0

    with torch.no_grad():
        for batch_idx, (pixel_values, indices) in enumerate(dataloader):
            # Skip already-processed batches
            if indices[0].item() < start_idx:
                continue

            pixel_values = pixel_values.to(device)

            # Use autocast for BFloat16
            with torch.amp.autocast(device_type=str(device).split(":")[0], dtype=torch.bfloat16):
                outputs = model.get_image_features(pixel_values=pixel_values)

            # L2-normalize in float32
            feats = outputs.float()
            feats = F.normalize(feats, p=2, dim=1)

            # Check for NaN/Inf
            if torch.isnan(feats).any() or torch.isinf(feats).any():
                print(f"  WARNING: NaN/Inf at batch {batch_idx}, replacing with zeros", flush=True)
                feats = torch.where(torch.isfinite(feats), feats, torch.zeros_like(feats))

            # Store
            for i, idx in enumerate(indices):
                embeddings[idx.item()] = feats[i].cpu().numpy()

            processed += len(indices)

            # Progress
            if processed % 5000 < BATCH_SIZE:
                elapsed = time.time() - t0
                rate = processed / elapsed if elapsed > 0 else 0
                eta = (N - start_idx - processed) / rate if rate > 0 else 0
                print(f"  [{processed + start_idx}/{N}] "
                      f"{rate:.1f} img/s, ETA {eta/60:.1f} min", flush=True)

            # Checkpoint
            if processed % CHECKPOINT_EVERY < BATCH_SIZE and processed > 0:
                np.save(emb_path, embeddings)
                with open(checkpoint_file, "w") as f:
                    json.dump({"last_completed": start_idx + processed,
                               "timestamp": datetime.now().isoformat()}, f)
                print(f"  Checkpoint saved at {start_idx + processed}", flush=True)

    # Save final
    final_path = os.path.join(OUTPUT_DIR, "cls_embeddings.npy")
    np.save(final_path, embeddings)

    # Save paths for verification
    paths_out = os.path.join(OUTPUT_DIR, "paths.json")
    with open(paths_out, "w") as f:
        json.dump(paths, f)

    # Validation
    norms = np.linalg.norm(embeddings, axis=1)
    n_zero = np.sum(norms < 1e-6)
    print(f"\n{'=' * 60}")
    print(f"EXTRACTION COMPLETE")
    print(f"  Output: {final_path}")
    print(f"  Shape: {embeddings.shape}")
    print(f"  Dtype: {embeddings.dtype}")
    print(f"  L2 norms: mean={norms.mean():.4f}, std={norms.std():.6f}")
    print(f"  Zero vectors: {n_zero} ({n_zero/N*100:.2f}%)")
    print(f"  Total time: {(time.time()-t0)/60:.1f} min")
    print(f"{'=' * 60}", flush=True)

    assert embeddings.shape == (N, EMBEDDING_DIM), \
        f"Shape mismatch: {embeddings.shape} vs ({N}, {EMBEDDING_DIM})"
    assert n_zero < N * 0.01, f"Too many zero vectors: {n_zero}"


if __name__ == "__main__":
    extract_embeddings()
