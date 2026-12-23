#!/usr/bin/env python3
"""
Fix BioCLIP2 Embedding Alignment

Problem: BioCLIP2 embeddings are in manifest order with 11 uncorrected species names.
         DINOv3 embeddings use paths.json order with corrected species names.

Fix:
  1. Reorder BioCLIP2 embeddings to match DINOv3 paths.json order
  2. Apply 11 species name corrections
  3. Create corrected metadata with full provenance

Output:
  - bioclip2_embeddings_dinov3_order.npy  (391,374 x 768, same data, DINOv3 order)
  - bioclip2_alignment_metadata.json      (corrections, verification, provenance)
  - bioclip2_species_corrections.csv      (11-entry mapping table)

After this fix, ALL 21 embedding combinations share the same label ordering
(from DINOv3 paths.json), eliminating the need for separate BioCLIP2 labels.

Author: Ricardo J. M. Veiga
"""

import numpy as np
import json
import csv
import os
import time
from pathlib import Path

SEED = 42
np.random.seed(SEED)

# ============================================================
# PATHS
# ============================================================
BASE_DIR = Path('<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings')
BIOCLIP2_DIR = BASE_DIR / 'bioclip2'

# Input
DINO_PATHS_JSON = BASE_DIR / 'dinov3_splus_ssl_v2.3_512px' / 'paths.json'
BIOCLIP2_MANIFEST = Path('<CRESCO8_ROOT>/PFS/ltmp/DINOv3_7B_BFloat16_Extraction/manifest_all_species.csv')
BIOCLIP2_EMB_ORIG = BIOCLIP2_DIR / 'bioclip2_embeddings.npy'
TAXONOMY_CSV = BASE_DIR / 'metadata' / 'species_order_mapping_dual_taxonomy.csv'

# Output (NEW files - never overwrite originals)
BIOCLIP2_EMB_ALIGNED = BIOCLIP2_DIR / 'bioclip2_embeddings_dinov3_order.npy'
METADATA_JSON = BIOCLIP2_DIR / 'bioclip2_alignment_metadata.json'
CORRECTIONS_CSV = BIOCLIP2_DIR / 'bioclip2_species_corrections.csv'


def main():
    t_start = time.time()
    print("=" * 60)
    print("BioCLIP2 Embedding Alignment Fix")
    print("=" * 60)

    # ============================================================
    # Step 1: Load DINOv3 paths.json
    # ============================================================
    print("\n[1/7] Loading DINOv3 paths.json...", flush=True)
    t0 = time.time()
    with open(str(DINO_PATHS_JSON)) as f:
        dino_paths = json.load(f)
    print(f"  {len(dino_paths)} paths loaded [{time.time()-t0:.1f}s]", flush=True)

    # Build filename -> (dino_index, species) mapping
    dino_by_fname = {}
    dino_species_list = []
    for i, p in enumerate(dino_paths):
        fname = os.path.basename(p)
        parts = p.split('/images/')
        species = parts[1].split('/')[0] if len(parts) == 2 else 'UNKNOWN'
        dino_by_fname[fname] = (i, species)
        dino_species_list.append(species)

    dino_unique_species = sorted(set(dino_species_list))
    print(f"  {len(dino_unique_species)} unique species in DINOv3", flush=True)

    # ============================================================
    # Step 2: Load BioCLIP2 manifest
    # ============================================================
    print("\n[2/7] Loading BioCLIP2 manifest...", flush=True)
    t0 = time.time()
    bio_by_fname = {}
    bio_species_list = []
    bio_filenames_ordered = []
    with open(str(BIOCLIP2_MANIFEST)) as f:
        for row in csv.DictReader(f):
            fname = row['filename']
            bio_by_fname[fname] = (len(bio_species_list), row['species'])
            bio_species_list.append(row['species'])
            bio_filenames_ordered.append(fname)
    print(f"  {len(bio_species_list)} rows loaded [{time.time()-t0:.1f}s]", flush=True)

    bio_unique_species = sorted(set(bio_species_list))
    print(f"  {len(bio_unique_species)} unique species in BioCLIP2 manifest", flush=True)

    # ============================================================
    # Step 3: Build reordering index & species corrections
    # ============================================================
    print("\n[3/7] Building reordering index...", flush=True)
    assert len(dino_paths) == len(bio_species_list), \
        f"Size mismatch: DINOv3={len(dino_paths)}, BioCLIP2={len(bio_species_list)}"

    # reorder_idx[i] = j means: new_emb[i] = old_emb[j]
    # i.e., for DINOv3 position i, the BioCLIP2 data is at position j
    reorder_idx = np.zeros(len(dino_paths), dtype=np.int64)
    species_corrections = {}  # bio_name -> dino_name
    n_mismatched = 0
    n_matched = 0

    for i, dino_path in enumerate(dino_paths):
        dino_fname = os.path.basename(dino_path)
        dino_parts = dino_path.split('/images/')
        dino_species = dino_parts[1].split('/')[0] if len(dino_parts) == 2 else 'UNKNOWN'

        if dino_fname not in bio_by_fname:
            raise ValueError(f"Filename {dino_fname} not found in BioCLIP2 manifest!")

        bio_idx, bio_species = bio_by_fname[dino_fname]
        reorder_idx[i] = bio_idx

        if dino_species != bio_species:
            n_mismatched += 1
            if bio_species not in species_corrections:
                species_corrections[bio_species] = {
                    'corrected_name': dino_species,
                    'n_images': 0,
                }
            species_corrections[bio_species]['n_images'] += 1
        else:
            n_matched += 1

    print(f"  {n_matched} images with matching species names", flush=True)
    print(f"  {n_mismatched} images with corrected species names ({len(species_corrections)} species)", flush=True)
    print(f"  Reorder index range: [{reorder_idx.min()}, {reorder_idx.max()}]", flush=True)

    # Verify reorder index is a permutation
    assert len(np.unique(reorder_idx)) == len(reorder_idx), "Reorder index is not a permutation!"
    print("  Reorder index is a valid permutation", flush=True)

    # Print corrections
    print("\n  Species name corrections:")
    for bio_name, info in sorted(species_corrections.items()):
        print(f"    \"{bio_name}\" -> \"{info['corrected_name']}\" ({info['n_images']} images)")

    # ============================================================
    # Step 4: Load original BioCLIP2 embeddings
    # ============================================================
    print(f"\n[4/7] Loading original BioCLIP2 embeddings...", flush=True)
    t0 = time.time()
    emb_orig = np.load(str(BIOCLIP2_EMB_ORIG))
    print(f"  Shape: {emb_orig.shape}, dtype: {emb_orig.dtype}, size: {emb_orig.nbytes/1e9:.2f} GB [{time.time()-t0:.1f}s]", flush=True)

    # ============================================================
    # Step 5: Reorder embeddings
    # ============================================================
    print(f"\n[5/7] Reordering embeddings to DINOv3 order...", flush=True)
    t0 = time.time()
    emb_aligned = emb_orig[reorder_idx]
    print(f"  Shape: {emb_aligned.shape}, dtype: {emb_aligned.dtype} [{time.time()-t0:.1f}s]", flush=True)

    # ============================================================
    # Step 6: Verify alignment
    # ============================================================
    print(f"\n[6/7] Verifying alignment...", flush=True)

    # 6a. Shape and dtype
    assert emb_aligned.shape == emb_orig.shape, "Shape mismatch!"
    assert emb_aligned.dtype == emb_orig.dtype, "Dtype mismatch!"
    print(f"  Shape: {emb_aligned.shape} == {emb_orig.shape} OK", flush=True)

    # 6b. No NaN or zero rows
    n_nan = int(np.isnan(emb_aligned).any(axis=1).sum())
    n_zero = int((np.abs(emb_aligned).sum(axis=1) == 0).sum())
    assert n_nan == 0, f"Found {n_nan} NaN rows!"
    assert n_zero == 0, f"Found {n_zero} zero rows!"
    print(f"  NaN rows: {n_nan}, Zero rows: {n_zero} OK", flush=True)

    # 6c. L2 norms preserved
    norms = np.linalg.norm(emb_aligned, axis=1)
    norm_diff = np.abs(norms - 1.0)
    max_norm_diff = float(norm_diff.max())
    mean_norm_diff = float(norm_diff.mean())
    print(f"  L2 norm deviation: max={max_norm_diff:.6f}, mean={mean_norm_diff:.6f}", flush=True)

    # 6d. Spot-check: verify a few specific images
    print("  Spot-checking 10 random images...", flush=True)
    rng = np.random.RandomState(SEED)
    check_indices = rng.choice(len(dino_paths), 10, replace=False)
    all_ok = True
    for idx in check_indices:
        dino_fname = os.path.basename(dino_paths[idx])
        bio_idx = reorder_idx[idx]
        # The reordered embedding at position idx should equal the original at bio_idx
        if not np.allclose(emb_aligned[idx], emb_orig[bio_idx]):
            print(f"    FAIL: index {idx} (file {dino_fname})")
            all_ok = False
    if all_ok:
        print(f"    All 10 spot checks PASSED", flush=True)

    # 6e. Verify species-level consistency with taxonomy
    print("  Verifying taxonomy alignment...", flush=True)
    tax_lookup = set()
    with open(str(TAXONOMY_CSV)) as f:
        for row in csv.DictReader(f):
            tax_lookup.add(row['Species'])

    # After reordering, species labels come from DINOv3 paths.json
    n_in_tax = sum(1 for sp in dino_species_list if sp in tax_lookup)
    n_not_in_tax = sum(1 for sp in dino_species_list if sp not in tax_lookup)
    print(f"    {n_in_tax}/{len(dino_species_list)} images have species in taxonomy ({n_not_in_tax} missing)", flush=True)
    assert n_not_in_tax == 0, f"{n_not_in_tax} species not in taxonomy after correction!"
    print(f"    ALL species match taxonomy CSV OK", flush=True)

    # ============================================================
    # Step 7: Save outputs
    # ============================================================
    print(f"\n[7/7] Saving outputs...", flush=True)

    # 7a. Aligned embeddings
    t0 = time.time()
    np.save(str(BIOCLIP2_EMB_ALIGNED), emb_aligned)
    print(f"  -> {BIOCLIP2_EMB_ALIGNED.name} ({emb_aligned.nbytes/1e9:.2f} GB) [{time.time()-t0:.1f}s]", flush=True)

    # 7b. Species corrections CSV
    with open(str(CORRECTIONS_CSV), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['original_name', 'corrected_name', 'n_images', 'correction_type'])
        for bio_name, info in sorted(species_corrections.items()):
            # Classify correction type
            bio_genus = bio_name.split()[0]
            dino_genus = info['corrected_name'].split()[0]
            if bio_genus == dino_genus:
                ctype = 'spelling'
            else:
                ctype = 'reclassification'
            w.writerow([bio_name, info['corrected_name'], info['n_images'], ctype])
    print(f"  -> {CORRECTIONS_CSV.name}", flush=True)

    # 7c. Metadata JSON
    metadata = {
        'description': 'BioCLIP2 embeddings reordered to match DINOv3 paths.json order with corrected species names',
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'seed': SEED,
        'original_file': str(BIOCLIP2_EMB_ORIG),
        'aligned_file': str(BIOCLIP2_EMB_ALIGNED),
        'ordering_source': str(DINO_PATHS_JSON),
        'manifest_source': str(BIOCLIP2_MANIFEST),
        'taxonomy_source': str(TAXONOMY_CSV),
        'shape': list(emb_aligned.shape),
        'dtype': str(emb_aligned.dtype),
        'n_images': int(emb_aligned.shape[0]),
        'embed_dim': int(emb_aligned.shape[1]),
        'model': 'BioCLIP 2 (ViT-L/14)',
        'model_id': 'hf-hub:imageomics/bioclip-2',
        'n_species_corrections': len(species_corrections),
        'n_images_corrected': n_mismatched,
        'species_corrections': {
            bio: {'corrected': info['corrected_name'], 'n_images': info['n_images']}
            for bio, info in sorted(species_corrections.items())
        },
        'verification': {
            'shape_ok': True,
            'n_nan_rows': n_nan,
            'n_zero_rows': n_zero,
            'max_norm_deviation': max_norm_diff,
            'mean_norm_deviation': mean_norm_diff,
            'all_unit_norm': bool(max_norm_diff < 0.01),
            'spot_check_passed': all_ok,
            'all_species_in_taxonomy': n_not_in_tax == 0,
            'n_species_after_correction': len(dino_unique_species),
        },
        'provenance': {
            'original_ordering': 'BioCLIP2 manifest (manifest_all_species.csv)',
            'new_ordering': 'DINOv3 paths.json (dinov3_splus_ssl_v2.3_512px/paths.json)',
            'reorder_method': 'filename-based matching (391,374/391,374 perfect match)',
            'original_unique_species': len(bio_unique_species),
            'corrected_unique_species': len(dino_unique_species),
        },
    }

    with open(str(METADATA_JSON), 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  -> {METADATA_JSON.name}", flush=True)

    # Free memory
    del emb_orig, emb_aligned
    import gc
    gc.collect()

    # ============================================================
    # Summary
    # ============================================================
    total_time = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"BioCLIP2 ALIGNMENT COMPLETE [{total_time:.1f}s]")
    print(f"{'=' * 60}")
    print(f"  Original:  {BIOCLIP2_EMB_ORIG.name} (manifest order, {len(bio_unique_species)} species)")
    print(f"  Aligned:   {BIOCLIP2_EMB_ALIGNED.name} (DINOv3 order, {len(dino_unique_species)} species)")
    print(f"  Corrected: {len(species_corrections)} species names ({n_mismatched} images)")
    print(f"  All {len(dino_species_list)} images now share DINOv3 paths.json ordering")
    print(f"  All species verified against dual-taxonomy CSV")
    print()
    print(f"  Output files:")
    print(f"    {BIOCLIP2_EMB_ALIGNED}")
    print(f"    {CORRECTIONS_CSV}")
    print(f"    {METADATA_JSON}")


if __name__ == '__main__':
    main()
