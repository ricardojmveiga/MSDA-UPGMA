#!/usr/bin/env python3
"""
Extract figures from the v4n sanity check notebook for the paper.

Source: sanity_check_7b_512px_v4n_executed.ipynb
Target: manuscript/figures/ (PNG + PDF for each figure)

Usage:
    python3 extract_v4n_figures.py
"""

import json
import base64
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
NOTEBOOK_PATH = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/"
    "00_embeddings/sanity_check_results/"
    "sanity_check_7b_512px_v4n_executed.ipynb"
)
OUTPUT_DIR = Path(__file__).parent  # manuscript/figures/

# ── Cell-to-figure mapping ─────────────────────────────────────────────────────
# Format: (cell_index, image_index_within_cell, output_filename_stem)
# image_index=0 means first image output in that cell

MAIN_FIGURES = [
    (33, 0, "figure5_taxonomic_distance_monotonicity"),
    (43, 0, "figure6_knn_accuracy_error_analysis"),
    (62, 0, "figure7_nmi_k_discovery_profile"),
    (38, 0, "figure8_order_dendrogram_upgma"),
    (39, 0, "figure9_tsne_species_centroids"),
    (52, 0, "figure10_cpcc_linkage_comparison"),
]

SUPPLEMENTARY_FIGURES = [
    (27, 0, "supplementary_figS1_class_imbalance"),
    (29, 0, "supplementary_figS2_intra_inter_separation"),
    (31, 0, "supplementary_figS3_per_species_analysis"),
    (36, 0, "supplementary_figS4_phylo_correlation"),
    (38, 1, "supplementary_figS5_species_dendrogram_truncated"),
    (40, 0, "supplementary_figS6_genus_family_dendrograms"),
    (41, 0, "supplementary_figS7_distance_distributions"),
    (47, 0, "supplementary_figS8_proxy_inp"),
    (49, 0, "supplementary_figS9_discriminability"),
    (58, 0, "supplementary_figS10_rankme_quality"),
    (64, 0, "supplementary_figS11_hubness"),
]

# Also extract the subsampled taxonomic distance (Cell 32) for reference
EXTRA_FIGURES = [
    (32, 0, "extra_taxonomic_distance_subsampled"),
]

ALL_FIGURES = MAIN_FIGURES + SUPPLEMENTARY_FIGURES + EXTRA_FIGURES


def extract_image_from_cell(cell, image_index=0):
    """Extract base64-encoded PNG data from a notebook cell's outputs.

    Returns decoded bytes or None if no image found at that index.
    """
    if cell["cell_type"] != "code" or "outputs" not in cell:
        return None

    img_count = 0
    for output in cell["outputs"]:
        if "data" in output and "image/png" in output["data"]:
            if img_count == image_index:
                img_data = output["data"]["image/png"]
                # Handle both string and list-of-strings formats
                if isinstance(img_data, list):
                    img_data = "".join(img_data)
                # Strip whitespace/newlines before decoding
                img_data = img_data.strip()
                return base64.b64decode(img_data)
            img_count += 1

    return None


def png_to_pdf(png_path, pdf_path):
    """Convert PNG to PDF using PIL (Pillow).

    Falls back to a simple copy message if Pillow is not available.
    """
    try:
        from PIL import Image
        img = Image.open(png_path)
        # Convert RGBA to RGB for PDF (PDF doesn't support alpha)
        if img.mode == "RGBA":
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[3])
            img = background
        elif img.mode != "RGB":
            img = img.convert("RGB")
        img.save(pdf_path, "PDF", resolution=300)
        return True
    except ImportError:
        print(f"  WARNING: Pillow not installed, skipping PDF conversion for {png_path.name}")
        return False
    except Exception as e:
        print(f"  WARNING: PDF conversion failed for {png_path.name}: {e}")
        return False


def main():
    print(f"Loading notebook: {NOTEBOOK_PATH}")
    with open(NOTEBOOK_PATH, "r") as f:
        nb = json.load(f)

    cells = nb["cells"]
    print(f"Total cells: {len(cells)}")
    print(f"Figures to extract: {len(ALL_FIGURES)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print()

    success_count = 0
    fail_count = 0

    for cell_idx, img_idx, stem in ALL_FIGURES:
        png_path = OUTPUT_DIR / f"{stem}.png"
        pdf_path = OUTPUT_DIR / f"{stem}.pdf"

        if cell_idx >= len(cells):
            print(f"  FAIL: Cell {cell_idx} out of range (max={len(cells)-1})")
            fail_count += 1
            continue

        img_bytes = extract_image_from_cell(cells[cell_idx], img_idx)

        if img_bytes is None:
            print(f"  FAIL: No image at cell {cell_idx}, index {img_idx}")
            fail_count += 1
            continue

        # Save PNG
        with open(png_path, "wb") as f:
            f.write(img_bytes)

        # Convert to PDF
        pdf_ok = png_to_pdf(png_path, pdf_path)

        size_kb = len(img_bytes) / 1024
        status = "PNG+PDF" if pdf_ok else "PNG only"
        print(f"  OK: Cell {cell_idx}[{img_idx}] → {stem} ({size_kb:.0f} KB, {status})")
        success_count += 1

    print()
    print(f"Done: {success_count} extracted, {fail_count} failed")

    # Print image dimensions for quality check
    print()
    print("Image dimensions (for DPI quality check):")
    try:
        from PIL import Image
        for cell_idx, img_idx, stem in ALL_FIGURES:
            png_path = OUTPUT_DIR / f"{stem}.png"
            if png_path.exists():
                img = Image.open(png_path)
                w, h = img.size
                # column width ~3.5in, full width ~7in
                # At 300 DPI: column needs 1050px, full needs 2100px
                dpi_col = w / 3.5
                dpi_full = w / 7.0
                quality = "HIGH" if w >= 2100 else ("OK" if w >= 1050 else "LOW")
                print(f"  {stem}: {w}×{h} px (col@{dpi_col:.0f}dpi, full@{dpi_full:.0f}dpi) [{quality}]")
    except ImportError:
        print("  (Pillow not available, skipping dimension check)")


if __name__ == "__main__":
    main()
