# ============================================================
# AUTOMATIC FILTERING OF SYNTHETIC EMCI SLICES
# ============================================================

"""
This script filters low-quality synthetic EMCI MRI slices generated
by a GAN. The filtering process ensures that only high-quality images
are retained for data augmentation during classifier training.

Filtering criteria:
1. Mean intensity threshold: removes images that are too dark or collapsed.
2. Foreground area: ensures sufficient brain-region coverage.
3. Edge strength (Laplacian variance): removes blurry images.
"""

import os
import cv2
import numpy as np
from tqdm import tqdm

# -----------------------------
# CONFIGURATION
# -----------------------------
SYN_DIR = "slices_256/augmented_10/EMCI_synthetic"          # Raw synthetic EMCI images
FILTERED_DIR = "slices_256/augmented_10/EMCI_synthetic_filtered"  # Directory for filtered images
os.makedirs(FILTERED_DIR, exist_ok=True)

SYN_DIR = "slices_256/augmented_20/EMCI_synthetic"          # Raw synthetic EMCI images
FILTERED_DIR = "slices_256/augmented_20/EMCI_synthetic_filtered"  # Directory for filtered images
os.makedirs(FILTERED_DIR, exist_ok=True)

SYN_DIR = "slices_256/train_augmented/EMCI_synthetic"          # Raw synthetic EMCI images
FILTERED_DIR = "slices_256/train_augmented/EMCI_synthetic_filtered"  # Directory for filtered images
os.makedirs(FILTERED_DIR, exist_ok=True)

# List all PNG images in the synthetic directory
files = [f for f in os.listdir(SYN_DIR) if f.endswith(".png")]

# Counters for reporting
kept = 0
removed = 0

# -----------------------------
# FILTERING LOOP
# -----------------------------
for fname in tqdm(files):
    path = os.path.join(SYN_DIR, fname)

    # Load image in grayscale
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue

    # Normalize pixel values to [0,1]
    img = img / 255.0

    # 1️⃣ Mean intensity: reject extremely dark images
    mean_intensity = img.mean()

    # 2️⃣ Foreground area: proportion of pixels above 0.1 intensity
    foreground_area = np.sum(img > 0.1) / img.size

    # 3️⃣ Edge strength using Laplacian variance: reject blurry images
    laplacian_var = cv2.Laplacian((img*255).astype(np.uint8), cv2.CV_64F).var()

    # ---- Apply filtering thresholds ----
    if (
        mean_intensity > 0.05 and
        foreground_area > 0.05 and
        laplacian_var > 15
    ):
        # Save the filtered image
        cv2.imwrite(os.path.join(FILTERED_DIR, fname), (img*255).astype(np.uint8))
        kept += 1
    else:
        removed += 1

# -----------------------------
# REPORT RESULTS
# -----------------------------
print("Filtering complete.")
print("Kept:", kept)
print("Removed:", removed)