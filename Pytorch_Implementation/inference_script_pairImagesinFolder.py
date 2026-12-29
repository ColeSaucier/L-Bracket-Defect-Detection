"""
Pair-aware anomaly inference script.
Evaluates two-sided components (A/B images) in a folder and prints defect / good decision.
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from pathlib import Path
from PIL import Image
import numpy as np
from sklearn.covariance import EmpiricalCovariance
import argparse
import re
from collections import defaultdict

# ====================== CONFIG ======================
# Update these paths to match your machine
DATA_ROOT = Path("/Users/colesaucier/Documents/3D Print Defect Model for L Bracket/Dataset Organized2")
TRAIN_DIR = DATA_ROOT / "Train"
THRESHOLD = 13.8929          # from previous run (95th percentile of good)

IMG_SIZE = 224
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ====================== MODEL ======================
print(f"Loading backbone on {DEVICE}...")
backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
backbone = nn.Sequential(*list(backbone.children())[:-1])
backbone = backbone.to(DEVICE).eval()

def extract_feature(image_path: Path) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feat = backbone(img_t).flatten(1).cpu().numpy()
    return feat

def fit_scorer():
    """Fit Mahalanobis covariance on training images (run once)."""
    print("Fitting Mahalanobis scorer on training set...")
    train_paths = list(TRAIN_DIR.glob("*.jpg")) + list(TRAIN_DIR.glob("*.png")) + list(TRAIN_DIR.glob("*.jpeg"))
    feats = []
    for p in train_paths:
        feats.append(extract_feature(p))
    train_feats = np.concatenate(feats, axis=0)
    cov = EmpiricalCovariance().fit(train_feats)
    return cov

def group_pairs(folder: Path):
    """Group images by component name, expecting *A.* and *B.* pairs."""
    groups = defaultdict(dict)
    for p in sorted(folder.glob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        stem = p.stem
        # Match something like "Good Batch16A" or "Bad Batch1B"
        m = re.match(r"(.*?)([AB])$", stem, re.IGNORECASE)
        if m:
            base, side = m.group(1).rstrip(), m.group(2).upper()
            groups[base][side] = p
        else:
            # fallback: treat as single image
            groups[stem]["A"] = p
    return groups

def evaluate_folder(folder: Path, cov, threshold: float = THRESHOLD):
    groups = group_pairs(folder)
    print(f"\nEvaluating folder: {folder}")
    print(f"Threshold: {threshold:.4f}\n")
    print(f"{'Component':<30} {'Score A':>10} {'Score B':>10} {'Average':>10} {'Decision':>12}")
    print("-" * 80)

    results = []
    for base, sides in sorted(groups.items()):
        scores = {}
        for side in ("A", "B"):
            if side in sides:
                feat = extract_feature(sides[side])
                scores[side] = float(cov.mahalanobis(feat)[0])
            else:
                scores[side] = None

        if scores["A"] is not None and scores["B"] is not None:
            avg = (scores["A"] + scores["B"]) / 2
        elif scores["A"] is not None:
            avg = scores["A"]
        else:
            avg = scores["B"]

        decision = "DEFECT" if avg > threshold else "GOOD"
        a_str = f"{scores['A']:.2f}" if scores["A"] is not None else "  -  "
        b_str = f"{scores['B']:.2f}" if scores["B"] is not None else "  -  "
        print(f"{base:<30} {a_str:>10} {b_str:>10} {avg:>10.2f} {decision:>12}")
        results.append((base, avg, decision))

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate two-sided components for defects")
    parser.add_argument("folder", type=str, help="Folder containing A/B image pairs")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="Anomaly score threshold")
    args = parser.parse_args()

    cov = fit_scorer()
    evaluate_folder(Path(args.folder), cov, args.threshold)