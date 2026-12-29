import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from PIL import Image
import numpy as np
from sklearn.covariance import EmpiricalCovariance
from sklearn.neighbors import NearestNeighbors

DATA_ROOT = Path("/Users/colesaucier/Documents/3D Print Defect Model for L Bracket/Dataset Organized2")
TRAIN_DIR = DATA_ROOT / "Train"
TEST_GOOD = DATA_ROOT / "Test" / "Good"
TEST_DEFECT = DATA_ROOT / "Test" / "Defect"

IMG_SIZE = 640
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {DEVICE}")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

class FlatImageFolder(Dataset):
    def __init__(self, root, transform=None):
        self.paths = sorted(
            list(Path(root).glob("*.jpg")) +
            list(Path(root).glob("*.png")) +
            list(Path(root).glob("*.jpeg"))
        )
        self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img) if self.transform else img

# Stronger frozen backbone
backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
backbone = nn.Sequential(*list(backbone.children())[:-1])  # global average pool features [2048]
backbone = backbone.to(DEVICE).eval()

def extract_features(folder):
    ds = FlatImageFolder(folder, transform)
    if len(ds) == 0:
        raise ValueError(f"No images found in {folder}")
    loader = DataLoader(ds, batch_size=8, shuffle=False)
    feats = []
    with torch.no_grad():
        for imgs in loader:
            imgs = imgs.to(DEVICE)
            f = backbone(imgs).flatten(1)  # [B, 2048]
            feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)

print("Extracting train features...")
train_feats = extract_features(TRAIN_DIR)
print(f"Train: {train_feats.shape[0]} images, feature dim {train_feats.shape[1]}")

# --- Method A: Mahalanobis distance (often better with small N) ---
cov = EmpiricalCovariance().fit(train_feats)
mean = train_feats.mean(axis=0)

def mahalanobis_scores(feats):
    return cov.mahalanobis(feats)

# --- Method B: k-NN distance (k=3 to reduce sensitivity) ---
nn_model = NearestNeighbors(n_neighbors=3, metric="euclidean")
nn_model.fit(train_feats)

def knn_scores(feats):
    dists, _ = nn_model.kneighbors(feats)
    return dists.mean(axis=1)  # average of 3 nearest

def evaluate(name, score_fn):
    good = score_fn(extract_features(TEST_GOOD))
    defect = score_fn(extract_features(TEST_DEFECT))
    # Threshold = 95th percentile of good (or of train if you prefer)
    thresh = np.percentile(good, 95)
    det_rate = (defect > thresh).mean() * 100
    fpr = (good > thresh).mean() * 100
    print(f"\n=== {name} ===")
    print(f"Good   mean={good.mean():.3f}  max={good.max():.3f}")
    print(f"Defect mean={defect.mean():.3f}  min={defect.min():.3f}")
    print(f"Threshold (95% good): {thresh:.3f}")
    print(f"Defect detection rate: {det_rate:.1f}%")
    print(f"False positive on Good: {fpr:.1f}%")
    # Rough separation signal
    print(f"Defect mean / Good mean: {defect.mean() / (good.mean() + 1e-8):.2f}x")

evaluate("Mahalanobis", mahalanobis_scores)
evaluate("k-NN (k=3)", knn_scores)