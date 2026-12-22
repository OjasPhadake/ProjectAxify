"""
Experiments to close the accuracy gap between baseline MNIST and axified/skeleton images.
Baseline: ~94.6%  |  Current skeleton MLP: ~69.5%

Experiments:
  1. MLP + more epochs (30)
  2. CNN on skeleton images
  3. CNN + morphological dilation preprocessing
"""

import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image
from scipy.ndimage import binary_dilation
from sklearn.model_selection import train_test_split
from pathlib import Path

SKELETON_DIR = Path(__file__).parent / "mnist_skeletons"
SEED = 42

# ── helpers ──────────────────────────────────────────────────────────────────

def extract_label(filename):
    match = re.search(r'(\d+)\.png', filename)
    return int(match.group(1)) if match else None

def load_skeletons(directory, n=5000):
    images, labels = [], []
    for filename in sorted(os.listdir(directory)):
        if not filename.endswith('.png'):
            continue
        label = extract_label(filename)
        if label is None:
            continue
        img = Image.open(os.path.join(directory, filename)).convert('L').resize((28, 28))
        images.append(np.array(img) / 255.0)
        labels.append(label)
        if len(images) == n:
            break
    return np.array(images, dtype=np.float32), np.array(labels)

def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

def make_loaders(X_tr, y_tr, X_te, y_te, batch=32):
    Xtr = torch.tensor(X_tr, dtype=torch.float32)
    Xte = torch.tensor(X_te, dtype=torch.float32)
    ytr = torch.tensor(y_tr, dtype=torch.long)
    yte = torch.tensor(y_te, dtype=torch.long)
    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch, shuffle=True)
    test_loader  = DataLoader(TensorDataset(Xte, yte),  batch_size=batch)
    return train_loader, test_loader, Xte, yte

def train(model, train_loader, test_loader, epochs, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    best_val = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for Xb, yb in train_loader:
            opt.zero_grad()
            logits = model(Xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(yb)
            correct    += (logits.argmax(1) == yb).sum().item()
            total      += len(yb)
        sched.step()

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for Xb, yb in test_loader:
                val_correct += (model(Xb).argmax(1) == yb).sum().item()
                val_total   += len(yb)
        val_acc = val_correct / val_total
        if val_acc > best_val:
            best_val = val_acc
        if epoch % 5 == 0 or epoch == epochs:
            print(f"  Epoch {epoch:>3}/{epochs} — loss: {total_loss/total:.4f}  "
                  f"acc: {correct/total:.4f}  val_acc: {val_acc:.4f}")
    return best_val

def evaluate(model, Xte, yte):
    model.eval()
    with torch.no_grad():
        logits = model(Xte)
    return (logits.argmax(1) == yte).float().mean().item()

# ── models ───────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64),  nn.ReLU(),
            nn.Linear(64, 10),
        )
    def forward(self, x):
        return self.net(x)

class CNN(nn.Module):
    """Small CNN suited for sparse 28x28 skeleton images."""
    def __init__(self, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                          # 14x14
            nn.Dropout2d(0.25),

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                          # 7x7
            nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        # x: (B, 28, 28) → add channel dim
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.classifier(self.features(x))

# ── preprocessing ─────────────────────────────────────────────────────────────

def dilate_skeletons(X, iterations=2):
    """Binary-dilate each skeleton image to thicken lines."""
    struct = np.ones((3, 3), dtype=bool)
    out = np.zeros_like(X)
    for i, img in enumerate(X):
        # skeleton pixels are dark (low value after normalization if background=white)
        # invert: digit pixels ≈ 0 after /255 on a white-background image
        digit_mask = img < 0.5
        dilated = binary_dilation(digit_mask, structure=struct, iterations=iterations)
        out[i] = np.where(dilated, 0.0, 1.0)   # keep same convention: digit=dark
    return out

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading skeleton images …")
    X_all, y_all = load_skeletons(SKELETON_DIR)
    print(f"  Loaded {len(X_all)} images\n")

    X_tr, X_te, y_tr, y_te = split(X_all, y_all)

    results = {}

    # ── Experiment 1: MLP with more epochs + BatchNorm + Dropout ─────────────
    print("=" * 60)
    print("Experiment 1: Improved MLP (30 epochs, BN, Dropout)")
    print("=" * 60)
    tr_loader, te_loader, Xte_t, yte_t = make_loaders(X_tr, y_tr, X_te, y_te)
    mlp = MLP()
    train(mlp, tr_loader, te_loader, epochs=30)
    acc1 = evaluate(mlp, Xte_t, yte_t)
    results["Improved MLP (30 ep)"] = acc1
    print(f"  >> Final test accuracy: {acc1:.4f}\n")

    # ── Experiment 2: CNN on raw skeletons ────────────────────────────────────
    print("=" * 60)
    print("Experiment 2: CNN on raw skeleton images (30 epochs)")
    print("=" * 60)
    tr_loader, te_loader, Xte_t, yte_t = make_loaders(X_tr, y_tr, X_te, y_te)
    cnn = CNN()
    train(cnn, tr_loader, te_loader, epochs=30)
    acc2 = evaluate(cnn, Xte_t, yte_t)
    results["CNN raw skeletons"] = acc2
    print(f"  >> Final test accuracy: {acc2:.4f}\n")

    # ── Experiment 3: CNN + dilated skeletons (iterations=2) ─────────────────
    print("=" * 60)
    print("Experiment 3: CNN + dilated skeletons (dilation=2, 30 epochs)")
    print("=" * 60)
    X_tr_d = dilate_skeletons(X_tr, iterations=2)
    X_te_d = dilate_skeletons(X_te, iterations=2)
    tr_loader, te_loader, Xte_t, yte_t = make_loaders(X_tr_d, y_tr, X_te_d, y_te)
    cnn2 = CNN()
    train(cnn2, tr_loader, te_loader, epochs=30)
    acc3 = evaluate(cnn2, Xte_t, yte_t)
    results["CNN + dilation-2"] = acc3
    print(f"  >> Final test accuracy: {acc3:.4f}\n")

    # ── Experiment 4: CNN + dilated skeletons (iterations=3) ─────────────────
    print("=" * 60)
    print("Experiment 4: CNN + dilated skeletons (dilation=3, 30 epochs)")
    print("=" * 60)
    X_tr_d3 = dilate_skeletons(X_tr, iterations=3)
    X_te_d3 = dilate_skeletons(X_te, iterations=3)
    tr_loader, te_loader, Xte_t, yte_t = make_loaders(X_tr_d3, y_tr, X_te_d3, y_te)
    cnn3 = CNN()
    train(cnn3, tr_loader, te_loader, epochs=30)
    acc4 = evaluate(cnn3, Xte_t, yte_t)
    results["CNN + dilation-3"] = acc4
    print(f"  >> Final test accuracy: {acc4:.4f}\n")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Baseline MNIST (MLP, 10 ep)      :  0.9460  [reference]")
    print(f"  Skeleton MLP (original, 10 ep)   :  0.6950  [original]")
    for name, acc in results.items():
        gap = 0.9460 - acc
        print(f"  {name:<38}: {acc:.4f}  (gap = {gap:+.4f})")

if __name__ == "__main__":
    main()
