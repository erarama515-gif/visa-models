#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""visa_ocr_v3.py - VisaOCRNet for BLS CAPTCHA digit recognition."""

import argparse, os, sys, re, random, io
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

IMG_W, IMG_H = 150, 80
NUM_POSITIONS = 3
NUM_CLASSES = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess_cell_v2(img_bytes: bytes) -> np.ndarray:
    """Preprocess CAPTCHA cell image to 80x150 normalized float32 mask."""
    try:
        pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return np.zeros((IMG_H, IMG_W), dtype=np.float32)
    rgb = np.array(pil)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    clean = np.zeros_like(thresh)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 20:
            clean[labels == i] = 255
    if clean.sum() == 0:
        clean = thresh
    coords = np.column_stack(np.where(clean > 0))
    if len(coords) == 0:
        return np.zeros((IMG_H, IMG_W), dtype=np.float32)
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    cropped = clean[y_min:y_max+1, x_min:x_max+1]
    canvas = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    h_crop, w_crop = cropped.shape
    scale = min(IMG_H / h_crop, IMG_W / w_crop) * 0.9
    new_w, new_h = int(w_crop * scale), int(h_crop * scale)
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x_offset = (IMG_W - new_w) // 2
    y_offset = (IMG_H - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return canvas.astype(np.float32) / 255.0


def augment_mask(mask: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply random augmentations for training."""
    img = (mask * 255).astype(np.uint8)
    h, w = img.shape
    M = np.float32([[1, 0, rng.randint(-4, 4)], [0, 1, rng.randint(-3, 3)]])
    img = cv2.warpAffine(img, M, (w, h), borderValue=0)
    if rng.random() < 0.25:
        for _ in range(rng.randint(1, 3)):
            ex, ey = rng.randint(0, w-10), rng.randint(0, h-5)
            ew, eh = rng.randint(4, 12), rng.randint(2, 6)
            img[ey:ey+eh, ex:ex+ew] = 0
    if rng.random() < 0.3:
        n = rng.randint(5, 25)
        ys = np.random.randint(0, h, n)
        xs = np.random.randint(0, w, n)
        img[ys, xs] = 255
    if rng.random() < 0.4:
        ksize = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (ksize, ksize), 0.8)
    return img.astype(np.float32) / 255.0


class VisaOCRNet(nn.Module):
    """Multi-head CNN for 3-digit CAPTCHA recognition."""
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.dropout = nn.Dropout(0.3)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
                nn.Linear(128 * 4 * 4, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(64, num_classes)
            ) for _ in range(NUM_POSITIONS)
        ])

    def forward(self, x):
        f = self.stem(x)
        f = self.layer1(f)
        f = self.layer2(f)
        f = self.layer3(f)
        f = self.dropout(f)
        _, _, _, W = f.shape
        third = W // 3
        slices = [
            f[:, :, :, max(0, i * third - 2): min(W, (i + 1) * third + 2)]
            for i in range(3)
        ]
        return [head(s) for head, s in zip(self.heads, slices)]


def parse_label(filename: str) -> Optional[str]:
    m = re.search(r'(\d{3})', Path(filename).stem)
    return m.group(1) if m else None


class CleanCaptchaDataset(Dataset):
    def __init__(self, image_paths: List[str], augment: bool = False):
        self.items = []
        for p in image_paths:
            label = parse_label(os.path.basename(p))
            if label:
                self.items.append((p, label))
        self.augment = augment
        self.rng = random.Random(42)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        with open(path, 'rb') as f:
            data = f.read()
        mask = preprocess_cell_v2(data)
        if self.augment and random.random() < 0.6:
            mask = augment_mask(mask, self.rng)
        x = torch.from_numpy(mask).unsqueeze(0).float()
        y = torch.tensor([int(c) for c in label], dtype=torch.long)
        return x, y


def train_epoch(model, loader, optimizer, criterion, epoch):
    model.train()
    total_loss = total_correct = total = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch:02d}", unit="batch")
    for x, y in pbar:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(x)
        loss = sum(criterion(out, y[:, i]) for i, out in enumerate(outputs)) / 3
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        preds = torch.stack([o.argmax(1) for o in outputs], dim=1)
        total_correct += (preds == y).all(dim=1).sum().item()
        total += x.size(0)
        total_loss += loss.item() * x.size(0)
        pbar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{100.*total_correct/total:.1f}%")
    return total_loss / total, 100.0 * total_correct / total


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for x, y in tqdm(loader, desc="Valid", unit="batch"):
        x, y = x.to(DEVICE), y.to(DEVICE)
        outputs = model(x)
        preds = torch.stack([o.argmax(1) for o in outputs], dim=1)
        correct += (preds == y).all(dim=1).sum().item()
        total += x.size(0)
    return 100.0 * correct / total if total else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_dir", required=True, help="Folder with labeled CAPTCHA images")
    ap.add_argument("--out_model", default="visa_model.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", help="Path to checkpoint to resume from")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    print(f"Device: {DEVICE}")

    img_dir = Path(args.real_dir)
    if not img_dir.exists():
        print(f"Folder not found: {img_dir}")
        sys.exit(1)
    all_files = []
    for ext in ("*.gif", "*.png", "*.jpg", "*.jpeg"):
        all_files.extend(str(p) for p in img_dir.glob(ext))
    print(f"Found {len(all_files)} images.")

    random.shuffle(all_files)
    split = int(0.85 * len(all_files))
    train_paths, val_paths = all_files[:split], all_files[split:]

    train_ds = CleanCaptchaDataset(train_paths, augment=True)
    val_ds = CleanCaptchaDataset(val_paths, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    model = VisaOCRNet().to(DEVICE)
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        print("Resumed model weights.")
    else:
        print("Starting from scratch.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        t_loss, t_acc = train_epoch(model, train_loader, optimizer, criterion, epoch)
        scheduler.step()
        v_acc = evaluate(model, val_loader)

        if v_acc > best_acc:
            best_acc = v_acc
            torch.save({"model_state": model.state_dict()}, args.out_model)
            flag = " *saved*"
        else:
            flag = ""

        print(f"Epoch {epoch:02d} | loss={t_loss:.4f} tr={t_acc:.1f}% val={v_acc:.1f}%{flag}")

    print(f"\nFinished. Best val accuracy = {best_acc:.2f}%")
    print(f"Model saved -> {args.out_model}")


if __name__ == "__main__":
    main()
