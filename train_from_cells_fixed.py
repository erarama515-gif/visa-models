#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_from_cells_fixed.py – Train CNN on single-digit cell images
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import random
import sys
import re
from collections import Counter
from PIL import Image


def extract_digit_28(mask_region):
    if mask_region.size == 0:
        return None
    rs = np.sum(mask_region == 255, axis=1)
    cs = np.sum(mask_region == 255, axis=0)
    ar = np.where(rs > 0)[0]
    ac = np.where(cs > 0)[0]
    if len(ar) == 0 or len(ac) == 0:
        return None
    cropped = mask_region[ar[0]:ar[-1]+1, ac[0]:ac[-1]+1]
    h, w = cropped.shape
    size = max(h, w) + 4
    sq = np.zeros((size, size), dtype=np.uint8)
    oy = (size - h) // 2
    ox = (size - w) // 2
    sq[oy:oy+h, ox:ox+w] = cropped
    return cv2.resize(sq, (28, 28), interpolation=cv2.INTER_AREA)


CELLS_DIR = "cells"
OUT_MODEL = "digit_cnn.pt"
EPOCHS = 40
BATCH_SIZE = 64
LEARNING_RATE = 0.001
VAL_SPLIT = 0.2
AUGMENT = True


class DigitCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def load_images_from_folder(folder):
    X = []
    y = []
    digit_folders = []
    for item in os.listdir(folder):
        sub = os.path.join(folder, item)
        if os.path.isdir(sub) and item.isdigit() and 0 <= int(item) <= 9:
            digit_folders.append((int(item), sub))

    if digit_folders:
        print("Detected digit folders (0-9).")
        for label, subfolder in digit_folders:
            for fname in os.listdir(subfolder):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif")):
                    path = os.path.join(subfolder, fname)
                    img = load_and_process_image(path)
                    if img is not None:
                        X.append(img)
                        y.append(label)
        return np.array(X, dtype=np.uint8), np.array(y, dtype=np.int64)

    print("Extracting labels from filenames.")
    for fname in os.listdir(folder):
        if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif")):
            match = re.search(r"\d", fname)
            if not match:
                continue
            label = int(match.group())
            if label < 0 or label > 9:
                continue
            path = os.path.join(folder, fname)
            img = load_and_process_image(path)
            if img is not None:
                X.append(img)
                y.append(label)
    return np.array(X, dtype=np.uint8), np.array(y, dtype=np.int64)


def load_and_process_image(path):
    try:
        pil_img = Image.open(path)
        if hasattr(pil_img, "n_frames") and pil_img.n_frames > 1:
            pil_img.seek(0)
        rgb = np.array(pil_img.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((2, 2), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        digit = extract_digit_28(mask)
        if digit is not None:
            return digit
        resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
        _, resized = cv2.threshold(resized, 30, 255, cv2.THRESH_BINARY)
        return resized
    except Exception as e:
        print(f"Error reading {path}: {e}")
        return None


def augment_image(img, label=None):
    h, w = img.shape
    img = img.copy()
    if random.random() < 0.7:
        tx, ty = random.randint(-2, 2), random.randint(-2, 2)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        img = cv2.warpAffine(img, M, (w, h), borderValue=0)
    if random.random() < 0.5:
        angle = random.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=0)
    if random.random() < 0.5:
        shear = random.uniform(-0.4, 0.4)
        M_shear = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
        img = cv2.warpAffine(img, M_shear, (w, h), borderValue=0)
    if random.random() < 0.5:
        scale = random.uniform(0.85, 1.15)
        new = int(w * scale)
        resized = cv2.resize(img, (new, new), interpolation=cv2.INTER_AREA)
        if new < w:
            pad = (w - new) // 2
            img = cv2.copyMakeBorder(resized, pad, w - new - pad, pad, w - new - pad, cv2.BORDER_CONSTANT, value=0)
        else:
            start = (new - w) // 2
            img = resized[start:start + w, start:start + w]
    if random.random() < 0.4:
        thickness = random.choice([1, 1, 2])
        if random.random() < 0.6:
            cy = h // 2 + random.randint(-2, 2)
            cv2.line(img, (0, cy), (w - 1, cy), 255, thickness)
        else:
            y_line = random.randint(8, 20)
            cv2.line(img, (0, y_line), (w - 1, y_line), 255, thickness)
    if random.random() < 0.3:
        y_cut = random.randint(6, 22)
        thickness = random.choice([1, 2])
        img[max(0, y_cut):min(h, y_cut + thickness), :] = 0
    if random.random() < 0.4:
        for _ in range(random.randint(2, 6)):
            img[random.randint(0, h - 1), random.randint(0, w - 1)] = 255
    if random.random() < 0.3:
        if random.random() < 0.5:
            img = cv2.dilate(img, np.ones((2, 2), np.uint8), iterations=1)
        else:
            img = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return img


def train_model(X, y, epochs=EPOCHS):
    idx = np.arange(len(X))
    np.random.seed(42)
    np.random.shuffle(idx)
    X, y = X[idx], y[idx]

    split = int((1 - VAL_SPLIT) * len(X))
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    print(f"Training: {len(X_train)} | Val: {len(X_val)}")

    class CellDataset(torch.utils.data.Dataset):
        def __init__(self, X, y, augment):
            self.X = X
            self.y = y
            self.augment = augment
        def __len__(self):
            return len(self.X)
        def __getitem__(self, idx):
            img = self.X[idx]
            label = int(self.y[idx])
            if self.augment:
                img = augment_image(img, label)
            t = torch.from_numpy(img).float() / 255.0
            return t.unsqueeze(0), label

    train_loader = DataLoader(CellDataset(X_train, y_train, AUGMENT), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(CellDataset(X_val, y_val, False), batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = DigitCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        train_correct = 0
        train_total = 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_correct += (logits.argmax(1) == yb).sum().item()
            train_total += Xb.size(0)

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                logits = model(Xb)
                val_correct += (logits.argmax(1) == yb).sum().item()
                val_total += Xb.size(0)

        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        print(f"Epoch {epoch:2d}/{epochs}: train={train_acc:.2f}% | val={val_acc:.2f}%")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), OUT_MODEL)
            print(f"  Saved best model (val={val_acc:.2f}%)")
        scheduler.step()

    print(f"\nBest val accuracy: {best_val_acc:.2f}%")
    print(f"Model saved: '{OUT_MODEL}'")


def main():
    print("=" * 60)
    print("     CNN Training on Single-Digit Cell Images")
    print("=" * 60)

    print(f"\nReading from: {CELLS_DIR}")
    X_real, y_real = load_images_from_folder(CELLS_DIR)
    if len(X_real) == 0:
        print("No valid images found.")
        sys.exit(1)
    print(f"Loaded {len(X_real)} images.")
    print(f"Distribution: {np.bincount(y_real, minlength=10)}")

    train_model(X_real, y_real, epochs=EPOCHS)
    print("\nDone. Use `digit_cnn.pt` in your OCR pipeline.")


if __name__ == "__main__":
    main()
