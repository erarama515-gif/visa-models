#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_cnn.py
============
يُدرّب شبكة CNN على الأرقام المُستخرجة من كابتشا فيزا الصناعية.

البنية: 3 Conv layers + 2 FC layers = ~50K parameter
الدقة المستهدفة: >99% على التحقق، >95% على العينات الحقيقية.

التدريب على CPU يستغرق ~2 دقيقة لـ 20K عينة و 15 epochs.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import cv2
import os
import random

# ------------------------------------------------------------------
# CNN Architecture
# ------------------------------------------------------------------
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
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # 14x14
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # 7x7
        x = F.relu(self.bn3(self.conv3(x)))              # 7x7
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

# ------------------------------------------------------------------
# Data Augmentation (محسّن لمقاومة الشطب)
# ------------------------------------------------------------------
def augment_image(img, label=None):
    """تحسين مقاومة النموذج بتنويعات عشوائية (بما فيها الإمالة الشديدة)."""
    h, w = img.shape
    img = img.copy()

    # Translation
    tx = random.randint(-2, 2)
    ty = random.randint(-2, 2)
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    img = cv2.warpAffine(img, M, (w, h), borderValue=0)

    # Rotation
    if random.random() < 0.5:
        angle = random.uniform(-8, 8)
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=0)

    # ⬇️⬇️⬇️ التعديل الجديد: إضافة Shear (إمالة) لمحاكاة الأرقام المائلة بشدة ⬇️⬇️⬇️
    if random.random() < 0.5:
        shear = random.uniform(-0.35, 0.35)   # إمالة لليمين (موجب) أو لليسار (سالب)
        M_shear = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
        img = cv2.warpAffine(img, M_shear, (w, h), borderValue=0)

    # Scale
    if random.random() < 0.5:
        scale = random.uniform(0.85, 1.15)
        new_size = int(w * scale)
        resized = cv2.resize(img, (new_size, new_size), interpolation=cv2.INTER_AREA)
        if new_size < w:
            pad = (w - new_size)//2
            img = cv2.copyMakeBorder(resized, pad, w - new_size - pad, pad, w - new_size - pad,
                                     cv2.BORDER_CONSTANT, value=0)
        else:
            start = (new_size - w)//2
            img = resized[start:start+w, start:start+w]

    # إضافة خط أفقي عشوائي (محاكاة شطب) بنمط قريب من الكابتشا
    # الهدف: تعليم CNN قراءة الرقم والخط عليه
    strike_prob = 0.4
    if label in (0,8,9):  # الأرقام ذات الحلقات تحتاج رؤية الخط كثيراً
        strike_prob = 0.55
    if random.random() < strike_prob:
        y_line = random.randint(8, 20)  # يمر في المنتصف غالباً
        thickness = random.choice([1, 1, 2])
        # الخط يمتد عرض الصورة كاملاً (محاكاة الشطب الطويل)
        cv2.line(img, (0, y_line), (w-1, y_line), 255, thickness)

    # إضافة نقط عشوائية صغيرة (محاكاة خلفية منقطة)
    if random.random() < 0.4:
        for _ in range(random.randint(2, 6)):
            px = random.randint(0, w-1)
            py = random.randint(0, h-1)
            img[py, px] = 255

    # Morphological thick/thin (محاكاة سمك الخطوط المختلفة)
    if random.random() < 0.35:
        if random.random() < 0.5:
            img = cv2.dilate(img, np.ones((2,2), np.uint8), iterations=1)   # thicker
        else:
            img = cv2.erode(img, np.ones((2,2), np.uint8), iterations=1)    # thinner

    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return img

# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------
def train(dataset_dir='dataset', out_path='digit_cnn.pt',
          epochs=15, batch_size=128, lr=0.001, val_split=0.1):
    X = np.load(os.path.join(dataset_dir, 'X.npy'))
    y = np.load(os.path.join(dataset_dir, 'y.npy'))
    print(f"[train] Loaded {len(X)} samples, shape {X.shape}")

    # اخلط
    indices = np.arange(len(X))
    np.random.seed(42)
    np.random.shuffle(indices)
    X = X[indices]
    y = y[indices]

    # Train/Val split
    n_val = int(len(X) * val_split)
    X_val, y_val = X[:n_val], y[:n_val]
    X_train, y_train = X[n_val:], y[n_val:]
    print(f"[train] Train: {len(X_train)}  Val: {len(X_val)}")

    class AugDataset(torch.utils.data.Dataset):
        def __init__(self, X, y, augment=False):
            self.X = X
            self.y = y
            self.augment = augment

        def __len__(self):
            return len(self.X)

        def __getitem__(self, idx):
            img = self.X[idx]
            label = int(self.y[idx])
            if self.augment:
                img = augment_image(img, label=label)
            t = torch.from_numpy(img).float() / 255.0
            return t.unsqueeze(0), label

    train_ds = AugDataset(X_train, y_train, augment=True)
    val_ds = AugDataset(X_val, y_val, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[train] Device: {device}")

    model = DigitCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            train_loss += loss.item() * Xb.size(0)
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

        train_acc = 100.0 * train_correct / train_total
        val_acc = 100.0 * val_correct / val_total
        train_loss_avg = train_loss / train_total
        print(f"  Epoch {epoch:2d}/{epochs}  loss={train_loss_avg:.4f}  "
              f"train_acc={train_acc:.2f}%  val_acc={val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), out_path)

        scheduler.step()

    print(f"[train] Best val acc: {best_val_acc:.2f}%  Saved to {out_path}")
    return out_path

if __name__ == '__main__':
    import sys
    dataset = sys.argv[1] if len(sys.argv) > 1 else 'dataset'
    out = sys.argv[2] if len(sys.argv) > 2 else 'digit_cnn.pt'
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 15
    train(dataset, out, epochs=epochs)