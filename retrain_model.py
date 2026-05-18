#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
retrain_model.py - إعادة تدريب نموذج CNN للتعرف على الأرقام (0-9)
باستخدام الصور الحقيقية المصنفة + بيانات صناعية.
ينتج ملف digit_cnn.pt جديد.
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
from collections import Counter

# ------------------------------------------------------------------
# استيراد الوظائف المساعدة من الملفات الموجودة
# ------------------------------------------------------------------
from visa_ocr_final import extract_digit_28, isolate_digit_mask, remove_small_noise
from synth_generator import generate_dataset  # لتوليد بيانات صناعية

# ------------------------------------------------------------------
# إعدادات
# ------------------------------------------------------------------
REAL_DATA_DIR = "labeled_data"      # المجلد الذي يحتوي على subfolders 0..9 (من واجهة التدريب)
SYNTH_DATA_DIR = "synth_dataset"    # مؤقت للبيانات الصناعية
MODEL_OUT = "digit_cnn.pt"
EPOCHS = 40
BATCH_SIZE = 64
LEARNING_RATE = 0.001
VAL_SPLIT = 0.2
NUM_SYNTH_PER_DIGIT = 500  # عدد العينات الصناعية لكل رقم (10 أرقام = 5000)

# ------------------------------------------------------------------
# نموذج CNN (نفس بنية DigitCNN)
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
        self.pool = nn.MaxPool2d(2,2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64*7*7, 128)
        self.fc2 = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

# ------------------------------------------------------------------
# تحميل البيانات الحقيقية من labeled_data (مجلدات 0..9)
# ------------------------------------------------------------------
def load_real_data():
    X, y = [], []
    for digit in range(10):
        folder = os.path.join(REAL_DATA_DIR, str(digit))
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                path = os.path.join(folder, fname)
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    # نطبيع الصورة إلى 28x28 (قد تكون بالفعل 28x28 من التحميل السابق، لكن للتأكيد)
                    if img.shape != (28,28):
                        img = cv2.resize(img, (28,28), interpolation=cv2.INTER_AREA)
                    X.append(img)
                    y.append(digit)
    X = np.array(X, dtype=np.uint8)
    y = np.array(y, dtype=np.int64)
    print(f"[REAL] Loaded {len(X)} samples. Distribution: {np.bincount(y, minlength=10)}")
    return X, y

# ------------------------------------------------------------------
# توليد بيانات صناعية باستخدام synth_generator
# ------------------------------------------------------------------
def generate_synthetic_data():
    # synth_generator.generate_dataset ينتج X.npy و y.npy في المجلد المحدد
    if not os.path.exists(SYNTH_DATA_DIR):
        os.makedirs(SYNTH_DATA_DIR, exist_ok=True)
    # توليد البيانات (كل رقم 500 عينة)
    total_samples = NUM_SYNTH_PER_DIGIT * 10
    generate_dataset(num_samples=total_samples, out_dir=SYNTH_DATA_DIR, seed=42)
    X_synth = np.load(os.path.join(SYNTH_DATA_DIR, 'X.npy'))
    y_synth = np.load(os.path.join(SYNTH_DATA_DIR, 'y.npy'))
    print(f"[SYNTH] Generated {len(X_synth)} samples. Distribution: {np.bincount(y_synth, minlength=10)}")
    return X_synth, y_synth

# ------------------------------------------------------------------
# دالة تحسين البيانات (Augmentation) قوية
# ------------------------------------------------------------------
def augment_image(img, label=None):
    h, w = img.shape
    img = img.copy()
    # 1. إزاحة عشوائية
    if random.random() < 0.7:
        tx, ty = random.randint(-2, 2), random.randint(-2, 2)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        img = cv2.warpAffine(img, M, (w, h), borderValue=0)
    # 2. دوران
    if random.random() < 0.5:
        angle = random.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=0)
    # 3. إمالة (Shear) – لمحاكاة الأرقام المائلة
    if random.random() < 0.5:
        shear = random.uniform(-0.4, 0.4)
        M_shear = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
        img = cv2.warpAffine(img, M_shear, (w, h), borderValue=0)
    # 4. تكبير/تصغير
    if random.random() < 0.5:
        scale = random.uniform(0.85, 1.15)
        new_size = int(w * scale)
        resized = cv2.resize(img, (new_size, new_size), interpolation=cv2.INTER_AREA)
        if new_size < w:
            pad = (w - new_size)//2
            img = cv2.copyMakeBorder(resized, pad, w-new_size-pad, pad, w-new_size-pad, cv2.BORDER_CONSTANT, value=0)
        else:
            start = (new_size - w)//2
            img = resized[start:start+w, start:start+w]
    # 5. شطب (Strikethrough) في المنتصف بنسبة 60% (لمحاكاة 0,8,9)
    if random.random() < 0.4:
        thickness = random.choice([1, 1, 2])
        if random.random() < 0.6:
            cy = h//2 + random.randint(-2, 2)
            cv2.line(img, (0, cy), (w-1, cy), 255, thickness)
        else:
            y_line = random.randint(8, 20)
            cv2.line(img, (0, y_line), (w-1, y_line), 255, thickness)
    # 6. قطع أفقي (محاكاة تلف بعد إزالة الشطب)
    if random.random() < 0.3:
        cut_y = random.randint(6, 22)
        thickness = random.choice([1, 2])
        img[max(0, cut_y):min(h, cut_y+thickness), :] = 0
    # 7. ضوضاء نقطية
    if random.random() < 0.4:
        for _ in range(random.randint(2, 6)):
            img[random.randint(0, h-1), random.randint(0, w-1)] = 255
    # 8. سماكة أو نحافة (Thick / Thin)
    if random.random() < 0.3:
        if random.random() < 0.5:
            img = cv2.dilate(img, np.ones((2,2), np.uint8), iterations=1)
        else:
            img = cv2.erode(img, np.ones((2,2), np.uint8), iterations=1)
    # 9. إعادة ضبط العتبة
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return img

# ------------------------------------------------------------------
# دمج البيانات والتدريب
# ------------------------------------------------------------------
def train_model(X, y, epochs=EPOCHS):
    # خلط البيانات
    idx = np.arange(len(X))
    np.random.seed(42)
    np.random.shuffle(idx)
    X, y = X[idx], y[idx]
    # تقسيم تدريب/تحقق
    split = int((1 - VAL_SPLIT) * len(X))
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")

    class AugmentedDataset(torch.utils.data.Dataset):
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

    train_loader = DataLoader(AugmentedDataset(X_train, y_train, True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(AugmentedDataset(X_val, y_val, False), batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    model = DigitCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(1, epochs+1):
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
        print(f"Epoch {epoch:2d}/{epochs}: train_acc={train_acc:.2f}% val_acc={val_acc:.2f}%")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_OUT)
            print(f"  ✅ New best model saved (val_acc={val_acc:.2f}%)")
        scheduler.step()
    print(f"\n🎉 Training completed. Best validation accuracy: {best_val_acc:.2f}%")
    return MODEL_OUT

# ------------------------------------------------------------------
# الوظيفة الرئيسية
# ------------------------------------------------------------------
def main():
    # 1. تحميل البيانات الحقيقية
    X_real, y_real = load_real_data()
    if len(X_real) == 0:
        print("❌ لا توجد بيانات حقيقية في مجلد 'labeled_data'. تأكد من وجود الصور المصنفة في مجلدات 0..9.")
        print("   قم بتشغيل واجهة التدريب أولاً لتصنيف الصور.")
        sys.exit(1)

    # 2. توليد بيانات صناعية (لضمان توازن الأرقام)
    print("\n⏳ Generating synthetic data...")
    X_synth, y_synth = generate_synthetic_data()

    # 3. دمج البيانات الحقيقية والصناعية
    X = np.concatenate([X_real, X_synth])
    y = np.concatenate([y_real, y_synth])
    print(f"\nTotal combined samples: {len(X)}")
    print(f"Final distribution: {np.bincount(y, minlength=10)}")

    # 4. تدريب النموذج
    train_model(X, y)

    print(f"\n✅ Model saved as '{MODEL_OUT}'. Place this file in the same directory as visa_ocr_final.py and restart backend.py.")

if __name__ == '__main__':
    main()