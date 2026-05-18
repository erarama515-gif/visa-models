"""
augmentations.py
================
تكبيرات (augmentations) لتدريب نماذج الكابتشا.

تحاكي:
  • خطوط الشطب الأفقية (أهم تكبير — يحاكي الصور 145, 512, 641, 681)
  • إزاحات وتدوير طفيف
  • تكبير/تصغير
  • ضوضاء salt-and-pepper
  • Random erasing
  • تمويه طفيف
  • Cutout للأعمدة (محاكاة الانقطاع بين الأرقام)

الإدخال: قناع float32 بين 0 و 1.
الإخراج: قناع float32 بين 0 و 1.
"""

from __future__ import annotations
import random
import cv2
import numpy as np


# ──────────────────────────────────────────────────────────────────
# Affine: إزاحة + دوران + تكبير
# ──────────────────────────────────────────────────────────────────
def aug_affine(img: np.ndarray, rng: random.Random,
               max_tx: int = 5, max_ty: int = 3,
               max_angle: float = 4.0,
               scale_range: tuple = (0.90, 1.10)) -> np.ndarray:
    h, w = img.shape
    tx = rng.randint(-max_tx, max_tx)
    ty = rng.randint(-max_ty, max_ty)
    angle = rng.uniform(-max_angle, max_angle)
    scale = rng.uniform(*scale_range)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    return cv2.warpAffine(img, M, (w, h), borderValue=0)


# ──────────────────────────────────────────────────────────────────
# خط الشطب الأفقي — أهم تكبير
# ──────────────────────────────────────────────────────────────────
def aug_strikethrough(img: np.ndarray, rng: random.Random,
                      prob: float = 0.35) -> np.ndarray:
    """إضافة خط أفقي عشوائي يحاكي خطوط الشطب."""
    if rng.random() > prob:
        return img
    h, w = img.shape
    out = img.copy()
    y = rng.randint(int(h * 0.35), int(h * 0.65))
    thickness = rng.randint(1, 3)
    x1 = rng.randint(0, int(w * 0.10))
    x2 = rng.randint(int(w * 0.90), w - 1)
    cv2.line(out, (x1, y), (x2, y), color=255, thickness=thickness)
    return out


# ──────────────────────────────────────────────────────────────────
# خط مائل خفيف (محاكاة إضافية)
# ──────────────────────────────────────────────────────────────────
def aug_diagonal_line(img: np.ndarray, rng: random.Random,
                      prob: float = 0.10) -> np.ndarray:
    if rng.random() > prob:
        return img
    h, w = img.shape
    out = img.copy()
    y1 = rng.randint(int(h * 0.2), int(h * 0.8))
    y2 = y1 + rng.randint(-5, 5)
    x1 = rng.randint(0, int(w * 0.15))
    x2 = rng.randint(int(w * 0.85), w - 1)
    cv2.line(out, (x1, y1), (x2, y2), color=255, thickness=rng.randint(1, 2))
    return out


# ──────────────────────────────────────────────────────────────────
# Random Erasing
# ──────────────────────────────────────────────────────────────────
def aug_erase(img: np.ndarray, rng: random.Random,
              prob: float = 0.25, max_erasures: int = 3) -> np.ndarray:
    if rng.random() > prob:
        return img
    h, w = img.shape
    out = img.copy()
    n = rng.randint(1, max_erasures)
    for _ in range(n):
        ew = rng.randint(3, max(4, w // 12))
        eh = rng.randint(2, max(3, h // 10))
        x = rng.randint(0, w - ew)
        y = rng.randint(0, h - eh)
        out[y:y + eh, x:x + ew] = 0
    return out


# ──────────────────────────────────────────────────────────────────
# ضوضاء salt-and-pepper
# ──────────────────────────────────────────────────────────────────
def aug_noise(img: np.ndarray, rng: random.Random,
              prob: float = 0.30) -> np.ndarray:
    if rng.random() > prob:
        return img
    h, w = img.shape
    out = img.copy()
    n = rng.randint(10, 60)
    ys = np.random.randint(0, h, n)
    xs = np.random.randint(0, w, n)
    vals = np.where(np.random.random(n) < 0.5, 255, 0).astype(np.uint8)
    out[ys, xs] = vals
    return out


# ──────────────────────────────────────────────────────────────────
# تمويه طفيف
# ──────────────────────────────────────────────────────────────────
def aug_blur(img: np.ndarray, rng: random.Random,
             prob: float = 0.25) -> np.ndarray:
    if rng.random() > prob:
        return img
    k = rng.choice([3, 5])
    return cv2.GaussianBlur(img, (k, k), 0.8)


# ──────────────────────────────────────────────────────────────────
# توسيع/تضييق سُمك الأرقام (محاكاة خطوط مختلفة السماكة)
# ──────────────────────────────────────────────────────────────────
def aug_thickness(img: np.ndarray, rng: random.Random,
                  prob: float = 0.20) -> np.ndarray:
    if rng.random() > prob:
        return img
    kernel = np.ones((2, 2), np.uint8)
    if rng.random() < 0.5:
        return cv2.dilate(img, kernel, iterations=1)
    else:
        return cv2.erode(img, kernel, iterations=1)


# ──────────────────────────────────────────────────────────────────
# Pipeline كامل للتدريب
# ──────────────────────────────────────────────────────────────────
def augment_train(mask: np.ndarray, rng: random.Random) -> np.ndarray:
    """تطبيق سلسلة التكبيرات على القناع (float32, 0-1)."""
    img = (mask * 255).astype(np.uint8)
    img = aug_affine(img, rng)
    img = aug_strikethrough(img, rng, prob=0.30)
    img = aug_diagonal_line(img, rng, prob=0.08)
    img = aug_thickness(img, rng, prob=0.20)
    img = aug_erase(img, rng, prob=0.25)
    img = aug_noise(img, rng, prob=0.30)
    img = aug_blur(img, rng, prob=0.20)
    return img.astype(np.float32) / 255.0
