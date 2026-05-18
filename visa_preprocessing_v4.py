"""
visa_preprocessing_v4.py
========================
معالجة مسبقة محسّنة لصور الكابتشا (150×80) — تعالج:
  • خطوط الشطب الأفقية (strikethrough)
  • ألوان أرقام مختلفة (داكنة/فاتحة)
  • خلفيات منقطة وملوّنة
  • سرعة عالية (بدون fastNlMeansDenoising)

تُصدر نسختين:
  • preprocess_cell_for_crnn(img_bytes)  → 48×160 يحافظ على الترتيب (للـ CRNN)
  • preprocess_cell_v3(img_bytes)        → 80×150 موسَّط (متوافق مع VisaOCRNet القديم)
"""

from __future__ import annotations
import io
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

# الأبعاد القياسية
IMG_H = 48      # ارتفاع للـ CRNN
IMG_W = 160     # عرض للـ CRNN
IMG_H_MH = 80   # ارتفاع للنموذج متعدد الرؤوس (القديم)
IMG_W_MH = 150  # عرض للنموذج متعدد الرؤوس


# ──────────────────────────────────────────────────────────────────
# قراءة الصورة
# ──────────────────────────────────────────────────────────────────
def _load_gray(img_bytes: bytes) -> Optional[np.ndarray]:
    """قراءة الصورة من bytes وتحويلها إلى رمادي."""
    try:
        pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return None
    rgb = np.array(pil)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# ──────────────────────────────────────────────────────────────────
# اختيار أفضل تصنيف ثنائي (يدعم الأرقام الداكنة والفاتحة)
# ──────────────────────────────────────────────────────────────────
def _score_binary(b: np.ndarray) -> float:
    """تقييم جودة التصنيف الثنائي بناءً على عدد المكونات الشبيهة بالأرقام."""
    if b.sum() == 0:
        return -1.0
    h_img, w_img = b.shape
    white_ratio = b.sum() / (255.0 * b.size)
    # عقوبة لو معظم الصورة بيضاء (= الخلفية انعكست بدل الأرقام)
    if white_ratio > 0.45 or white_ratio < 0.005:
        return -1.0

    n, _, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    digit_count = 0
    for i in range(1, n):
        h_c = stats[i, cv2.CC_STAT_HEIGHT]
        w_c = stats[i, cv2.CC_STAT_WIDTH]
        area = stats[i, cv2.CC_STAT_AREA]
        # مكوّن يبدو كرقم: ارتفاع كافٍ، نسبة عرض/ارتفاع معقولة
        if h_c >= int(0.3 * h_img) and area >= 30:
            ratio = w_c / max(h_c, 1)
            if 0.2 <= ratio <= 1.5:
                digit_count += 1
    # نريد 3 مكوّنات (3 أرقام)
    return digit_count - abs(digit_count - 3) * 0.5


def _best_binarization(gray: np.ndarray) -> np.ndarray:
    """يجرب اتجاهات Otsu المختلفة ويرجع الأفضل."""
    _, t_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, t_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    s_inv = _score_binary(t_inv)
    s_bin = _score_binary(t_bin)
    return t_inv if s_inv >= s_bin else t_bin


# ──────────────────────────────────────────────────────────────────
# إزالة خطوط الشطب
# ──────────────────────────────────────────────────────────────────
def _remove_horizontal_strikethrough(binary: np.ndarray) -> np.ndarray:
    """إزالة الخطوط الأفقية الطويلة (خطوط الشطب) مع المحافظة على الأرقام."""
    if binary.sum() == 0:
        return binary
    h, w = binary.shape
    # نواة أفقية بطول ≈ 35% من العرض (أطول من أي رقم)
    kw = max(15, int(w * 0.35))
    horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
    lines_only = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz)
    cleaned = cv2.subtract(binary, lines_only)
    # إصلاح الفجوات الرأسية في الأرقام (الناتجة عن إزالة الخط)
    vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    healed = cv2.dilate(cleaned, vert, iterations=1)
    # حصرها داخل التصنيف الأصلي حتى لا تتوسع
    return cv2.bitwise_and(healed, binary)


# ──────────────────────────────────────────────────────────────────
# تصفية المكوّنات (إزالة الضوضاء النقطية والخطوط الرفيعة)
# ──────────────────────────────────────────────────────────────────
def _filter_components(
    binary: np.ndarray,
    min_area_ratio: float = 0.001,
    min_height_ratio: float = 0.22,
    max_aspect_ratio: float = 7.0,
) -> np.ndarray:
    """احتفظ بالمكوّنات التي تشبه الأرقام فقط."""
    h, w = binary.shape
    min_area = max(15, int(h * w * min_area_ratio))
    min_height = max(int(h * min_height_ratio), 7)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(binary)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        h_c = stats[i, cv2.CC_STAT_HEIGHT]
        w_c = stats[i, cv2.CC_STAT_WIDTH]
        # ارفض القطع العريضة جدًا الرفيعة (بقايا خطوط)
        if h_c > 0 and (w_c / h_c) > max_aspect_ratio:
            continue
        if area >= min_area and h_c >= min_height:
            out[labels == i] = 255
    return out if out.sum() > 0 else binary


# ──────────────────────────────────────────────────────────────────
# الدالة الرئيسية للمعالجة المسبقة
# ──────────────────────────────────────────────────────────────────
def preprocess_robust(
    img_bytes: bytes,
    img_h: int = IMG_H,
    img_w: int = IMG_W,
    preserve_layout: bool = True,
) -> np.ndarray:
    """
    المعالجة المسبقة الكاملة.

    preserve_layout=True  → resize مباشر يحافظ على الترتيب (للـ CRNN)
    preserve_layout=False → توسيط الأرقام داخل لوحة (للنموذج متعدد الرؤوس)
    """
    gray = _load_gray(img_bytes)
    if gray is None:
        return np.zeros((img_h, img_w), dtype=np.float32)

    # 1. تحسين التباين
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # 2. إزالة ضوضاء سريعة (medianBlur بدلًا من fastNlMeansDenoising — أسرع 50×)
    gray = cv2.medianBlur(gray, 3)

    # 3. تصنيف ثنائي ذكي (يجرب الاتجاهين)
    thresh = _best_binarization(gray)

    # 4. إزالة خطوط الشطب
    thresh = _remove_horizontal_strikethrough(thresh)

    # 5. تنظيف المكوّنات الصغيرة والخطوط
    clean = _filter_components(thresh)

    if preserve_layout:
        # للـ CRNN: resize مباشر، يحافظ على المواضع
        resized = cv2.resize(clean, (img_w, img_h), interpolation=cv2.INTER_AREA)
    else:
        # للنموذج متعدد الرؤوس: توسيط
        coords = np.column_stack(np.where(clean > 0))
        if len(coords) == 0:
            return np.zeros((img_h, img_w), dtype=np.float32)
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        cropped = clean[y_min:y_max + 1, x_min:x_max + 1]
        h_c, w_c = cropped.shape
        scale = min(img_h / h_c, img_w / w_c) * 0.85
        new_w, new_h = max(1, int(w_c * scale)), max(1, int(h_c * scale))
        rc = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((img_h, img_w), dtype=np.uint8)
        x_off = (img_w - new_w) // 2
        y_off = (img_h - new_h) // 2
        canvas[y_off:y_off + new_h, x_off:x_off + new_w] = rc
        resized = canvas

    return resized.astype(np.float32) / 255.0


# ──────────────────────────────────────────────────────────────────
# واجهات قصيرة
# ──────────────────────────────────────────────────────────────────
def preprocess_cell_for_crnn(img_bytes: bytes) -> np.ndarray:
    """48×160 محافظة على الترتيب — للـ CRNN+CTC."""
    return preprocess_robust(img_bytes, img_h=IMG_H, img_w=IMG_W, preserve_layout=True)


def preprocess_cell_v3(img_bytes: bytes) -> np.ndarray:
    """80×150 موسَّطة — متوافقة مع VisaOCRNet القديم. تستبدل preprocess_cell_v2."""
    return preprocess_robust(img_bytes, img_h=IMG_H_MH, img_w=IMG_W_MH, preserve_layout=False)


# ──────────────────────────────────────────────────────────────────
# أداة تصحيح: حفظ نتائج المعالجة كصور للفحص البصري
# ──────────────────────────────────────────────────────────────────
def debug_save(img_bytes: bytes, out_path: str, mode: str = "crnn") -> None:
    """احفظ ناتج المعالجة كصورة PNG للفحص البصري."""
    if mode == "crnn":
        mask = preprocess_cell_for_crnn(img_bytes)
    else:
        mask = preprocess_cell_v3(img_bytes)
    out = (mask * 255).astype(np.uint8)
    cv2.imwrite(out_path, out)


if __name__ == "__main__":
    # اختبار سريع
    import sys
    if len(sys.argv) >= 2:
        with open(sys.argv[1], "rb") as f:
            data = f.read()
        out_path = sys.argv[2] if len(sys.argv) >= 3 else "preview.png"
        debug_save(data, out_path)
        print(f"✅ حُفظت معاينة المعالجة في: {out_path}")
