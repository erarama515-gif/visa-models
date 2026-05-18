"""
decoration_detector.py — Detect strikethrough/underline/plain in CAPTCHA cells.
═══════════════════════════════════════════════════════════════════════════════
الوظيفة: تكتشف الزخرفة المرسومة على الأرقام في خلايا الكابتشا.

الفكرة:
  - الموقع بيرسم الأرقام مع 3 أنماط:
      • strikethrough  → خط أفقي يقطع النص (إجابة خاطئة)
      • underline      → خط أفقي تحت النص (إجابة صحيحة)
      • plain          → بدون أي خط (إجابة خاطئة)
  - الكل مرسوم داخل GIF واحد (مفيش CSS/HTML hints).

الاستراتيجية:
  1. نستخرج 2 masks للـ foreground:
       full_mask    = كل الـ pixels اللي مش بـ background
       digits_only  = نفس الـ mask بعد فلترة components صغيرة
                      (هنا الـ underline البعيد عن الأرقام بيتشال)
  2. underline detection:
       extra = full_mask - digits_only
       لو في band أفقي عريض في الـ extra تحت الأرقام → underline
  3. strikethrough detection (طريقتين):
       A) Local spike: row فيها fg pixels أكتر بكتير من جيرانها (شطب منفصل)
       B) Plateau: 3+ rows متتالية كلها فوق 75% من عرض الأرقام
                   (شطب مدمج تماماً مع الأرقام)
  4. لو مفيش حاجة → plain.

النتيجة المُختَبرة: 14/14 على عينة متنوعة (ألوان/خلفيات مختلفة).
"""
from __future__ import annotations

import io
import logging
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

_logger = logging.getLogger("captcha_solver")


# ═══════════════════════════════════════════════════════════════════════════
# Helpers (inlined from visa_ocr_v3 to avoid hard dependency)
# ═══════════════════════════════════════════════════════════════════════════
def _score_mask_for_digits(mask: np.ndarray) -> Tuple[float, np.ndarray]:
    """نقيّم mask: كم بيشبه أرقام (3 components متوسطة طولها)."""
    h, w = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    big_components = []
    for i in range(1, n):
        x, y, cw, ch_, area = stats[i]
        if ch_ >= max(8, int(0.25 * h)) and area >= max(20, int(0.001 * h * w)):
            cleaned[labels == i] = 255
            big_components.append((area, ch_, cw, x + cw / 2.0))
    if not big_components:
        return -1e9, cleaned
    fg_ratio = (cleaned == 255).mean()
    if fg_ratio < 0.015 or fg_ratio > 0.45:
        return -1e9 + fg_ratio, cleaned
    n_comp = len(big_components)
    ratio_score = 1.0 - abs(fg_ratio - 0.10) * 4.0
    if n_comp <= 8:
        comp_count_score = 1.0 - abs(n_comp - 3) * 0.1
    else:
        comp_count_score = -0.2 * (n_comp - 8)
    avg_height = np.mean([c[1] for c in big_components]) / h
    height_score = min(1.0, avg_height * 2.0)
    score = ratio_score + comp_count_score + height_score
    return score, cleaned


def _get_best_masks(rgb: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    يجرب multiple color projections و Otsu، ويرجع أحسن mask.
    Returns (full_mask, digits_only_mask).
       full = كل الـ fg (digits + lines)
       digits_only = بعد فلترة الـ small components (lines might or might not survive)
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    candidates = {
        "gray": gray, "R": R, "G": G, "B": B,
        "S": hsv[:, :, 1], "invV": 255 - hsv[:, :, 2],
        "L": lab[:, :, 0], "a": lab[:, :, 1], "b": lab[:, :, 2],
        "R-G": cv2.subtract(R, G), "G-R": cv2.subtract(G, R),
        "R-B": cv2.subtract(R, B), "B-R": cv2.subtract(B, R),
        "G-B": cv2.subtract(G, B), "B-G": cv2.subtract(B, G),
    }
    best_score = -1e18
    best_full = None
    best_digits = None
    for name, ch in candidates.items():
        for inv_flag in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
            _, m = cv2.threshold(ch, 0, 255, inv_flag + cv2.THRESH_OTSU)
            m_clean = cv2.morphologyEx(
                m, cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2)),
            )
            score, cleaned = _score_mask_for_digits(m_clean)
            if score > best_score:
                best_score = score
                best_full = m_clean
                best_digits = cleaned
    return best_full, best_digits


# ═══════════════════════════════════════════════════════════════════════════
# Main API
# ═══════════════════════════════════════════════════════════════════════════
def _load_rgb(img_bytes: bytes) -> Optional[np.ndarray]:
    """يحوّل bytes (GIF/PNG/JPEG) لـ RGB ndarray."""
    try:
        pil = Image.open(io.BytesIO(img_bytes))
        if getattr(pil, "n_frames", 1) > 1:
            pil.seek(0)
        return np.array(pil.convert("RGB"))
    except Exception as e:
        _logger.warning(f"decoration_detector: cannot load image: {e}")
        return None


def detect_decoration(img_bytes: bytes, debug: bool = False) -> str:
    """
    Detect cell decoration.
    
    Returns: 'strikethrough' | 'underline' | 'plain'
    
    'underline'     → الخلية صحيحة (يجب الضغط عليها لو رقمها يطابق الهدف)
    'strikethrough' → الخلية خاطئة (متضغطش حتى لو الرقم يطابق)
    'plain'         → الخلية خاطئة (متضغطش)
    """
    rgb = _load_rgb(img_bytes)
    if rgb is None:
        return "plain"
    
    h, w = rgb.shape[:2]
    full, digits = _get_best_masks(rgb)
    
    if full is None or digits is None or digits.sum() == 0:
        if debug: _logger.debug("decoration: no_mask")
        return "plain"
    
    # Digit bounding box
    digit_rows = np.where((digits > 0).any(axis=1))[0]
    digit_cols = np.where((digits > 0).any(axis=0))[0]
    if len(digit_rows) == 0:
        if debug: _logger.debug("decoration: no_digits")
        return "plain"
    
    dt, db = digit_rows[0], digit_rows[-1]
    dl = digit_cols[0] if len(digit_cols) > 0 else 0
    dr = digit_cols[-1] if len(digit_cols) > 0 else w - 1
    digit_w = dr - dl + 1
    
    # Per-row counts
    h_proj_full = (full > 0).sum(axis=1)
    h_proj_dig = (digits > 0).sum(axis=1)
    h_proj_extra = np.clip(h_proj_full - h_proj_dig, 0, w)
    
    # ─── PASS 1: UNDERLINE DETECTION (via EXTRA channel) ───
    UNDERLINE_PEAK_MIN = int(w * 0.45)
    underline_rows = []
    # نبص في rows من قبل bottom بـ 1 لـ 18 بعدها
    for y in range(max(db - 1, 0), min(h, db + 18)):
        if h_proj_extra[y] >= UNDERLINE_PEAK_MIN:
            underline_rows.append((y, int(h_proj_extra[y])))
    
    underline_band = None
    if underline_rows:
        bands = []
        cur = [underline_rows[0]]
        for r in underline_rows[1:]:
            if r[0] - cur[-1][0] <= 3:
                cur.append(r)
            else:
                bands.append(cur)
                cur = [r]
        bands.append(cur)
        best_band = max(bands, key=lambda b: max(r[1] for r in b))
        if len(best_band) <= 6:
            underline_band = best_band
    
    if underline_band:
        if debug:
            y_avg = sum(r[0] for r in underline_band) / len(underline_band)
            peak = max(r[1] for r in underline_band)
            _logger.debug(f"decoration: UNDERLINE @y={y_avg:.0f} peak={peak}")
        return "underline"
    
    # ─── PASS 2: STRIKETHROUGH DETECTION ───
    digit_area_widths = h_proj_dig[dt:db + 1].astype(float)
    n_rows = len(digit_area_widths)
    
    # Method A: Local spike (شطب يبان كـ row أعرض من جيرانه)
    spike_scores = np.zeros(n_rows)
    for i in range(n_rows):
        neighbors = []
        for offset in [-3, -2, -1, 1, 2, 3]:
            j = i + offset
            if 0 <= j < n_rows:
                neighbors.append(digit_area_widths[j])
        if neighbors:
            spike_scores[i] = digit_area_widths[i] - np.median(neighbors)
    
    method_a_strikes = []
    for i, y in enumerate(range(dt, db + 1)):
        full_w = int(h_proj_full[y])
        spike = spike_scores[i]
        cond_a = (full_w >= int(digit_w * 0.70)) and (spike >= digit_w * 0.30)
        cond_b = full_w >= int(digit_w * 0.92) and spike >= 5
        if cond_a or cond_b:
            method_a_strikes.append((y, full_w, int(spike)))
    
    if method_a_strikes:
        bands = []
        cur = [method_a_strikes[0]]
        for r in method_a_strikes[1:]:
            if r[0] - cur[-1][0] <= 2:
                cur.append(r)
            else:
                bands.append(cur)
                cur = [r]
        bands.append(cur)
        thin_bands = [b for b in bands if len(b) <= 5]
        if thin_bands:
            best = max(thin_bands, key=lambda b: max(r[1] for r in b))
            if debug:
                y_avg = sum(r[0] for r in best) / len(best)
                peak = max(r[1] for r in best)
                _logger.debug(f"decoration: STRIKETHROUGH (spike) @y={y_avg:.0f} peak={peak}")
            return "strikethrough"
    
    # Method B: Plateau detection (شطب مدمج: 3+ rows متتالية عرض كل واحدة >=75% digit_w)
    PLATEAU_W = int(digit_w * 0.75)
    PLATEAU_MIN_LEN = 3
    
    wide_rows = [y for y in range(dt, db + 1) if h_proj_dig[y] >= PLATEAU_W]
    
    plateaus = []
    if wide_rows:
        cur = [wide_rows[0]]
        for y in wide_rows[1:]:
            if y - cur[-1] <= 1:
                cur.append(y)
            else:
                plateaus.append(cur)
                cur = [y]
        plateaus.append(cur)
    
    long_plateaus = [p for p in plateaus if len(p) >= PLATEAU_MIN_LEN]
    
    if long_plateaus:
        best_p = max(long_plateaus, key=len)
        if debug:
            y_c = (best_p[0] + best_p[-1]) // 2
            _logger.debug(f"decoration: STRIKETHROUGH (plateau) @y={y_c} len={len(best_p)}")
        return "strikethrough"
    
    if debug:
        _logger.debug("decoration: PLAIN (no decoration found)")
    return "plain"


# ═══════════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    if len(sys.argv) < 2:
        print("Usage: python decoration_detector.py <image_path> [more...]")
        sys.exit(1)
    
    logging.basicConfig(level=logging.DEBUG)
    
    for path in sys.argv[1:]:
        with open(path, "rb") as f:
            data = f.read()
        result = detect_decoration(data, debug=True)
        print(f"{Path(path).name}: {result}")