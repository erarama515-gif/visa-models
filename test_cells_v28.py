#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Blind Cell Tester – V28 (Training‑Ready)
══════════════════════════════════════════════════════════════════
* يحاكي محرك OCR الحالي (V27) مع تحكم في وزن CNN
* يولد تقريراً إحصائياً مفصلاً
* ينسخ الصور الفاشلة أو منخفضة الثقة إلى مجلد retrain_cells
  لاستخدامها لاحقاً في تدريب visa_model.pt
"""

import os, sys, re, time, shutil, argparse
from collections import Counter, defaultdict

import cv2
import numpy as np
import pytesseract

DEFAULT_DIR = r"E:\Work\Bls\visa-monitor\visa-monitor-portable\New folder\cells"
RETRAIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "retrain_cells")

# ══════════════════════════════════════════════════════════════════
# دوال الفلترة (مطابقة لـ V27)
# ══════════════════════════════════════════════════════════════════
def _hamming_distance(a: str, b: str) -> int:
    if len(a) != len(b): return 99
    return sum(1 for x, y in zip(a, b) if x != y)

def _remove_background_dots(gray: np.ndarray) -> np.ndarray:
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    clean = np.zeros_like(thresh)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 15:
            clean[labels == i] = 255
    return 255 - clean

def _get_gradient_edges(gray: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
    _, thresh = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh

def _get_cpi_filter_v27(gray: np.ndarray):
    try:
        _, m = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY_INV)
        if m.sum() == 0:
            _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1: return None
        hh, ww = m.shape
        keep = np.zeros_like(m)
        for i in range(1, n):
            x, y, cw, ch_, area = stats[i]
            if ch_ >= int(0.2 * hh) and area >= 20:
                keep[labels == i] = 255
        if keep.sum() == 0: return None
        ys, xs = np.where(keep > 0)
        if len(ys) < 5: return None
        y1, y2 = ys.min(), ys.max()
        x1, x2 = xs.min(), xs.max()
        cropped = keep[y1:y2+1, x1:x2+1]
        inverted = 255 - cropped
        pad = max(20, cropped.shape[0] // 4)
        return cv2.copyMakeBorder(inverted, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    except Exception:
        return None

def _get_ultra_smooth_cpi_v27(bgr: np.ndarray, sigma: float = 15.0):
    try:
        h, w = bgr.shape[:2]
        big = cv2.resize(bgr, (w * 6, h * 6), interpolation=cv2.INTER_LANCZOS4)
        gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        k = int(sigma * 4) | 1
        smooth = cv2.GaussianBlur(gray, (k, k), sigma)
        clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4))
        enh = clahe.apply(smooth)
        _, t = cv2.threshold(enh, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(t, connectivity=8)
        keep = np.zeros_like(t)
        bh, bw = t.shape
        for i in range(1, n):
            x, y, cw, ch_, area = stats[i]
            if ch_ >= int(0.2 * bh) and area >= 150:
                keep[labels == i] = 255
        if keep.sum() == 0: return None
        ys, xs = np.where(keep > 0)
        if len(ys) < 5: return None
        y1, y2 = ys.min(), ys.max()
        x1, x2 = xs.min(), xs.max()
        cropped = keep[y1:y2+1, x1:x2+1]
        inverted = 255 - cropped
        pad = max(20, cropped.shape[0] // 4)
        return cv2.copyMakeBorder(inverted, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════
# محاكي scan_cell (مع تحكم في وزن CNN)
# ══════════════════════════════════════════════════════════════════
def read_cell(image_path, cnn_weight=0):
    with open(image_path, 'rb') as f:
        data = f.read()
    nparr = np.frombuffer(data, np.uint8)
    bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if bgr is None:
        return "???", {}, 0

    h, w = bgr.shape[:2]
    all_readings = []

    # CNN (وزن متغير – 0 يعني تجاهل النموذج)
    if cnn_weight > 0:
        try:
            from visa_ocr_v3 import load_model
            from captcha_solver_v3 import predict_cell_with_visa_model
            visa_model = load_model("visa_model.pt")
            pred_cnn, _ = predict_cell_with_visa_model(data, visa_model)
            if pred_cnn != "???" and len(pred_cnn) == 3:
                all_readings.extend([pred_cnn] * cnn_weight)
        except Exception:
            pass

    # Ultra‑Smooth CPI
    usc = _get_ultra_smooth_cpi_v27(bgr, sigma=15.0)
    if usc is not None:
        for psm in (7, 8, 13):
            try:
                text = pytesseract.image_to_string(usc, config=f'--psm {psm} -c tessedit_char_whitelist=0123456789').strip()
                for m in re.findall(r'\d{3}', text):
                    all_readings.append(m)
            except Exception:
                pass

    # Multi-filter Tesseract
    for scale in [2, 3]:
        big = cv2.resize(bgr, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)
        gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        clean_bg = _remove_background_dots(gray)
        cpi = _get_cpi_filter_v27(clean_bg)

        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        cl_gray = clahe.apply(clean_bg)
        _, otsu = cv2.threshold(cl_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_inv = 255 - otsu

        blurred = cv2.medianBlur(big, 5)
        gray_blur = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        _, otsu_blur = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        lab = cv2.cvtColor(big, cv2.COLOR_BGR2LAB)
        _, l_thresh = cv2.threshold(lab[:, :, 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, a_thresh = cv2.threshold(lab[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, b_thresh = cv2.threshold(lab[:, :, 2], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
        _, sat_mask = cv2.threshold(hsv[:, :, 1], 35, 255, cv2.THRESH_BINARY)

        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 1))
        lines = cv2.morphologyEx(otsu_inv, cv2.MORPH_OPEN, horiz_kernel)
        no_lines = cv2.subtract(otsu_inv, lines)
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
        healed_inv = cv2.dilate(no_lines, vert_kernel, iterations=1)

        kernel_close = np.ones((3, 3), np.uint8)
        filled_inv = cv2.morphologyEx(otsu_inv, cv2.MORPH_CLOSE, kernel_close)
        kernel_dilate = np.ones((2, 2), np.uint8)
        thick_inv = cv2.dilate(otsu_inv, kernel_dilate, iterations=1)
        gradient_edges = _get_gradient_edges(gray)
        edges = cv2.Canny(gray_blur, 50, 150)

        candidates = [
            otsu, otsu_inv,
            otsu_blur, 255 - otsu_blur,
            255 - healed_inv, 255 - filled_inv, 255 - thick_inv,
            l_thresh, 255 - l_thresh, a_thresh, 255 - a_thresh,
            b_thresh, 255 - b_thresh, 255 - sat_mask,
            gradient_edges, 255 - gradient_edges,
            edges, 255 - edges,
        ]
        if cpi is not None:
            candidates.append(cpi)

        for thresh in candidates:
            for psm in (7, 8, 13):
                try:
                    text = pytesseract.image_to_string(thresh,
                        config=f'--psm {psm} -c tessedit_char_whitelist=0123456789').strip()
                    for m in re.findall(r'\d{3}', text):
                        all_readings.append(m)
                except Exception:
                    pass

    if not all_readings:
        return "???", {}, 0

    counter = Counter(all_readings)
    best = counter.most_common(1)[0][0]
    return best, dict(counter), len(all_readings)


# ══════════════════════════════════════════════════════════════════
# البرنامج الرئيسي
# ══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="V28 Training‑Ready Evaluator")
    parser.add_argument("folders", nargs="*", help="مجلدات أو ملفات للاختبار")
    parser.add_argument("--cnn-weight", type=int, default=0,
                        help="وزن CNN (0=تجاهل, 5=متوازن, 8=عالي)")
    parser.add_argument("--retrain-dir", default=RETRAIN_DIR,
                        help="مسار مجلد حفظ صور إعادة التدريب")
    args = parser.parse_args()

    # جمع الملفات
    if args.folders:
        paths = []
        for p in args.folders:
            if os.path.isdir(p):
                for f in os.listdir(p):
                    if f.lower().endswith('.gif'):
                        paths.append(os.path.join(p, f))
            elif os.path.isfile(p):
                paths.append(p)
    else:
        if os.path.isdir(DEFAULT_DIR):
            paths = [os.path.join(DEFAULT_DIR, f) for f in os.listdir(DEFAULT_DIR) if f.lower().endswith('.gif')]
        else:
            print(f"Default folder not found: {DEFAULT_DIR}")
            sys.exit(1)

    if not paths:
        print("No .gif files found.")
        sys.exit(1)

    paths.sort()
    print(f"\n{'='*110}")
    print(f"  V28 Training‑Ready Evaluator | CNN weight = {args.cnn_weight} | Files: {len(paths)}")
    print(f"{'='*110}")

    # إعداد مجلد إعادة التدريب
    os.makedirs(args.retrain_dir, exist_ok=True)
    copied = 0
    stats = defaultdict(int)

    with open("readings_v28.txt", "w", encoding="utf-8") as out:
        out.write(f"{'File':<40} {'Best':<8} {'Votes':<6} {'Conf%':<8} {'Top 5'}\n")
        out.write("-" * 110 + "\n")

        for p in paths:
            fname = os.path.basename(p)
            best, counts, total = read_cell(p, cnn_weight=args.cnn_weight)
            if total == 0:
                conf = 0.0; top5 = "NONE"
            else:
                conf = counts[best] / total * 100.0
                top5 = ", ".join(f"{v}({c})" for v, c in sorted(counts.items(), key=lambda x: -x[1])[:5])

            line = f"{fname:<40} {best:<8} {counts.get(best,0):<6} {conf:<6.1f}%  {top5}"
            print(f"  {line}")
            out.write(f"  {line}\n")

            # تحليل الأخطاء لو اسم الملف يحوي الرقم الحقيقي
            true_digits = re.findall(r'\d{3}', fname)
            if true_digits:
                true = true_digits[0]
                if best == true:
                    stats['correct'] += 1
                elif best != "???":
                    if _hamming_distance(best, true) == 1:
                        stats['fuzzy'] += 1
                    else:
                        stats['wrong'] += 1
                        # نسخ الصور الخاطئة لإعادة التدريب
                        dest = os.path.join(args.retrain_dir, f"err_{best}_true_{true}_{fname}")
                        shutil.copy(p, dest)
                        copied += 1
                else:
                    stats['unreadable'] += 1
                    dest = os.path.join(args.retrain_dir, f"unreadable_{fname}")
                    shutil.copy(p, dest)
                    copied += 1
            else:
                stats['unnamed'] += 1
                if best == "???":
                    dest = os.path.join(args.retrain_dir, f"unreadable_{fname}")
                    shutil.copy(p, dest)
                    copied += 1

            # أيضاً نسخ الصور منخفضة الثقة (أقل من 65%) حتى لو كان الاسم غير دال
            if conf < 65.0 and total > 0:
                dest = os.path.join(args.retrain_dir, f"low_conf_{best}_{fname}")
                shutil.copy(p, dest)
                copied += 1

    total_labeled = stats['correct'] + stats['fuzzy'] + stats['wrong'] + stats['unreadable']
    print(f"\n{'='*110}")
    print(f"  📊 Statistical Summary")
    print(f"  {'─'*40}")
    if total_labeled > 0:
        print(f"  ✅ Correct    : {stats['correct']:>4}  ({100*stats['correct']/total_labeled:.1f}%)")
        print(f"  🟡 Fuzzy (1 off): {stats['fuzzy']:>4}")
        print(f"  ❌ Wrong      : {stats['wrong']:>4}")
        print(f"  ⬜ Unreadable : {stats['unreadable']:>4}")
    else:
        print("  (No ground truth labels found in filenames.)")
    print(f"  📁 Files copied to retrain_cells: {copied}")
    print(f"{'='*110}\n")

    if copied > 0:
        print(f"👉 Next step: use the collected cells in '{args.retrain_dir}' to retrain visa_model.pt")
        print(f"   Run: python visa_ocr_v3.py train --real_dir {args.retrain_dir} --out_model visa_model.pt\n")


if __name__ == "__main__":
    main()