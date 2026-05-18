#!/  "python3"
# -*- coding: utf-8 -*-
"""
مولد بيانات اصطناعي متقدم – يحاكي خلايا الكابتشا بدقة عالية
══════════════════════════════════════════════════════════════════
* يحلل صور GIF/PNG حقيقية لاستخراج:
  - نمط الخلفية (نقاط، ضوضاء، لون)
  - لون وسمك الخطوط (الأرقام)
  - خصائص خط الشطب (Strikethrough) إن وجد
* يولد 20,000 صورة جديدة بأرقام عشوائية تحاكي الواقع
* يحفظ الصور في مجلد synthetic_cells بأسماء مناسبة للتدريب
"""

import os, argparse, random
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ────────────────────────────────────────────────────────────
# إعدادات قابلة للتخصيص
WIDTH, HEIGHT = 100, 100          # أبعاد الخلية
NUM_IMAGES = 20000                # العدد المطلوب
FONT_PATHS = [
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/verdanab.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/timesbd.ttf",
]
DEFAULT_FONT = "C:/Windows/Fonts/arialbd.ttf"

# ────────────────────────────────────────────────────────────
# تحليل الصور المرجعية
# ────────────────────────────────────────────────────────────
def analyze_reference_images(folder: str) -> dict:
    """
    يمسح مجلد الصور الحقيقية ويستخرج إحصائيات عن:
    - ألوان الخلفية السائدة
    - ألوان النص
    - وجود خطوط شطب وألوانها
    - وجود نقاط تشويش (Noise)
    """
    bg_colors = []
    text_colors = []
    line_colors = []
    noise_amounts = []
    
    for fname in os.listdir(folder):
        if not fname.lower().endswith(('.gif','.png','.jpg','.jpeg')):
            continue
        path = os.path.join(folder, fname)
        img = cv2.imread(path)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # لون الخلفية (الزوايا)
        corners = [img_rgb[2,2], img_rgb[2, -3], img_rgb[-3, 2], img_rgb[-3, -3]]
        bg = np.mean(corners, axis=0).astype(int)
        bg_colors.append(tuple(bg))
        
        # تقدير لون النص (أغمق من الخلفية غالباً)
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if thresh.sum() > 100:
            text_pixels = img_rgb[thresh > 0]
            text_col = np.median(text_pixels, axis=0).astype(int)
            text_colors.append(tuple(text_col))
        
        # كشف خطوط الشطب (باستخدام horizontal kernel)
        if thresh.sum() > 100:
            horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 1))
            lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horiz)
            if lines.sum() > 200:
                line_col = np.median(img_rgb[lines > 0], axis=0).astype(int)
                line_colors.append(tuple(line_col))
        
        # مقدار التشويش
        noise_amounts.append(np.std(gray))
    
    return {
        'bg_colors': bg_colors or [(245,245,245)],
        'text_colors': text_colors or [(50,50,50)],
        'line_colors': line_colors or [(180,80,80)],
        'noise_std': np.mean(noise_amounts) if noise_amounts else 5.0,
    }

# ────────────────────────────────────────────────────────────
# توليد صورة واحدة
# ────────────────────────────────────────────────────────────
def generate_cell(digits: str, stats: dict) -> np.ndarray:
    """
    يبني صورة 100x100 بأرقام عشوائية تحاكي خصائص الصور الحقيقية.
    """
    width, height = WIDTH, HEIGHT
    
    # اختيار ألوان من الإحصائيات
    bg_color = random.choice(stats['bg_colors'])
    text_color = random.choice(stats['text_colors'])
    line_color = random.choice(stats['line_colors'])
    
    # إنشاء الخلفية
    img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)
    
    # إضافة نقاط تشويش (Noise)
    noise_std = stats['noise_std'] * 0.7
    for _ in range(random.randint(80, 250)):
        x = random.randint(0, width-1)
        y = random.randint(0, height-1)
        r, g, b = bg_color
        # إضافة ظلال داكنة أو فاتحة
        shade = random.randint(-25, 25)
        color = (
            max(0, min(255, r + shade)),
            max(0, min(255, g + shade)),
            max(0, min(255, b + shade))
        )
        draw.point((x, y), fill=color)
    
    # اختيار خط عشوائي
    font_path = random.choice(FONT_PATHS)
    if not os.path.exists(font_path):
        font_path = DEFAULT_FONT
    font_size = random.randint(36, 50)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except:
        font = ImageFont.load_default()
    
    # رسم الأرقام على طبقة شفافة
    canvas = Image.new("RGBA", (width, height), (0,0,0,0))
    draw_c = ImageDraw.Draw(canvas)
    
    # تدوير إجمالي بسيط
    angle = random.uniform(-8, 8)
    
    digit_imgs = []
    for d in digits:
        bbox = draw_c.textbbox((0,0), d, font=font)
        dw, dh = bbox[2]-bbox[0], bbox[3]-bbox[1]
        di = Image.new("RGBA", (dw+8, dh+8), (0,0,0,0))
        di_d = ImageDraw.Draw(di)
        di_d.text((4-bbox[0], 4-bbox[1]), d, fill=text_color+(255,), font=font)
        if random.random() < 0.4:
            di = di.rotate(random.uniform(-12, 12), resample=Image.BICUBIC, expand=True)
        digit_imgs.append(di)
    
    # توسيط الأرقام أفقياً
    total_w = sum(d.size[0] for d in digit_imgs)
    gap = random.randint(-2, 5)
    start_x = (width - total_w - gap * (len(digits)-1)) // 2
    cur_x = start_x
    base_y = (height - max(d.size[1] for d in digit_imgs)) // 2
    
    for di in digit_imgs:
        y = base_y + random.randint(-2, 2)
        canvas.alpha_composite(di, (cur_x, y))
        cur_x += di.size[0] + gap
    
    # دمج الطبقات
    final = Image.alpha_composite(img.convert("RGBA"), canvas).convert("RGB")
    arr = np.array(final)
    
    # إضافة خط شطب (Strikethrough)
    if random.random() < 0.4:
        cv2_img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        y = height // 2 + random.randint(-8, 8)
        thickness = random.choice([1, 2, 3])
        lc = tuple(int(np.clip(c + random.randint(-30,30), 0,255)) for c in line_color)
        cv2.line(cv2_img, (5, y), (width-5, y), lc, thickness)
        arr = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    
    # تمويه أو تباين منخفض (لإنتاج خلايا شبحية)
    if random.random() < 0.2:
        arr = cv2.GaussianBlur(arr, (3,3), 1.5)
        # تقليل التباين
        arr = (arr * random.uniform(0.4, 0.7) + 
               np.full_like(arr, bg_color) * (1 - random.uniform(0.4, 0.7))).astype(np.uint8)
    
    return arr

# ────────────────────────────────────────────────────────────
# البرنامج الرئيسي
# ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref_dir", required=True, help="مجلد الصور الحقيقية لتحليلها")
    parser.add_argument("--out_dir", default="synthetic_cells", help="مجلد حفظ الصور المولدة")
    parser.add_argument("--count", type=int, default=NUM_IMAGES)
    args = parser.parse_args()
    
    print("Analyzing reference images...")
    stats = analyze_reference_images(args.ref_dir)
    print(f"  Background colors sampled: {len(stats['bg_colors'])}")
    print(f"  Text colors sampled: {len(stats['text_colors'])}")
    print(f"  Line colors sampled: {len(stats['line_colors'])}")
    
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Generating {args.count} synthetic cells...")
    
    for i in range(args.count):
        digits = f"{random.randint(0,999):03d}"
        img = generate_cell(digits, stats)
        fname = f"{digits}_{i:05d}.png"
        cv2.imwrite(os.path.join(args.out_dir, fname), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if (i+1) % 2000 == 0:
            print(f"  {i+1} images generated...")
    
    print(f"Done! {args.count} images saved in {args.out_dir}")

if __name__ == "__main__":
    main()