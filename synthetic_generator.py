#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Advanced Synthetic Captcha Generator (Anti-Obfuscation Training)
══════════════════════════════════════════════════════════════════
* يولد آلاف الصور المطابقة للكابتشا المعقدة (BLS/Visa-Monitor).
* يحاكي المشاكل: الخطوط المشطوبة، الخلايا الشبحية، والنقاط المشتتة.
* يقوم بتصنيف الصور تلقائياً (Auto-Labeling) جاهزة لتدريب الـ CNN (PyTorch/YOLO).
"""

import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# إعدادات المولد (Generator Config)
OUTPUT_DIR = "training_data"
NUM_SAMPLES = 10000  # عدد الصور المطلوب توليدها (ابحث عن 10,000+ للتدريب القوي)
WIDTH, HEIGHT = 120, 60  # أبعاد الخلية القياسية (عدلها حسب حجم خلاياك الأصلية)
FONT_PATH = "captcha_font.ttf"  # ⚠️ يجب توفير ملف الخط الأصلي هنا
FONT_SIZE = 40  # حجم الخط

# ══════════════════════════════════════════════════════════════════
# أدوات المحاكاة (Simulation Tools)
# ══════════════════════════════════════════════════════════════════

def add_background_noise(draw: ImageDraw, width: int, height: int, density: float = 0.05):
    """إضافة نقاط مشتتة تحاكي خلفية الكابتشا."""
    num_dots = int(width * height * density)
    for _ in range(num_dots):
        x = random.randint(0, width - 1)
        y = random.randint(0, height - 1)
        # ألوان النقاط (باهتة عادة)
        color = (random.randint(180, 220), random.randint(180, 220), random.randint(180, 220))
        draw.point((x, y), fill=color)

def add_strikethrough_lines(draw: ImageDraw, width: int, height: int, color: tuple):
    """
    إضافة خطوط مشطوبة متغيرة (أفقي أو مائل قليلاً، سماكة متغيرة، موقع متغير).
    هذا هو السر لتعليم النموذج التمييز بين (1 و 4) و (9 و 0).
    """
    num_lines = random.choice([1, 2]) # أحياناً خط واحد، أحياناً خطين
    for _ in range(num_lines):
        # تحديد موقع البداية والنهاية للخط
        start_y = random.randint(int(height * 0.3), int(height * 0.7))
        end_y = start_y + random.randint(-15, 15)  # ميلان طفيف
        
        # التأكد من بقاء الخط داخل حدود الصورة
        end_y = max(0, min(height - 1, end_y))
        
        thickness = random.randint(1, 3) # سماكة متغيرة
        
        # أحياناً يكون الخط بنفس لون النص، وأحياناً بلون مختلف قليلاً
        line_color = color if random.random() > 0.3 else (random.randint(50, 150), random.randint(50, 150), random.randint(50, 150))
        
        draw.line([(0, start_y), (width, end_y)], fill=line_color, width=thickness)

def generate_color(is_ghost_cell: bool = False) -> tuple:
    """توليد لون للنص والخطوط. إما لون قوي أو لون باهت (الخلايا الشبحية)."""
    if is_ghost_cell:
        # ألوان باهتة (Low Contrast)
        base = random.randint(150, 200)
        return (base, base + random.randint(-20, 20), base + random.randint(-20, 20))
    else:
        # ألوان قوية (الوردي، الأزرق، الأخضر، البني)
        themes = [
            (random.randint(150, 200), random.randint(0, 50), random.randint(100, 150)), # Pink/Magenta
            (random.randint(0, 50), random.randint(100, 150), random.randint(150, 200)), # Blue/Cyan
            (random.randint(0, 100), random.randint(100, 200), random.randint(0, 100)),  # Green
            (random.randint(100, 150), random.randint(50, 100), random.randint(0, 50))   # Brown
        ]
        return random.choice(themes)

# ══════════════════════════════════════════════════════════════════
# المحرك الرئيسي (Core Generator)
# ══════════════════════════════════════════════════════════════════

def generate_synthetic_captcha(target_number: str, font: ImageFont) -> Image.Image:
    """يولد صورة كابتشا واحدة بناءً على رقم محدد."""
    
    # تحديد ما إذا كانت ستكون "خلية شبحية" (فرصة 20%)
    is_ghost = random.random() < 0.20
    
    # إنشاء خلفية بيضاء تقريباً
    bg_color = (random.randint(240, 255), random.randint(240, 255), random.randint(240, 255))
    image = Image.new('RGB', (WIDTH, HEIGHT), color=bg_color)
    draw = ImageDraw.Draw(image)

    # 1. إضافة النقاط الخلفية
    add_background_noise(draw, WIDTH, HEIGHT, density=random.uniform(0.02, 0.08))

    # 2. تحديد لون النص
    text_color = generate_color(is_ghost_cell=is_ghost)

    # 3. رسم النص (مع إزاحة عشوائية طفيفة)
    # استخدام textbbox بدلاً من textsize للحصول على الأبعاد الدقيقة للنص
    left, top, right, bottom = draw.textbbox((0, 0), target_number, font=font)
    text_width = right - left
    text_height = bottom - top
    
    x = (WIDTH - text_width) // 2 + random.randint(-5, 5)
    y = (HEIGHT - text_height) // 2 - top + random.randint(-5, 5) # طرح top مهم لمحاذاة الخط بشكل صحيح
    
    draw.text((x, y), target_number, font=font, fill=text_color)

    # 4. إضافة الخط المشطوب (السر الرئيسي)
    add_strikethrough_lines(draw, WIDTH, HEIGHT, text_color)

    # 5. تشويش نهائي بسيط جداً لدمج الحواف (اختياري)
    # image = image.filter(ImageFilter.GaussianBlur(radius=0.5))

    return image

def main():
    if not os.path.exists(FONT_PATH):
        print(f"❌ الخطأ الأهم: ملف الخط غير موجود ({FONT_PATH})")
        print("💡 نصيحة: يجب توفير الخط الأصلي أو أقرب خط له (مثل Courier New, Times New Roman, أو خط مخصص) ليكون التدريب فعالاً.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    try:
        font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
    except IOError:
        print(f"❌ لم أتمكن من تحميل الخط من {FONT_PATH}")
        return

    print(f"🔥 بدء توليد {NUM_SAMPLES} صورة اصطناعية...")
    print(f"📁 سيتم الحفظ في المجلد: {OUTPUT_DIR}")
    
    for i in range(NUM_SAMPLES):
        # توليد رقم عشوائي من 3 خانات
        target_number = f"{random.randint(0, 999):03d}"
        
        img = generate_synthetic_captcha(target_number, font)
        
        # حفظ الملف باسم يتضمن الرقم الحقيقي والـ ID لعدم تكرار الأسماء
        # مثلاً: 145_00001.gif
        filename = f"{target_number}_{i:05d}.gif"
        filepath = os.path.join(OUTPUT_DIR, filename)
        
        img.save(filepath, format='GIF')
        
        if (i + 1) % 1000 == 0:
            print(f"✅ تم توليد {i + 1} صورة...")

    print("\n🎯 اكتمل التوليد بنجاح! بياناتك التدريبية (Dataset) جاهزة.")

if __name__ == "__main__":
    main()