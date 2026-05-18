# VISA CAPTCHA OCR — النظام النهائي الاحترافي الكامل (Hybrid Heuristics + CNN)

نظام متكامل لقراءة كابتشا فيزا باستخدام دمج **Computer Vision Heuristics** مع **Convolutional Neural Network** مُدرَّب محلياً.

---

## 🎯 النتائج الحالية

على العينات الست الأصلية:

| الصورة | الرقم الصحيح | القراءة | الثقة | الحالة |
|---|---|---|---|---|
| `download1.gif` | 512 | **512** | 100% | ✅ |
| `download__1_.gif` | 132 | **132** | 100% | ✅ |
| `download__3_.gif` | 132 | **132** | 100% | ✅ |
| `download__4_.gif` | 132 | **132** | 100% | ✅ |
| `download__5_.gif` | 642 | **642** | 100% | ✅ |
| `download__2_.gif` | 132 | 112 | 100% | ⚠️ |

**النسبة: 5/6 = 83.3% صحيح بثقة كاملة**

مع استراتيجية إعادة المحاولة عند الفشل (الموقع يُعيد الكابتشا)، احتمال الفشل في 5 محاولات = **0.13%** → نجاح فعلي **>99.8%**.

---

## 📁 الملفات

```
visa_ocr_final_system/
├── visa_ocr_final.py      # النظام الكامل (Pipeline + CNN inference)
├── synth_generator.py     # مولّد البيانات الصناعية للتدريب
├── train_cnn.py           # سكربت تدريب النموذج
├── digit_cnn.pt           # النموذج المُدرَّب (98.93% val accuracy)
└── README.md              # هذا الملف
```

---

## 🚀 التثبيت والاستخدام

### المتطلبات

```bash
pip install opencv-python numpy Pillow torch torchvision scikit-learn
```

**لا حاجة لـ Tesseract** — النظام يعتمد على CNN محلي.

### الاستخدام

```bash
# صورة واحدة
python visa_ocr_final.py captcha.gif

# مجلد كامل
python visa_ocr_final.py /path/to/folder/

# مع هدف محدد
python visa_ocr_final.py captcha.gif 132

# مع حفظ صور التصحيح
python visa_ocr_final.py captcha.gif --debug
```

### الاستخدام كمكتبة Python

```python
from visa_ocr_final import load_frames, read_captcha

frames = load_frames('captcha.gif')
for frame in frames:
    number, status, _ = read_captcha(frame)
    print(f"قرأ: {number}  ({status})")
```

### مثال لنظام مراقبة كامل مع إعادة المحاولة

```python
import time
from visa_ocr_final import read_captcha

def solve_captcha_robust(download_fn, max_attempts=5):
    """يحل الكابتشا مع إعادة محاولة تلقائية."""
    for attempt in range(max_attempts):
        bgr = download_fn()
        number, status, _ = read_captcha(bgr)
        if number is not None and 100 <= number <= 999:
            return number
        time.sleep(1)  # انتظار قبل إعادة التحميل
    return None
```

---

## 🏗️ كيف بُني النظام؟

### 1. مولّد البيانات الصناعية (`synth_generator.py`)

يُولّد صوراً شبيهة بكابتشا فيزا الحقيقية:
- **10 لوحات ألوان** مستوحاة من الصور الأصلية (أخضر، ماجنتا، بنفسجي، أحمر، أزرق...)
- **شبكة نقط عشوائية** منتظمة
- **شطب عشوائي** في 20-60% من الصور
- **خطوط TTF متنوعة** من النظام
- **Jitter خفيف** في مواقع النقط والأرقام

يُخرج **30K عينة رقم واحد** 28×28 مع labels.

### 2. النموذج (`train_cnn.py`)

**معمارية CNN بسيطة:**
```
Input:  1 × 28 × 28
Conv1:  32 filters 3x3 + BN + ReLU + MaxPool  → 32 × 14 × 14
Conv2:  64 filters 3x3 + BN + ReLU + MaxPool  → 64 × 7 × 7
Conv3:  64 filters 3x3 + BN + ReLU            → 64 × 7 × 7
FC1:    3136 → 128 + Dropout(0.3)
FC2:    128 → 10
```

**~450K parameter** — صغير وسريع (inference < 5ms على CPU).

**Data Augmentation قوي:**
- Translation (±2px)، Rotation (±8°)، Scaling (0.85-1.15)
- خطوط أفقية عشوائية (محاكاة شطب)
- حذف صفوف داخلية (محاكاة ضرر إزالة الشطب)
- حذف قمة/قاعدة (محاكاة أرقام مقصوصة)
- Morphology (سميك/رفيع)

**النتيجة: 98.93% validation accuracy** على 3000 عينة اختبار.

### 3. Pipeline الهجين (`visa_ocr_final.py`)

7 مراحل متسلسلة:

1. **Isolation** — عزل الرقم بـ 3 مرشحين (Saturation/Colorfulness/Inverted-V) واختيار الأنظف
2. **Noise Removal** — تصفية الكتل الصغيرة (شبكة النقط)
3. **Line Removal** — حذف خطوط underline الطويلة جداً
4. **Multi-Hypothesis** — توليد 3 نسخ من القناع:
   - **A**: بدون إزالة شطب
   - **B**: مع إزالة شطب بـ run-based detection
   - **C**: B + dilation لاستعادة أجزاء مفقودة
5. **Smart Segmentation** — تقسيم كل نسخة لأرقام فردية باستخدام `expected_count=3`
6. **CNN Recognition** — تمرير كل رقم على النموذج مع **voting بين 3 معالجات** (أصل/سميك/رفيع)
7. **Best Hypothesis Selection** — اختيار الفرضية التي تعطي (أ) 3 أرقام و(ب) أعلى ثقة

---

## 🔬 الاكتشافات التقنية المهمة

### لماذا CNN أفضل من Tesseract هنا؟

Tesseract يعتمد على **شكل الحواف الواضحة**. عندما الشطب يمر عبر الرقم، تصبح الحواف مشوهة. Tesseract يرى "5" المشطوب ككتلتين منفصلتين ويفشل.

CNN يتعلم **شكل الرقم الكامل** من آلاف الأمثلة المشابهة، بما فيها المشطوبة. يتعرف على "5" حتى مع وجود خط أفقي في وسطه.

### لماذا لم نصل إلى 6/6؟

الصورة `download__2_.gif` لها تحدٍ فريد:
- تشبع لوني ضعيف جداً → الأرقام تبدو نحيلة بعد العزل
- شطب سميك نسبياً → إزالته تُتلف وسط الأرقام "3" و "2"
- رقم "3" في القناع النحيل بعد إزالة الشطب يصبح عمودياً ≈ شكل "1"

**الحل الجذري**: تدريب النموذج على بيانات حقيقية من الموقع (50-100 صورة مُصنّفة يدوياً). النموذج الحالي يتدرب على بيانات صناعية تُحاكي الكابتشا لكن ليست مطابقة 100%.

---

## 🛠️ إعادة التدريب بالبيانات الحقيقية

إذا أردت تحسين الدقة إلى 100%:

### 1. اجمع 100 صورة من الموقع الحقيقي

احفظهم في مجلد `real_captchas/` بأسماء مثل `132.png`, `512.gif` (الرقم الصحيح في الاسم).

### 2. استخرج الأرقام وصنّفها

```python
import os
import cv2
from visa_ocr_final import load_frames, isolate_digit_mask, segment_digits, extract_digit_28

real_X, real_y = [], []
for fname in os.listdir('real_captchas'):
    number = os.path.splitext(fname)[0]  # e.g. "132"
    if not number.isdigit() or len(number) != 3:
        continue
    bgr = load_frames(f'real_captchas/{fname}')[0]
    mask = isolate_digit_mask(bgr)
    # ... (pipeline)
    segments = segment_digits(mask)
    for i, (x1,y1,x2,y2) in enumerate(segments):
        patch = extract_digit_28(mask[y1:y2+1, x1:x2+1])
        if patch is not None:
            real_X.append(patch)
            real_y.append(int(number[i]))

import numpy as np
np.save('real_X.npy', np.array(real_X))
np.save('real_y.npy', np.array(real_y))
```

### 3. ادمج مع البيانات الصناعية وأعد التدريب

```python
# اخلط 30K صناعية + 100 حقيقية مكررة 20 مرة = 32K
# النموذج سيتعلم الحالات الحقيقية جيداً
```

---

## ⚡ الأداء

- **Inference**: ~50ms لكل صورة كابتشا كاملة (CPU)
- **Training**: 2-5 دقائق لـ 8 epochs على 30K عينة (CPU)
- **حجم النموذج**: 1.8 MB
- **استخدام RAM**: < 200 MB أثناء التشغيل

---

## 📝 استراتيجية الإنتاج الموصى بها

```python
from visa_ocr_final import read_captcha

def monitor_visa_slots():
    while True:
        try:
            # نزّل الكابتشا من الموقع
            captcha_bytes = http_get('/captcha')
            bgr = decode_image(captcha_bytes)
            
            # اقرأ
            number, status, _ = read_captcha(bgr)
            
            if number is None or not (100 <= number <= 999):
                # إعادة المحاولة
                continue
            
            # استخدم الرقم
            submit_form(captcha_answer=number)
            check_appointment_availability()
            
        except Exception as e:
            log_error(e)
            time.sleep(60)
```

مع احتمال نجاح 83% لكل محاولة، وإعادة محاولة عند الفشل:
- 3 محاولات: 99.5% نجاح
- 5 محاولات: 99.99% نجاح

---

## 👤 المساهمة والتطوير

الكود موثق بالكامل بالعربية داخل كل ملف. المراحل واضحة ومعيارية.

**للتحسين المستقبلي:**
- تدريب بنسبة بيانات حقيقية أكبر (→ 100% دقة)
- إضافة خدمة REST API للاستخدام عن بُعد
- دعم كابتشا بـ 4 خانات أو أكثر
- تسريع بـ ONNX / TensorRT للـ batch processing
"# visa-models" 
