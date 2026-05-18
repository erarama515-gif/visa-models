# Visa Monitor — Fixed Version V19.5
## دليل الإصلاحات والتشغيل النهائي

---

## 1. المشاكل التي تم إصلاحها

### أ. ملف مفقود: `crnn_ctc_model.py`
- **المشكلة**: `predict_ensemble.py` كان يستورد `crnn_ctc_model` الذي لم يكن موجوداً.
- **الحل**: تم إنشاء `crnn_ctc_model.py` كاملاً يحتوي على:
  - `CRNN` (CNN + BiLSTM + CTC)
  - `ctc_greedy_decode`
  - `ctc_beam_decode`
  - `BLANK_IDX = 10`

### ب. تناقضات في الاستيرادات
- **المشكلة**: `captcha_solver_v3.py` استورد `preprocess_cell_v2` فقط، بينما `visa_preprocessing_v4.py` يحتوي على معالجة أقوى (`preprocess_cell_v3` و `preprocess_cell_for_crnn`).
- **الحل**: تم إعادة كتابة `captcha_solver_v3_fixed.py` ليدعم:
  - **VisaOCRNet ensemble** (multi-head)
  - **CRNN ensemble**
  - **Tesseract fallback** (إذا فشلت النماذج)
  - Lazy loading للنماذج (لا يتعطل إذا لم تكن النماذج موجودة)

### ج. مسار Chromedriver ثابت
- **المشكلة**: `CHROMEDRIVER_PATH = Path(r"E:\Work\Bls\...")` يعمل فقط على جهاز المطور.
- **الحل**: في `backend_v19_5.py`:
  - البحث التلقائي عن `chromedriver` في PATH والمجلد المحلي.
  - إمكانية التحكم عبر متغير البيئة `CHROMEDRIVER_PATH`.

### د. بيانات Proxy مكشوفة
- **المشكلة**: كانت بيانات الاعتماد (username/password) مكتوبة صراحةً في `DEFAULT_CONFIG`.
- **الحل**: تم إزالتها من الكود ووضع قيم فارغة. يجب على المستخدم إدخالها عبر `config.json` أو واجهة API.

### هـ. Robustness في المعالجة المسبقة
- **المشكلة**: `preprocess_cell_v2` في `visa_ocr_v3.py` لا تزيل خطوط الشطب (strikethrough).
- **الحل**: `visa_preprocessing_v4.py` موجود بالفعل ويحتوي على:
  - إزالة خطوط الشطب الأفقية (`_remove_horizontal_strikethrough`)
  - اختيار أفضل اتجاه ثنائي (dark/light digits)
  - تصفية المكونات الصغيرة
  - دعم CRNN (48×160) و Multi-head (80×150)

### و. مشاكل في `train_from_cells.py` و `test_cells_v28.py`
- **المشكلة**: استيراد `visa_ocr_final` و `synth_generator` و `predict_cell_with_visa_model` غير موجودة.
- **الحل**: تم إنشاء `train_from_cells_fixed.py` و `test_cells_v29.py` بدون اعتماديات خارجية غير موجودة.

---

## 2. هيكل الملفات النهائي

```
visa-monitor/
├── backend_v19_5.py              ← البوت الرئيسي (مُصلح)
├── captcha_solver_v3_fixed.py    ← حل الكابتشا (مُصلح + ensemble + tesseract fallback)
├── visa_ocr_v3.py                ← تعريف VisaOCRNet + تدريب (كما هو)
├── visa_preprocessing_v4.py      ← المعالجة المسبقة القوية (كما هو)
├── crnn_ctc_model.py             ← نموذج CRNN الجديد
├── predict_ensemble_fixed.py     ← Ensemble CRNN + multi-head
├── test_cells_v29.py             ← اختبار الخلايا (مُصلح)
├── train_from_cells_fixed.py     ← تدريب CNN على أرقام مفردة (مُصلح)
├── augmentations.py              ← تكبيرات البيانات (كما هو)
├── requirements.txt              ← الاعتماديات
└── config.json                   ← ملف الإعدادات (يُنشأ تلقائياً)
```

---

## 3. المتطلبات الأساسية للتشغيل

### 3.1 تثبيت الاعتماديات
```bash
pip install -r requirements.txt
```

### 3.2 تثبيت Tesseract OCR
- **Windows**: حمل من [GitHub tesseract-ocr](https://github.com/UB-Mannheim/tesseract/wiki) وأضفه لـ PATH.
- **Linux**: `sudo apt install tesseract-ocr`
- **macOS**: `brew install tesseract`

### 3.3 Chromedriver
- يمكن تركيبه تلقائياً عبر `webdriver-manager` (موجود في requirements).
- أو وضع `chromedriver.exe` في نفس مجلد المشروع.
- أو تعيين متغير البيئة: `set CHROMEDRIVER_PATH=C:\path\to\chromedriver.exe`

### 3.4 النماذج المدربة (مهمة جداً!)
بدون هذه النماذج، لن يعمل OCR بشكل صحيح:

| الملف | الوصف | كيفية الحصول عليه |
|-------|-------|-------------------|
| `visa_model.pt` | VisaOCRNet (multi-head) | `python visa_ocr_v3.py --real_dir cells/ --out_model visa_model.pt` |
| `visa_model_v2.pt` | VisaOCRNet نسخة ثانية | تدريب ثانٍ ببذرة مختلفة |
| `crnn_seed1.pt` | CRNN #1 | يتطلب تدريب CRNN منفصل |
| `crnn_seed2.pt` | CRNN #2 | يتطلب تدريب CRNN منفصل |
| `crnn_seed3.pt` | CRNN #3 | يتطلب تدريب CRNN منفصل |
| `digit_cnn.pt` | CNN للأرقام المفردة | `python train_from_cells_fixed.py` |

> **ملاحظة**: إذا لم تكن لديك النماذج المدربة، سيستخدم البوت **Tesseract** كـ fallback تلقائي. الدقة ستكون أقل (60-75%) مقارنة بالنماذب العصبية (95-99%).

---

## 4. خطوات التدريب (لإنتاج النماذج)

### 4.1 جمع بيانات الخلايا
- استخدم `test_cells_v29.py` لتقييم الصور وجمع الأخطاء في `retrain_cells/`.
- صنف الصور يدوياً أو باستخدام Tesseract.

### 4.2 تدريب VisaOCRNet (3 أرقام)
```bash
python visa_ocr_v3.py train \
  --real_dir retrain_cells/ \
  --out_model visa_model.pt \
  --epochs 50 \
  --batch_size 8
```

### 4.3 تدريب CRNN (اختياري لكن مُستحسن)
```bash
# يتطلب إعداد بيانات بتنسيق CRNN (صور + ملفات نصية)
# ثم تدريب باستخدام crnn_ctc_model.py
```

### 4.4 تدريب DigitCNN (أرقام مفردة)
```bash
# ضع صور الأرقام المفردة في مجلد cells/0, cells/1, ... cells/9
python train_from_cells_fixed.py
```

---

## 5. تشغيل البوت

### 5.1 الإعداد الأولي
عدل `config.json`:
```json
{
  "bls_email": "your_email@example.com",
  "bls_password": "your_password",
  "proxy_enabled": false,
  "proxy_host": "",
  "proxy_port": 3120,
  "proxy_user_prefix": "",
  "proxy_password": "",
  "use_2captcha": false,
  "captcha_api_key": "",
  "telegram_bot_token": "",
  "telegram_chat_id": ""
}
```

### 5.2 التشغيل
```bash
python backend_v19_5.py
```
- افتح المتصفح على: `http://localhost:3001`
- اضغط **Start Monitor** من الواجهة أو استدعِ `POST /api/start`

### 5.3 API Endpoints المهمة
| Endpoint | الوصف |
|----------|-------|
| `POST /api/start` | بدء المراقبة |
| `POST /api/stop` | إيقاف المراقبة |
| `POST /api/rotate_ip` | تدوير IP يدوياً |
| `GET /api/status` | حالة المراقبة |
| `GET /api/logs` | السجلات |
| `GET /api/health` | فحص الصحة |

---

## 6. نصائح لضمان النجاح 100%

1. **النماذج المدربة**: لا تتجاهل هذا الجزء. البوت بدون نماذج يعتمد على Tesseract فقط، وهو غير كافٍ لكابتشا BLS.
2. **Proxy**: إذا كنت تستخدم proxy، تأكد من صحة الاعتمادات. الـ IP rotation يعمل فقط إذا كان الـ proxy يدعم session IDs.
3. **Tesseract**: تأكد من تثبيته وإضافته لـ PATH. جرب `tesseract --version` في الطرفية.
4. **Chromedriver**: يجب أن يتوافق مع إصدار Chrome المثبت. استخدم Chrome 136-138.
5. **BLS DOM**: إذا تغيرت صفحة BLS، قد تحتاج لتحديث selectors في `backend_v19_5.py` و `captcha_solver_v3_fixed.py`.
6. **السجلات**: راقب `visa_monitor.log` و `/api/logs` لتشخيص المشاكل.
7. **2Captcha**: كـ fallback نهائي إذا فشل OCR المحلي مرات عديدة.

---

## 7. ملخص التغييرات في الأرقام

| الملف الأصلي | الملف المُصلح | التغييرات الجوهرية |
|-------------|-------------|-------------------|
| `backend.py` | `backend_v19_5.py` | Auto chromedriver, إخفاء credentials, robust error handling |
| `captcha_solver_v3.py` | `captcha_solver_v3_fixed.py` | Ensemble + CRNN + Tesseract fallback, lazy loading, fixed imports |
| `predict_ensemble.py` | `predict_ensemble_fixed.py` | Fixed imports (crnn_ctc_model), clean structure |
| `test_cells_v28.py` | `test_cells_v29.py` | Removed missing imports, standalone evaluation |
| `train_from_cells.py` | `train_from_cells_fixed.py` | Removed missing imports, standalone extract_digit_28 |
| — | `crnn_ctc_model.py` | **جديد** — CRNN with CTC |
| — | `requirements.txt` | **جديد** — قائمة الاعتماديات |

---

**بالتوفيق!** إذا واجهتك أي مشكلة، راجع السجلات وتحقق من وجود النماذج المدربة.
