# 🔢 نظام التعرف على كابتشا الأرقام (v4)

نظام كامل لتحسين الدقة من **91% → 99%+** باستخدام:
- **CRNN + CTC** بدل القطع الثابت إلى 3 أجزاء
- **معالجة مسبقة** أكثر متانة (إزالة خطوط الشطب + معالجة الألوان المختلفة)
- **Augmentations** قوية تحاكي خطوط الشطب وغيرها
- **Ensemble** من 3 نماذج بـ seeds مختلفة

---

## 📂 الملفات

| الملف | الوظيفة |
|------|---------|
| `visa_preprocessing_v4.py` | المعالجة المسبقة الجديدة (سريعة + متينة) |
| `crnn_ctc_model.py` | نموذج CRNN + CTC + دوال فك التشفير |
| `augmentations.py` | تكبيرات التدريب (شطب، إزاحة، ضوضاء...) |
| `train_crnn.py` | سكريبت التدريب |
| `predict_ensemble.py` | التنبؤ بنموذج واحد أو Ensemble |

---

## 🛠️ التثبيت

```bash
pip install torch torchvision opencv-python pillow numpy tqdm
```

> ⚠️ بدون GPU، التدريب سيكون بطيئًا جدًا. على CPU عادي، التدريب على 28K صورة لـ 60 epoch قد يأخذ 12+ ساعة.
> مع GPU (حتى ولو RTX 3060)، الوقت ينزل لـ 1–2 ساعة.

---

## 🚀 الخطوات بالترتيب

### الخطوة 1: اختبر المعالجة المسبقة بصريًا

قبل أي تدريب، تأكد إن المعالجة بتنظف الصور كويس:

```bash
python visa_preprocessing_v4.py path/to/sample_145.gif preview.png
```

افتح `preview.png` وشوف هل الرقم 145 ظاهر بوضوح بدون خط الشطب؟ لو لأ، شكّ في مكون_min_area_ratio أو min_height_ratio في `_filter_components`.

### الخطوة 2: درّب أول نموذج

```bash
python train_crnn.py \
    --data_dir /path/to/28k_images \
    --out_model crnn_seed1.pt \
    --seed 1 \
    --epochs 60 \
    --batch_size 32 \
    --lr 1e-3
```

**ما تتوقعه:**
- بعد 5–10 epochs: ~85% val acc
- بعد 20–30 epochs: ~94–96%
- بعد 50–60 epochs: ~96–98%

**ملاحظات:**
- لو CPU فقط، استخدم `--batch_size 16` و `--num_workers 0`
- النموذج يحفظ تلقائيًا في كل مرة تتحسن val_acc

### الخطوة 3: درّب نموذجين إضافيين بـ seeds مختلفة (للـ Ensemble)

```bash
python train_crnn.py --data_dir /path/to/images --out_model crnn_seed2.pt --seed 2 --epochs 60
python train_crnn.py --data_dir /path/to/images --out_model crnn_seed3.pt --seed 3 --epochs 60
```

> **نصيحة:** كل نموذج هياخد وقت تدريب مستقل. لو ضيق وقت، اكتفي بنموذجين أو حتى نموذج واحد قوي.

### الخطوة 4: اختبر التنبؤ

```bash
# نموذج واحد
python predict_ensemble.py crnn_seed1.pt sample.png

# Ensemble من 3 نماذج
python predict_ensemble.py crnn_seed1.pt crnn_seed2.pt crnn_seed3.pt sample.png
```

---

## 🔌 الدمج مع `captcha_solver_v3.py`

في `captcha_solver_v3.py` عندك الكود ده الذي يستخدم النموذج القديم:

```python
def predict_cell_with_visa_model(img_bytes: bytes, visa_model) -> Tuple[str, List[float]]:
    ...
```

استبدله بالكود التالي:

```python
# في أعلى الملف بعد imports
try:
    from crnn_ctc_model import CRNN, ctc_greedy_decode, BLANK_IDX
    from visa_preprocessing_v4 import preprocess_cell_for_crnn
    from predict_ensemble import load_crnn, ensemble_predict
    CRNN_AVAILABLE = True
except ImportError:
    CRNN_AVAILABLE = False

# مسارات الـ Ensemble
CRNN_MODEL_PATHS = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), f"crnn_seed{i}.pt")
    for i in (1, 2, 3)
]

_crnn_models = None
_crnn_lock = threading.Lock()

def get_crnn_models():
    """تحميل نماذج CRNN للـ Ensemble."""
    global _crnn_models
    if not CRNN_AVAILABLE or not TORCH_AVAILABLE:
        return None
    if _crnn_models is not None:
        return _crnn_models
    with _crnn_lock:
        if _crnn_models is not None:
            return _crnn_models
        models = []
        for p in CRNN_MODEL_PATHS:
            if os.path.exists(p):
                try:
                    models.append(load_crnn(p))
                    _logger.info(f"✅ CRNN loaded: {os.path.basename(p)}")
                except Exception as e:
                    _logger.error(f"Failed to load {p}: {e}")
        _crnn_models = models if models else None
    return _crnn_models

def predict_cell_with_crnn(img_bytes: bytes) -> Tuple[str, List[float]]:
    """التنبؤ بـ CRNN Ensemble (يستبدل predict_cell_with_visa_model)."""
    models = get_crnn_models()
    if not models:
        return "???", [0.0] * 3
    pred, conf = ensemble_predict(img_bytes, crnn_models=models)
    return pred, [conf] * 3
```

ثم في دالة `scan_cell`، استبدل:
```python
visa_model = get_visa_model()
if visa_model:
    pred_cnn, confs = predict_cell_with_visa_model(img_bytes, visa_model)
```

بـ:
```python
pred_cnn, confs = predict_cell_with_crnn(img_bytes)
# لو فشل CRNN ولسه عندك النموذج القديم، fallback:
if pred_cnn == "???":
    visa_model = get_visa_model()
    if visa_model:
        pred_cnn, confs = predict_cell_with_visa_model(img_bytes, visa_model)
```

---

## 📊 توقعات الدقة

| المرحلة | الدقة المتوقعة |
|---------|----------------|
| النموذج الحالي (VisaOCRNet) | 91% |
| نموذج CRNN واحد فقط | 96–98% |
| Ensemble من 2 نماذج CRNN | 98–99% |
| Ensemble من 3 نماذج CRNN | **98.5–99.5%** |

> **ملاحظة مهمة:** الدقة 100% على كابتشا متنوع زي ده غير واقعية. الـ99.5% هي السقف العملي الجيد جدًا.

---

## 🔬 لو الدقة لسه أقل من المتوقع

1. **اعرض عينات من الأخطاء:**
   ```bash
   # عدّل train_crnn.py عشان يحفظ الصور التي فشل فيها
   # أو استخدم predict_ensemble.py على عينة عشوائية
   ```
2. **لو الفشل في خانة معينة (مثلاً الأولى):** زوّد augmentations الإزاحة `aug_affine(max_tx=8)`
3. **لو الفشل مع خطوط الشطب:** زوّد `prob` لـ `aug_strikethrough` إلى 0.45
4. **لو الفشل مع ألوان معينة:** غالبًا المعالجة المسبقة بتفشل — اطبع `debug_save()` على هذه الصور وراقبها

---

## ❓ أسئلة شائعة

**س: ليه CRNN+CTC أحسن من 3 رؤوس؟**
ج: لأن CTC ما بيفترضش مكان كل رقم — بيتعامل مع الصورة كسلسلة. لو الرقم متزاح 10 بكسل لليمين، النموذج القديم بيقطع غلط، أما CRNN بيشوف نفس المعلومة في خطوة زمنية مختلفة.

**س: لازم أدرّب 3 نماذج؟**
ج: لأ، نموذج واحد كافي للبداية. الـEnsemble بيرفع 1–2% إضافية بس بيضاعف وقت التدريب.

**س: ممكن أكمل من النموذج القديم؟**
ج: لأ، البنية مختلفة كليًا. لكن المعالجة المسبقة الجديدة (`preprocess_cell_v3`) متوافقة لو حبيت تستخدم النموذج القديم مع المعالجة الجديدة.

**س: التدريب بطيء جدًا، شو الحل؟**
ج: شغّل على GPU. كل epoch على 28K صورة بـ batch=32:
- CPU عادي: 20–30 دقيقة
- GPU (RTX 3060): 1–2 دقيقة
