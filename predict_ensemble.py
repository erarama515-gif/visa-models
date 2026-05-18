"""
predict_ensemble.py
===================
التنبؤ باستخدام Ensemble من عدة نماذج CRNN (وعدلًا نموذج multi-head قديم).

يجمع التنبؤات بالتصويت الموزون لكل خانة، مرجِّحًا الأصوات بالثقة.

الاستخدام البرمجي:
    from predict_ensemble import load_crnn, ensemble_predict
    models = [load_crnn(f"crnn_seed{i}.pt") for i in (1, 2, 3)]
    with open("img.png", "rb") as f:
        prediction, confidence = ensemble_predict(f.read(), crnn_models=models)

الاستخدام من سطر الأوامر:
    python predict_ensemble.py crnn_seed1.pt crnn_seed2.pt crnn_seed3.pt img.png
"""

from __future__ import annotations
import os
import sys
import threading
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from crnn_ctc_model import CRNN, ctc_greedy_decode, ctc_beam_decode, BLANK_IDX
from visa_preprocessing_v4 import preprocess_cell_for_crnn, preprocess_cell_v3


_default_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════════
# تحميل النماذج
# ══════════════════════════════════════════════════════════════════
def load_crnn(path: str, device: Optional[torch.device] = None) -> CRNN:
    if device is None:
        device = _default_device
    model = CRNN()
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model


# ══════════════════════════════════════════════════════════════════
# تنبؤ من نموذج CRNN واحد
# ══════════════════════════════════════════════════════════════════
def predict_crnn(
    model: CRNN,
    img_bytes: bytes,
    device: Optional[torch.device] = None,
    use_beam: bool = False,
    beam_size: int = 5,
) -> Tuple[str, float, np.ndarray]:
    """
    إرجاع: (السلسلة المتوقعة, الثقة الكلية, مصفوفة الاحتمالات لكل timestep).
    """
    if device is None:
        device = next(model.parameters()).device

    mask = preprocess_cell_for_crnn(img_bytes)
    x = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float().to(device)

    with torch.no_grad():
        logits = model(x)  # (T, 1, C)
        probs = F.softmax(logits, dim=-1).squeeze(1).cpu().numpy()  # (T, C)
        if use_beam:
            decoded = ctc_beam_decode(logits, beam_size=beam_size)[0]
        else:
            decoded = ctc_greedy_decode(logits)[0]

    # الثقة = متوسط أعلى احتمال على timesteps غير الـ blank
    preds_t = probs.argmax(axis=-1)
    mask_active = preds_t != BLANK_IDX
    if mask_active.sum() > 0:
        conf = float(probs.max(axis=-1)[mask_active].mean())
    else:
        conf = 0.0

    return decoded, conf, probs


# ══════════════════════════════════════════════════════════════════
# Ensemble: تصويت موزون لكل خانة
# ══════════════════════════════════════════════════════════════════
def ensemble_predict(
    img_bytes: bytes,
    crnn_models: Optional[List[CRNN]] = None,
    multihead_models: Optional[list] = None,
    device: Optional[torch.device] = None,
    weights: Optional[dict] = None,
    use_beam: bool = False,
) -> Tuple[str, float]:
    """
    Ensemble بالتصويت الموزون.

    weights: مثل {"crnn": 1.0, "multihead": 0.6}
             — يعكس مدى ثقتك في كل نوع نموذج.

    إرجاع: (السلسلة النهائية, متوسط الثقة).
    """
    if device is None:
        device = _default_device
    if weights is None:
        weights = {"crnn": 1.0, "multihead": 0.6}

    # كل تنبؤ: (السلسلة, الثقة, الوزن)
    predictions: List[Tuple[str, float, float]] = []

    if crnn_models:
        for m in crnn_models:
            try:
                p, c, _ = predict_crnn(m, img_bytes, device, use_beam=use_beam)
                if len(p) == 3 and p.isdigit():
                    predictions.append((p, c, weights["crnn"]))
            except Exception:
                continue

    if multihead_models:
        for m in multihead_models:
            try:
                p, c = _predict_multihead(m, img_bytes, device)
                if len(p) == 3 and p.isdigit():
                    predictions.append((p, c, weights["multihead"]))
            except Exception:
                continue

    if not predictions:
        return "???", 0.0

    # تصويت موزون لكل خانة من الخانات الثلاث
    final = []
    final_confs = []
    for pos in range(3):
        votes: dict = {}
        for pred, conf, w in predictions:
            d = pred[pos]
            # وزن التصويت = الوزن × (1 + الثقة) — يفضّل النماذج الواثقة
            votes[d] = votes.get(d, 0.0) + w * (1.0 + conf)
        best_d = max(votes.items(), key=lambda kv: kv[1])[0]
        final.append(best_d)
        # الثقة لهذه الخانة = متوسط ثقة من اتفقوا
        agreeing = [c for p, c, _ in predictions if p[pos] == best_d]
        final_confs.append(sum(agreeing) / len(agreeing) if agreeing else 0.0)

    return ''.join(final), sum(final_confs) / len(final_confs)


# ══════════════════════════════════════════════════════════════════
# Multi-head (متوافق مع VisaOCRNet القديم)
# ══════════════════════════════════════════════════════════════════
def _predict_multihead(model, img_bytes: bytes,
                       device: torch.device) -> Tuple[str, float]:
    mask = preprocess_cell_v3(img_bytes)  # 80×150
    x = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float().to(device)
    with torch.no_grad():
        outs = model(x)  # list of 3 tensors (1, 10)
    digits, confs = [], []
    for o in outs:
        probs = F.softmax(o, dim=-1)
        c, idx = probs.max(dim=-1)
        digits.append(str(idx.item()))
        confs.append(float(c.item()))
    return ''.join(digits), sum(confs) / len(confs)


# ══════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════
def main():
    if len(sys.argv) < 3:
        print("Usage: python predict_ensemble.py <model1.pt> [model2.pt ...] <image>")
        print("Example: python predict_ensemble.py crnn_seed1.pt crnn_seed2.pt crnn_seed3.pt sample.png")
        sys.exit(1)

    *model_paths, image_path = sys.argv[1:]

    if not os.path.exists(image_path):
        print(f"❌ الصورة غير موجودة: {image_path}")
        sys.exit(1)

    print(f"📥 تحميل {len(model_paths)} نموذج...")
    models = []
    for p in model_paths:
        if not os.path.exists(p):
            print(f"⚠️  تخطّي (غير موجود): {p}")
            continue
        models.append(load_crnn(p))
        print(f"   ✓ {p}")

    if not models:
        print("❌ لم يتم تحميل أي نموذج")
        sys.exit(1)

    with open(image_path, "rb") as f:
        img_bytes = f.read()

    # تنبؤ كل نموذج على حدة
    print("\n🔍 تنبؤات النماذج الفردية:")
    for i, m in enumerate(models):
        p, c, _ = predict_crnn(m, img_bytes)
        print(f"   النموذج {i + 1}: {p} (ثقة: {c:.1%})")

    # تنبؤ Ensemble
    pred, conf = ensemble_predict(img_bytes, crnn_models=models)
    print(f"\n🏆 Ensemble: {pred} (ثقة: {conf:.1%})")


if __name__ == "__main__":
    main()
