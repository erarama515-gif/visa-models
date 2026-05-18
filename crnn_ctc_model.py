"""
crnn_ctc_model.py
=================
نموذج CRNN بسيط مع CTC Loss للتعرف على أرقام الكابتشا (3 أرقام).
"""
from __future__ import annotations
import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BLANK_IDX = 10  # الفهرس الفارغ لـ CTC (الأرقام 0-9)


class CRNN(nn.Module):
    """
    CNN + BiLSTM + CTC.
    المدخل: (B, 1, H, W)  —  H=48, W متغير
    المخرج: (T, B, C)      —  T ≈ W/4, C=11 (0-9 + blank)
    """
    def __init__(self, num_classes: int = 11, in_channels: int = 1):
        super().__init__()
        self.num_classes = num_classes

        # --- CNN backbone ---
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # /2

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # /4

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # ارتفاع /2، عرض ثابت

            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # ارتفاع /2
        )

        # حساب أبعاد المخرج بعد CNN
        # افتراضياً: 48 -> 48/2/2/2/2 = 3 (ارتفاع)
        self.rnn_input_size = 512 * 3  # 1536

        self.rnn = nn.LSTM(
            input_size=self.rnn_input_size,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            dropout=0.3,
            batch_first=False,
        )

        self.fc = nn.Linear(512, num_classes)  # 256*2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, H, W)
        conv = self.cnn(x)          # (B, 512, H', W')
        b, c, h, w = conv.size()
        conv = conv.permute(3, 0, 1, 2)  # (W, B, C, H)
        conv = conv.reshape(w, b, c * h)  # (T, B, features)

        rnn_out, _ = self.rnn(conv)   # (T, B, 512)
        logits = self.fc(rnn_out)     # (T, B, num_classes)
        return logits  # CTC expects (T, B, C)


def ctc_greedy_decode(logits: torch.Tensor) -> List[str]:
    """فك التشفير الجشع لـ CTC."""
    # logits: (T, B, C)
    preds = logits.argmax(dim=-1).cpu().numpy()  # (T, B)
    batch_size = preds.shape[1]
    results = []
    for b in range(batch_size):
        seq = preds[:, b]
        out = []
        prev = -1
        for p in seq:
            if p != BLANK_IDX and p != prev:
                out.append(str(p))
            prev = p
        results.append(''.join(out))
    return results


def ctc_beam_decode(logits: torch.Tensor, beam_size: int = 5) -> List[str]:
    """
    Beam search بسيط جداً (بدون لغة).
    للإنتاج استخدم greedy_decode لأنه أسرع وكافٍ لـ 3 أرقام.
    """
    # fallback إلى greedy
    return ctc_greedy_decode(logits)
