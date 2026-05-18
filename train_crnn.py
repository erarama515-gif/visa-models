"""
train_crnn.py
=============
تدريب نموذج CRNN+CTC على صور الكابتشا.

كيفية الاستخدام:
    python train_crnn.py --data_dir /path/to/images --epochs 60 --batch_size 32

لتدريب نماذج Ensemble (3 نماذج بـ seeds مختلفة):
    python train_crnn.py --data_dir ./images --seed 1 --out_model crnn_seed1.pt
    python train_crnn.py --data_dir ./images --seed 2 --out_model crnn_seed2.pt
    python train_crnn.py --data_dir ./images --seed 3 --out_model crnn_seed3.pt

اسم الصورة يجب أن يبدأ بـ 3 أرقام (مثلاً: 145_xxx.png أو 145.gif).
"""

from __future__ import annotations
import argparse
import os
import re
import random
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# الوحدات الخاصة بنا
from visa_preprocessing_v4 import preprocess_cell_for_crnn, IMG_H, IMG_W
from crnn_ctc_model import CRNN, ctc_greedy_decode, NUM_CLASSES, BLANK_IDX
from augmentations import augment_train


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════
LABEL_RE = re.compile(r'^(\d{3})')


def parse_label(filename: str) -> Optional[str]:
    """استخراج التسمية من اسم الملف (مثل 145_xxx.png → 145)."""
    m = LABEL_RE.match(Path(filename).stem)
    return m.group(1) if m else None


class CaptchaDataset(Dataset):
    def __init__(self, image_paths: List[str], augment: bool = False, seed: int = 42):
        self.items = []
        skipped = 0
        for p in image_paths:
            label = parse_label(os.path.basename(p))
            if label and len(label) == 3:
                self.items.append((p, label))
            else:
                skipped += 1
        self.augment = augment
        self.rng = random.Random(seed)
        if skipped:
            print(f"  ⚠️ تم تخطي {skipped} ملف بدون label صالح")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        with open(path, 'rb') as f:
            data = f.read()
        mask = preprocess_cell_for_crnn(data)

        if self.augment and random.random() < 0.75:
            mask = augment_train(mask, self.rng)

        x = torch.from_numpy(mask).unsqueeze(0).float()  # (1, H, W)
        y = torch.tensor([int(c) for c in label], dtype=torch.long)
        return x, y, len(label)


def collate_fn(batch):
    """تجميع لـ CTC: targets مسطّحة + أطوالها."""
    xs, ys, lens = zip(*batch)
    xs = torch.stack(xs, dim=0)
    targets = torch.cat(ys)
    target_lengths = torch.tensor(lens, dtype=torch.long)
    return xs, targets, target_lengths


# ══════════════════════════════════════════════════════════════════
# تدريب وتقييم
# ══════════════════════════════════════════════════════════════════
def targets_to_strings(targets: torch.Tensor, lengths: torch.Tensor) -> List[str]:
    out = []
    offset = 0
    for L in lengths.cpu().numpy():
        seg = targets[offset:offset + L].cpu().numpy()
        out.append(''.join(str(int(s)) for s in seg))
        offset += int(L)
    return out


def train_one_epoch(model, loader, optimizer, ctc_loss, scaler, epoch):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch:02d} train", leave=False)
    for xs, targets, target_lengths in pbar:
        xs = xs.to(DEVICE, non_blocking=True)
        targets_d = targets.to(DEVICE)
        target_lengths_d = target_lengths.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        use_amp = scaler is not None
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(xs)                                   # (T, B, C)
            log_probs = F.log_softmax(logits, dim=-1)
            T, B = log_probs.size(0), log_probs.size(1)
            input_lengths = torch.full((B,), T, dtype=torch.long, device=DEVICE)
            loss = ctc_loss(log_probs, targets_d, input_lengths, target_lengths_d)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        # حساب دقة سريع
        with torch.no_grad():
            decoded = ctc_greedy_decode(logits.detach())
            actuals = targets_to_strings(targets, target_lengths)
            total_correct += sum(1 for d, a in zip(decoded, actuals) if d == a)
            total_samples += B
            total_loss += loss.item() * B

        pbar.set_postfix(
            loss=f"{loss.item():.3f}",
            acc=f"{100. * total_correct / total_samples:.1f}%"
        )

    return total_loss / total_samples, 100.0 * total_correct / total_samples


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_correct = 0
    total = 0
    per_pos_correct = [0, 0, 0]
    for xs, targets, target_lengths in tqdm(loader, desc="eval", leave=False):
        xs = xs.to(DEVICE, non_blocking=True)
        logits = model(xs)
        decoded = ctc_greedy_decode(logits)
        actuals = targets_to_strings(targets, target_lengths)
        for d, a in zip(decoded, actuals):
            if d == a:
                total_correct += 1
            for i in range(3):
                if i < len(d) and i < len(a) and d[i] == a[i]:
                    per_pos_correct[i] += 1
        total += xs.size(0)

    full_acc = 100.0 * total_correct / total if total else 0.0
    pos_acc = [100.0 * c / total for c in per_pos_correct] if total else [0, 0, 0]
    return full_acc, pos_acc


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="مجلد صور الكابتشا")
    ap.add_argument("--out_model", default="crnn_best.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_split", type=float, default=0.1)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--resume", help="مسار checkpoint لاستئناف التدريب")
    ap.add_argument("--no_amp", action="store_true", help="تعطيل Mixed Precision")
    args = ap.parse_args()

    # Seed
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    print(f"🖥️  Device: {DEVICE}")
    print(f"🎲 Seed: {args.seed}")
    if DEVICE.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")

    # جمع الصور
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"❌ المجلد غير موجود: {data_dir}")
        sys.exit(1)

    all_files = []
    for ext in ("*.png", "*.gif", "*.jpg", "*.jpeg", "*.PNG", "*.GIF", "*.JPG"):
        all_files.extend(str(p) for p in data_dir.glob(ext))
    print(f"📁 وُجدت {len(all_files)} صورة في {data_dir}")

    if len(all_files) < 100:
        print("⚠️  عدد الصور قليل جدًا — يُنصح بـ 5,000+ على الأقل.")

    random.Random(args.seed).shuffle(all_files)
    # تقسيم آمن: على الأقل 1 للـ val ولا نتجاوز نصف الداتا
    n_val = int(len(all_files) * args.val_split)
    n_val = max(1, min(n_val, len(all_files) // 2))
    if len(all_files) >= 500:
        n_val = max(50, n_val)  # الحد الأدنى 50 لداتا الكبيرة
    train_paths = all_files[n_val:]
    val_paths = all_files[:n_val]

    train_ds = CaptchaDataset(train_paths, augment=True, seed=args.seed)
    val_ds = CaptchaDataset(val_paths, augment=False, seed=args.seed)
    print(f"🚂 Train: {len(train_ds)} | 🧪 Val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=DEVICE.type == "cuda", drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=DEVICE.type == "cuda",
    )

    # النموذج
    model = CRNN().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"🧠 عدد المعاملات: {n_params:,}")

    start_epoch = 1
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"🔄 تم استئناف التدريب من {args.resume} (epoch {start_epoch})")

    # المُحسِّن والجدولة (Warmup + CosineAnnealing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                   weight_decay=args.weight_decay)

    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / max(1, args.warmup_epochs)
        # Cosine بعد warmup
        progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # CTC Loss
    ctc_loss = nn.CTCLoss(blank=BLANK_IDX, reduction='mean', zero_infinity=True)

    # Mixed Precision
    use_amp = (DEVICE.type == "cuda") and (not args.no_amp)
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    if use_amp:
        print("⚡ Mixed Precision: ENABLED")

    # Training loop
    best_val_acc = 0.0
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        t_loss, t_acc = train_one_epoch(model, train_loader, optimizer,
                                         ctc_loss, scaler, epoch)
        scheduler.step()

        v_acc, v_pos = evaluate(model, val_loader)
        lr_now = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - epoch_start

        flag = ""
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_acc": v_acc,
                "args": vars(args),
            }, args.out_model)
            flag = "  ★ saved"

        print(
            f"Epoch {epoch:02d} | lr={lr_now:.2e} | "
            f"loss={t_loss:.4f} train={t_acc:.2f}% | "
            f"val={v_acc:.2f}% [pos: {v_pos[0]:.1f}/{v_pos[1]:.1f}/{v_pos[2]:.1f}] | "
            f"{epoch_time:.0f}s{flag}"
        )

    total_time = time.time() - t0
    print(f"\n✅ انتهى التدريب في {total_time/60:.1f} دقيقة")
    print(f"🏆 أفضل دقة تحقق = {best_val_acc:.2f}%")
    print(f"💾 النموذج محفوظ في: {args.out_model}")


if __name__ == "__main__":
    main()
