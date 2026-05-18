#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
واجهة تدريب متكاملة – دقة 100% للكابتشا
- دعم GIF و PNG و JPG
- استخراج 3 أرقام من اسم الملف (أول 3 أرقام)
- عزل وتقطيع الخلايا باستخدام أفضل قناع (sat/diff/dark)
- فلترة الخلايا التالفة (نسبة بيضاء غير مناسبة)
- معاينة الخلايا مع إمكانية حذف التالف منها
- تدريب CNN مع Augmentation قوي
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import random
import threading
import time
import re
import shutil
from flask import Flask, render_template_string, request, jsonify, send_file
from werkzeug.utils import secure_filename
from PIL import Image

# ------------------------------------------------------------------
# استيراد دوال العزل والتقطيع من visa_ocr_final
# ------------------------------------------------------------------
try:
    from visa_ocr_final import isolate_digit_mask, segment_digits, remove_small_noise, extract_digit_28
    VISA_OK = True
except ImportError:
    VISA_OK = False
    print("❌ visa_ocr_final.py غير موجود. ضع الملف في نفس المجلد.")

try:
    from synth_generator import generate_dataset
    SYNTH_OK = True
except ImportError:
    SYNTH_OK = False
    print("⚠️ synth_generator.py غير موجود، لن تُولد بيانات صناعية.")

# ------------------------------------------------------------------
# إعدادات Flask
# ------------------------------------------------------------------
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}

config = {
    'real_data_dir': 'real_digits',
    'synth_data_dir': 'synth_dataset',
    'combined_npy_dir': 'combined_data',
    'epochs': 40,
    'batch_size': 64,
    'lr': 0.001,
    'val_split': 0.2,
    'model_out': 'digit_cnn.pt'
}

training_status = {
    'running': False,
    'progress': 0,
    'logs': [],
    'best_val_acc': 0.0,
    'finished': False,
    'model_path': None
}

for d in range(10):
    os.makedirs(os.path.join(config['real_data_dir'], str(d)), exist_ok=True)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(config['combined_npy_dir'], exist_ok=True)

# ------------------------------------------------------------------
# نموذج CNN
# ------------------------------------------------------------------
class DigitCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2,2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64*7*7, 128)
        self.fc2 = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

# ------------------------------------------------------------------
# دوال معالجة الصور المتقدمة
# ------------------------------------------------------------------
def load_image_as_bgr(filepath):
    """قراءة أي صورة (GIF, PNG, JPG) كـ BGR numpy array."""
    try:
        pil_img = Image.open(filepath)
        if hasattr(pil_img, 'n_frames') and pil_img.n_frames > 1:
            pil_img.seek(0)
        rgb = np.array(pil_img.convert('RGB'))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"خطأ في قراءة {filepath}: {e}")
        return None

def get_best_digit_mask(bgr):
    """تجربة الأقنعة الثلاثة وإرجاع القناع الذي يعطي أفضل تقسيم إلى 3 أجزاء."""
    h, w = bgr.shape[:2]
    img_area = h * w

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:,:,1]
    v = hsv[:,:,2]
    _, mask_sat = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    b_c, g_c, r_c = cv2.split(bgr.astype(np.int16))
    color_diff = np.max([np.abs(r_c - g_c), np.abs(g_c - b_c), np.abs(r_c - b_c)], axis=0).astype(np.uint8)
    _, mask_diff = cv2.threshold(color_diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask_dark = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    masks = [('sat', mask_sat), ('diff', mask_diff), ('dark', mask_dark)]
    best_score = -1
    best_mask = None
    best_rois = None

    for name, mask in masks:
        clean = remove_small_noise(mask, img_area)
        rois = segment_digits(clean, expected_count=3)
        n = len(rois)
        score = -abs(n - 3)
        if n == 3:
            score += 10
        if score > best_score:
            best_score = score
            best_mask = clean
            best_rois = rois
    return best_mask, best_rois

def force_split_mask(mask, target_count=3):
    """تقسيم القناع بالقوة إذا فشلت الخوارزمية العادية."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = np.argmax(areas) + 1
    main_mask = (labels == largest_idx).astype(np.uint8) * 255

    col_sum = np.sum(main_mask == 255, axis=0)
    active = np.where(col_sum > 0)[0]
    if len(active) == 0:
        return None
    x1, x2 = active[0], active[-1]
    total_width = x2 - x1 + 1
    step = total_width // target_count
    rois = []
    for i in range(target_count):
        sx = x1 + i * step
        ex = x1 + (i+1)*step - 1 if i < target_count-1 else x2
        col_slice = main_mask[:, sx:ex+1]
        rows = np.where(np.any(col_slice == 255, axis=1))[0]
        if len(rows) == 0:
            continue
        y1, y2 = rows[0], rows[-1]
        rois.append((sx, y1, ex, y2))
    return rois if len(rois) == target_count else None

def is_valid_digit_image(digit_28, min_white_ratio=0.05, max_white_ratio=0.70):
    """التحقق من صحة صورة الرقم: نسبة البكسلات البيضاء بين min و max."""
    if digit_28 is None:
        return False
    white = np.count_nonzero(digit_28)
    total = digit_28.size
    ratio = white / total
    return min_white_ratio <= ratio <= max_white_ratio

def extract_digits_from_full_captcha(image_path, filename):
    """استخراج الأرقام الثلاثة مع فلترة الصلاحية."""
    bgr = load_image_as_bgr(image_path)
    if bgr is None:
        return None, "لا يمكن قراءة الصورة"

    match = re.search(r'\d{3}', filename)
    if not match:
        return None, "اسم الملف لا يحتوي على 3 أرقام"
    true_label_str = match.group(0)

    best_mask, rois = get_best_digit_mask(bgr)
    if rois is None or len(rois) != 3:
        if best_mask is not None:
            rois = force_split_mask(best_mask, 3)
        if rois is None:
            return None, "فشل في تقسيم الأرقام الثلاثة"

    rois_sorted = sorted(rois, key=lambda r: r[0])
    valid_digits = []
    for i, (x1, y1, x2, y2) in enumerate(rois_sorted):
        digit_mask = best_mask[y1:y2+1, x1:x2+1]
        digit_28 = extract_digit_28(digit_mask)
        if digit_28 is not None and is_valid_digit_image(digit_28):
            label = int(true_label_str[i])
            valid_digits.append((label, digit_28))
        else:
            return None, f"الرقم {i+1} تالف (نسبة بيضاء {np.count_nonzero(digit_28)/digit_28.size:.2f} غير مناسبة)"
    if len(valid_digits) == 3:
        return valid_digits, true_label_str
    else:
        return None, f"تم استخراج {len(valid_digits)} خلية صالحة فقط"

def process_uploaded_captcha(filepath, filename):
    """معالجة الصورة وحفظ الخلايا الصالحة فقط، مع تقرير مفصل."""
    result = extract_digits_from_full_captcha(filepath, filename)
    if result[0] is None:
        return False, result[1]
    digits, true_label = result
    saved = 0
    base = os.path.splitext(filename)[0]
    for label, digit_img in digits:
        out_dir = os.path.join(config['real_data_dir'], str(label))
        out_name = f"{base}_{label}_{int(time.time())}_{random.randint(1000,9999)}.png"
        cv2.imwrite(os.path.join(out_dir, out_name), digit_img)
        saved += 1
    return True, f"✅ حفظ {saved} أرقام (الصورة: {true_label})"

# ------------------------------------------------------------------
# دوال التوليد الصناعي والدمج والتدريب
# ------------------------------------------------------------------
def generate_synthetic_data(num_per_digit=500):
    if not SYNTH_OK:
        return None
    out_dir = config['synth_data_dir']
    if not os.path.exists(os.path.join(out_dir, 'X.npy')):
        print("جاري توليد بيانات صناعية...")
        generate_dataset(num_samples=num_per_digit*10, out_dir=out_dir, seed=42)
    X = np.load(os.path.join(out_dir, 'X.npy'))
    y = np.load(os.path.join(out_dir, 'y.npy'))
    return X, y

def load_real_data():
    X, y = [], []
    for d in range(10):
        folder = os.path.join(config['real_data_dir'], str(d))
        if os.path.isdir(folder):
            for f in os.listdir(folder):
                if f.lower().endswith('.png'):
                    img = cv2.imread(os.path.join(folder, f), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        X.append(img); y.append(d)
    return np.array(X, dtype=np.uint8), np.array(y, dtype=np.int64)

def combine_and_save():
    X_real, y_real = load_real_data()
    X_synth, y_synth = generate_synthetic_data() if SYNTH_OK else (None, None)
    if X_real.shape[0] == 0 and X_synth is None:
        return None, None
    if X_synth is not None:
        X = np.concatenate([X_real, X_synth]) if X_real.shape[0]>0 else X_synth
        y = np.concatenate([y_real, y_synth]) if y_real.shape[0]>0 else y_synth
    else:
        X, y = X_real, y_real
    idx = np.arange(len(X))
    np.random.seed(42)
    np.random.shuffle(idx)
    X, y = X[idx], y[idx]
    np.save(os.path.join(config['combined_npy_dir'], 'X.npy'), X)
    np.save(os.path.join(config['combined_npy_dir'], 'y.npy'), y)
    return X, y

def augment_image(img):
    h, w = img.shape
    img = img.copy()
    if random.random() < 0.7:
        tx, ty = random.randint(-2, 2), random.randint(-2, 2)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        img = cv2.warpAffine(img, M, (w, h), borderValue=0)
    if random.random() < 0.5:
        angle = random.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=0)
    if random.random() < 0.5:
        shear = random.uniform(-0.4, 0.4)
        M_shear = np.float32([[1, shear, -shear*h/2], [0, 1, 0]])
        img = cv2.warpAffine(img, M_shear, (w, h), borderValue=0)
    if random.random() < 0.5:
        scale = random.uniform(0.85, 1.15)
        new = int(w*scale)
        resized = cv2.resize(img, (new, new), interpolation=cv2.INTER_AREA)
        if new < w:
            pad = (w - new)//2
            img = cv2.copyMakeBorder(resized, pad, w-new-pad, pad, w-new-pad, cv2.BORDER_CONSTANT, value=0)
        else:
            start = (new - w)//2
            img = resized[start:start+w, start:start+w]
    if random.random() < 0.4:
        thickness = random.choice([1, 1, 2])
        if random.random() < 0.6:
            cy = h//2 + random.randint(-2, 2)
            cv2.line(img, (0, cy), (w-1, cy), 255, thickness)
        else:
            y_line = random.randint(8, 20)
            cv2.line(img, (0, y_line), (w-1, y_line), 255, thickness)
    if random.random() < 0.3:
        y_cut = random.randint(6, 22)
        thickness = random.choice([1, 2])
        img[max(0, y_cut):min(h, y_cut+thickness), :] = 0
    if random.random() < 0.4:
        for _ in range(random.randint(2, 6)):
            img[random.randint(0, h-1), random.randint(0, w-1)] = 255
    if random.random() < 0.3:
        if random.random() < 0.4:
            img = cv2.dilate(img, np.ones((2,2), np.uint8), iterations=1)
        else:
            img = cv2.erode(img, np.ones((2,2), np.uint8), iterations=1)
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return img

def train_model():
    training_status['running'] = True
    training_status['finished'] = False
    training_status['logs'] = []
    training_status['progress'] = 0
    def log(msg):
        training_status['logs'].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        print(msg)
    try:
        log("دمج البيانات الحقيقية والاصطناعية...")
        X, y = combine_and_save()
        if X is None or len(X)==0:
            log("❌ لا توجد بيانات. قم برفع صور كابتشا صالحة.")
            training_status['running'] = False
            return
        log(f"✅ إجمالي العينات: {len(X)}. التوزيع: {np.bincount(y, minlength=10)}")
        idx = np.arange(len(X))
        np.random.seed(42)
        np.random.shuffle(idx)
        X, y = X[idx], y[idx]
        split = int(0.8 * len(X))
        X_train, y_train = X[:split], y[:split]
        X_val, y_val = X[split:], y[split:]

        class AugDataset(torch.utils.data.Dataset):
            def __init__(self, X, y, augment):
                self.X = X; self.y = y; self.augment = augment
            def __len__(self): return len(self.X)
            def __getitem__(self, idx):
                img = self.X[idx]; label = int(self.y[idx])
                if self.augment:
                    img = augment_image(img)
                return torch.from_numpy(img).float()/255.0, label

        train_loader = DataLoader(AugDataset(X_train, y_train, True), batch_size=config['batch_size'], shuffle=True)
        val_loader = DataLoader(AugDataset(X_val, y_val, False), batch_size=config['batch_size'], shuffle=False)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        log(f"🖥️ الجهاز: {device}")
        model = DigitCNN().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=config['lr'])
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
        best_acc = 0.0
        for epoch in range(1, config['epochs']+1):
            model.train()
            tr_corr, tr_tot = 0,0
            for Xb, yb in train_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                opt.zero_grad()
                logits = model(Xb.unsqueeze(1))
                loss = F.cross_entropy(logits, yb)
                loss.backward()
                opt.step()
                tr_corr += (logits.argmax(1)==yb).sum().item()
                tr_tot += Xb.size(0)
            model.eval()
            val_corr, val_tot = 0,0
            with torch.no_grad():
                for Xb, yb in val_loader:
                    Xb, yb = Xb.to(device), yb.to(device)
                    logits = model(Xb.unsqueeze(1))
                    val_corr += (logits.argmax(1)==yb).sum().item()
                    val_tot += Xb.size(0)
            tr_acc = 100*tr_corr/tr_tot
            val_acc = 100*val_corr/val_tot
            log(f"Epoch {epoch}/{config['epochs']} | train_acc={tr_acc:.2f}% | val_acc={val_acc:.2f}%")
            training_status['progress'] = int(100*epoch/config['epochs'])
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), config['model_out'])
                log(f"✨ حفظ أفضل نموذج (val_acc={best_acc:.2f}%)")
            scheduler.step()
        training_status['best_val_acc'] = best_acc
        training_status['model_path'] = config['model_out']
        log(f"🎉 انتهى التدريب. أفضل دقة: {best_acc:.2f}%")
    except Exception as e:
        log(f"❌ خطأ: {str(e)}")
    finally:
        training_status['running'] = False
        training_status['finished'] = True

# ------------------------------------------------------------------
# واجهة HTML مع إمكانية حذف الخلايا
# ------------------------------------------------------------------
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>تدريب متكامل – فحص الخلايا وحذف التالف</title>
    <style>
        body{font-family:Arial;margin:20px;background:#f4f4f4}
        .container{max-width:1200px;margin:auto;background:white;padding:20px;border-radius:10px}
        .upload-area{border:2px dashed #3498db;padding:20px;text-align:center;margin-bottom:20px;cursor:pointer;background:#eef5ff}
        .preview-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:10px;max-height:500px;overflow-y:auto;border:1px solid #ddd;padding:10px;background:#fafafa;margin-top:10px}
        .preview-item{text-align:center;background:white;border-radius:8px;padding:5px;border:1px solid #ccc}
        .preview-item img{max-width:80px;max-height:80px}
        .delete-btn{background:#e74c3c;color:white;border:none;border-radius:4px;padding:2px 8px;cursor:pointer;margin-top:5px}
        .btn{padding:10px 20px;border-radius:5px;cursor:pointer;font-weight:bold;margin:5px;border:none}
        .btn-primary{background:#3498db;color:white}
        .btn-success{background:#2ecc71;color:white}
        .btn-danger{background:#e74c3c;color:white}
        .progress-bar{width:100%;background:#ddd;border-radius:5px;margin:10px 0}
        .progress-fill{height:30px;background:#2ecc71;width:0%;text-align:center;line-height:30px;color:white}
        .log-box{background:#1e1e1e;color:#0f0;font-family:monospace;padding:10px;height:250px;overflow-y:auto;margin-top:20px;font-size:12px}
        .note{color:#e67e22;font-weight:bold}
    </style>
</head>
<body>
<div class="container">
    <h1>🧠 تدريب CNN – فحص وحذف الخلايا التالفة</h1>
    <p class="note">⚠️ يجب أن تحتوي أسماء الملفات على 3 أرقام في بدايتها (مثال: 668.gif).</p>
    <div class="upload-area" id="dropzone">
        📤 اسحب وأفلت الصور أو اضغط للاختيار<br>
        <input type="file" id="fileInput" multiple accept="image/*" style="display:none">
        <button type="button" class="btn btn-primary" onclick="document.getElementById('fileInput').click()">اختر صور كابتشا</button>
    </div>
    <div id="uploadStatus"></div>
    <h3>📸 الخلايا المستخرجة (يمكنك حذف التالفة)</h3>
    <div id="previewGrid" class="preview-grid">جاري التحميل...</div>
    <div>
        <button id="trainBtn" class="btn btn-success">🚀 بدء التدريب</button>
        <button id="downloadBtn" class="btn btn-primary" disabled>📥 تحميل النموذج</button>
        <button id="clearAllBtn" class="btn btn-danger">🗑️ حذف كل الخلايا</button>
    </div>
    <div class="progress-bar" id="progressBar" style="display:none;"><div class="progress-fill" id="progressFill">0%</div></div>
    <div class="log-box" id="logBox"></div>
</div>

<script>
    let trainingActive = false, lastLogs=0;
    function refreshPreview(){
        fetch('/api/images').then(res=>res.json()).then(data=>{
            const grid=document.getElementById('previewGrid');
            if(data.images.length===0){ grid.innerHTML='لا توجد خلايا صالحة. ارفع صور كابتشا سليمة.'; return; }
            let html='';
            for(let img of data.images){
                html+=`<div class="preview-item">
                            <img src="/image/${img.label}/${img.filename}">
                            <div>الرقم: ${img.label}</div>
                            <button class="delete-btn" onclick="deleteImage('${img.filename}')">🗑️ حذف</button>
                        </div>`;
            }
            grid.innerHTML=html;
        });
    }
    function deleteImage(filename){
        fetch('/api/delete_image',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({filename})})
        .then(()=>refreshPreview());
    }
    document.getElementById('fileInput').addEventListener('change',function(e){
        const fd=new FormData();
        for(let f of e.target.files) fd.append('captchas',f);
        fetch('/api/upload_captchas',{method:'POST',body:fd}).then(res=>res.json()).then(data=>{
            document.getElementById('uploadStatus').innerText=data.message;
            refreshPreview();
        });
    });
    document.getElementById('trainBtn').onclick=()=>{
        if(trainingActive) return;
        trainingActive=true;
        document.getElementById('progressBar').style.display='block';
        document.getElementById('trainBtn').disabled=true;
        fetch('/api/start_training',{method:'POST'}).then(()=>poll());
    };
    function poll(){
        fetch('/api/training_status').then(res=>res.json()).then(data=>{
            document.getElementById('progressFill').style.width=data.progress+'%';
            document.getElementById('progressFill').innerText=data.progress+'%';
            const logBox=document.getElementById('logBox');
            if(data.logs.length>lastLogs){
                for(let i=lastLogs;i<data.logs.length;i++){
                    let p=document.createElement('div'); p.textContent=data.logs[i];
                    logBox.appendChild(p); logBox.scrollTop=logBox.scrollHeight;
                }
                lastLogs=data.logs.length;
            }
            if(!data.running && data.finished){
                document.getElementById('trainBtn').disabled=false;
                document.getElementById('downloadBtn').disabled=false;
                trainingActive=false;
                document.getElementById('progressBar').style.display='none';
                alert('التدريب انتهى! أفضل دقة: '+data.best_val_acc.toFixed(2)+'%');
            }else setTimeout(poll,2000);
        });
    }
    document.getElementById('downloadBtn').onclick=()=>{ window.location.href='/api/download_model'; };
    document.getElementById('clearAllBtn').onclick=()=>{ if(confirm('حذف كل الخلايا؟')) fetch('/api/clear_all',{method:'POST'}).then(()=>refreshPreview()); };
    refreshPreview();
    setInterval(()=>{
        fetch('/api/training_status').then(res=>res.json()).then(data=>{
            if(data.running && !trainingActive){
                trainingActive=true;
                document.getElementById('progressBar').style.display='block';
                document.getElementById('trainBtn').disabled=true;
                poll();
            }
        });
    },5000);
</script>
</body>
</html>
'''

# ------------------------------------------------------------------
# مسارات Flask API
# ------------------------------------------------------------------
@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/image/<int:label>/<filename>')
def get_image(label, filename):
    path = os.path.join(config['real_data_dir'], str(label), filename)
    if not os.path.exists(path): return "Not found",404
    return send_file(path, mimetype='image/png')

@app.route('/api/images')
def api_images():
    images = []
    for d in range(10):
        folder = os.path.join(config['real_data_dir'], str(d))
        if os.path.isdir(folder):
            for f in os.listdir(folder):
                if f.lower().endswith('.png'):
                    images.append({'filename': f, 'label': d})
    return jsonify({'images': images})

@app.route('/api/upload_captchas', methods=['POST'])
def api_upload_captchas():
    if 'captchas' not in request.files:
        return jsonify({'message': 'لا توجد ملفات'}),400
    files = request.files.getlist('captchas')
    saved = 0
    errors = []
    for f in files:
        if not f.filename or not allowed_file(f.filename):
            errors.append(f.filename)
            continue
        filename = f.filename
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
        f.save(temp_path)
        ok, msg = process_uploaded_captcha(temp_path, filename)
        if ok:
            saved += 1
        else:
            errors.append(f"{filename}: {msg}")
        os.remove(temp_path)
    return jsonify({'message': f'تمت معالجة {saved} صورة كابتشا. الأخطاء: {", ".join(errors[:5])}'})

@app.route('/api/delete_image', methods=['POST'])
def delete_image():
    data = request.json
    filename = data.get('filename')
    # البحث عن الملف في مجلدات 0-9
    for d in range(10):
        path = os.path.join(config['real_data_dir'], str(d), filename)
        if os.path.exists(path):
            os.remove(path)
            return jsonify({'status': 'ok'})
    return jsonify({'status': 'not found'})

@app.route('/api/clear_all', methods=['POST'])
def clear_all():
    for d in range(10):
        folder = os.path.join(config['real_data_dir'], str(d))
        if os.path.isdir(folder):
            for f in os.listdir(folder):
                os.remove(os.path.join(folder, f))
    if os.path.exists(config['synth_data_dir']):
        shutil.rmtree(config['synth_data_dir'])
    if os.path.exists(config['combined_npy_dir']):
        shutil.rmtree(config['combined_npy_dir'])
    os.makedirs(config['combined_npy_dir'], exist_ok=True)
    return jsonify({'status': 'ok'})

@app.route('/api/start_training', methods=['POST'])
def start_training():
    if training_status['running']:
        return jsonify({'status': 'already_running'})
    thread = threading.Thread(target=train_model)
    thread.daemon = True
    thread.start()
    return jsonify({'status': 'started'})

@app.route('/api/training_status')
def training_status_route():
    return jsonify({
        'running': training_status['running'],
        'progress': training_status['progress'],
        'logs': training_status['logs'][-50:],
        'best_val_acc': training_status['best_val_acc'],
        'finished': training_status['finished']
    })

@app.route('/api/download_model')
def download_model():
    if os.path.exists(config['model_out']):
        return send_file(config['model_out'], as_attachment=True, download_name='digit_cnn.pt')
    return "النموذج غير موجود",404

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED_EXTENSIONS

# ------------------------------------------------------------------
# تشغيل
# ------------------------------------------------------------------
if __name__ == '__main__':
    if not VISA_OK:
        print("❌ visa_ocr_final.py غير موجود. الرجاء وضعه في نفس المجلد.")
        exit(1)
    print("🚀 تشغيل واجهة التدريب الاحترافية – فحص الخلايا وحذف التالف")
    print("افتح http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)