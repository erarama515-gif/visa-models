#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
synth_generator.py – يولد بيانات تدريب تحاكي الكابتشا الحقيقية.
تم تعديل add_strikethrough لجعل الشطب يمر في المنتصف (لتدريب CNN على رؤية الأرقام مشطوبة).
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import random
import glob

def find_system_fonts():
    candidates = []
    patterns = [
        '/usr/share/fonts/**/*.ttf', '/usr/share/fonts/**/*.TTF',
        '/usr/local/share/fonts/**/*.ttf', '/System/Library/Fonts/**/*.ttf',
        'C:/Windows/Fonts/*.ttf', 'C:/Windows/Fonts/*.TTF'
    ]
    for pattern in patterns:
        candidates.extend(glob.glob(pattern, recursive=True))
    preferred_keywords = ['DejaVu', 'Liberation', 'Ubuntu', 'Noto', 'FreeSans',
                          'Sans', 'Times', 'Serif', 'Georgia']
    preferred = [f for f in candidates if any(kw.lower() in f.lower() for kw in preferred_keywords)
                 and 'Mono' not in f]
    return preferred if preferred else candidates

SYSTEM_FONTS = find_system_fonts()
print(f"[synth] Found {len(SYSTEM_FONTS)} fonts")

PALETTES = [
    {'bg': (245,250,230), 'digit': (60,130,30),  'dot': (180,210,150), 'strike_p': 0.3},
    {'bg': (250,250,245), 'digit': (220,30,190), 'dot': (210,215,210), 'strike_p': 0.2},
    {'bg': (245,250,250), 'digit': (80,150,130), 'dot': (200,215,210), 'strike_p': 0.5},
    {'bg': (228,230,190), 'digit': (80,170,140), 'dot': (200,210,160), 'strike_p': 0.4},
    {'bg': (250,248,252), 'digit': (50,20,100),  'dot': (200,195,210), 'strike_p': 0.3},
    {'bg': (250,250,250), 'digit': (100,40,70),  'dot': (195,190,190), 'strike_p': 0.6},
    {'bg': (248,255,240), 'digit': (30,100,180), 'dot': (200,210,220), 'strike_p': 0.3},
    {'bg': (255,250,240), 'digit': (180,80,30),  'dot': (220,210,190), 'strike_p': 0.3},
    {'bg': (240,250,255), 'digit': (20,80,140),  'dot': (200,215,220), 'strike_p': 0.4},
    {'bg': (252,240,250), 'digit': (160,30,120), 'dot': (220,200,215), 'strike_p': 0.3},
]

def add_dot_grid(img, dot_color, spacing=None, dot_radius=None, jitter=1):
    h,w = img.shape[:2]
    spacing = spacing or random.choice([5,6,7])
    dot_radius = dot_radius or random.choice([0,1,1])
    for y in range(spacing, h, spacing):
        for x in range(spacing, w, spacing):
            jx = x + random.randint(-jitter, jitter)
            jy = y + random.randint(-jitter, jitter)
            if 0 <= jx < w and 0 <= jy < h:
                if dot_radius == 0:
                    img[jy, jx] = dot_color
                else:
                    cv2.circle(img, (jx, jy), dot_radius, dot_color, -1)
    return img

def add_strikethrough(img, color, bbox):
    """
    يضيف شطباً في المنتصف (يعبر من أول رقم لآخر رقم) بنسبة 75%،
    وخطاً سفلياً بنسبة 25%، لمحاكاة الكابتشا الحقيقية.
    """
    x1,y1,x2,y2 = bbox
    kind = random.choice(['strike_center','strike_center','strike_center','underline'])
    thickness = random.choice([1,1,2])
    if kind == 'strike_center':
        cy = (y1+y2)//2 + random.randint(-1,2)
        cv2.line(img, (x1, cy), (x2, cy), color, thickness)
    else:
        cy = y2 + random.randint(1,3)
        cv2.line(img, (x1-2, cy), (x2+2, cy), color, thickness)
    return img

def draw_digits_pil(number_str, palette, size=(150,80)):
    w,h = size
    img = Image.new('RGB', size, palette['bg'])
    draw = ImageDraw.Draw(img)
    font_path = random.choice(SYSTEM_FONTS) if SYSTEM_FONTS else None
    font_size = random.randint(32,44)
    if font_path:
        try:
            font = ImageFont.truetype(font_path, font_size)
        except:
            font = ImageFont.load_default()
    else:
        font = ImageFont.load_default()
    try:
        bbox_text = draw.textbbox((0,0), number_str, font=font)
        text_w = bbox_text[2]-bbox_text[0]
        text_h = bbox_text[3]-bbox_text[1]
    except AttributeError:
        text_w, text_h = draw.textsize(number_str, font=font)
        bbox_text = (0,0,text_w,text_h)
    x0 = (w - text_w)//2 + random.randint(-5,5) - bbox_text[0]
    y0 = (h - text_h)//2 + random.randint(-3,3) - bbox_text[1]
    draw.text((x0, y0), number_str, fill=palette['digit'], font=font)
    digit_bbox = (x0+bbox_text[0], y0+bbox_text[1],
                  x0+bbox_text[0]+text_w, y0+bbox_text[1]+text_h)
    return np.array(img), digit_bbox

def generate_captcha(number_str=None, palette=None):
    if number_str is None:
        number_str = ''.join(random.choice('0123456789') for _ in range(3))
    if palette is None:
        palette = random.choice(PALETTES)
    size = (150,80)
    img, digits_bbox = draw_digits_pil(number_str, palette, size)
    img = add_dot_grid(img, palette['dot'])
    if random.random() < palette['strike_p']:
        img = add_strikethrough(img, palette['digit'], digits_bbox)
    x1,y1,x2,y2 = digits_bbox
    total_w = x2 - x1
    per_digit = []
    for i, d in enumerate(number_str):
        dx1 = x1 + int(total_w * i / len(number_str))
        dx2 = x1 + int(total_w * (i+1) / len(number_str))
        per_digit.append((d, (dx1, y1, dx2, y2)))
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return bgr, number_str, per_digit

def extract_digit_patch(bgr, bbox, out_size=28):
    x1,y1,x2,y2 = bbox
    pad = 3
    h_img,w_img = bgr.shape[:2]
    x1 = max(0,x1-pad); y1 = max(0,y1-pad)
    x2 = min(w_img,x2+pad); y2 = min(h_img,y2+pad)
    patch = bgr[y1:y2, x1:x2]
    if patch.size==0 or min(patch.shape[:2])<5: return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    s = hsv[:,:,1]
    v = hsv[:,:,2]
    _, mask_s = cv2.threshold(s,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    _, mask_v = cv2.threshold(v,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    if cv2.countNonZero(mask_s)>20 and cv2.countNonZero(mask_s)<mask_s.size*0.5:
        mask = mask_s
    else:
        mask = mask_v
    cs = np.sum(mask==255,axis=0)
    rs = np.sum(mask==255,axis=1)
    ac = np.where(cs>0)[0]
    ar = np.where(rs>0)[0]
    if len(ac)==0 or len(ar)==0: return None
    cx1,cx2 = ac[0], ac[-1]
    cy1,cy2 = ar[0], ar[-1]
    crop = mask[cy1:cy2+1, cx1:cx2+1]
    h,w = crop.shape
    size = max(h,w)+4
    sq = np.zeros((size,size), dtype=np.uint8)
    oy = (size-h)//2; ox = (size-w)//2
    sq[oy:oy+h, ox:ox+w] = crop
    resized = cv2.resize(sq, (out_size,out_size), interpolation=cv2.INTER_AREA)
    return resized

def generate_dataset(num_samples=20000, out_dir=None, seed=42):
    random.seed(seed); np.random.seed(seed)
    X,y = [],[]
    skipped = 0
    captchas_generated = 0
    while len(X) < num_samples:
        num = ''.join(random.choice('0123456789') for _ in range(3))
        bgr, _, per_digit = generate_captcha(num)
        captchas_generated += 1
        for label_str, bbox in per_digit:
            patch = extract_digit_patch(bgr, bbox)
            if patch is None:
                skipped += 1
                continue
            X.append(patch)
            y.append(int(label_str))
            if len(X) >= num_samples: break
    X = np.array(X, dtype=np.uint8)
    y = np.array(y, dtype=np.int64)
    print(f"[synth] Generated {len(X)} samples from {captchas_generated} captchas (skipped {skipped})")
    print(f"[synth] Label distribution: {np.bincount(y, minlength=10)}")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir,'X.npy'), X)
        np.save(os.path.join(out_dir,'y.npy'), y)
        preview_dir = os.path.join(out_dir,'preview')
        os.makedirs(preview_dir, exist_ok=True)
        for i in range(min(50,len(X))):
            cv2.imwrite(os.path.join(preview_dir, f'{i:03d}_label{y[i]}.png'), X[i])
        full_dir = os.path.join(out_dir,'full_samples')
        os.makedirs(full_dir, exist_ok=True)
        for i in range(10):
            num = ''.join(random.choice('0123456789') for _ in range(3))
            bgr, n, _ = generate_captcha(num)
            cv2.imwrite(os.path.join(full_dir, f'captcha_{i}_{n}.png'), bgr)
    return X,y

if __name__ == '__main__':
    import sys
    n = int(sys.argv[1]) if len(sys.argv)>1 else 20000
    out = sys.argv[2] if len(sys.argv)>2 else 'dataset'
    generate_dataset(n, out)