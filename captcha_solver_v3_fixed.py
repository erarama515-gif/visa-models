#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BLS CAPTCHA Solver V27 - Production Ready."""

from __future__ import annotations

import base64
import io
import logging
import os
import random
import re
import threading
import time
from typing import Any, List, Optional, Tuple

import numpy as np
import requests
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

CV2_AVAILABLE = False
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    cv2 = None

PIL_AVAILABLE = False
try:
    from PIL import Image as PILImage
    PIL_AVAILABLE = True
except ImportError:
    PILImage = None

TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    F = None

TESSERACT_AVAILABLE = False
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    pytesseract = None

VISA_MODEL_AVAILABLE = False
try:
    from visa_ocr_v3 import VisaOCRNet, preprocess_cell_v2
    VISA_MODEL_AVAILABLE = True
except ImportError:
    VisaOCRNet = None
    preprocess_cell_v2 = None

PREPROC_V4_AVAILABLE = False
try:
    from visa_preprocessing_v4 import preprocess_cell_v3, preprocess_cell_for_crnn
    PREPROC_V4_AVAILABLE = True
except ImportError:
    preprocess_cell_v3 = None
    preprocess_cell_for_crnn = None

CRNN_AVAILABLE = False
try:
    from crnn_ctc_model import CRNN, ctc_greedy_decode, BLANK_IDX
    CRNN_AVAILABLE = True
except ImportError:
    CRNN = None
    ctc_greedy_decode = None
    BLANK_IDX = 10

PREDICT_ENSEMBLE_AVAILABLE = False
try:
    from predict_ensemble_fixed import load_crnn, ensemble_predict
    PREDICT_ENSEMBLE_AVAILABLE = True
except ImportError:
    load_crnn = None
    ensemble_predict = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH_V1 = os.path.join(BASE_DIR, "visa_model.pt")
MODEL_PATH_V2 = os.path.join(BASE_DIR, "visa_model_v2.pt")
CRNN_MODEL_PATHS = [os.path.join(BASE_DIR, f"crnn_seed{i}.pt") for i in (1, 2, 3)]

CELL_IMAGE_TIMEOUT = 10
TARGET_CACHE_TTL = 10

_logger = logging.getLogger("captcha_solver")

_ensemble_models = []
_crnn_models = []
_model_lock = threading.Lock()
_models_loaded = False


def _load_models():
    global _ensemble_models, _crnn_models, _models_loaded
    if _models_loaded:
        return
    with _model_lock:
        if _models_loaded:
            return
        if TORCH_AVAILABLE and VISA_MODEL_AVAILABLE:
            for path in [MODEL_PATH_V1, MODEL_PATH_V2]:
                if os.path.exists(path):
                    try:
                        m = VisaOCRNet()
                        ckpt = torch.load(path, map_location="cpu")
                        m.load_state_dict(ckpt["model_state"])
                        m.eval()
                        _ensemble_models.append(m)
                        _logger.info("Loaded VisaOCRNet: %s", os.path.basename(path))
                    except Exception as e:
                        _logger.warning("Failed to load %s: %s", path, e)
        if PREDICT_ENSEMBLE_AVAILABLE and CRNN_AVAILABLE:
            for p in CRNN_MODEL_PATHS:
                if os.path.exists(p):
                    try:
                        m = load_crnn(p, device=torch.device("cpu"))
                        _crnn_models.append(m)
                        _logger.info("Loaded CRNN: %s", os.path.basename(p))
                    except Exception as e:
                        _logger.warning("Failed to load CRNN %s: %s", p, e)
        _models_loaded = True


def _load_bgr(img_bytes: bytes) -> Optional[np.ndarray]:
    if not CV2_AVAILABLE:
        return None
    arr = np.frombuffer(img_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None:
        return bgr
    if PIL_AVAILABLE:
        try:
            pil = PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
            return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        except Exception:
            pass
    return None


def _hamming_distance(a: str, b: str) -> int:
    if len(a) != len(b):
        return 99
    return sum(1 for x, y in zip(a, b) if x != y)


def _predict_with_visa_ensemble(img_bytes: bytes) -> Tuple[str, float]:
    if not _ensemble_models or preprocess_cell_v2 is None:
        return "???", 0.0
    try:
        mask = preprocess_cell_v2(img_bytes)
        if mask is None:
            return "???", 0.0
        x = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
        predictions = []
        confidences = []
        for model in _ensemble_models:
            with torch.no_grad():
                outputs = model(x)
            digits = []
            confs = []
            for out in outputs:
                probs = F.softmax(out, dim=1)
                conf, idx = probs.max(dim=1)
                digits.append(str(idx.item()))
                confs.append(float(conf.item()))
            predictions.append("".join(digits))
            confidences.append(sum(confs) / len(confs))
        if len(predictions) == 1:
            return predictions[0], confidences[0]
        if predictions[0] == predictions[1]:
            return predictions[0], max(confidences)
        best_idx = 0 if confidences[0] >= confidences[1] else 1
        return predictions[best_idx], confidences[best_idx]
    except Exception as e:
        _logger.debug("Visa ensemble error: %s", e)
        return "???", 0.0


def _predict_with_crnn_ensemble(img_bytes: bytes) -> Tuple[str, float]:
    if not _crnn_models or not PREPROC_V4_AVAILABLE:
        return "???", 0.0
    try:
        if ensemble_predict is not None:
            pred, conf = ensemble_predict(img_bytes, crnn_models=_crnn_models, multihead_models=None)
            return pred, conf
        preds = []
        for m in _crnn_models:
            mask = preprocess_cell_for_crnn(img_bytes)
            x = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
            with torch.no_grad():
                logits = m(x)
            decoded = ctc_greedy_decode(logits)[0]
            if len(decoded) == 3 and decoded.isdigit():
                preds.append(decoded)
        if not preds:
            return "???", 0.0
        from collections import Counter
        c = Counter(preds)
        best, count = c.most_common(1)[0]
        return best, count / len(preds)
    except Exception as e:
        _logger.debug("CRNN ensemble error: %s", e)
        return "???", 0.0


def _predict_with_tesseract(img_bytes: bytes) -> Tuple[str, float]:
    if not TESSERACT_AVAILABLE or not CV2_AVAILABLE:
        return "???", 0.0
    try:
        bgr = _load_bgr(img_bytes)
        if bgr is None:
            return "???", 0.0
        h, w = bgr.shape[:2]
        all_readings = []
        for scale in [2, 3]:
            big = cv2.resize(bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
            _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            _, otsu_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            cl = clahe.apply(gray)
            _, cl_otsu = cv2.threshold(cl, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            for thresh in [otsu, otsu_inv, cl_otsu, gray]:
                for psm in (7, 8, 13):
                    try:
                        text = pytesseract.image_to_string(
                            thresh,
                            config=f"--psm {psm} -c tessedit_char_whitelist=0123456789"
                        ).strip()
                        for m in re.findall(r"\d{3}", text):
                            all_readings.append(m)
                    except Exception:
                        pass
        if not all_readings:
            return "???", 0.0
        from collections import Counter
        c = Counter(all_readings)
        best, count = c.most_common(1)[0]
        return best, count / len(all_readings)
    except Exception as e:
        _logger.debug("Tesseract error: %s", e)
        return "???", 0.0


def predict_cell(img_bytes: bytes) -> Tuple[str, float]:
    _load_models()
    pred, conf = _predict_with_visa_ensemble(img_bytes)
    if pred != "???" and len(pred) == 3 and conf >= 0.75:
        return pred, conf
    pred2, conf2 = _predict_with_crnn_ensemble(img_bytes)
    if pred2 != "???" and len(pred2) == 3:
        if pred != "???" and pred == pred2:
            return pred, max(conf, conf2)
        if conf2 >= 0.65:
            return pred2, conf2
    pred3, conf3 = _predict_with_tesseract(img_bytes)
    if pred3 != "???" and len(pred3) == 3:
        if pred == pred3 or pred2 == pred3:
            return pred3, max(conf3, 0.5)
        if conf3 >= 0.6:
            return pred3, conf3
    candidates = [(pred, conf), (pred2, conf2), (pred3, conf3)]
    candidates = [(p, c) for p, c in candidates if p != "???" and len(p) == 3]
    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0]
    return "???", 0.0


_target_cache = {"value": None, "timestamp": 0}


def extract_target_number(driver, force_refresh=False, debug=True) -> Optional[str]:
    now = time.time()
    if not force_refresh and _target_cache["value"] and (now - _target_cache["timestamp"]) < TARGET_CACHE_TTL:
        return _target_cache["value"]
    candidates = []
    try:
        js = """var labels = document.querySelectorAll("#captcha-main-div .box-label");
        var results = [];
        for (var i = 0; i < labels.length; i++) {
            var t = labels[i].innerText || labels[i].textContent || "";
            var m = t.match(/(\\d{3})/);
            if (m) results.push(m[1]);
        }
        return results;"""
        dom_results = driver.execute_script(js) or []
        candidates = [str(r) for r in dom_results if isinstance(r, str) and r.isdigit() and len(r) == 3]
    except Exception as e:
        _logger.warning("DOM extraction failed: %s", e)
    image_readings = []
    if TESSERACT_AVAILABLE and CV2_AVAILABLE:
        try:
            container = driver.find_element(By.ID, "captcha-main-div")
            img_bytes = container.screenshot_as_png
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is not None:
                h_full = img.shape[0]
                for ratio in [0.15, 0.20, 0.25]:
                    strip_h = max(20, int(h_full * ratio))
                    region = img[:strip_h, :]
                    region = cv2.resize(region, (region.shape[1] * 3, region.shape[0] * 3), interpolation=cv2.INTER_CUBIC)
                    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
                    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    _, otsu_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                    for thresh in [otsu, otsu_inv, gray]:
                        for psm in (6, 7, 11):
                            try:
                                text = pytesseract.image_to_string(
                                    thresh,
                                    config=f"--psm {psm} -c tessedit_char_whitelist=0123456789"
                                ).strip()
                                for num in re.findall(r"(?<!\d)\d{3}(?!\d)", text):
                                    image_readings.append(num)
                            except Exception:
                                continue
        except Exception as e:
            _logger.error("OCR target extraction failed: %s", e)
    candidate_set = set(candidates)
    if candidate_set and image_readings:
        match_votes = {}
        for r in image_readings:
            if r in candidate_set:
                match_votes[r] = match_votes.get(r, 0) + 1
        if match_votes:
            best = max(match_votes.items(), key=lambda x: x[1])[0]
            _target_cache["value"] = best
            _target_cache["timestamp"] = now
            return best
    if candidate_set:
        best = list(candidate_set)[0]
        _target_cache["value"] = best
        _target_cache["timestamp"] = now
        return best
    if image_readings:
        from collections import Counter
        c = Counter(image_readings)
        best, _ = c.most_common(1)[0]
        _target_cache["value"] = best
        _target_cache["timestamp"] = now
        return best
    return None


def is_captcha_present(driver) -> bool:
    try:
        divs = driver.find_elements(By.ID, "captcha-main-div")
        if divs and divs[0].is_displayed():
            return True
        body_text = driver.find_element(By.TAG_NAME, "body").text.lower()
        return "please select all boxes with number" in body_text
    except Exception:
        return False


def get_captcha_grid_cells(driver) -> List[Tuple[Any, bytes]]:
    cells = []
    try:
        try:
            container = WebDriverWait(driver, 8).until(
                EC.presence_of_element_located((By.ID, "captcha-main-div"))
            )
        except Exception:
            _logger.error("#captcha-main-div not found")
            return []
        driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'});", container)
        time.sleep(0.5)
        for _ in range(15):
            img_count = driver.execute_script(
                "return document.querySelectorAll('#captcha-main-div img').length;"
            ) or 0
            if img_count >= 9:
                break
            time.sleep(0.2)
        js_script = """
        var containers = document.querySelectorAll(
            '#captcha-main-div .col-4, #captcha-main-div .col-6, #captcha-main-div .captcha-cell'
        );
        var cellData = [];
        for(var i=0; i<containers.length; i++) {
            var rect = containers[i].getBoundingClientRect();
            if(rect.width > 10 && rect.height > 10) {
                cellData.push({el: containers[i], x: rect.left, y: rect.top});
            }
        }
        cellData.sort(function(a, b) {
            var yDiff = a.y - b.y;
            if(Math.abs(yDiff) > 20) return yDiff;
            return a.x - b.x;
        });
        var finalImages = [];
        for(var i=0; i<cellData.length; i++) {
            var imgs = cellData[i].el.querySelectorAll('img');
            var bestImg = null;
            for(var j=0; j<imgs.length; j++) {
                var img = imgs[j];
                var style = window.getComputedStyle(img);
                var op = parseFloat(style.opacity);
                if(isNaN(op)) op = 1.0;
                if(style.display !== 'none' && style.visibility !== 'hidden' && op > 0.1) {
                    bestImg = img; break;
                }
            }
            if(bestImg) finalImages.push(bestImg);
        }
        return finalImages;
        """
        valid_imgs = driver.execute_script(js_script)
        if len(valid_imgs) != 9:
            valid_imgs = _fallback_extract_by_images(driver)
        if len(valid_imgs) != 9:
            return []
        for idx, img in enumerate(valid_imgs):
            src = img.get_attribute("src") or ""
            if src.startswith("data:image"):
                try:
                    b64_data = re.sub(r"^data:image/.+;base64,", "", src)
                    b64_data += "=" * ((4 - len(b64_data) % 4) % 4)
                    cells.append((img, base64.b64decode(b64_data)))
                except Exception as e:
                    _logger.error("Cell %d base64 decode error: %s", idx+1, e)
            elif src.startswith("http"):
                try:
                    resp = requests.get(src, timeout=CELL_IMAGE_TIMEOUT)
                    if resp.status_code == 200:
                        cells.append((img, resp.content))
                except Exception as e:
                    _logger.error("Cell %d download error: %s", idx+1, e)
        return cells if len(cells) == 9 else []
    except Exception as e:
        _logger.error("get_captcha_grid_cells error: %s", e)
        return []


def _fallback_extract_by_images(driver) -> List[Any]:
    _logger.info("Fallback: direct image extraction")
    try:
        img_elements = driver.execute_script("""
            var container = document.getElementById('captcha-main-div');
            if (!container) return [];
            var allImgs = container.querySelectorAll('img');
            var visible = [];
            for (var i=0; i<allImgs.length; i++) {
                var img = allImgs[i];
                var rect = img.getBoundingClientRect();
                var style = window.getComputedStyle(img);
                var op = parseFloat(style.opacity);
                if(isNaN(op)) op = 1.0;
                if (rect.width > 30 && rect.height > 30 &&
                    style.display !== 'none' &&
                    style.visibility !== 'hidden' &&
                    op > 0.1 &&
                    img.src && img.src.length > 100) {
                    visible.push({el: img, x: rect.left, y: rect.top});
                }
            }
            visible.sort(function(a, b) {
                var yDiff = a.y - b.y;
                if (Math.abs(yDiff) > 20) return yDiff;
                return a.x - b.x;
            });
            return visible.map(function(v) { return v.el; });
        """)
        if len(img_elements) >= 9:
            return img_elements[:9]
        return img_elements
    except Exception as e:
        _logger.error("Fallback extraction error: %s", e)
        return []


def scan_cell(img_bytes, target, cell_index=0, debug_dir=None, timeout=45, save_path=None):
    target_str = str(target).zfill(3)
    pred_text, conf = predict_cell(img_bytes)
    if pred_text == "???":
        return False, 0.0, "???"
    is_match = (pred_text == target_str)
    if is_match:
        _logger.info("  Cell %d: [%s] vs [%s] -> MATCH", cell_index, pred_text, target_str)
    else:
        _logger.debug("  Cell %d: [%s] vs [%s] -> IGNORE", cell_index, pred_text, target_str)
    return is_match, conf, pred_text


def preprocess_and_read(img_bytes, debug_dir=None, cell_index=0) -> str:
    pred, _ = predict_cell(img_bytes)
    return pred


def _clear_selection(driver) -> bool:
    for by, sel in [
        (By.CSS_SELECTOR, "a[href*='onUndo'], a[href*='clear']"),
        (By.XPATH, "//a[contains(translate(text(),'CLEAR','clear'),'clear')]"),
        (By.XPATH, "//a[contains(translate(text(),'UNDO','undo'),'undo')]"),
    ]:
        try:
            btn = WebDriverWait(driver, 2).until(EC.presence_of_element_located((by, sel)))
            if btn.is_displayed():
                driver.execute_script("arguments[0].click();", btn)
                time.sleep(0.3)
                return True
        except Exception:
            continue
    return False


def _click_cells(driver, indices: List[int]) -> None:
    cells = get_captcha_grid_cells(driver)
    if not cells or len(cells) != 9:
        _logger.error("Cannot click: grid not ready")
        return
    actions = ActionChains(driver)
    for idx in sorted(indices):
        try:
            img_element, _ = cells[idx - 1]
            driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'});", img_element)
            time.sleep(random.uniform(0.15, 0.35))
            try:
                actions.move_to_element(img_element).click().perform()
            except Exception:
                driver.execute_script("arguments[0].click();", img_element)
            time.sleep(random.uniform(0.6, 1.2))
        except Exception as e:
            _logger.error("Failed to click Cell %d: %s", idx, e)


def _submit(driver) -> bool:
    btn = None
    for by, sel in [
        (By.XPATH, "//button[contains(text(),'Submit Selection')]"),
        (By.XPATH, "//button[contains(text(),'Submit')]"),
        (By.ID, "btnVerify"),
        (By.CSS_SELECTOR, "button[type='submit']"),
        (By.XPATH, "//button[contains(@class,'btn-primary')]"),
    ]:
        try:
            b = WebDriverWait(driver, 5).until(EC.element_to_be_clickable((by, sel)))
            if b:
                btn = b
                break
        except Exception:
            continue
    if not btn:
        return False
    try:
        driver.execute_script("arguments[0].scrollIntoView({block:'center'});", btn)
        time.sleep(random.uniform(0.3, 0.6))
        try:
            ActionChains(driver).move_to_element(btn).click().perform()
        except Exception:
            btn.click()
    except Exception:
        driver.execute_script("arguments[0].click();", btn)
    _logger.info("Submitted")
    time.sleep(random.uniform(2.5, 3.5))
    try:
        alert = driver.switch_to.alert
        txt = alert.text
        _logger.warning("Alert: %s", txt)
        alert.accept()
        if any(k in txt.lower() for k in ("wrong", "try again", "invalid")):
            return False
    except Exception:
        pass
    try:
        WebDriverWait(driver, 12).until_not(EC.presence_of_element_located((By.ID, "captcha-main-div")))
        return True
    except Exception:
        return not is_captcha_present(driver)


def _solve_2captcha(driver, target, api_key, timeout=90) -> bool:
    if not api_key:
        return False
    try:
        div = driver.find_element(By.ID, "captcha-main-div")
        img_b64 = base64.b64encode(div.screenshot_as_png).decode()
        resp = requests.post(
            "https://api.2captcha.com/createTask",
            json={
                "clientKey": api_key,
                "task": {
                    "type": "GridTask",
                    "body": img_b64,
                    "comment": f"Click all boxes containing the number {target}",
                    "rows": 3,
                    "columns": 3,
                    "minClicks": 1,
                    "maxClicks": 9,
                },
            },
            timeout=25,
        ).json()
        if resp.get("errorId"):
            _logger.warning("2captcha createTask error: %s", resp)
            return False
        task_id = resp.get("taskId")
        start = time.time()
        while time.time() - start < timeout:
            time.sleep(5)
            res = requests.post(
                "https://api.2captcha.com/getTaskResult",
                json={"clientKey": api_key, "taskId": task_id},
                timeout=15,
            ).json()
            if res.get("status") == "ready":
                clicks = res.get("solution", {}).get("click") or []
                cells = get_captcha_grid_cells(driver)
                _clear_selection(driver)
                for c in clicks:
                    i = int(c) - 1
                    if 0 <= i < len(cells):
                        driver.execute_script("arguments[0].click();", cells[i][0])
                        time.sleep(random.uniform(0.4, 0.7))
                return _submit(driver)
    except Exception as e:
        _logger.error("2captcha error: %s", e)
    return False


def wait_and_solve_captcha(driver, captcha_api_key="", timeout=240, stop_event=None, debug_dir=None) -> bool:
    _stop = stop_event or threading.Event()
    deadline = time.time() + timeout
    attempt = 0
    used_api = False
    _logger.info("CAPTCHA Solver V27 (Production)")
    while time.time() < deadline:
        if _stop.is_set():
            return False
        if not is_captcha_present(driver):
            return True
        attempt += 1
        target_str = extract_target_number(driver)
        if not target_str or len(target_str) != 3:
            _target_cache["value"] = None
            time.sleep(random.uniform(2, 4))
            continue
        target = int(target_str)
        cells = get_captcha_grid_cells(driver)
        if len(cells) != 9:
            _target_cache["value"] = None
            time.sleep(random.uniform(2, 3))
            continue
        if not used_api and captcha_api_key:
            remaining = int(deadline - time.time())
            if _solve_2captcha(driver, target, captcha_api_key, min(90, remaining)):
                return True
            used_api = True
            _clear_selection(driver)
            _target_cache["value"] = None
            time.sleep(2)
            continue
        solution = None
        try:
            matches = [idx for idx, (_, ib) in enumerate(cells, 1) if scan_cell(ib, target, idx)[0]]
            if matches:
                solution = matches
        except Exception as e:
            _logger.warning("Local solver error: %s", e)
        if solution:
            _clear_selection(driver)
            _click_cells(driver, solution)
            time.sleep(random.uniform(1.0, 1.8))
            if _submit(driver):
                _logger.info("CAPTCHA solved!")
                return True
            _clear_selection(driver)
        else:
            _logger.warning("No matching cells for %d", target)
        if attempt >= 3 and not captcha_api_key:
            return False
        _target_cache["value"] = None
        time.sleep(random.uniform(3, 5))
    return False
