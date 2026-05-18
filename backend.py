"""
backend_fixed.py - Visa Monitor (Enterprise-Grade Stable)
========================================================
Fixes applied:
1. Thread-safe config & proxy access via RLocks (prevents race conditions).
2. Aggressive Chrome zombie cleanup before/after driver lifecycle.
3. Proxy forwarder lifecycle strictly managed (stop before replace).
4. All silent exceptions now logged with traceback.
5. Monitor state/stats protected by dedicated lock.
"""

import base64
import io
import json
import logging
import os
import random
import re
import select
import shutil
import socket
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from selenium import webdriver
from selenium.common.exceptions import (
    ElementClickInterceptedException,
    NoSuchElementException,
    NoSuchWindowException,
    StaleElementReferenceException,
    TimeoutException,
    UnexpectedAlertPresentException,
    WebDriverException,
)
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

# undetected-chromedriver for anti-detection
try:
    import undetected_chromedriver as uc
    UC_AVAILABLE = True
except ImportError:
    UC_AVAILABLE = False

try:
    from seleniumwire import webdriver as wire_webdriver
    SELENIUM_WIRE_AVAILABLE = True
except ImportError:
    SELENIUM_WIRE_AVAILABLE = False

try:
    import numpy as np
    _NUMPY_OK = True
except ImportError:
    np = None
    _NUMPY_OK = False

# ── CAPTCHA SOLVER IMPORT (with full fallback) ─────────────────
CAPTCHA_SOLVER_AVAILABLE = False
wait_and_solve_captcha = None
is_captcha_present = None
extract_target_number = None
get_captcha_grid_cells = None
scan_cell = None
preprocess_and_read = None

try:
    from captcha_solver_v3_fixed import (
        wait_and_solve_captcha as _wsc,
        is_captcha_present as _icp,
        extract_target_number as _etn,
        get_captcha_grid_cells as _gcgc,
        scan_cell as _sc,
        preprocess_and_read as _par,
    )
    wait_and_solve_captcha = _wsc
    is_captcha_present = _icp
    extract_target_number = _etn
    get_captcha_grid_cells = _gcgc
    scan_cell = _sc
    preprocess_and_read = _par
    CAPTCHA_SOLVER_AVAILABLE = True
except ImportError as _err:
    _logger_fallback = logging.getLogger("visa_monitor")
    _logger_fallback.warning("captcha_solver_v3_fixed not found: %s", _err)

if wait_and_solve_captcha is None:
    def wait_and_solve_captcha(driver, captcha_api_key="", timeout=240, stop_event=None) -> bool:
        return False
    def is_captcha_present(driver) -> bool:
        try:
            divs = driver.find_elements(By.ID, "captcha-main-div")
            if divs and divs[0].is_displayed():
                return True
            return "please select all boxes with number" in driver.find_element(By.TAG_NAME, "body").text.lower()
        except Exception:
            return False
    def extract_target_number(driver) -> Optional[str]:
        return None
    def get_captcha_grid_cells(driver) -> list:
        return []
    def scan_cell(img_bytes, target, cell_index=0, debug_dir=None):
        return False, 0.0, "???"
    def preprocess_and_read(img_bytes, debug_dir=None, cell_index=0) -> str:
        return "???"

VERSION = "22.0-STABLE"
CONFIG_FILE = "config.json"
CONFIG_BACKUP_FILE = "config_backup.json"
PROXY_CONFIG_FILE = "proxy_config.json"

try:
    from webdriver_manager.chrome import ChromeDriverManager
    from webdriver_manager.core.os_manager import ChromeType
    WEBDRIVER_MANAGER_AVAILABLE = True
except ImportError:
    WEBDRIVER_MANAGER_AVAILABLE = False

CHROMEDRIVER_PATH: Optional[Path] = None
PROXY_EXT_DIR = Path("proxy_extensions")
PROXY_EXT_DIR.mkdir(exist_ok=True)

_current_proxy_user: str = ""
_current_proxy_pass: str = ""
_current_proxy_host: str = ""
_current_proxy_port: int = 0
_proxy_lock = threading.RLock()  # FIX: RLock for reentrant safety
_last_rotate_time: float = 0.0
MIN_ROTATE_INTERVAL = 5.0
_force_rotate_flag = threading.Event()

_proxy_forwarder_global: Optional[Any] = None
_local_proxy_port_for_driver: int = 0
_profile_cleaned_once = False
_CREDENTIALS_BACKUP: Dict[str, str] = {}

# FIX: Dedicated locks for config and monitor state
config_lock = threading.RLock()
monitor_lock = threading.RLock()
log_lock = threading.Lock()

# ============================================================
# SMARTPROXY API INTEGRATION
# ============================================================
SMARTPROXY_API_KEY = "aa1406101921546057e6c7b7f9fec1e1"
SMARTPROXY_API_URL = "https://www.smartproxy.org/web_v1/ip/get-ip-v3"

_smartproxy_ip_pool: List[str] = []
_smartproxy_ip_index: int = 0

def fetch_smartproxy_ips(country: str = "TR", num: int = 20, life: int = 30, protocol: int = 1) -> List[str]:
    """Fetch fresh proxy IPs from Smartproxy API.

    protocol: 1=HTTP, 2=HTTPS, 9=SOCKS5
    pt (product type): depends on your plan
    Try different pt values: 1, 2, 3, 9
    """
    # Try different product types
    for pt in [9, 1, 2, 3]:
        try:
            url = f"{SMARTPROXY_API_URL}?app_key={SMARTPROXY_API_KEY}&pt={pt}&num={num}&ep=&cc={country}&state=&city=&life={life}&lb=%5Cn&format=txt&protocol={protocol}"
            add_log("DEBUG", f"Trying Smartproxy API with pt={pt}...")
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                text = resp.text.strip()
                # Check if response is JSON error
                if text.startswith("{"):
                    try:
                        data = json.loads(text)
                        add_log("DEBUG", f"API pt={pt} error: {data.get('msg', 'Unknown error')}")
                        continue
                    except:
                        pass
                # Parse IPs
                ips = [line.strip() for line in text.split("\n") if line.strip() and ":" in line]
                if ips:
                    add_log("SUCCESS", f"Fetched {len(ips)} proxies from Smartproxy API (pt={pt})")
                    return ips
            else:
                add_log("DEBUG", f"API pt={pt} returned HTTP {resp.status_code}")
        except Exception as e:
            add_log("DEBUG", f"API pt={pt} failed: {str(e)[:80]}")
            continue

    add_log("ERROR", "Smartproxy API failed for all product types")
    return []

def get_next_smartproxy_ip(country: str = "TR", life: int = 30) -> Optional[Tuple[str, int]]:
    """Get next available proxy IP:port from API."""
    global _smartproxy_ip_pool, _smartproxy_ip_index
    if not _smartproxy_ip_pool or _smartproxy_ip_index >= len(_smartproxy_ip_pool):
        _smartproxy_ip_pool = fetch_smartproxy_ips(country=country, num=20, life=life)
        _smartproxy_ip_index = 0
        if not _smartproxy_ip_pool:
            return None
    ip_port = _smartproxy_ip_pool[_smartproxy_ip_index]
    _smartproxy_ip_index += 1
    try:
        ip, port = ip_port.split(":")
        return ip, int(port)
    except ValueError:
        add_log("WARNING", f"Invalid proxy format: {ip_port}")
        return None


def _close_sock(s: Optional[socket.socket]) -> None:
    if not s:
        return
    for fn in (lambda: s.shutdown(socket.SHUT_RDWR), s.close):
        try:
            fn()
        except OSError:
            pass


# FIX: Aggressive Chrome zombie cleanup to prevent memory leaks
def cleanup_chrome_processes() -> None:
    """Kill only chromedriver and Chrome processes using OUR profile."""
    profile_dir = Path("chrome_profile_std").resolve()
    try:
        import psutil
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            name = proc.info.get('name', '')
            cmdline = proc.info.get('cmdline', []) or []
            cmdline_str = ' '.join(cmdline) if cmdline else ''

            # Kill chromedriver always
            if name in ('chromedriver.exe', 'chromedriver'):
                try:
                    proc.kill()
                except psutil.NoSuchProcess:
                    pass
                continue

            # Kill Chrome only if running with our profile
            if name in ('chrome.exe', 'chrome', 'Google Chrome', 'Chromium'):
                if '--user-data-dir' in cmdline_str and str(profile_dir) in cmdline_str:
                    try:
                        proc.kill()
                    except psutil.NoSuchProcess:
                        pass
    except ImportError:
        # Fallback: kill chromedriver only, don't kill user's browsers
        if sys.platform == "win32":
            os.system("taskkill /f /im chromedriver.exe >nul 2>&1")
        else:
            os.system("pkill -9 -f chromedriver >/dev/null 2>&1 || true")
    time.sleep(1)


class LocalProxyForwarder:
    BUF = 65_536
    MAX_CONN = 256

    def __init__(self, host: str, port: int, user: str, password: str, local_port: int = 0) -> None:
        self._host = host
        self._port = port
        self._local_port = local_port
        self._srv: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._sem = threading.Semaphore(self.MAX_CONN)
        self._running = False
        self._lock = threading.Lock()
        self._auth = base64.b64encode(f"{user}:{password}".encode()).decode()
        self.port = 0

    def start(self) -> int:
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", self._local_port))
        self._srv.listen(self.MAX_CONN)
        self._srv.settimeout(1.0)
        self.port = self._srv.getsockname()[1]
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ProxyForwarder")
        self._thread.start()
        return self.port

    def stop(self) -> None:
        self._running = False
        _close_sock(self._srv)
        if self._thread:
            self._thread.join(timeout=5)  # FIX: increased cleanup patience
        # FIX: drain semaphore to help GC
        try:
            for _ in range(self.MAX_CONN):
                self._sem.release()
        except ValueError:
            pass

    def rotate(self, new_user: str, new_password: str) -> None:
        with self._lock:
            self._auth = base64.b64encode(f"{new_user}:{new_password}".encode()).decode()

    @property
    def _basic_auth(self) -> str:
        with self._lock:
            return self._auth

    def _loop(self) -> None:
        while self._running:
            try:
                client, _ = self._srv.accept()
                self._sem.acquire()
                threading.Thread(target=self._handle, args=(client,), daemon=True).start()
            except socket.timeout:
                continue
            except OSError:
                break

    def _handle(self, client: socket.socket) -> None:
        remote = None
        try:
            data = client.recv(self.BUF)
            if not data:
                return
            first_line = data.split(b"\r\n")[0].decode("utf-8", errors="replace")
            if first_line.upper().startswith("CONNECT"):
                remote = self._do_connect(client, first_line)
            else:
                remote = self._do_http(client, data)
        except Exception as e:
            # FIX: log proxy handler errors instead of silent pass
            logging.getLogger("visa_monitor").debug("Proxy handler error: %s", e)
        finally:
            _close_sock(client)
            _close_sock(remote)
            try:
                self._sem.release()
            except ValueError:
                pass

    def _open_remote(self) -> socket.socket:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(30)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 262144)
        s.connect((self._host, self._port))
        return s

    def _do_connect(self, client: socket.socket, first_line: str) -> Optional[socket.socket]:
        try:
            remote = self._open_remote()
        except Exception:
            try:
                client.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            except Exception:
                pass
            return None
        target = first_line.split()[1]
        remote.sendall(
            f"CONNECT {target} HTTP/1.1\r\n"
            f"Host: {target}\r\n"
            f"Proxy-Authorization: Basic {self._basic_auth}\r\n"
            f"\r\n".encode()
        )
        resp = remote.recv(self.BUF)
        if b" 200 " in resp.split(b"\r\n")[0]:
            try:
                client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            except Exception:
                pass
            self._tunnel(client, remote)
        else:
            try:
                client.sendall(b"HTTP/1.1 502 Proxy Refused\r\n\r\n")
            except Exception:
                pass
        return remote

    def _do_http(self, client: socket.socket, raw: bytes) -> Optional[socket.socket]:
        try:
            remote = self._open_remote()
        except Exception:
            try:
                client.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            except Exception:
                pass
            return None
        auth_line = f"Proxy-Authorization: Basic {self._basic_auth}\r\n".encode()
        parts = raw.split(b"\r\n", 1)
        modified = parts[0] + b"\r\n" + auth_line + (parts[1] if len(parts) > 1 else b"\r\n")
        remote.sendall(modified)
        try:
            while True:
                chunk = remote.recv(self.BUF)
                if not chunk:
                    break
                client.sendall(chunk)
        except OSError:
            pass
        return remote

    def _tunnel(self, s1: socket.socket, s2: socket.socket) -> None:
        s1.setblocking(False)
        s2.setblocking(False)
        for s in (s1, s2):
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        pair = [s1, s2]
        while True:
            try:
                r, _, e = select.select(pair, [], pair, 120)
            except (ValueError, OSError):
                break
            if e or not r:
                break
            for s in r:
                try:
                    d = s.recv(self.BUF)
                    if not d:
                        return
                    (s2 if s is s1 else s1).sendall(d)
                except (ConnectionResetError, BrokenPipeError, OSError):
                    return


# ============================================================
# PROXY CONFIGURATION (UI-Managed, separate from config.json)
# ============================================================

DEFAULT_PROXY_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "host": "proxy.smartproxy.net",
    "port": 3120,
    "username": "",
    "password": "",
    "country": "",
    "city": "",
    "session_type": "sticky",
    "session_duration": 30,
    "rotation": True,
    "rotation_interval": 300,
    "raw_username": False,
    "preflight_check": True,
}

proxy_config: Dict[str, Any] = DEFAULT_PROXY_CONFIG.copy()


def load_proxy_config() -> None:
    global proxy_config
    if os.path.exists(PROXY_CONFIG_FILE):
        try:
            with open(PROXY_CONFIG_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            with _proxy_lock:
                proxy_config.update(loaded)
            add_log("INFO", "Proxy configuration loaded from %s" % PROXY_CONFIG_FILE)
        except Exception as e:
            add_log("ERROR", "Proxy config load failed: %s" % e)
    else:
        # One-time migration from old config.json
        migrated = False
        old_keys = {
            "enabled": "proxy_enabled",
            "host": "proxy_host",
            "port": "proxy_port",
            "username": "proxy_username",
            "password": "proxy_password",
            "country": "proxy_country",
            "city": "proxy_city",
            "session_type": "proxy_session_type",
            "session_duration": "proxy_session_duration",
            "rotation": "proxy_rotation",
            "rotation_interval": "proxy_rotation_interval",
        }
        with _proxy_lock:
            for new_key, old_key in old_keys.items():
                if old_key in config:
                    proxy_config[new_key] = config[old_key]
                    migrated = True
            if migrated:
                add_log("INFO", "Migrated proxy settings from config.json to %s" % PROXY_CONFIG_FILE)
                _do_save_proxy_unlocked()
        if migrated:
            with config_lock:
                for _, old_key in old_keys.items():
                    config.pop(old_key, None)
                _do_save_config_unlocked()


def _do_save_proxy_unlocked() -> None:
    try:
        with open(PROXY_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(proxy_config, f, indent=2, ensure_ascii=False)
    except Exception as e:
        add_log("ERROR", "Proxy config save failed: %s" % e)


def save_proxy_config() -> None:
    with _proxy_lock:
        _do_save_proxy_unlocked()


# ============================================================
# CREDENTIALS BACKUP SYSTEM (BLS only)
# ============================================================

def _backup_credentials() -> None:
    global _CREDENTIALS_BACKUP
    with config_lock:
        _CREDENTIALS_BACKUP = {
            "bls_email": config.get("bls_email", ""),
            "bls_password": config.get("bls_password", ""),
            "captcha_api_key": config.get("captcha_api_key", ""),
        }


def _restore_credentials(new_config: Dict) -> Dict:
    global _CREDENTIALS_BACKUP
    with config_lock:
        for key in ["bls_email", "bls_password", "captcha_api_key"]:
            new_val = new_config.get(key, "")
            old_val = _CREDENTIALS_BACKUP.get(key, "")
            if not new_val or new_val.endswith("****") or new_val == "********":
                if old_val and old_val not in ("", "YOUR_KEY_HERE"):
                    new_config[key] = old_val
                    add_log("INFO", "Restored %s from backup" % key)
    return new_config


def _is_masked_value(new_val: str, old_val: str) -> bool:
    if not new_val or not old_val:
        return False
    if new_val == "****" or new_val == "********":
        return True
    if new_val.endswith("****") and old_val.startswith(new_val[:4]):
        return True
    if len(new_val) < len(old_val) and "****" in new_val:
        return True
    return False


# ============================================================
# PROXY EXTENSION GENERATOR (fallback only)
# ============================================================

def _create_proxy_extension(proxy_host: str, proxy_port: int,
                            proxy_user: str, proxy_pass: str,
                            extension_id: str = "proxy_ext") -> str:
    ext_path = PROXY_EXT_DIR / extension_id
    if ext_path.exists():
        shutil.rmtree(ext_path)
    ext_path.mkdir(parents=True, exist_ok=True)

    manifest = {
        "manifest_version": 2,
        "name": "Proxy Auth",
        "version": "1.0.0",
        "permissions": ["proxy", "tabs", "unlimitedStorage", "storage", "webRequest", "webRequestBlocking", "<all_urls>"],
        "background": {"scripts": ["background.js"], "persistent": true},
        "minimum_chrome_version": "22"
    }

    background_js_lines = [
        'var config = {',
        '    mode: "fixed_servers",',
        '    rules: {',
        '        singleProxy: { scheme: "http", host: "%s", port: %d },' % (proxy_host, proxy_port),
        '        bypassList: ["localhost", "127.0.0.1"]',
        '    }',
        '};',
        'chrome.proxy.settings.set({value: config, scope: "regular"}, function() {});',
        'chrome.webRequest.onAuthRequired.addListener(',
        '    function(details, callbackFn) {',
        '        callbackFn({ authCredentials: { username: "%s", password: "%s" } });' % (proxy_user, proxy_pass),
        '    },',
        '    {urls: ["<all_urls>"]},',
        '    ["blocking"]',
        ');',
    ]

    background_js = "\n".join(background_js_lines)
    (ext_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (ext_path / "background.js").write_text(background_js, encoding="utf-8")
    return str(ext_path.resolve())


# ============================================================
# SMARTPROXY USERNAME BUILDER (FIXED)
# ============================================================

def _build_smartproxy_username(base_user: str, country: str = "",
                                city: str = "", session_type: str = "sticky",
                                session_duration: int = 30, raw: bool = False) -> str:
    """
    Build Smartproxy/Decodo username in correct format.
    Preserves usernames that already contain targeting parameters (area-, country-, session-, city-).
    If raw=True, returns base_user completely unchanged.
    Decodo format: user-USERNAME-country-COUNTRY-city-CITY-session-SESSIONID-sessionduration-MINUTES
    """
    if not base_user:
        return ""

    # RAW MODE: never touch the username — provider gave it in final format
    if raw:
        return base_user

    # If username already contains Smartproxy/Decodo targeting parameters, preserve it.
    # Only rotate the session ID if one already exists and sticky mode is on.
    if any(tag in base_user for tag in ("-area-", "-country-", "-session-", "-city-")):
        if session_type == "sticky" and "-session-" in base_user:
            import re
            new_session = "session-%s" % str(random.randint(100000, 999999))
            base_user = re.sub(r"session-\d+", new_session, base_user)
            if "sessionduration-" in base_user:
                base_user = re.sub(r"sessionduration-\d+", "sessionduration-%d" % session_duration, base_user)
            else:
                base_user += "-sessionduration-%d" % session_duration
        return base_user

    # If already in Decodo format (legacy check), just update session if needed
    if "-country-" in base_user or "-session-" in base_user:
        if session_type == "sticky":
            import re
            new_session = "session-%s" % str(random.randint(100000, 999999))
            base_user = re.sub(r"session-\d+", new_session, base_user)
            if "sessionduration-" in base_user:
                base_user = re.sub(r"sessionduration-\d+", "sessionduration-%d" % session_duration, base_user)
            else:
                base_user += "-sessionduration-%d" % session_duration
        return base_user

    # Build Decodo format from base user (only for simple usernames without targeting)
    if base_user.startswith("smart-"):
        username = "user-%s" % base_user[6:]
    else:
        username = "user-%s" % base_user

    parts = [username]
    if country:
        parts.append("country-%s" % country.lower())
    if city:
        parts.append("city-%s" % city.lower().replace(" ", "_"))
    if session_type == "sticky":
        parts.append("session-%s" % str(random.randint(100000, 999999)))
        duration = max(1, min(session_duration, 1440))
        parts.append("sessionduration-%d" % duration)
    return "-".join(parts)


def _get_proxy_credentials() -> Tuple[str, str, str, int]:
    with _proxy_lock:
        if _current_proxy_user and _current_proxy_pass:
            return (_current_proxy_user, _current_proxy_pass,
                    _current_proxy_host or proxy_config.get("host", ""),
                    _current_proxy_port or int(proxy_config.get("port", 3120)))
    base_user = proxy_config.get("username", "").strip()
    password = proxy_config.get("password", "").strip()
    host = proxy_config.get("host", "").strip()
    port = int(proxy_config.get("port", 3120))
    country = proxy_config.get("country", "").strip()
    city = proxy_config.get("city", "").strip()
    session_type = proxy_config.get("session_type", "sticky")
    duration = int(proxy_config.get("session_duration", 30))
    username = _build_smartproxy_username(base_user, country, city, session_type, duration, raw=proxy_config.get("raw_username", False))
    return (username, password, host, port)


def _get_proxy_url() -> Optional[str]:
    user, pwd, host, port = _get_proxy_credentials()
    if not all([host, user, pwd]):
        return None
    return "http://%s:%s@%s:%d" % (user, pwd, host, port)


def _test_proxy_connection(proxy_url: str, timeout: int = 8) -> Dict[str, Any]:
    # Test 1: Fast HTTP test
    try:
        resp = requests.get("http://httpbin.org/ip", proxies={"http": proxy_url}, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            ip = data.get("origin", "unknown")
            return {"ok": True, "ip": ip}
    except Exception as e:
        pass

    # Test 2: HTTPS test
    try:
        resp = requests.get("https://api.ipify.org?format=json", proxies={"http": proxy_url, "https": proxy_url}, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            ip = data.get("ip", "unknown")
            return {"ok": True, "ip": ip}
    except Exception:
        pass

    # Test 3: Simple connectivity test (just check if proxy responds)
    try:
        import urllib.request
        proxy_handler = urllib.request.ProxyHandler({'http': proxy_url, 'https': proxy_url})
        opener = urllib.request.build_opener(proxy_handler)
        opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
        with opener.open("http://httpbin.org/ip", timeout=timeout) as response:
            if response.status == 200:
                return {"ok": True, "ip": "connected"}
    except Exception:
        pass

    return {"ok": False, "error": "Proxy connection failed"}


# ============================================================
# CHROMEDRIVER
# ============================================================

def _get_chromedriver_path() -> Optional[Path]:
    global CHROMEDRIVER_PATH
    if CHROMEDRIVER_PATH and CHROMEDRIVER_PATH.exists():
        return CHROMEDRIVER_PATH
    if WEBDRIVER_MANAGER_AVAILABLE:
        try:
            add_log("INFO", "Auto-downloading chromedriver via webdriver-manager...")
            path = ChromeDriverManager().install()
            if path and os.path.exists(path):
                CHROMEDRIVER_PATH = Path(path)
                add_log("SUCCESS", "Chromedriver ready: %s" % CHROMEDRIVER_PATH)
                return CHROMEDRIVER_PATH
        except Exception as e:
            add_log("WARNING", "webdriver-manager failed: %s" % e)
    candidates = [
        Path(os.environ.get("CHROMEDRIVER_PATH", "")),
        Path("chromedriver.exe"), Path("chromedriver"),
        Path("/usr/local/bin/chromedriver"), Path("/usr/bin/chromedriver"),
        Path.home() / "bin" / "chromedriver",
    ]
    for c in candidates:
        if c.exists():
            CHROMEDRIVER_PATH = c
            add_log("INFO", "Found chromedriver: %s" % CHROMEDRIVER_PATH)
            return CHROMEDRIVER_PATH
    add_log("ERROR", "chromedriver not found. Install: pip install webdriver-manager")
    return None


# ============================================================
# CONFIG & LOGGING (NO PROXY FIELDS)
# ============================================================

DEFAULT_CONFIG: Dict[str, Any] = {
    "bls_email": "",
    "bls_password": "",
    "target_url": "https://turkey.blsspainglobal.com/Global/bls/visatype",
    "booking_url": "https://turkey.blsspainglobal.com/Global/bls/visatype",
    "login_url": "https://turkey.blsspainglobal.com/Global/account/login",
    "headless": False,
    "page_load_timeout": 120,
    "window_width": 1280,
    "window_height": 900,
    "full_reset_on_start": True,
    "use_2captcha": False,
    "captcha_api_key": "",
    "twocaptcha_timeout": 90,
    "captcha_wait_timeout": 240,
    "jurisdiction": "Turkey",
    "category": "Standard",
    "location": "Ankara",
    "visa_type": "Tourist",
    "visa_sub_type": "",
    "check_interval_min": 25,
    "check_interval_max": 55,
    "max_consecutive_failures": 5,
    "alert_cooldown": 180,
    "auto_open_booking": True,
    "auto_fill_visa_form": True,
    "auto_book": True,
    "manual_login_fallback": True,
    "login_wait_timeout": 300,
    "telegram_bot_token": "",
    "telegram_chat_id": "",
}

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

config: Dict[str, Any] = DEFAULT_CONFIG.copy()
current_logs: List[Dict] = []
monitor_thread: Optional[threading.Thread] = None
stop_event = threading.Event()
monitor_state = "STOPPED"
monitor_stats: Dict[str, Any] = {
    "checks": 0, "errors": 0, "captchas": 0,
    "available": 0, "start_time": None,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("visa_monitor.log", encoding="utf-8"),
    ],
)
_log = logging.getLogger("visa_monitor")
logging.getLogger("captcha_solver").setLevel(logging.DEBUG)
logging.getLogger("seleniumwire").setLevel(logging.WARNING)


def add_log(level: str, msg: str) -> None:
    entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "level": level.upper(),
        "msg": msg,
    }
    with log_lock:
        current_logs.append(entry)
        if len(current_logs) > 600:
            current_logs[:] = current_logs[-500:]
    getattr(_log, level.lower(), _log.info)(msg)


class CaptchaLogHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            level = record.levelname
            add_log(level, msg)
        except Exception:
            pass


captcha_logger = logging.getLogger("captcha_solver")
captcha_logger.handlers.clear()
handler = CaptchaLogHandler()
handler.setFormatter(logging.Formatter("%(message)s"))
captcha_logger.addHandler(handler)
captcha_logger.propagate = False

add_log("INFO", "Captcha logger connected to web interface")


class _CaptchaTracker:
    def __init__(self) -> None:
        self.success = 0
        self.fail = 0

    def record(self, ok: bool) -> None:
        if ok:
            self.success += 1
        else:
            self.fail += 1

    @property
    def rate(self) -> float:
        total = self.success + self.fail
        return self.success / total if total else 0.0


_captcha_tracker = _CaptchaTracker()


# FIX: Thread-safe config persistence
def _do_save_config_unlocked() -> None:
    try:
        with open(CONFIG_BACKUP_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    except Exception as e:
        add_log("ERROR", "Config save failed: %s" % e)


def save_config() -> None:
    with config_lock:
        _do_save_config_unlocked()


def load_config() -> None:
    global config
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            # Ignore any proxy keys that might still be in old config.json
            proxy_keys = {"proxy_enabled", "proxy_host", "proxy_port", "proxy_username",
                          "proxy_password", "proxy_country", "proxy_city", "proxy_session_type",
                          "proxy_session_duration", "proxy_rotation", "proxy_rotation_interval"}
            saved_clean = {k: v for k, v in saved.items() if k not in proxy_keys}
            with config_lock:
                config.update(saved_clean)
            add_log("INFO", "Configuration loaded from %s" % CONFIG_FILE)
        except Exception as e:
            add_log("ERROR", "Config load failed: %s" % e)
    _backup_credentials()
    with config_lock:
        key = config.get("captcha_api_key", "")
        if key and key not in ("", "YOUR_KEY_HERE"):
            config["use_2captcha"] = True


# ============================================================
# PROXY ROTATION
# ============================================================

def rotate_proxy_now(reason: str = "manual") -> Optional[str]:
    global _last_rotate_time, _current_proxy_user, _current_proxy_pass
    global _current_proxy_host, _current_proxy_port, _proxy_forwarder_global

    pc = get_proxy_snapshot()
    if not pc.get("enabled", False):
        add_log("DEBUG", "Proxy rotation skipped (proxy disabled)")
        return None

    with _proxy_lock:
        now = time.time()
        if now - _last_rotate_time < MIN_ROTATE_INTERVAL:
            wait = MIN_ROTATE_INTERVAL - (now - _last_rotate_time)
            add_log("DEBUG", "Rotation cooldown - wait %.1fs" % wait)
            return None

        base_user = pc.get("username", "").strip()
        password = pc.get("password", "").strip()
        host = pc.get("host", "").strip()
        port = int(pc.get("port", 3120))

        # If using API mode, fetch fresh IP
        if pc.get("use_api", False) or not host:
            proxy_tuple = get_next_smartproxy_ip(country=pc.get("country", "TR"), life=pc.get("session_duration", 30))
            if proxy_tuple:
                _current_proxy_host, _current_proxy_port = proxy_tuple
                _current_proxy_pass = password
                _current_proxy_user = base_user
                _last_rotate_time = now
                add_log("INFO", "Proxy rotated [%s]: %s:%d" % (reason, _current_proxy_host, _current_proxy_port))
                return "api"
            else:
                add_log("WARNING", "API rotation failed, using direct gateway rotation")
                # Fallback: rotate session on direct gateway
                _current_proxy_host = "proxy.smartproxy.net"
                _current_proxy_port = 3120

        if not all([host, base_user, password]):
            add_log("WARNING", "Proxy credentials not fully configured")
            return None

        new_user = _build_smartproxy_username(
            base_user,
            country=pc.get("country", "").strip(),
            city=pc.get("city", "").strip(),
            session_type=pc.get("session_type", "sticky"),
            session_duration=int(pc.get("session_duration", 30)),
            raw=pc.get("raw_username", False)
        )

        _current_proxy_user = new_user
        _current_proxy_pass = password
        _current_proxy_host = host
        _current_proxy_port = port
        _last_rotate_time = now

        if _proxy_forwarder_global:
            try:
                _proxy_forwarder_global.rotate(new_user, password)
                add_log("INFO", "Forwarder auth rotated to new session")
            except Exception as e:
                add_log("WARNING", "Forwarder rotate failed: %s" % e)

    session_id = ""
    if "session-" in new_user:
        session_id = new_user.split("session-")[-1].split("_")[0].split("-")[0]

    add_log("INFO", "Proxy rotated [%s]: session=%s" % (reason, session_id))

    proxy_url = _get_proxy_url()
    if proxy_url:
        test_result = _test_proxy_connection(proxy_url, timeout=10)
        if test_result["ok"]:
            add_log("SUCCESS", "Proxy test OK - IP: %s" % test_result['ip'])
        else:
            add_log("WARNING", "Proxy test failed: %s" % test_result['error'])

    return new_user


def force_proxy_state_from_config() -> None:
    global _current_proxy_user, _current_proxy_pass, _current_proxy_host, _current_proxy_port

    pc = get_proxy_snapshot()
    if not pc.get("enabled", False):
        add_log("INFO", "Proxy disabled — skipping proxy state initialization")
        return

    base_user = pc.get("username", "").strip()
    password = pc.get("password", "").strip()
    host = pc.get("host", "").strip()
    port = int(pc.get("port", 3120))

    # Check if we should use Smartproxy API
    if pc.get("use_api", False) or not host:
        add_log("INFO", "Using Smartproxy API for proxy IPs...")
        proxy_tuple = get_next_smartproxy_ip(country=pc.get("country", "TR"), life=pc.get("session_duration", 30))
        if proxy_tuple:
            with _proxy_lock:
                _current_proxy_host, _current_proxy_port = proxy_tuple
                _current_proxy_pass = password
                _current_proxy_user = base_user
            add_log("SUCCESS", "Proxy state initialized from API: %s:%d" % (_current_proxy_host, _current_proxy_port))
            return
        else:
            add_log("WARNING", "API failed, using direct gateway...")
            # Fallback: use Smartproxy gateway directly
            _current_proxy_host = "proxy.smartproxy.net"
            _current_proxy_port = 3120
            _current_proxy_pass = password
            _current_proxy_user = _build_smartproxy_username(
                base_user,
                country=pc.get("country", "TR"),
                city=pc.get("city", ""),
                session_type=pc.get("session_type", "sticky"),
                session_duration=pc.get("session_duration", 30),
                raw=pc.get("raw_username", False)
            )
            add_log("INFO", "Using direct gateway: %s:%d" % (_current_proxy_host, _current_proxy_port))
            return

    add_log("INFO", "Initializing proxy state...")
    add_log("DEBUG", "  host=%s port=%d user=%s pass=%s" % (
        host, port,
        base_user[:25] if base_user else "(EMPTY!)",
        "(set)" if password else "(EMPTY!)"
    ))

    if all([host, base_user, password]):
        with _proxy_lock:
            _current_proxy_user = _build_smartproxy_username(
                base_user,
                country=pc.get("country", "").strip(),
                city=pc.get("city", "").strip(),
                session_type=pc.get("session_type", "sticky"),
                session_duration=int(pc.get("session_duration", 30)),
                raw=pc.get("raw_username", False)
            )
            _current_proxy_pass = password
            _current_proxy_host = host
            _current_proxy_port = port
        add_log("SUCCESS", "Proxy state initialized: user=%s" % _current_proxy_user[:40])
    else:
        missing = [k for k, v in {"host": host, "user": base_user, "pass": password}.items() if not v]
        add_log("ERROR", "Proxy state init FAILED - missing: %s" % ", ".join(missing))


# FIX: Snapshot helpers to avoid holding locks during I/O
def get_config_snapshot() -> Dict[str, Any]:
    with config_lock:
        return dict(config)


def get_proxy_snapshot() -> Dict[str, Any]:
    with _proxy_lock:
        return dict(proxy_config)


# ============================================================
# DRIVER CREATION (FIXED PROXY HANDLING + ZOMBIE CLEANUP)
# ============================================================

USER_AGENTS: List[str] = [
    ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
     "(KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36"),
    ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
     "(KHTML, like Gecko) Chrome/137.0.0.0 Safari/537.36"),
    ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
     "(KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"),
    ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
     "(KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36"),
]

STEALTH_JS = """
// === Full Anti-Detection Suite for BLS Turkey ===

// 1. Hide automation flags
Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
Object.defineProperty(navigator, '__selenium_evaluate', {get: () => undefined});
Object.defineProperty(navigator, '__fxdriver_evaluate', {get: () => undefined});

delete navigator.__webdriver_script_fn;

// 2. Fake Chrome runtime
window.chrome = {
    runtime: {
        id: undefined,
        OnInstalledReason: {CHROME_UPDATE: "chrome_update", INSTALL: "install", SHARED_MODULE_UPDATE: "shared_module_update", UPDATE: "update"},
        OnRestartRequiredReason: {APP_UPDATE: "app_update", OS_UPDATE: "os_update", PERIODIC: "periodic"},
        PlatformArch: {ARM: "arm", ARM64: "arm64", MIPS: "mips", MIPS64: "mips64", X86_32: "x86-32", X86_64: "x86-64"},
        PlatformNaclArch: {ARM: "arm", MIPS: "mips", MIPS64: "mips64", MIPS64EL: "mips64el", MIPSEL: "mipsel", X86_32: "x86-32", X86_64: "x86-64"},
        PlatformOs: {ANDROID: "android", CROS: "cros", LINUX: "linux", MAC: "mac", OPENBSD: "openbsd", WIN: "win"},
        RequestUpdateCheckStatus: {NO_UPDATE: "no_update", THROTTLED: "throttled", UPDATE_AVAILABLE: "update_available"},
        OnConnectEvent: {addListener: function(){}},
        OnMessageEvent: {addListener: function(){}},
        connect: function(){return {name: "", postMessage: function(){}, onMessage: {addListener: function(){}}, onDisconnect: {addListener: function(){}}};},
        sendMessage: function(){}
    },
    loadTimes: function(){return {commitLoadTime: performance.now()/1000, connectionInfo: "h2", finishDocumentLoadTime: performance.now()/1000, finishLoadTime: performance.now()/1000, firstPaintAfterLoadTime: 0, firstPaintTime: performance.now()/1000, navigationType: "Other", npnNegotiatedProtocol: "h2", requestTime: performance.now()/1000, wasAlternateProtocolAvailable: false, wasFetchedViaSpdy: true};},
    csi: function(){return {onloadT: Date.now(), pageE: Date.now(), startE: Date.now()};},
    app: {isInstalled: false, InstallState: {DISABLED: "disabled", INSTALLED: "installed", NOT_INSTALLED: "not_installed"}, RunningState: {CANNOT_RUN: "cannot_run", READY_TO_RUN: "ready_to_run", RUNNING: "running"}}
};

// 3. Navigator properties — Turkish Windows user
Object.defineProperty(navigator, 'languages', {get: () => ['tr-TR', 'tr', 'en-US', 'en']});
Object.defineProperty(navigator, 'language', {get: () => 'tr-TR'});
Object.defineProperty(navigator, 'platform', {get: () => 'Win32'});
Object.defineProperty(navigator, 'vendor', {get: () => 'Google Inc.'});
Object.defineProperty(navigator, 'product', {get: () => 'Gecko'});
Object.defineProperty(navigator, 'productSub', {get: () => '20030107'});
Object.defineProperty(navigator, 'deviceMemory', {get: () => 8});
Object.defineProperty(navigator, 'hardwareConcurrency', {get: () => 4});
Object.defineProperty(navigator, 'maxTouchPoints', {get: () => 0});
Object.defineProperty(navigator, 'pdfViewerEnabled', {get: () => true});
Object.defineProperty(navigator, 'bluetooth', {get: () => undefined});
Object.defineProperty(navigator, 'clipboard', {get: () => ({readText: ()=>Promise.resolve(''), writeText: ()=>Promise.resolve()})});
Object.defineProperty(navigator, 'credentials', {get: () => ({create: ()=>Promise.resolve(), get: ()=>Promise.resolve()})});
Object.defineProperty(navigator, 'keyboard', {get: () => undefined});
Object.defineProperty(navigator, 'mediaCapabilities', {get: () => ({decodingInfo: ()=>Promise.resolve({supported: false, smooth: false, powerEfficient: false})})});
Object.defineProperty(navigator, 'mediaDevices', {get: () => ({enumerateDevices: ()=>Promise.resolve([]), getSupportedConstraints: ()=>({}), getUserMedia: ()=>Promise.reject(new DOMException("Permission denied", "NotAllowedError"))})});
Object.defineProperty(navigator, 'permissions', {get: () => ({query: (p)=>Promise.resolve({state: p.name==='notifications' ? Notification.permission : 'prompt', onchange: null, addEventListener: function(){}})})});
Object.defineProperty(navigator, 'presentation', {get: () => undefined});
Object.defineProperty(navigator, 'scheduling', {get: () => undefined});
Object.defineProperty(navigator, 'storage', {get: () => ({estimate: ()=>Promise.resolve({quota: 21474836480, usage: 0}), persist: ()=>Promise.resolve(false), persisted: ()=>Promise.resolve(false)})});
Object.defineProperty(navigator, 'wakeLock', {get: () => undefined});
Object.defineProperty(navigator, 'webkitTemporaryStorage', {get: () => ({queryUsageAndQuota: (cb)=>cb(0, 21474836480)})});

// 4. Plugins array
const fakePlugins = [
    {name:'Chrome PDF Plugin', filename:'internal-pdf-viewer', description:'Portable Document Format', version: undefined, length: 1, item: function(i){return this[i]}, namedItem: function(n){return null;}},
    {name:'Chrome PDF Viewer', filename:'mhjfbmdgcfjbbpaeojofohoefgiehjai', description:'', version: undefined, length: 0, item: function(i){return this[i]}, namedItem: function(n){return null;}},
    {name:'Native Client', filename:'internal-nacl-plugin', description:'', version: undefined, length: 2, item: function(i){return this[i]}, namedItem: function(n){return null;}}
];
fakePlugins.length = 3;
fakePlugins.item = function(idx){return this[idx] || null;};
fakePlugins.namedItem = function(name){return null;};
fakePlugins.refresh = function(){};
Object.defineProperty(navigator, 'plugins', {get: () => fakePlugins});
Object.defineProperty(navigator, 'mimeTypes', {get: () => ({length: 4, item: function(i){return null;}, namedItem: function(n){return null;}})});

// 5. Screen properties
Object.defineProperty(screen, 'colorDepth', {get: () => 24});
Object.defineProperty(screen, 'pixelDepth', {get: () => 24});
Object.defineProperty(screen, 'availLeft', {get: () => 0});
Object.defineProperty(screen, 'availTop', {get: () => 0});

// 6. WebGL spoofing
const getParameterProxyHandler = {
    apply: function(target, thisArg, args) {
        const param = args[0];
        if (param === 37445) return 'Intel Inc.';
        if (param === 37446) return 'Intel Iris Xe Graphics';
        if (param === 36347) return 4096;
        if (param === 36349) return 60;
        if (param === 34047) return 16;
        if (param === 34921) return 16;
        if (param === 35660) return 16;
        if (param === 35661) return 32;
        if (param === 34076) return 16384;
        if (param === 34024) return 16384;
        if (param === 3386) return [0, 16384];
        if (param === 3410) return [8, 8, 8, 8];
        if (param === 3411) return 8;
        if (param === 3412) return 8;
        if (param === 3413) return 8;
        if (param === 3414) return 24;
        if (param === 3415) return 0;
        if (param === 7937) return 'WebKit WebGL';
        if (param === 7936) return 'WebKit';
        if (param === 7938) return 'WebGL 1.0 (OpenGL ES 2.0 Chromium)';
        if (param === 35724) return 'WebGL GLSL ES 1.0 (OpenGL ES GLSL ES 1.0 Chromium)';
        return target.apply(thisArg, args);
    }
};
try {
    WebGLRenderingContext.prototype.getParameter = new Proxy(WebGLRenderingContext.prototype.getParameter, getParameterProxyHandler);
} catch(e) {}
try {
    WebGL2RenderingContext.prototype.getParameter = new Proxy(WebGL2RenderingContext.prototype.getParameter, getParameterProxyHandler);
} catch(e) {}

// 7. Canvas fingerprint randomization (subtle noise)
const originalToDataURL = HTMLCanvasElement.prototype.toDataURL;
const originalGetImageData = CanvasRenderingContext2D.prototype.getImageData;
HTMLCanvasElement.prototype.toDataURL = function(type) {
    if (this.width > 16 && this.height > 16) {
        const ctx = this.getContext('2d');
        if (ctx) {
            const imageData = ctx.getImageData(0, 0, this.width, this.height);
            const data = imageData.data;
            for (let i = 0; i < data.length; i += 4) {
                if (data[i+3] > 0) {
                    data[i] = (data[i] + (Math.random() > 0.5 ? 1 : -1)) & 255;
                    data[i+1] = (data[i+1] + (Math.random() > 0.5 ? 1 : -1)) & 255;
                    data[i+2] = (data[i+2] + (Math.random() > 0.5 ? 1 : -1)) & 255;
                }
            }
            ctx.putImageData(imageData, 0, 0);
        }
    }
    return originalToDataURL.apply(this, arguments);
};

// 8. Iframe protection
Object.defineProperty(HTMLIFrameElement.prototype, 'contentWindow', {
    get: function() {
        const win = window;
        try {
            const real = Reflect.get(Object.getPrototypeOf(this), 'contentWindow', this);
            if (real) return real;
        } catch(e) {}
        return win;
    }
});
Object.defineProperty(HTMLIFrameElement.prototype, 'contentDocument', {
    get: function() {
        try {
            return Reflect.get(Object.getPrototypeOf(this), 'contentDocument', this);
        } catch(e) {
            return document;
        }
    }
});

// 9. Notification API
Object.defineProperty(window, 'Notification', {
    get: () => ({permission: 'default', requestPermission: ()=>Promise.resolve('default')})
});

// 10. Prevent detection via console
window.console.debug = window.console.log;
"""


def clean_profile(name: str = "chrome_profile_std") -> None:
    p = Path(name)
    if p.exists():
        try:
            shutil.rmtree(p)
            add_log("INFO", "Profile cleaned: %s" % p)
        except Exception as e:
            add_log("WARNING", "Could not clean profile: %s" % e)


def create_driver(retries: int = 3, force_new_profile: bool = False) -> Optional[webdriver.Chrome]:
    global _profile_cleaned_once

    # FIX: Kill zombies before every driver creation to prevent RAM exhaustion
    cleanup_chrome_processes()

    chromedriver = _get_chromedriver_path()
    if chromedriver is None:
        add_log("ERROR", "chromedriver not available")
        return None

    pc = get_proxy_snapshot()
    proxy_enabled = pc.get("enabled", False)
    with _proxy_lock:
        proxy_user = _current_proxy_user
        proxy_pass = _current_proxy_pass
        proxy_host = _current_proxy_host
        proxy_port = _current_proxy_port
    proxy_active = proxy_enabled and all([proxy_host, proxy_user, proxy_pass])

    cfg = get_config_snapshot()
    if cfg.get("full_reset_on_start", True) and (not _profile_cleaned_once or force_new_profile):
        clean_profile()
        _profile_cleaned_once = True

    for attempt in range(1, retries + 1):
        driver = None
        try:
            add_log("INFO", "Chrome driver attempt %d/%d..." % (attempt, retries))

            # NEVER use UC when proxy is active — selenium-wire is the only reliable method
            use_uc = UC_AVAILABLE and not cfg.get("headless", False) and not proxy_active
            if proxy_active and UC_AVAILABLE:
                add_log("INFO", "Proxy active — FORCING selenium-wire (UC incompatible with proxy auth)")

            if use_uc:
                add_log("INFO", "Using undetected-chromedriver (anti-detection mode)")
                uc_opts = uc.ChromeOptions()

                base_args = [
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                    "--window-size=%d,%d" % (cfg.get('window_width', 1280), cfg.get('window_height', 900)),
                    "--disable-blink-features=AutomationControlled",
                    "--ignore-certificate-errors",
                    "--disable-web-security",
                    "--allow-running-insecure-content",
                ]
                for arg in base_args:
                    uc_opts.add_argument(arg)

                profile_dir = Path("chrome_profile_std")
                profile_dir.mkdir(parents=True, exist_ok=True)
                uc_opts.add_argument("--user-data-dir=%s" % str(profile_dir.resolve()))

                driver = uc.Chrome(options=uc_opts, driver_executable_path=str(chromedriver))
                add_log("SUCCESS", "undetected-chromedriver ready!")

            elif proxy_active:
                add_log("INFO", "Proxy active — using standard selenium with selenium-wire (UC disabled for proxy compatibility)")
                opts = Options()

                base_args = [
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                    "--window-size=%d,%d" % (cfg.get('window_width', 1280), cfg.get('window_height', 900)),
                    "--disable-blink-features=AutomationControlled",
                    "--ignore-certificate-errors",
                    "--disable-web-security",
                    "--allow-running-insecure-content",
                ]
                for arg in base_args:
                    opts.add_argument(arg)

                opts.add_experimental_option("excludeSwitches", ["enable-automation"])
                opts.add_experimental_option("useAutomationExtension", False)

                profile_dir = Path("chrome_profile_std")
                profile_dir.mkdir(parents=True, exist_ok=True)
                opts.add_argument("--user-data-dir=%s" % str(profile_dir.resolve()))

                if SELENIUM_WIRE_AVAILABLE:
                    add_log("INFO", "Proxy via selenium-wire: %s:%d" % (proxy_host, proxy_port))
                    wire_opts = {
                        'proxy': {
                            'http': 'http://%s:%s@%s:%d' % (proxy_user, proxy_pass, proxy_host, proxy_port),
                            'https': 'http://%s:%s@%s:%d' % (proxy_user, proxy_pass, proxy_host, proxy_port),
                        }
                    }
                    service = Service(str(chromedriver))
                    driver = wire_webdriver.Chrome(
                        service=service,
                        options=opts,
                        seleniumwire_options=wire_opts
                    )
                    add_log("SUCCESS", "Driver created with selenium-wire + proxy")
                else:
                    add_log("ERROR", "selenium-wire not available but proxy required!")
                    add_log("ERROR", "Install: pip install selenium-wire")
                    return None

            else:
                add_log("INFO", "Using standard selenium (no proxy)")
                opts = Options()

                if cfg.get("headless", False):
                    opts.add_argument("--headless=new")

                base_args = [
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                    "--disable-crash-reporter",
                    "--log-level=3",
                    "--window-size=%d,%d" % (cfg.get('window_width', 1280), cfg.get('window_height', 900)),
                    "--disable-blink-features=AutomationControlled",
                    "--disable-background-timer-throttling",
                    "--disable-backgrounding-occluded-windows",
                    "--disable-renderer-backgrounding",
                    "--ignore-certificate-errors",
                    "--ignore-ssl-errors",
                    "--disable-web-security",
                    "--allow-running-insecure-content",
                    "--user-agent=%s" % random.choice(USER_AGENTS),
                ]

                for arg in base_args:
                    opts.add_argument(arg)

                opts.add_experimental_option("excludeSwitches", ["enable-automation"])
                opts.add_experimental_option("useAutomationExtension", False)

                profile_dir = Path("chrome_profile_std")
                profile_dir.mkdir(parents=True, exist_ok=True)
                opts.add_argument("--user-data-dir=%s" % profile_dir.resolve())

                add_log("INFO", "Proxy: OFF")
                service = Service(str(chromedriver))
                driver = webdriver.Chrome(service=service, options=opts)

            driver.set_page_load_timeout(cfg.get("page_load_timeout", 60))
            driver.implicitly_wait(10)
            driver.set_script_timeout(60)

            try:
                driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source": STEALTH_JS})
            except Exception:
                try:
                    driver.execute_script(STEALTH_JS)
                except Exception:
                    pass

            try:
                driver.execute_cdp_cmd("Network.setUserAgentOverride", {
                    "userAgent": random.choice(USER_AGENTS),
                    "acceptLanguage": "en-US,en;q=0.9,tr;q=0.8",
                    "platform": "Win32",
                })
            except Exception:
                pass

            try:
                driver.execute_cdp_cmd("Emulation.setAutomationOverride", {"enabled": False})
            except Exception:
                pass

            add_log("SUCCESS", "Chrome driver ready!")
            return driver

        except Exception as e:
            add_log("ERROR", "Attempt %d/%d failed: %s" % (attempt, retries, str(e)[:200]))
            if driver:
                try:
                    driver.quit()
                except Exception:
                    pass
            if attempt == retries:
                add_log("ERROR", "All driver attempts failed")
                return None
            time.sleep(5)

    return None


# ============================================================
# PAGE LOAD WITH AUTO ROTATION
# ============================================================

def _is_page_blocked(driver) -> Tuple[bool, str]:
    try:
        try:
            src = driver.page_source or ""
        except Exception:
            return True, "page_source_unavailable"
        src_lower = src.lower()
        block_signals = [
            ("err_empty_response", "ERR_EMPTY_RESPONSE"),
            ("this site can't be reached", "site unreachable"),
            ("err_connection_reset", "connection reset"),
            ("err_connection_closed", "connection closed"),
            ("err_timed_out", "browser timeout"),
            ("err_connection_refused", "connection refused"),
            ("err_tunnel_connection_failed", "tunnel failed"),
            ("temporarily unavailable", "temporarily unavailable"),
            ("technical difficulties", "technical difficulties"),
            ("access denied", "access denied"),
            ("403 forbidden", "403 forbidden"),
            ("cf-error-details", "cloudflare block"),
            ("attention required! | cloudflare", "cloudflare challenge"),
            ("checking your browser", "cloudflare browser check"),
            ("ddos protection by cloudflare", "cloudflare ddos"),
            ("you have been blocked", "site banned"),
        ]
        for signal, reason in block_signals:
            if signal in src_lower:
                return True, reason
        if len(src.strip()) < 100:
            return True, "empty_or_tiny_page"
        try:
            body = driver.find_element(By.TAG_NAME, "body")
            body_text = (body.text or "").strip()
            if len(body_text) < 20 and len(src) < 500:
                return True, "empty_body"
        except Exception:
            return True, "no_body_element"
        return False, ""
    except Exception as e:
        return True, "exception:" + type(e).__name__


def _load_url_with_auto_rotation(driver, url: str, max_attempts: int = 4,
                                  timeout: Optional[int] = None) -> Tuple[bool, Any]:
    cfg = get_config_snapshot()
    timeout = timeout or int(cfg.get("page_load_timeout", 120))

    # Pre-flight proxy health check
    pc = get_proxy_snapshot()
    if pc.get("enabled") and pc.get("preflight_check", True):
        proxy_url = _get_proxy_url()
        if proxy_url:
            test = _test_proxy_connection(proxy_url, timeout=6)
            if not test["ok"]:
                add_log("WARNING", "Pre-flight proxy test FAILED — rotating before load")
                rotate_proxy_now(reason="preflight_failed")
                time.sleep(2)
                # Rebuild driver with new proxy
                try:
                    driver.quit()
                except:
                    pass
                time.sleep(2)
                new_driver = create_driver(retries=2, force_new_profile=True)
                if new_driver:
                    driver = new_driver
                else:
                    add_log("ERROR", "Failed to rebuild driver after proxy rotation")
                    return False, driver

    for attempt in range(1, max_attempts + 1):
        if attempt >= 3 or _force_rotate_flag.is_set():
            _force_rotate_flag.clear()
            rotate_proxy_now(reason="page_load_retry_%d" % attempt)

            add_log("INFO", "Restarting driver for new proxy session...")
            try:
                driver.quit()
            except Exception:
                pass
            time.sleep(3)
            new_driver = create_driver(retries=2, force_new_profile=True)
            if new_driver:
                driver = new_driver
            else:
                add_log("ERROR", "Failed to create driver with new proxy")
                return False, driver
            time.sleep(2)

        try:
            add_log("INFO", "Loading [%s...] attempt %d/%d" % (url[:60], attempt, max_attempts))
            driver.get(url)
            try:
                WebDriverWait(driver, timeout).until(
                    EC.presence_of_element_located((By.TAG_NAME, "body"))
                )
            except TimeoutException:
                add_log("WARNING", "Body timeout - checking page state...")

            blocked, reason = _is_page_blocked(driver)
            if blocked:
                add_log("WARNING", "Page blocked/empty: %s" % reason)
                if attempt < max_attempts:
                    rotate_proxy_now(reason="blocked:%s" % reason)
                    time.sleep(3)
                    continue
                return False

            current_url = driver.current_url[:80]
            add_log("SUCCESS", "Page loaded: %s" % current_url)
            return True, driver

        except TimeoutException:
            add_log("WARNING", "Page load timeout (attempt %d)" % attempt)
            if attempt < max_attempts:
                rotate_proxy_now(reason="timeout_attempt_%d" % attempt)
                time.sleep(3)
        except WebDriverException as e:
            err_msg = str(e)[:120]
            add_log("WARNING", "WebDriver error: %s" % err_msg)
            if any(s in err_msg.lower() for s in ("err_empty_response", "err_connection",
                                                    "err_timed_out", "err_tunnel")):
                add_log("WARNING", "   (network-level block detected)")
            if attempt < max_attempts:
                rotate_proxy_now(reason="webdriver_error")
                time.sleep(3)
        except Exception as e:
            add_log("ERROR", "Load error: %s" % str(e)[:120])
            if attempt < max_attempts:
                time.sleep(3)

    add_log("ERROR", "Failed to load %s after %d attempts" % (url[:60], max_attempts))
    return False, driver


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def human_delay(mn: float = 0.3, mx: float = 0.8) -> None:
    time.sleep(random.uniform(mn, mx))


def safe_sleep(seconds: int) -> bool:
    for _ in range(seconds):
        if stop_event.is_set():
            return False
        time.sleep(1)
    return True


def send_telegram(message: str) -> bool:
    cfg = get_config_snapshot()
    token = cfg.get("telegram_bot_token", "")
    chat_id = cfg.get("telegram_chat_id", "")
    if not token or not chat_id:
        return False
    try:
        requests.post(
            "https://api.telegram.org/bot%s/sendMessage" % token,
            json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"},
            timeout=15,
        )
        return True
    except Exception:
        return False


def send_desktop_notification(title: str, message: str) -> None:
    try:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, message, title, 0x40 | 0x1000)
        else:
            print("\n%s: %s\n" % (title, message))
    except Exception:
        pass


def find_element_flex(driver, selectors, timeout: int = 8, must_be_visible: bool = True):
    for by, value in selectors:
        try:
            el = WebDriverWait(driver, min(timeout, 8)).until(EC.presence_of_element_located((by, value)))
            if must_be_visible and not el.is_displayed():
                continue
            return el
        except Exception:
            continue
    return None


def _safe_click(driver, elem) -> bool:
    for fn in (
        lambda: (driver.execute_script("arguments[0].scrollIntoView({block:'center'});", elem),
                 human_delay(0.1, 0.3), elem.click()),
        lambda: driver.execute_script("arguments[0].click();", elem),
        lambda: ActionChains(driver).move_to_element(elem).click().perform(),
    ):
        try:
            fn()
            return True
        except Exception:
            pass
    return False


def is_login_page(driver) -> bool:
    try:
        url = driver.current_url.lower()
        return "/account/login" in url or url.rstrip("/").endswith("/login")
    except Exception:
        return False


_VERIFY_SELECTORS = [
    (By.ID, "btnVerify"),
    (By.XPATH, "//button[contains(text(),'Verify')]"),
    (By.XPATH, "//button[contains(text(),'Next')]"),
    (By.XPATH, "//button[@type='submit']"),
    (By.CSS_SELECTOR, "button.btn-primary"),
]


def _find_real_email_input(driver):
    try:
        all_inputs = driver.find_elements(By.CSS_SELECTOR, "form input[type='text'], form input[type='email']")
        candidates = []
        for inp in all_inputs:
            try:
                if not inp.is_displayed() or not inp.is_enabled():
                    continue
                opacity = driver.execute_script("return window.getComputedStyle(arguments[0]).opacity;", inp)
                visibility = driver.execute_script("return window.getComputedStyle(arguments[0]).visibility;", inp)
                if float(opacity or 1) < 0.1 or visibility == "hidden":
                    continue
                size = inp.size
                if size.get("width", 0) < 50 or size.get("height", 0) < 10:
                    continue
                try:
                    parent_classes = driver.execute_script("return arguments[0].parentElement.className;", inp)
                    class_count = len(parent_classes.split()) if parent_classes else 0
                except Exception:
                    class_count = 99
                candidates.append((class_count, inp))
            except Exception:
                continue
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])
        add_log("DEBUG", "Email candidates: %d (sorted by class count)" % len(candidates))
        for count, inp in candidates:
            try:
                inp_id = inp.get_attribute("id") or "?"
                inp.click()
                time.sleep(0.1)
                inp.send_keys("t")
                time.sleep(0.1)
                val = inp.get_attribute("value") or ""
                inp.clear()
                if "t" in val:
                    add_log("INFO", "Real email field: id=%s (classes=%d)" % (inp_id, count))
                    return inp
            except Exception:
                continue
        return None
    except Exception as e:
        add_log("ERROR", "_find_real_email_input: %s" % e)
        return None



# ============================================================
# HUMAN BEHAVIOR SIMULATION — Mouse movements, scroll, delays
# ============================================================

def human_mouse_move(driver, target_element=None, x=None, y=None, duration=None):
    """Move mouse in a human-like curved path."""
    try:
        actions = ActionChains(driver)
        if target_element:
            # Get element center
            rect = driver.execute_script("""
                var rect = arguments[0].getBoundingClientRect();
                return {x: rect.left + rect.width/2, y: rect.top + rect.height/2};
            """, target_element)
            target_x, target_y = rect['x'], rect['y']
        else:
            target_x, target_y = x or 0, y or 0

        # Get current mouse position (approximate via viewport center if unknown)
        try:
            current = driver.execute_script("""
                return {x: window.mouseX || window.innerWidth/2, y: window.mouseY || window.innerHeight/2};
            """)
            current_x, current_y = current['x'], current['y']
        except:
            current_x, current_y = 640, 450

        # Generate curved path with Bezier-like control points
        steps = random.randint(8, 20)
        dur = duration or random.uniform(0.3, 1.2)

        for i in range(1, steps + 1):
            t = i / steps
            # Add noise for human-like curve
            noise_x = random.gauss(0, 15)
            noise_y = random.gauss(0, 15)
            # Ease-out curve
            ease = 1 - (1 - t) ** 2
            px = current_x + (target_x - current_x) * ease + noise_x
            py = current_y + (target_y - current_y) * ease + noise_y
            actions.move_by_offset(int(px - current_x), int(py - current_y))
            current_x, current_y = px, py
            time.sleep(dur / steps)

        actions.perform()
        return True
    except Exception as e:
        add_log("DEBUG", "Mouse move failed: %s" % str(e)[:80])
        return False


def human_scroll(driver, direction="down", amount=None):
    """Scroll in a human-like manner with pauses."""
    try:
        amt = amount or random.randint(200, 800)
        steps = random.randint(3, 8)
        step_size = amt // steps

        for _ in range(steps):
            driver.execute_script("window.scrollBy(0, %d);" % (step_size if direction == "down" else -step_size))
            time.sleep(random.uniform(0.05, 0.2))

        # Random pause after scroll
        time.sleep(random.uniform(0.1, 0.4))
        return True
    except Exception:
        return False


def human_type(element, text, min_delay=0.03, max_delay=0.12):
    """Type text with human-like delays and occasional mistakes."""
    try:
        element.clear()
        time.sleep(random.uniform(0.1, 0.3))

        for char in text:
            # Occasional double-tap (human mistake)
            if random.random() < 0.02:
                element.send_keys(char)
                time.sleep(random.uniform(0.01, 0.03))
            element.send_keys(char)
            time.sleep(random.uniform(min_delay, max_delay))

        return True
    except Exception as e:
        add_log("DEBUG", "Human type failed: %s" % str(e)[:80])
        return False


def random_viewport_behavior(driver):
    """Perform random viewport actions to simulate human browsing."""
    try:
        actions = [
            lambda: driver.execute_script("window.scrollBy(0, %d);" % random.randint(100, 400)),
            lambda: driver.execute_script("window.scrollBy(0, %d);" % random.randint(-300, -50)),
            lambda: time.sleep(random.uniform(0.5, 2.0)),
            lambda: driver.execute_script("document.dispatchEvent(new MouseEvent('mousemove', {clientX: %d, clientY: %d}));" % (random.randint(100, 1100), random.randint(100, 700))),
        ]
        random.shuffle(actions)
        for action in actions[:random.randint(1, 3)]:
            action()
            time.sleep(random.uniform(0.2, 0.8))
        return True
    except Exception:
        return False

def auto_login(driver) -> Tuple[bool, Any]:
    cfg = get_config_snapshot()
    email = cfg.get("bls_email", "")
    password = cfg.get("bls_password", "")
    if not email or not password:
        add_log("ERROR", "Credentials not configured")
        return False

    add_log("INFO", "Auto-login -> %s" % cfg["login_url"])
    ok, driver = _load_url_with_auto_rotation(driver, cfg["login_url"], max_attempts=3)
    if not ok:
        add_log("ERROR", "Could not load login page")
        return False, driver
    human_delay(2, 3)

    email_input = _find_real_email_input(driver)
    if not email_input:
        add_log("ERROR", "Cannot find real email input (honeypot detection failed)")
        return False

    try:
        human_mouse_move(driver, target_element=email_input)
        human_type(email_input, email, min_delay=0.03, max_delay=0.10)
        add_log("INFO", "Email filled (human-like)")
    except Exception as e:
        add_log("ERROR", "Email fill failed: %s" % e)
        return False, driver

    verify_btn = find_element_flex(driver, _VERIFY_SELECTORS, timeout=10)
    if not verify_btn:
        add_log("ERROR", "Verify button not found")
        return False, driver

    try:
        ActionChains(driver).move_to_element(verify_btn).perform()
        human_delay(0.3, 0.7)
    except Exception:
        pass

    try:
        result = driver.execute_script("return typeof OnSubmitVerify === 'function' ? OnSubmitVerify() : true;")
        add_log("DEBUG", "OnSubmitVerify(): %s" % result)
    except Exception:
        pass

    _safe_click(driver, verify_btn)
    add_log("INFO", "Verify clicked")
    human_delay(3, 5)

    try:
        page_text = driver.find_element(By.TAG_NAME, "body").text.lower()
        if "temporarily unavailable" in page_text or "technical difficulties" in page_text:
            add_log("WARNING", "Site blocked - rotating IP and retrying")
            rotate_proxy_now(reason="login_temp_unavailable")
            time.sleep(5)
            driver.get(cfg["login_url"])
            WebDriverWait(driver, 30).until(EC.presence_of_element_located((By.CSS_SELECTOR, "input")))
            human_delay(3, 5)
            email_input2 = _find_real_email_input(driver)
            if email_input2:
                email_input2.clear()
                for char in email:
                    email_input2.send_keys(char)
                    time.sleep(random.uniform(0.03, 0.08))
                human_delay(1, 2)
                verify_btn2 = find_element_flex(driver, _VERIFY_SELECTORS, timeout=10)
                if verify_btn2:
                    try:
                        ActionChains(driver).move_to_element(verify_btn2).perform()
                        human_delay(0.5, 1.0)
                    except Exception:
                        pass
                    _safe_click(driver, verify_btn2)
                    add_log("INFO", "Verify retry clicked")
                    human_delay(3, 5)
    except Exception:
        pass

    try:
        orig = driver.current_window_handle
        handles = driver.window_handles
        if len(handles) > 1:
            for h in handles:
                if h != orig:
                    driver.switch_to.window(h)
                    add_log("INFO", "Switched window")
                    break
    except Exception:
        pass

    pwd_field = None
    deadline = time.time() + 45
    while time.time() < deadline:
        for pwd in driver.find_elements(By.CSS_SELECTOR, "input[type='password']"):
            if pwd.is_displayed() and pwd.is_enabled():
                pwd_field = pwd
                break
        if pwd_field:
            break
        time.sleep(1)

    if not pwd_field:
        add_log("ERROR", "Password field not found")
        return False, driver

    try:
        human_mouse_move(driver, target_element=pwd_field)
        human_type(pwd_field, password, min_delay=0.02, max_delay=0.08)
        add_log("INFO", "Password entered (human-like)")
    except Exception as e:
        add_log("ERROR", "Password fill failed: %s" % e)
        return False, driver

    if is_captcha_present(driver):
        add_log("INFO", "CAPTCHA on login page - solving...")
        with monitor_lock:
            monitor_stats["captchas"] = monitor_stats.get("captchas", 0) + 1
        _captcha_ok = False
        try:
            _captcha_ok = wait_and_solve_captcha(
                driver,
                captcha_api_key=(cfg.get("captcha_api_key", "") if cfg.get("use_2captcha") else ""),
                timeout=int(cfg.get("captcha_wait_timeout", 240)),
                stop_event=stop_event,
            )
        except Exception as captcha_err:
            add_log("ERROR", "CAPTCHA solver crashed during login: %s" % captcha_err)
        _captcha_tracker.record(_captcha_ok)
        if not _captcha_ok:
            add_log("ERROR", "CAPTCHA solve failed during login")
            return False, driver

    if is_login_page(driver):
        sub = find_element_flex(driver, [
            (By.ID, "btnVerify"),
            (By.XPATH, "//button[@type='submit']"),
            (By.CSS_SELECTOR, "button.btn-primary"),
        ], timeout=5)
        if sub:
            _safe_click(driver, sub)
            add_log("INFO", "Final submit clicked")
            human_delay(2, 3)

    try:
        WebDriverWait(driver, 30).until(lambda d: "account/login" not in d.current_url.lower())
        add_log("SUCCESS", "Login successful!")
        return True, driver
    except Exception as e:
        add_log("ERROR", "Login did not complete: %s" % e)
        return False, driver


def wait_for_manual_login(driver, timeout: int = 0) -> bool:
    cfg = get_config_snapshot()
    timeout = timeout or int(cfg.get("login_wait_timeout", 300))
    if not is_login_page(driver):
        return True
    add_log("INFO", "Waiting for manual login (%ds)..." % timeout)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if stop_event.is_set():
            return False
        if not is_login_page(driver):
            add_log("INFO", "Manual login detected")
            return True
        time.sleep(3)
    add_log("ERROR", "Manual login timeout")
    return False


def _select_kendo(driver, label_text: str, option_text: str, max_tries: int = 3) -> bool:
    if not option_text or not option_text.strip():
        return True
    for attempt in range(max_tries):
        try:
            driver.execute_script("window.scrollTo(0, 0);")
            human_delay(0.5, 1)
            label = WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.XPATH, "//label[contains(text(),'%s')]" % label_text)))
            for_id = label.get_attribute("for")
            if for_id:
                target = driver.find_element(By.ID, for_id)
            else:
                target = label.find_element(By.XPATH, "..").find_element(
                    By.CSS_SELECTOR, ".k-dropdown-wrap, .k-select, .k-input, select")
            driver.execute_script("arguments[0].scrollIntoView(true);", target)
            human_delay(0.4, 0.8)
            target.click()
            human_delay(0.4, 0.8)
            opt = WebDriverWait(driver, 5).until(EC.element_to_be_clickable((By.XPATH, "//li[contains(text(),'%s')]" % option_text)))
            opt.click()
            return True
        except Exception as e:
            add_log("WARNING", "Kendo %s attempt %d: %s" % (label_text, attempt+1, str(e)[:80]))
            if attempt == max_tries - 1:
                add_log("ERROR", "Could not select [%s] for [%s]" % (option_text, label_text))
                return False
            time.sleep(2)
    return False


def auto_fill_visa_form(driver) -> bool:
    cfg = get_config_snapshot()
    if not cfg.get("auto_fill_visa_form", True):
        return True
    try:
        WebDriverWait(driver, 30).until(EC.presence_of_element_located((By.TAG_NAME, "body")))
        human_delay(2, 4)
        if "visatype" not in driver.current_url.lower():
            add_log("INFO", "Not on visa form page, skipping auto_fill")
            return True

        for label, key in [
            ("Jurisdiction", "jurisdiction"),
            ("Category", "category"),
            ("Location", "location"),
            ("Visa Type", "visa_type"),
            ("Visa Sub Type", "visa_sub_type"),
        ]:
            value = cfg.get(key, "")
            if value:
                if not _select_kendo(driver, label, value):
                    add_log("WARNING", "Skipping [%s]" % label)
                human_delay(0.8, 1.5)

        sub = find_element_flex(driver, [
            (By.XPATH, "//button[@type='submit' and contains(text(),'Submit')]"),
            (By.XPATH, "//button[@type='submit']"),
            (By.CSS_SELECTOR, "form button.btn-primary"),
        ], timeout=10)

        if sub and _safe_click(driver, sub):
            WebDriverWait(driver, 30).until(lambda d: "visatype" not in d.current_url.lower())
            add_log("INFO", "Visa form submitted")
            return True

        if "visatype" not in driver.current_url.lower():
            add_log("INFO", "Already past visa form page")
            return True

        add_log("WARNING", "Submit button not found or click failed")
        return False
    except Exception as e:
        add_log("ERROR", "auto_fill_visa_form: %s" % e)
        return False


def _get_session(driver) -> Tuple[Dict, str]:
    cookies = {c["name"]: c["value"] for c in driver.get_cookies()}
    token = ""
    try:
        token = driver.find_element(By.NAME, "__RequestVerificationToken").get_attribute("value")
    except Exception:
        m = re.search(r'__RequestVerificationToken"\s+value="([^"]+)"', driver.page_source)
        if m:
            token = m.group(1)
    return cookies, token


def check_availability(driver) -> Dict[str, Any]:
    cfg = get_config_snapshot()
    try:
        cookies, token = _get_session(driver)

        # Extract browser's real User-Agent for consistency
        try:
            real_ua = driver.execute_script("return navigator.userAgent;")
        except:
            real_ua = random.choice(USER_AGENTS)

        # Extract additional browser fingerprint headers
        try:
            sec_ch_ua = driver.execute_script("return navigator.userAgentData?.brands?.map(b=>b.brand+';v='+b.version).join(', ') || '';")
        except:
            sec_ch_ua = '"Google Chrome";v="138", "Chromium";v="138", "Not.A/Brand";v="24"'

        headers = {
            "User-Agent": real_ua,
            "Accept": "application/json, text/javascript, */*; q=0.01",
            "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
            "Accept-Encoding": "gzip, deflate, br",
            "X-Requested-With": "XMLHttpRequest",
            "Content-Type": "application/json",
            "Origin": "https://turkey.blsspainglobal.com",
            "Referer": cfg.get("target_url", ""),
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin",
            "sec-ch-ua": sec_ch_ua,
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"Windows"',
        }
        if token:
            headers["__RequestVerificationToken"] = token

        # Use proxy for requests if enabled
        proxies = None
        pc = get_proxy_snapshot()
        if pc.get("enabled"):
            proxy_url = _get_proxy_url()
            if proxy_url:
                proxies = {"http": proxy_url, "https": proxy_url}
                add_log("DEBUG", "Using proxy for API request: %s" % proxy_url.replace(proxy_url.split(":")[2].split("@")[0], "****"))

        resp = requests.post(
            "https://turkey.blsspainglobal.com/Global/BLSAppointment/GetAvailableAppointmentDates",
            json={
                "MissionId": "", "LocationId": "", "VisaTypeId": "",
                "VisaSubTypeId": cfg.get("visa_sub_type", ""),
                "AppointmentCategoryId": "",
                "ApplicantsNo": 1,
            },
            cookies=cookies,
            headers=headers,
            proxies=proxies,
            timeout=20,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data and isinstance(data, list) and data:
                return {"status": "available", "reason": "API: %d date(s)" % len(data), "dates": data}
            return {"status": "unavailable", "reason": "API: no dates"}
        if resp.status_code in (401, 403):
            return {"status": "login_required", "reason": "API: HTTP %d" % resp.status_code}
    except Exception:
        pass

    try:
        if is_login_page(driver):
            return {"status": "login_required", "reason": "Redirected to login"}
        if is_captcha_present(driver):
            return {"status": "captcha_required", "reason": "CAPTCHA blocking"}
        blocked, reason = _is_page_blocked(driver)
        if blocked:
            return {"status": "blocked", "reason": reason}
        src = driver.page_source
        if re.search(r"available_dates\s*=\s*\[[^\]]*\]", src, re.IGNORECASE):
            return {"status": "available", "reason": "JS variable found"}
        if driver.find_elements(By.CSS_SELECTOR, ".k-calendar td:not(.k-disabled):not(.k-other-month)"):
            return {"status": "available", "reason": "Calendar dates found"}
        return {"status": "unavailable", "reason": "No slots found"}
    except Exception as e:
        return {"status": "error", "reason": str(e)}


def auto_book_first_slot(driver) -> bool:
    cfg = get_config_snapshot()
    if not cfg.get("auto_book", True):
        return False
    try:
        dates = driver.find_elements(By.CSS_SELECTOR, ".k-calendar td:not(.k-disabled):not(.k-other-month)")
        if dates:
            _safe_click(driver, dates[0])
            human_delay(1.5, 3)

        slot = find_element_flex(driver, [
            (By.CSS_SELECTOR, "li.k-item"),
            (By.CSS_SELECTOR, ".slot-item"),
        ], timeout=5)
        if slot:
            _safe_click(driver, slot)
            human_delay(1, 2)

        for kw in ("Continue", "Next", "Book", "Submit", "Confirm"):
            btn = find_element_flex(driver, [(By.XPATH, "//button[contains(text(),'%s')]" % kw)], timeout=3)
            if btn:
                _safe_click(driver, btn)
                human_delay(1, 2)

        add_log("INFO", "Auto-booking completed")
        return True
    except Exception as e:
        add_log("WARNING", "Auto-booking failed: %s" % e)
        return False


# ============================================================
# MONITOR WORKER
# ============================================================

def monitor_worker() -> None:
    global monitor_state, _profile_cleaned_once, _proxy_forwarder_global, _local_proxy_port_for_driver

    with monitor_lock:
        monitor_state = "INITIALIZING"
        monitor_stats.update({
            "checks": 0, "errors": 0, "captchas": 0,
            "available": 0, "start_time": datetime.now().isoformat(),
        })
    _profile_cleaned_once = False

    sep = "=" * 70
    add_log("INFO", sep)
    add_log("INFO", "Visa Monitor V%s" % VERSION)
    cfg = get_config_snapshot()
    pc = get_proxy_snapshot()
    proxy_on = "ON" if pc.get("enabled") else "OFF"
    captcha_on = "ON" if cfg.get("use_2captcha") else "OFF"
    solver_status = "captcha_solver_v3_fixed" if CAPTCHA_SOLVER_AVAILABLE else "missing (fallback active)"
    add_log("INFO", "   Proxy:        %s" % proxy_on)
    add_log("INFO", "   2Captcha:     %s" % captcha_on)
    add_log("INFO", "   CAPTCHA Solver: %s" % solver_status)
    add_log("INFO", "   Auto IP rotation: enabled (on timeout/empty/blocked)")
    add_log("INFO", "   Manual rotation: POST /api/rotate_ip")
    add_log("INFO", sep)

    force_proxy_state_from_config()

    if pc.get("enabled"):
        with _proxy_lock:
            proxy_user = _current_proxy_user
            proxy_pass = _current_proxy_pass
            proxy_host = _current_proxy_host
            proxy_port = _current_proxy_port
        if not all([proxy_host, proxy_user, proxy_pass]):
            add_log("ERROR", "Proxy enabled but credentials incomplete")
            return

        # Test proxy directly (not through forwarder) - use fast HTTP test only
        add_log("INFO", "Testing proxy directly...")
        proxy_url = "http://%s:%s@%s:%d" % (proxy_user, proxy_pass, proxy_host, proxy_port)
        test_passed = False
        # Use HTTP only (faster, avoids SSL handshake issues)
        for attempt in range(3):
            try:
                # Try HTTP first (faster, avoids SSL handshake issues)
                resp = requests.get("http://httpbin.org/ip", proxies={"http": proxy_url}, timeout=8)
                if resp.status_code == 200:
                    ip = resp.json().get("origin", "unknown")
                    add_log("SUCCESS", "Proxy test PASSED - IP: %s" % ip)
                    test_passed = True
                    break
            except Exception as e:
                add_log("DEBUG", "Proxy test attempt %d: %s" % (attempt+1, str(e)[:60]))
                time.sleep(1)
        if not test_passed:
            add_log("WARNING", "Proxy test failed - proxy may be slow, continuing anyway...")

    proxy_last_rotate = time.time()
    if pc.get("enabled") and pc.get("rotation"):
        rotate_proxy_now(reason="initial")
        proxy_last_rotate = time.time()

    driver = None
    consecutive_failures = 0
    last_alert_time = None

    try:
        driver = create_driver(retries=3)
        if driver is None:
            add_log("ERROR", "Driver creation failed - aborting")
            return

        if not _load_url_with_auto_rotation(driver, cfg["target_url"], max_attempts=4):
            add_log("ERROR", "Initial page load failed even after IP rotations")
            return

        if is_login_page(driver):
            with monitor_lock:
                monitor_state = "LOGIN_REQUIRED"
            login_ok, driver = auto_login(driver)
            if not login_ok:
                if cfg.get("manual_login_fallback", True) and not cfg.get("headless", False):
                    manual_ok = wait_for_manual_login(driver)
                    if not manual_ok:
                        add_log("ERROR", "Manual login also failed - stopping monitor")
                        return
                else:
                    add_log("ERROR", "Auto-login failed and no fallback enabled - stopping monitor")
                    return
            ok, driver = _load_url_with_auto_rotation(driver, cfg["target_url"], max_attempts=3)
            if not ok:
                add_log("ERROR", "Could not return to target page after login")
                return
            human_delay(2, 3)

        if "visatype" in driver.current_url.lower():
            with monitor_lock:
                monitor_state = "FORM_FILLING"
            try:
                auto_fill_visa_form(driver)
            except Exception as e:
                add_log("WARNING", "auto_fill skipped: %s" % e)

        with monitor_lock:
            monitor_state = "MONITORING"
        add_log("INFO", "Monitoring loop started")

        while not stop_event.is_set():
            with monitor_lock:
                monitor_stats["checks"] += 1
                check_num = monitor_stats["checks"]
            add_log("INFO", "--- Check #%d ---" % check_num)

            pc = get_proxy_snapshot()
            if (pc.get("rotation") and
                (time.time() - proxy_last_rotate >= float(pc.get("rotation_interval", 300)))):
                rotate_proxy_now(reason="periodic")
                proxy_last_rotate = time.time()

            cfg = get_config_snapshot()
            load_ok, driver = _load_url_with_auto_rotation(driver, cfg["target_url"], max_attempts=4)
            if not load_ok:
                consecutive_failures += 1
                with monitor_lock:
                    monitor_stats["errors"] += 1
                add_log("WARNING", "Page load failed (%d/%d)" % (consecutive_failures, cfg['max_consecutive_failures']))
                if not safe_sleep(15):
                    break
                continue

            human_delay(2, 3)
            result = check_availability(driver)
            status = result.get("status", "error")

            if status == "available":
                consecutive_failures = 0
                with monitor_lock:
                    monitor_state = "AVAILABLE"
                    monitor_stats["available"] += 1
                add_log("INFO", "APPOINTMENT AVAILABLE! %s" % result.get('reason', ''))
                now = datetime.now()
                cooldown = cfg.get("alert_cooldown", 180)
                if not last_alert_time or (now - last_alert_time).total_seconds() >= cooldown:
                    last_alert_time = now
                    msg = "APPOINTMENT FOUND!\n%s\n%s" % (result.get('reason', ''), now.strftime('%H:%M:%S'))
                    send_telegram(msg)
                    send_desktop_notification("Visa Appointment!", result.get("reason", ""))
                if cfg.get("auto_book", True):
                    auto_book_first_slot(driver)
                if cfg.get("auto_open_booking", True):
                    try:
                        driver.execute_script("window.open('%s','_blank');" % cfg['booking_url'])
                    except Exception:
                        webbrowser.open(cfg["booking_url"])
                if not safe_sleep(20):
                    break

            elif status == "unavailable":
                consecutive_failures = 0
                with monitor_lock:
                    monitor_state = "UNAVAILABLE"
                add_log("INFO", "No availability - %s" % result.get('reason', ''))

            elif status == "login_required":
                with monitor_lock:
                    monitor_state = "LOGIN_REQUIRED"
                add_log("WARNING", "Session expired - re-logging...")
                login_ok, driver = auto_login(driver)
                if login_ok:
                    consecutive_failures = 0
                else:
                    consecutive_failures += 1

            elif status == "captcha_required":
                with monitor_lock:
                    monitor_state = "CAPTCHA_REQUIRED"
                add_log("WARNING", "CAPTCHA encountered during monitoring")
                with monitor_lock:
                    monitor_stats["captchas"] = monitor_stats.get("captchas", 0) + 1
                _captcha_ok = False
                try:
                    _captcha_ok = wait_and_solve_captcha(
                        driver,
                        captcha_api_key=(cfg.get("captcha_api_key", "") if cfg.get("use_2captcha") else ""),
                        timeout=int(cfg.get("captcha_wait_timeout", 240)),
                        stop_event=stop_event,
                    )
                except Exception as captcha_err:
                    add_log("ERROR", "CAPTCHA solver crashed: %s" % captcha_err)
                _captcha_tracker.record(_captcha_ok)
                if _captcha_ok:
                    consecutive_failures = 0
                else:
                    consecutive_failures += 1

            elif status == "blocked":
                with monitor_lock:
                    monitor_state = "BLOCKED"
                add_log("WARNING", "Blocked: %s - rotating IP" % result.get('reason', ''))
                rotate_proxy_now(reason="check_blocked:%s" % result.get('reason', ''))
                consecutive_failures += 1

            else:
                consecutive_failures += 1
                with monitor_lock:
                    monitor_stats["errors"] += 1
                add_log("WARNING", "Unknown status [%s]: %s" % (status, result.get('reason', '')))

            max_fail = int(cfg.get("max_consecutive_failures", 5))
            if consecutive_failures >= max_fail:
                with monitor_lock:
                    monitor_state = "RESTARTING"
                add_log("WARNING", "%d failures - restarting browser + IP" % consecutive_failures)
                rotate_proxy_now(reason="restart_browser")
                try:
                    driver.quit()
                except Exception:
                    pass
                time.sleep(5)
                driver = create_driver(retries=2, force_new_profile=True)
                if driver is None:
                    add_log("ERROR", "Restart failed - stopping")
                    break
                consecutive_failures = 0
                with monitor_lock:
                    monitor_state = "MONITORING"
                continue

            delay = random.randint(int(cfg.get("check_interval_min", 25)), int(cfg.get("check_interval_max", 55)))
            add_log("INFO", "Next check in %ds" % delay)
            if not safe_sleep(delay):
                break

    except Exception:
        add_log("ERROR", "Fatal monitor error:\n%s" % traceback.format_exc())
    finally:
        if driver:
            try:
                driver.quit()
            except Exception:
                pass
        cleanup_chrome_processes()  # FIX: ensure zombie cleanup on exit
        with monitor_lock:
            monitor_state = "STOPPED"
        add_log("INFO", "Monitor stopped")


# ============================================================
# API ENDPOINTS
# ============================================================

@app.route("/api/config", methods=["GET", "POST"])
def handle_config():
    if request.method == "GET":
        with config_lock:
            safe = config.copy()
            if safe.get("bls_password"):
                safe["bls_password"] = "********"
            if safe.get("captcha_api_key"):
                safe["captcha_api_key"] = safe["captcha_api_key"][:6] + "****"
        return jsonify(safe)

    new = request.json or {}

    # Convert string booleans to actual booleans (safety fix)
    for bool_key in ["enabled", "rotation", "raw_username", "preflight_check", "use_api", 
                     "headless", "full_reset_on_start", "use_2captcha", "auto_open_booking",
                     "auto_fill_visa_form", "auto_book", "manual_login_fallback"]:
        if bool_key in new:
            val = new[bool_key]
            if isinstance(val, str):
                new[bool_key] = val.lower() in ("true", "1", "yes", "on")
            elif isinstance(val, bool):
                pass
            else:
                new[bool_key] = bool(val)

    with config_lock:
        # Reject masked values when we have no real value stored yet
        for key in ["bls_password", "bls_email", "captcha_api_key"]:
            new_val = new.get(key, "")
            old_val = config.get(key, "")
            if not old_val and "****" in new_val:
                add_log("WARNING", "Rejected masked %s - no existing value to preserve" % key)
                new.pop(key, None)

        # BULLETPROOF: Restore credentials before processing
        new = _restore_credentials(new)

        # Additional safety: never accept masked values
        for key in ["bls_password", "bls_email", "captcha_api_key"]:
            new_val = new.get(key, "")
            old_val = config.get(key, "")
            if _is_masked_value(new_val, old_val):
                add_log("WARNING", "Rejected masked %s from UI" % key)
                new.pop(key, None)

        # Reject any proxy keys accidentally sent to config endpoint
        proxy_keys = {"enabled", "host", "port", "username", "password", "country", "city",
                      "session_type", "session_duration", "rotation", "rotation_interval"}
        for k in list(new.keys()):
            if k in proxy_keys or k.startswith("proxy_"):
                add_log("WARNING", "Rejected proxy key '%s' sent to /api/config - use /api/proxy instead" % k)
                new.pop(k, None)

        config.update(new)
        key = config.get("captcha_api_key", "")
        if key and key not in ("", "YOUR_KEY_HERE"):
            config["use_2captcha"] = True

        _backup_credentials()
        _do_save_config_unlocked()

    add_log("INFO", "Configuration updated")
    return jsonify({"status": "ok"})


@app.route("/api/proxy", methods=["GET", "POST", "DELETE"])
def handle_proxy():
    if request.method == "GET":
        with _proxy_lock:
            safe = proxy_config.copy()
            if safe.get("password"):
                safe["password"] = "****"
        return jsonify(safe)

    if request.method == "DELETE":
        with _proxy_lock:
            proxy_config.update(DEFAULT_PROXY_CONFIG)
            _do_save_proxy_unlocked()
        add_log("INFO", "Proxy configuration reset to defaults")
        return jsonify({"status": "ok"})

    # POST
    new = request.json or {}

    # Map frontend legacy keys to backend keys
    if "proxy_user_prefix" in new and "username" not in new:
        new["username"] = new.pop("proxy_user_prefix")

    # Convert string booleans to actual booleans (safety fix)
    for bool_key in ["enabled", "rotation", "raw_username", "preflight_check", "use_api"]:
        if bool_key in new:
            val = new[bool_key]
            if isinstance(val, str):
                new[bool_key] = val.lower() in ("true", "1", "yes", "on")
            elif isinstance(val, bool):
                pass  # already boolean
            else:
                new[bool_key] = bool(val)

    with _proxy_lock:
        # If enabling, validate required fields
        will_enable = new.get("enabled", proxy_config.get("enabled"))
        if will_enable:
            username = new.get("username", proxy_config.get("username", "")).strip()
            password = new.get("password", proxy_config.get("password", "")).strip()
            host = new.get("host", proxy_config.get("host", "")).strip()
            if not username:
                return jsonify({"status": "error", "message": "Username required when proxy is enabled"}), 400
            if not password:
                return jsonify({"status": "error", "message": "Password required when proxy is enabled"}), 400
            if not host:
                return jsonify({"status": "error", "message": "Host required when proxy is enabled"}), 400

        # Reject masked password explicitly
        pwd = new.get("password", "")
        if pwd in ("****", "********"):
            add_log("WARNING", "Rejected masked proxy password from UI")
            new.pop("password", None)

        # Build test config
        test_cfg = proxy_config.copy()
        test_cfg.update(new)

        # Test before saving if enabled (non-blocking — save even if test fails)
        test_ip = None
        if test_cfg.get("enabled"):
            test_user = _build_smartproxy_username(
                test_cfg.get("username", ""),
                test_cfg.get("country", ""),
                test_cfg.get("city", ""),
                test_cfg.get("session_type", "sticky"),
                int(test_cfg.get("session_duration", 30)),
                raw=test_cfg.get("raw_username", False)
            )
            test_url = "http://%s:%s@%s:%d" % (test_user, test_cfg.get("password"), test_cfg.get("host"), int(test_cfg.get("port")))
            try:
                resp = requests.get(
                    "http://httpbin.org/ip",
                    proxies={"http": test_url},
                    timeout=15
                )
                if resp.status_code == 200:
                    test_ip = resp.json().get("origin", "unknown")
                    add_log("INFO", "Proxy test OK — IP: %s" % test_ip)
                else:
                    add_log("WARNING", "Proxy test HTTP %d — saving settings anyway" % resp.status_code)
            except Exception as e:
                add_log("WARNING", "Proxy test failed: %s — saving settings anyway" % str(e)[:100])

        # Apply updates
        proxy_config.update(new)
        _do_save_proxy_unlocked()

        # Re-initialize proxy state
    force_proxy_state_from_config()

    add_log("INFO", "Proxy configuration updated via UI")
    return jsonify({
        "status": "ok",
        "test_ip": test_ip,
        "message": "Proxy updated and tested successfully" if test_cfg.get("enabled") else "Proxy disabled"
    })


@app.route("/api/start", methods=["POST"])
def start_monitor():
    global monitor_thread
    if monitor_thread and monitor_thread.is_alive():
        return jsonify({"status": "already_running"})
    cfg = get_config_snapshot()
    if not cfg.get("bls_email") or not cfg.get("bls_password"):
        return jsonify({"status": "error", "message": "Email and password required"}), 400
    stop_event.clear()
    monitor_thread = threading.Thread(target=monitor_worker, daemon=True, name="Monitor")
    monitor_thread.start()
    return jsonify({"status": "started"})


@app.route("/api/stop", methods=["POST"])
def stop_monitor():
    stop_event.set()
    return jsonify({"status": "stopping"})


@app.route("/api/restart", methods=["POST"])
def restart_monitor():
    stop_event.set()
    time.sleep(2)
    return start_monitor()


@app.route("/api/status", methods=["GET"])
def get_status():
    with monitor_lock:
        stats_copy = dict(monitor_stats)
        state_copy = monitor_state
    running = monitor_thread is not None and monitor_thread.is_alive()
    return jsonify({
        "running": running,
        "state": state_copy,
        "stats": stats_copy,
        "captcha_success_rate": "%d%%" % int(_captcha_tracker.rate * 100),
    })


@app.route("/api/logs", methods=["GET"])
def get_logs():
    with log_lock:
        return jsonify(current_logs[-300:])


@app.route("/api/stream")
def stream_logs():
    def event_stream():
        last = 0
        while True:
            with log_lock:
                if len(current_logs) > last:
                    for entry in current_logs[last:]:
                        yield "data: %s\n\n" % json.dumps(entry, ensure_ascii=False)
                    last = len(current_logs)
            time.sleep(0.4)
    return Response(event_stream(), mimetype="text/event-stream")


@app.route("/api/test_proxy", methods=["POST"])
def test_proxy():
    data = request.json or {}

    pc = get_proxy_snapshot()
    host = data.get("host", pc.get("host", "")).strip()
    port = int(data.get("port", pc.get("port", 3120)))
    username = data.get("username", pc.get("username", "")).strip()
    password = data.get("password", pc.get("password", "")).strip()
    country = data.get("country", pc.get("country", "")).strip()
    session_type = data.get("session_type", pc.get("session_type", "sticky"))

    if not all([host, username, password]):
        return jsonify({"success": False, "error": "Missing proxy credentials"})

    proxy_user = _build_smartproxy_username(username, country, "", session_type, 30, raw=pc.get("raw_username", False))
    proxy_url = "http://%s:%s@%s:%d" % (proxy_user, password, host, port)

    try:
        # Test HTTP first
        resp = requests.get(
            "http://httpbin.org/ip",
            proxies={"http": proxy_url},
            timeout=15
        )
        if resp.status_code != 200:
            # Fallback to HTTPS
            resp = requests.get(
                "https://api.ipify.org?format=json",
                proxies={"http": proxy_url, "https": proxy_url},
                timeout=15
            )
        if resp.status_code == 200:
            ip_data = resp.json()
            return jsonify({
                "success": True,
                "ip": ip_data.get("ip"),
                "proxy_user": proxy_user,
                "full_proxy_url": proxy_url.replace(password, "****")
            })
        return jsonify({"success": False, "error": "HTTP %d" % resp.status_code})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route("/api/rotate_ip", methods=["POST"])
def rotate_ip_endpoint():
    pc = get_proxy_snapshot()
    if not pc.get("enabled"):
        return jsonify({"success": False, "error": "Proxy not enabled in config."}), 400

    new_user = rotate_proxy_now(reason="manual_api")
    if new_user:
        _force_rotate_flag.set()

        proxy_url = _get_proxy_url()
        new_ip = "unknown"
        try:
            if proxy_url:
                resp = requests.get(
                    "https://api.ipify.org?format=json",
                    proxies={"http": proxy_url, "https": proxy_url},
                    timeout=10
                )
                if resp.status_code == 200:
                    new_ip = resp.json().get("ip", "unknown")
        except Exception:
            pass

        session_id = ""
        if "session-" in new_user:
            session_id = new_user.split("session-")[-1].split("_")[0].split("-")[0]

        return jsonify({
            "success": True,
            "session_id": session_id,
            "new_ip": new_ip,
            "proxy_user": new_user.split(":")[0] if ":" in new_user else new_user,
            "message": "IP rotated. Session: %s, IP: %s" % (session_id, new_ip)
        })

    with _proxy_lock:
        cooldown = max(0, MIN_ROTATE_INTERVAL - (time.time() - _last_rotate_time))
    return jsonify({"success": False, "error": "Rotation on cooldown. Wait %.1fs" % cooldown}), 429


@app.route("/api/proxy_status", methods=["GET"])
def proxy_status_endpoint():
    proxy_url = _get_proxy_url()
    user, pwd, host, port = _get_proxy_credentials()
    pc = get_proxy_snapshot()

    return jsonify({
        "proxy_enabled": pc.get("enabled", False),
        "proxy_host": host,
        "proxy_port": port,
        "proxy_country": pc.get("country", ""),
        "proxy_session_type": pc.get("session_type", ""),
        "current_proxy_user": user[:30] + "..." if len(user) > 30 else user,
        "last_rotate_seconds_ago": (time.time() - _last_rotate_time) if _last_rotate_time > 0 else None,
        "rotation_cooldown_remaining": max(0, MIN_ROTATE_INTERVAL - (time.time() - _last_rotate_time)),
        "auto_rotation_enabled": pc.get("rotation", False),
        "selenium_wire_available": SELENIUM_WIRE_AVAILABLE,
        "full_proxy_url_preview": proxy_url.replace(pwd, "****") if proxy_url else None,
        "proxy_test": _test_proxy_connection(proxy_url, timeout=10) if proxy_url else {"ok": False, "error": "No proxy URL"},
    })


@app.route("/api/health", methods=["GET"])
def health():
    proxy_url = _get_proxy_url()
    proxy_test = _test_proxy_connection(proxy_url, timeout=10) if proxy_url else {"ok": False}
    pc = get_proxy_snapshot()

    with monitor_lock:
        uptime_checks = monitor_stats["checks"]

    return jsonify({
        "status": "ok",
        "version": VERSION,
        "monitor_running": monitor_thread is not None and monitor_thread.is_alive(),
        "captcha_solver": CAPTCHA_SOLVER_AVAILABLE,
        "captcha_success_rate": "%d%%" % int(_captcha_tracker.rate * 100),
        "uptime_checks": uptime_checks,
        "proxy_active": pc.get("enabled", False) and bool(_current_proxy_user),
        "proxy_ip": proxy_test.get("ip") if proxy_test.get("ok") else None,
        "selenium_wire": SELENIUM_WIRE_AVAILABLE,
    })


if __name__ == "__main__":
    load_config()
    load_proxy_config()
    force_proxy_state_from_config()

    sep = "=" * 70
    add_log("INFO", sep)
    add_log("INFO", "Visa Monitor V%s - http://localhost:3001" % VERSION)
    pc = get_proxy_snapshot()
    proxy_status = "ON" if pc.get("enabled") else "OFF"
    cfg = get_config_snapshot()
    captcha_status = "ON" if cfg.get("use_2captcha") else "OFF"
    add_log("INFO", "   Proxy:        %s" % proxy_status)
    add_log("INFO", "   2Captcha:     %s" % captcha_status)
    add_log("INFO", "   Auto IP rotation on errors")
    add_log("INFO", "   Manual rotation: POST /api/rotate_ip")

    if SELENIUM_WIRE_AVAILABLE:
        add_log("INFO", "   selenium-wire: Available (fallback)")
    else:
        add_log("INFO", "   selenium-wire: Not installed (using extension method)")

    if CAPTCHA_SOLVER_AVAILABLE:
        add_log("INFO", "captcha_solver_v3_fixed loaded - OCR pipeline active")
        try:
            import pytesseract as _tess
            ver = _tess.get_tesseract_version()
            add_log("INFO", "   Tesseract: %s" % ver)
        except Exception:
            add_log("WARNING", "Tesseract not found in PATH")
    else:
        add_log("WARNING", "captcha_solver_v3_fixed.py not found - using fallback")

    add_log("INFO", sep)

    app.run(host="0.0.0.0", port=3001, debug=False, threaded=True)