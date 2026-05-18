#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
سكربت احترافي لفتح موقع BLS عبر البروكسي باستخدام LocalProxyForwarder.
نفس الآلية المستخدمة في backend.py.

الاستخدام:
    python open_bls_via_proxy.py

سيفتح المتصفح ويعرض صفحة تسجيل الدخول، ويبقى مفتوحاً حتى تضغط Enter.
"""

import base64
import json
import os
import random
import select
import socket
import threading
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service

# ============================================================================
# إعدادات البروكسي (نفس إعدادات backend.py)
# ============================================================================
CONFIG_FILE = "config.json"
DEFAULT_CONFIG = {
    "proxy_enabled": True,
    "proxy_host": "proxy.smartproxy.net",
    "proxy_port": 3120,
    "proxy_user_prefix": "smart-lihmxh9zlhnj_area-TR",
    "proxy_password": "1PrWAaa1Q9KSSs5o",
    "proxy_rotation": True,
}

def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_CONFIG

config = load_config()

PROXY_HOST = config.get("proxy_host", "proxy.smartproxy.net")
PROXY_PORT = int(config.get("proxy_port", 3120))
PROXY_USER_PREFIX = config.get("proxy_user_prefix", "smart-lihmxh9zlhnj_area-TR")
PROXY_PASSWORD = config.get("proxy_password", "1PrWAaa1Q9KSSs5o")

# توليد session ID عشوائي (للتجديد)
import random
SESSION_ID = random.randint(100_000, 999_999)
PROXY_USER = f"{PROXY_USER_PREFIX}_session-{SESSION_ID}"

# ============================================================================
# مسار chromedriver
# ============================================================================
CHROMEDRIVER_PATH = Path(r"E:\Work\Bls\visa-monitor\chromedriver.exe")

# ============================================================================
# LocalProxyForwarder (نفس الكود من backend.py)
# ============================================================================
def _close_sock(s):
    if not s:
        return
    for fn in (lambda: s.shutdown(socket.SHUT_RDWR), s.close):
        try:
            fn()
        except OSError:
            pass

class LocalProxyForwarder:
    BUF = 65_536
    MAX_CONN = 256

    def __init__(self, host, port, user, password, local_port=0):
        self._host = host
        self._port = port
        self._local_port = local_port
        self._srv = None
        self._thread = None
        self._sem = threading.Semaphore(self.MAX_CONN)
        self._running = False
        self._lock = threading.Lock()
        self._auth = base64.b64encode(f"{user}:{password}".encode()).decode()
        self.port = 0

    def start(self):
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

    def stop(self):
        self._running = False
        _close_sock(self._srv)
        if self._thread:
            self._thread.join(timeout=3)

    def rotate(self, new_user, new_password):
        with self._lock:
            self._auth = base64.b64encode(f"{new_user}:{new_password}".encode()).decode()

    @property
    def _basic_auth(self):
        with self._lock:
            return self._auth

    def _loop(self):
        while self._running:
            try:
                client, _ = self._srv.accept()
                self._sem.acquire()
                threading.Thread(target=self._handle, args=(client,), daemon=True).start()
            except socket.timeout:
                continue
            except OSError:
                break

    def _handle(self, client):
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
        except Exception:
            pass
        finally:
            _close_sock(client)
            _close_sock(remote)
            self._sem.release()

    def _open_remote(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(30)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 262144)
        s.connect((self._host, self._port))
        return s

    def _do_connect(self, client, first_line):
        try:
            remote = self._open_remote()
        except Exception:
            client.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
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
            client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            self._tunnel(client, remote)
        else:
            client.sendall(b"HTTP/1.1 502 Proxy Refused\r\n\r\n")
        return remote

    def _do_http(self, client, raw):
        try:
            remote = self._open_remote()
        except Exception:
            client.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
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

    def _tunnel(self, s1, s2):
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

# ============================================================================
# إعدادات المتصفح
# ============================================================================
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36",
]

STEALTH_JS = """
Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
Object.defineProperty(navigator, 'languages', {get: () => ['en-US', 'en', 'tr']});
window.chrome = { runtime: {} };
"""

def create_driver(local_proxy_port):
    options = Options()
    options.add_argument(f"--proxy-server=http://127.0.0.1:{local_proxy_port}")
    options.add_argument(f"--window-size=1280,900")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument(f"user-agent={random.choice(USER_AGENTS)}")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)

    profile_dir = Path("chrome_profile_test")
    profile_dir.mkdir(exist_ok=True)
    options.add_argument(f"--user-data-dir={profile_dir.resolve()}")

    service = Service(str(CHROMEDRIVER_PATH))
    driver = webdriver.Chrome(service=service, options=options)
    driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source": STEALTH_JS})
    return driver

# ============================================================================
# الرئيسية
# ============================================================================
def main():
    print("="*60)
    print("  فتح موقع BLS عبر البروكسي (LocalProxyForwarder)")
    print("="*60)

    # بدء الـ LocalProxyForwarder
    forwarder = LocalProxyForwarder(
        host=PROXY_HOST,
        port=PROXY_PORT,
        user=PROXY_USER,
        password=PROXY_PASSWORD,
        local_port=0
    )
    local_port = forwarder.start()
    print(f"✅ LocalProxyForwarder يعمل على 127.0.0.1:{local_port}")
    print(f"🔑 اسم المستخدم: {PROXY_USER}")

    # تشغيل المتصفح
    driver = create_driver(local_port)
    print("🌐 جاري فتح صفحة تسجيل الدخول...")
    driver.get("https://turkey.blsspainglobal.com/Global/account/login")
    print("✅ تم فتح الصفحة. المتصفح يبقى مفتوحاً.")
    print("⏎ اضغط Enter لإغلاق المتصفح وإيقاف البروكسي...")
    input()

    # التنظيف
    driver.quit()
    forwarder.stop()
    print("🔒 تم الإغلاق.")

if __name__ == "__main__":
    main()