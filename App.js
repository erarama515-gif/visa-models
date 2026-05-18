import { useState, useEffect, useRef } from "react";

const DEFAULT_CONFIG = {
  bls_email: "", bls_password: "",
  target_url: "https://turkey.blsspainglobal.com/Global/bls/visatype",
  booking_url: "https://turkey.blsspainglobal.com/Global/bls/visatype",
  login_url: "https://turkey.blsspainglobal.com/Global/account/login",
  headless: false, page_load_timeout: 120,
  window_width: 1280, window_height: 900,
  full_reset_on_start: true,
  use_2captcha: false, captcha_api_key: "",
  twocaptcha_timeout: 90,
  captcha_wait_timeout: 240,
  jurisdiction: "Turkey", category: "Standard", location: "Ankara",
  visa_type: "Tourist", visa_sub_type: "",
  check_interval_min: 25, check_interval_max: 55,
  max_consecutive_failures: 5, alert_cooldown: 180,
  auto_open_booking: true, auto_fill_visa_form: true,
  auto_book: true, manual_login_fallback: true,
  login_wait_timeout: 300,
  telegram_bot_token: "", telegram_chat_id: "",
};

const DEFAULT_PROXY = {
  enabled: false,
  host: "proxy.smartproxy.net",
  port: 3120,
  username: "",
  password: "",
  country: "TR",
  city: "",
  session_type: "sticky",
  session_duration: 30,
  rotation: true,
  rotation_interval: 300,
};

const API_BASE = "http://localhost:3001/api";

const JURISDICTIONS = ["Turkey", "Azerbaijan", "Georgia", "Turkmenistan"];
const CATEGORIES = ["Standard", "Premium"];
const LOCATIONS = ["Ankara", "Istanbul", "Izmir", "Antalya", "Gaziantep"];
const VISA_TYPES = ["Tourist", "Business", "Student", "Work", "Transit", "Family"];

const STATE_INFO = {
  STOPPED: { label: "متوقف", labelEn: "Stopped", color: "#64748b", icon: "⏹" },
  INITIALIZING: { label: "جارٍ التهيئة", labelEn: "Initializing", color: "#3b82f6", icon: "⚙️" },
  LOGIN_REQUIRED: { label: "تسجيل الدخول مطلوب", labelEn: "Login Required", color: "#f59e0b", icon: "🔐" },
  CAPTCHA_REQUIRED: { label: "كابتشا مطلوبة", labelEn: "CAPTCHA Required", color: "#f59e0b", icon: "🧩" },
  FORM_FILLING: { label: "ملء النموذج", labelEn: "Filling Form", color: "#3b82f6", icon: "📝" },
  MONITORING: { label: "يراقب", labelEn: "Monitoring", color: "#10b981", icon: "👁" },
  AVAILABLE: { label: "موعد متاح!", labelEn: "Available!", color: "#ef4444", icon: "🎉" },
  UNAVAILABLE: { label: "لا مواعيد", labelEn: "Unavailable", color: "#64748b", icon: "⏳" },
  ERROR: { label: "خطأ", labelEn: "Error", color: "#ef4444", icon: "⚠️" },
  RESTARTING: { label: "إعادة تشغيل", labelEn: "Restarting", color: "#8b5cf6", icon: "🔄" },
};

function apiRequest(path, options = {}) {
  return new Promise((resolve) => {
    const xhr = new XMLHttpRequest();
    const method = options.method || "GET";
    const url = path.startsWith("http") ? path : `${API_BASE}${path}`;
    let finished = false;
    const finish = (value) => { if (!finished) { finished = true; resolve(value); } };

    try {
      xhr.open(method, url, true);
      xhr.timeout = 8000;
      if (options.body) xhr.setRequestHeader("Content-Type", "application/json");
      xhr.onload = () => {
        try {
          finish(xhr.status >= 200 && xhr.status < 300 ? JSON.parse(xhr.responseText) : null);
        } catch { finish(null); }
      };
      xhr.onerror = () => finish(null);
      xhr.ontimeout = () => finish(null);
      xhr.onabort = () => finish(null);
      xhr.send(options.body || null);
    } catch {
      finish(null);
    }
    setTimeout(() => finish(null), 9000);
  });
}

if (typeof window !== "undefined" && !window.__visaMonitorErrorHandler) {
  window.__visaMonitorErrorHandler = true;
  window.addEventListener("unhandledrejection", (event) => {
    const msg = String(event.reason && event.reason.message || event.reason || "");
    const stack = String(event.reason && event.reason.stack || "");
    if (stack.includes("chrome-extension://") || msg === "Failed to fetch" || msg.includes("NetworkError")) {
      event.preventDefault();
    }
  });
  window.addEventListener("error", (event) => {
    if (event.filename && event.filename.includes("chrome-extension://")) {
      event.preventDefault();
    }
  });
}

export default function App() {
  const [page, setPage] = useState("dashboard");
  const [config, setConfig] = useState(DEFAULT_CONFIG);
  const [proxy, setProxy] = useState(DEFAULT_PROXY);
  const [monitorState, setMonitorState] = useState("STOPPED");
  const [isRunning, setIsRunning] = useState(false);
  const [checkCount, setCheckCount] = useState(0);
  const [logs, setLogs] = useState([]);
  const [startTime, setStartTime] = useState(null);
  const [stats, setStats] = useState({ checks: 0, errors: 0, captchas: 0, available: 0 });
  const [showPassword, setShowPassword] = useState({});
  const [savedNotice, setSavedNotice] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [backendOnline, setBackendOnline] = useState(false);
  const [toast, setToast] = useState(null);
  const logRef = useRef(null);
  const configTimerRef = useRef(null);
  const proxyTimerRef = useRef(null);
  const esRef = useRef(null);
  const firstLoadRef = useRef(true);

  // FIX: Prevent server polls from overwriting user input
  const isUserEditing = useRef(false);
  const editTimerRef = useRef(null);

  const showToast = (msg, type = "info") => {
    setToast({ msg, type });
    setTimeout(() => setToast(null), 3500);
  };

  useEffect(() => {
    let mounted = true;

    const loadInitial = async () => {
      const [cfgData, proxyData, logData] = await Promise.all([
        apiRequest("/config"),
        apiRequest("/proxy"),
        apiRequest("/logs"),
      ]);
      // FIX: Only update state from server if user is NOT currently editing
      if (cfgData && mounted && !isUserEditing.current) {
        const safeCfg = { ...cfgData };
        const proxyRoots = ["enabled","host","port","username","password","country","city","session_type","session_duration","rotation","rotation_interval"];
        proxyRoots.forEach(k => { delete safeCfg[k]; delete safeCfg["proxy_" + k]; });
        setConfig(prev => ({ ...prev, ...safeCfg }));
        setBackendOnline(true);
      }
      if (proxyData && mounted && !isUserEditing.current) {
        setProxy(prev => ({ ...prev, ...proxyData }));
      }
      if (logData && Array.isArray(logData) && mounted) setLogs(logData);
    };
    loadInitial();

    const connectSSE = () => {
      try {
        const es = new EventSource(`${API_BASE}/stream`);
        es.onmessage = (event) => {
          try {
            const newLog = JSON.parse(event.data);
            if (!mounted) return;
            setLogs(prev => [...prev.slice(-299), newLog]);
            const m = newLog.msg || "";
            if (m.includes("APPOINTMENT AVAILABLE")) setMonitorState("AVAILABLE");
            else if (m.includes("Session expired")) setMonitorState("LOGIN_REQUIRED");
            else if (m.includes("CAPTCHA detected")) setMonitorState("CAPTCHA_REQUIRED");
            else if (m.includes("── Check #")) {
              setMonitorState("MONITORING");
              setCheckCount(c => c + 1);
            }
          } catch (e) { }
        };
        es.onerror = () => { };
        esRef.current = es;
      } catch (e) { }
    };
    connectSSE();

    const pollStatus = async () => {
      const data = await apiRequest("/status");
      if (!mounted) return;
      if (data) {
        setBackendOnline(true);
        setIsRunning(!!data.running);
        if (data.state) setMonitorState(data.state);
        if (data.stats) setStats(data.stats);
        if (!data.running && monitorState !== "STOPPED") setMonitorState("STOPPED");
      } else {
        setBackendOnline(false);
      }
    };
    pollStatus();
    const interval = setInterval(pollStatus, 3000);

    return () => {
      mounted = false;
      if (esRef.current) { try { esRef.current.close(); } catch (e) { } }
      clearInterval(interval);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Auto-save config
  useEffect(() => {
    if (firstLoadRef.current) { firstLoadRef.current = false; return; }
    if (!backendOnline) return;
    if (configTimerRef.current) clearTimeout(configTimerRef.current);
    configTimerRef.current = setTimeout(() => {
      const toSend = { ...config };
      const proxyRoots = ["enabled","host","port","username","password","country","city","session_type","session_duration","rotation","rotation_interval"];
      proxyRoots.forEach(k => { delete toSend[k]; delete toSend["proxy_" + k]; });
      if (toSend.bls_password === "********") delete toSend.bls_password;
      if (toSend.captcha_api_key && toSend.captcha_api_key.endsWith("****")) delete toSend.captcha_api_key;
      apiRequest("/config", { method: "POST", body: JSON.stringify(toSend) }).then(() => {
        // FIX: Release editing lock shortly after successful save
        setTimeout(() => { isUserEditing.current = false; }, 1500);
      }).catch(() => {
        isUserEditing.current = false;
      });
    }, 800);
    return () => { if (configTimerRef.current) clearTimeout(configTimerRef.current); };
  }, [config, backendOnline]);

  // Auto-save proxy
  useEffect(() => {
    if (firstLoadRef.current) return;
    if (!backendOnline) return;
    if (proxyTimerRef.current) clearTimeout(proxyTimerRef.current);
    proxyTimerRef.current = setTimeout(() => {
      const toSend = { ...proxy };
      if (toSend.password === "****") delete toSend.password;
      apiRequest("/proxy", { method: "POST", body: JSON.stringify(toSend) }).then(() => {
        setTimeout(() => { isUserEditing.current = false; }, 1500);
      }).catch(() => {
        isUserEditing.current = false;
      });
    }, 800);
    return () => { if (proxyTimerRef.current) clearTimeout(proxyTimerRef.current); };
  }, [proxy, backendOnline]);

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [logs]);

  const handleStart = async () => {
    if (!backendOnline) {
      showToast("الخادم غير متصل — شغّل الباك إند أولاً", "error");
      return;
    }
    if (!config.bls_email || !config.bls_password || config.bls_password === "********") {
      showToast("أدخل البريد وكلمة المرور", "warning");
      setPage("settings");
      return;
    }
    // Send both config and proxy before starting
    const cfgSend = { ...config };
    const proxyRoots = ["enabled","host","port","username","password","country","city","session_type","session_duration","rotation","rotation_interval"];
    proxyRoots.forEach(k => { delete cfgSend[k]; delete cfgSend["proxy_" + k]; });
    if (cfgSend.bls_password === "********") delete cfgSend.bls_password;
    await apiRequest("/config", { method: "POST", body: JSON.stringify(cfgSend) });

    const proxySend = { ...proxy };
    if (proxySend.password === "****") delete proxySend.password;
    await apiRequest("/proxy", { method: "POST", body: JSON.stringify(proxySend) });

    const data = await apiRequest("/start", { method: "POST" });
    if (data) {
      if (data.status === "started") {
        setIsRunning(true);
        setMonitorState("INITIALIZING");
        setStartTime(Date.now());
        showToast("بدأت المراقبة", "success");
      } else if (data.status === "already_running") {
        showToast("المراقبة تعمل بالفعل", "info");
      } else if (data.message) {
        showToast(data.message, "error");
      }
    } else {
      showToast("فشل الاتصال بالخادم", "error");
    }
  };

  const handleStop = async () => {
    const data = await apiRequest("/stop", { method: "POST" });
    setIsRunning(false);
    setMonitorState("STOPPED");
    if (data) showToast("تم إيقاف المراقبة", "info");
  };

  // FIX: Mark editing active on user input to block server overwrites
  const updateConfig = (key, value) => {
    isUserEditing.current = true;
    if (editTimerRef.current) clearTimeout(editTimerRef.current);
    setConfig(prev => ({ ...prev, [key]: value }));
    setSavedNotice(true);
    editTimerRef.current = setTimeout(() => setSavedNotice(false), 1500);
  };

  const updateProxy = (key, value) => {
    isUserEditing.current = true;
    if (editTimerRef.current) clearTimeout(editTimerRef.current);
    setProxy(prev => ({ ...prev, [key]: value }));
    setSavedNotice(true);
    editTimerRef.current = setTimeout(() => setSavedNotice(false), 1500);
  };

  const resetConfig = async () => {
    if (!window.confirm("إعادة ضبط جميع الإعدادات؟")) return;
    if (backendOnline) {
      await apiRequest("/config", { method: "POST", body: JSON.stringify(DEFAULT_CONFIG) });
      await apiRequest("/proxy", { method: "DELETE" });
    }
    setConfig({ ...DEFAULT_CONFIG });
    setProxy({ ...DEFAULT_PROXY });
    showToast("تم إعادة الضبط", "success");
  };

  const testProxy = async () => {
    showToast("جاري اختبار البروكسي...", "info");
    const data = await apiRequest("/test_proxy", {
      method: "POST",
      body: JSON.stringify({
        host: proxy.host,
        port: proxy.port,
        username: proxy.username,
        password: proxy.password === "****" ? undefined : proxy.password,
        country: proxy.country,
        session_type: proxy.session_type,
      }),
    });
    if (data && data.success) showToast(`✅ IP: ${data.ip}`, "success");
    else showToast(`❌ ${(data && data.error) || "فشل"}`, "error");
  };

  const elapsed = startTime ? Math.floor((Date.now() - startTime) / 1000) : 0;
  const elapsedStr = startTime
    ? `${Math.floor(elapsed/3600)}h ${Math.floor((elapsed%3600)/60)}m ${elapsed%60}s`
    : "--";
  const stateInfo = STATE_INFO[monitorState] || STATE_INFO.STOPPED;

  return (
    <div style={styles.root}>
      <style>{globalCSS}</style>

      {!backendOnline && (
        <div style={styles.offlineBanner}>
          ⚠️ الخادم غير متصل — شغّل: <code style={styles.codeInline}>python backend_fixed.py</code>
        </div>
      )}

      {toast && (
        <div style={{ ...styles.toast, ...styles[`toast_${toast.type}`] }}>{toast.msg}</div>
      )}

      <aside style={{ ...styles.sidebar, ...(sidebarOpen ? {} : styles.sidebarClosed), ...(!backendOnline ? {marginTop: 36} : {}) }}>
        <div style={styles.sidebarHeader}>
          <div style={styles.logoBlock}>
            <div style={styles.logoIcon}>V</div>
            {sidebarOpen && <span style={styles.logoText}>Visa Monitor</span>}
          </div>
          <button style={styles.toggleBtn} onClick={() => setSidebarOpen(s => !s)}>{sidebarOpen ? "◀" : "▶"}</button>
        </div>
        <nav style={styles.nav}>
          {[
            { id: "dashboard", icon: "📊", label: "لوحة التحكم" },
            { id: "settings", icon: "⚙️", label: "الإعدادات" },
            { id: "proxy", icon: "🌐", label: "البروكسي" },
            { id: "captcha", icon: "🧩", label: "الكابتشا" },
            { id: "visa", icon: "📋", label: "نوع التأشيرة" },
            { id: "logs", icon: "📜", label: "السجلات" },
          ].map(item => (
            <button key={item.id} style={{ ...styles.navItem, ...(page === item.id ? styles.navItemActive : {}) }} onClick={() => setPage(item.id)}>
              <span style={styles.navIcon}>{item.icon}</span>
              {sidebarOpen && <span style={styles.navLabel}>{item.label}</span>}
            </button>
          ))}
        </nav>
        {sidebarOpen && (
          <div style={styles.sidebarFooter}>
            <div style={styles.stateChip}>
              <span style={{ ...styles.stateDot, background: backendOnline ? stateInfo.color : "#ef4444" }} />
              <span style={styles.stateLabel}>{backendOnline ? stateInfo.label : "غير متصل"}</span>
            </div>
          </div>
        )}
      </aside>

      <main style={{ ...styles.main, ...(!backendOnline ? {marginTop: 36} : {}) }}>
        <header style={styles.topBar}>
          <h1 style={styles.pageTitle}>{
            { dashboard: "لوحة التحكم", settings: "الإعدادات العامة",
              proxy: "إعدادات البروكسي", captcha: "إعدادات الكابتشا",
              visa: "نوع التأشيرة", logs: "سجل العمليات" }[page]
          }</h1>
          <div style={styles.topActions}>
            {isRunning
              ? <button style={styles.stopBtn} onClick={handleStop}><span>⏹</span> إيقاف</button>
              : <button style={{ ...styles.startBtn, opacity: backendOnline ? 1 : 0.5 }} onClick={handleStart}><span>▶</span> بدء المراقبة</button>
            }
          </div>
        </header>
        <div style={styles.content}>
          {page === "dashboard" && <DashboardPage stats={stats} stateInfo={stateInfo} monitorState={monitorState} isRunning={isRunning} elapsedStr={elapsedStr} checkCount={checkCount} logs={logs} logRef={logRef} config={config} proxy={proxy} backendOnline={backendOnline} />}
          {page === "settings" && <SettingsPage config={config} updateConfig={updateConfig} showPassword={showPassword} setShowPassword={setShowPassword} resetConfig={resetConfig} savedNotice={savedNotice} />}
          {page === "proxy" && <ProxyPage proxy={proxy} updateProxy={updateProxy} showPassword={showPassword} setShowPassword={setShowPassword} testProxy={testProxy} backendOnline={backendOnline} />}
          {page === "captcha" && <CaptchaPage config={config} updateConfig={updateConfig} />}
          {page === "visa" && <VisaPage config={config} updateConfig={updateConfig} />}
          {page === "logs" && <LogsPage logs={logs} logRef={logRef} setLogs={setLogs} />}
        </div>
      </main>
    </div>
  );
}

function DashboardPage({ stats, stateInfo, monitorState, isRunning, elapsedStr, checkCount, logs, logRef, config, proxy, backendOnline }) {
  return (
    <div style={styles.dashGrid}>
      <div style={{ ...styles.card, ...styles.statusCard, gridColumn: "1 / -1" }}>
        <div style={styles.statusInner}>
          <div style={{ ...styles.statusBadge, background: `${stateInfo.color}22`, borderColor: stateInfo.color }}>
            <span style={styles.statusIcon}>{stateInfo.icon}</span>
            <div>
              <div style={{ ...styles.statusLabel, color: stateInfo.color }}>{stateInfo.label}</div>
              <div style={styles.statusLabelEn}>{stateInfo.labelEn}</div>
            </div>
          </div>
          <div style={styles.statusMeta}>
            <div style={styles.metaItem}><span style={styles.metaValue}>{checkCount}</span><span style={styles.metaLabel}>فحص</span></div>
            <div style={styles.metaDivider} />
            <div style={styles.metaItem}><span style={styles.metaValue}>{elapsedStr}</span><span style={styles.metaLabel}>مدة التشغيل</span></div>
            <div style={styles.metaDivider} />
            <div style={styles.metaItem}><span style={styles.metaValue}>{config.check_interval_min}-{config.check_interval_max}s</span><span style={styles.metaLabel}>فاصل الفحص</span></div>
          </div>
        </div>
        {isRunning && <div style={{ ...styles.pulseBar, background: stateInfo.color }} />}
      </div>

      {[
        { label: "إجمالي الفحوصات", value: stats.checks || 0, color: "#3b82f6", icon: "🔍" },
        { label: "مواعيد متاحة", value: stats.available || 0, color: "#10b981", icon: "✅" },
        { label: "كابتشا محلولة", value: stats.captchas || 0, color: "#f59e0b", icon: "🧩" },
        { label: "أخطاء", value: stats.errors || 0, color: "#ef4444", icon: "⚠️" },
      ].map((s, i) => (
        <div key={i} style={styles.card}>
          <div style={styles.statCard}>
            <div style={{ ...styles.statIcon, background: `${s.color}18`, color: s.color }}>{s.icon}</div>
            <div style={styles.statInfo}>
              <div style={{ ...styles.statValue, color: s.color }}>{s.value}</div>
              <div style={styles.statLabel}>{s.label}</div>
            </div>
          </div>
        </div>
      ))}

      <div style={{ ...styles.card, gridColumn: "1 / 3" }}>
        <h3 style={styles.cardTitle}>الإعدادات النشطة</h3>
        <div style={styles.configGrid}>
          {[
            { k: "الخادم", v: backendOnline ? "✅ متصل" : "❌ غير متصل", warn: !backendOnline },
            { k: "البريد", v: config.bls_email || "غير محدد", warn: !config.bls_email },
            { k: "البروكسي", v: proxy.enabled ? `✅ ${proxy.host}:${proxy.port}` : "❌ معطل" },
            { k: "المتصفح", v: config.headless ? "بدون واجهة" : "مع واجهة" },
            { k: "الموقع", v: config.location },
            { k: "نوع التأشيرة", v: config.visa_type },
            { k: "الدولة", v: proxy.country || "غير محدد" },
          ].map((item, i) => (
            <div key={i} style={styles.configRow}>
              <span style={styles.configKey}>{item.k}</span>
              <span style={{ ...styles.configVal, ...(item.warn ? { color: "#ef4444" } : {}) }}>{item.v}</span>
            </div>
          ))}
        </div>
      </div>

      <div style={{ ...styles.card, gridColumn: "3 / 5" }}>
        <h3 style={styles.cardTitle}>آخر السجلات</h3>
        <div ref={logRef} style={styles.miniLog}>
          {logs.slice(-8).map((l, i) => (
            <div key={i} style={styles.logLine}>
              <span style={styles.logTime}>{l.time}</span>
              <span style={{ ...styles.logLevel, color: logColor(l.level) }}>{l.level}</span>
              <span style={styles.logMsg}>{l.msg}</span>
            </div>
          ))}
          {logs.length === 0 && <div style={styles.emptyLog}>لا توجد سجلات بعد</div>}
        </div>
      </div>

      <div style={{ ...styles.card, gridColumn: "1 / -1" }}>
        <h3 style={styles.cardTitle}>حالات المراقب</h3>
        <div style={styles.stateFlow}>
          {Object.entries(STATE_INFO).map(([key, info]) => (
            <div key={key} style={{ ...styles.stateNode, background: monitorState === key ? `${info.color}22` : "transparent", borderColor: monitorState === key ? info.color : "#2a2a3e", transform: monitorState === key ? "scale(1.08)" : "scale(1)" }}>
              <span style={styles.stateNodeIcon}>{info.icon}</span>
              <span style={{ ...styles.stateNodeLabel, color: monitorState === key ? info.color : "#8892a4" }}>{info.label}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function SettingsPage({ config, updateConfig, showPassword, setShowPassword, resetConfig, savedNotice }) {
  return (
    <div style={styles.settingsWrap}>
      <div style={styles.savedRow}>
        <button style={styles.resetBtn} onClick={resetConfig}>🔄 إعادة ضبط الكل</button>
        {savedNotice && <span style={styles.savedNote}>✓ محفوظ تلقائياً</span>}
      </div>
      <Section title="بيانات تسجيل الدخول" icon="🔐">
        <Field label="البريد الإلكتروني" value={config.bls_email} onChange={v => updateConfig("bls_email", v)} placeholder="your@email.com" required />
        <Field label="كلمة المرور" value={config.bls_password} onChange={v => updateConfig("bls_password", v)} type={showPassword.bls ? "text" : "password"} placeholder="••••••••" required suffix={<button style={styles.eyeBtn} onClick={() => setShowPassword(s => ({...s, bls: !s.bls}))}>{showPassword.bls ? "🙈" : "👁"}</button>} />
      </Section>
      <Section title="إعدادات المتصفح" icon="🌍">
        <Toggle label="وضع بدون واجهة (Headless)" checked={config.headless} onChange={v => updateConfig("headless", v)} desc="أسرع لكن لا يمكنك حل الكابتشا يدوياً" />
        <Field label="مهلة تحميل الصفحة (ثانية)" value={config.page_load_timeout} onChange={v => updateConfig("page_load_timeout", parseInt(v) || 120)} type="number" />
      </Section>
      <Section title="توقيت المراقبة" icon="⏱">
        <div style={styles.fieldRow}>
          <Field label="أقل فاصل (ثانية)" value={config.check_interval_min} onChange={v => updateConfig("check_interval_min", parseInt(v) || 30)} type="number" />
          <Field label="أقصى فاصل (ثانية)" value={config.check_interval_max} onChange={v => updateConfig("check_interval_max", parseInt(v) || 60)} type="number" />
        </div>
        <div style={styles.fieldRow}>
          <Field label="أقصى أخطاء متتالية" value={config.max_consecutive_failures} onChange={v => updateConfig("max_consecutive_failures", parseInt(v) || 5)} type="number" />
          <Field label="فاصل التنبيهات (ثانية)" value={config.alert_cooldown} onChange={v => updateConfig("alert_cooldown", parseInt(v) || 300)} type="number" />
        </div>
      </Section>
      <Section title="الروابط" icon="🔗">
        <Field label="رابط الهدف" value={config.target_url} onChange={v => updateConfig("target_url", v)} />
        <Field label="رابط الحجز" value={config.booking_url} onChange={v => updateConfig("booking_url", v)} />
        <Field label="رابط تسجيل الدخول" value={config.login_url} onChange={v => updateConfig("login_url", v)} />
      </Section>
      <Section title="السلوك عند التوفر" icon="🎯">
        <Toggle label="فتح رابط الحجز تلقائياً" checked={config.auto_open_booking} onChange={v => updateConfig("auto_open_booking", v)} desc="فتح نافذة جديدة لاستكمال الحجز" />
        <Toggle label="حجز تلقائي" checked={config.auto_book} onChange={v => updateConfig("auto_book", v)} desc="يحاول النقر على أول موعد متاح تلقائياً" />
        <Toggle label="ملء النموذج تلقائياً" checked={config.auto_fill_visa_form} onChange={v => updateConfig("auto_fill_visa_form", v)} />
        <Toggle label="العودة لتسجيل الدخول يدوياً" checked={config.manual_login_fallback} onChange={v => updateConfig("manual_login_fallback", v)} />
      </Section>
      <Section title="تيليجرام (اختياري)" icon="📱">
        <Field label="Bot Token" value={config.telegram_bot_token} onChange={v => updateConfig("telegram_bot_token", v)} placeholder="123456:ABC-DEF..." />
        <Field label="Chat ID" value={config.telegram_chat_id} onChange={v => updateConfig("telegram_chat_id", v)} placeholder="-100123456789" />
      </Section>
    </div>
  );
}

function ProxyPage({ proxy, updateProxy, showPassword, setShowPassword, testProxy, backendOnline }) {
  return (
    <div style={styles.settingsWrap}>
      <Section title="إعدادات الوكيل" icon="🌐">
        <Toggle label="تفعيل البروكسي" checked={proxy.enabled} onChange={v => updateProxy("enabled", v)} desc="توجيه الاتصال عبر وكيل لإخفاء IP" />
        {proxy.enabled && (<>
          <div style={styles.fieldRow}>
            <Field label="عنوان السيرفر" value={proxy.host} onChange={v => updateProxy("host", v)} />
            <Field label="المنفذ" value={proxy.port} onChange={v => updateProxy("port", parseInt(v) || 3120)} type="number" />
          </div>
          <Field label="اسم المستخدم" value={proxy.username} onChange={v => updateProxy("username", v)} placeholder="smart-xxx أو user-spxxx" />
          <Field label="كلمة المرور" value={proxy.password} onChange={v => updateProxy("password", v)} type={showPassword.proxy ? "text" : "password"} suffix={<button style={styles.eyeBtn} onClick={() => setShowPassword(s => ({...s, proxy: !s.proxy}))}>{showPassword.proxy ? "🙈" : "👁"}</button>} />
          <div style={styles.fieldRow}>
            <Field label="الدولة (رمز)" value={proxy.country} onChange={v => updateProxy("country", v)} placeholder="TR" />
            <Field label="المدينة (اختياري)" value={proxy.city} onChange={v => updateProxy("city", v)} />
          </div>
          <button style={{ ...styles.testBtn, opacity: backendOnline ? 1 : 0.5 }} onClick={testProxy} disabled={!backendOnline}>🔍 اختبار البروكسي</button>
        </>)}
      </Section>
      {proxy.enabled && (
        <Section title="تدوير الجلسات" icon="🔄">
          <Toggle label="تدوير الجلسة تلقائياً" checked={proxy.rotation} onChange={v => updateProxy("rotation", v)} desc="تغيير معرّف الجلسة كل فترة" />
          {proxy.rotation && <Field label="فاصل التدوير (ثانية)" value={proxy.rotation_interval} onChange={v => updateProxy("rotation_interval", parseInt(v) || 300)} type="number" />}
          <SelectField label="نوع الجلسة" value={proxy.session_type} options={["sticky", "rotating"]} onChange={v => updateProxy("session_type", v)} />
          {proxy.session_type === "sticky" && <Field label="مدة الجلسة (1-30 دقيقة)" value={proxy.session_duration} onChange={v => updateProxy("session_duration", parseInt(v) || 30)} type="number" />}
        </Section>
      )}
    </div>
  );
}

function CaptchaPage({ config, updateConfig }) {
  return (
    <div style={styles.settingsWrap}>
      <Section title="حل الكابتشا" icon="🧩">
        <Field label="مهلة الانتظار (ثانية)" value={config.captcha_wait_timeout} onChange={v => updateConfig("captcha_wait_timeout", parseInt(v) || 240)} type="number" />
      </Section>
      <Section title="2Captcha API (اختياري)" icon="🤖">
        <Toggle label="تفعيل 2Captcha" checked={config.use_2captcha} onChange={v => updateConfig("use_2captcha", v)} desc="خدمة مدفوعة — دقة أعلى" />
        {config.use_2captcha && <Field label="API Key" value={config.captcha_api_key} onChange={v => updateConfig("captcha_api_key", v)} placeholder="مفتاح 2Captcha" />}
      </Section>
    </div>
  );
}

function VisaPage({ config, updateConfig }) {
  return (
    <div style={styles.settingsWrap}>
      <Section title="اختيارات نموذج التأشيرة" icon="📋">
        <SelectField label="الاختصاص القضائي" value={config.jurisdiction} options={JURISDICTIONS} onChange={v => updateConfig("jurisdiction", v)} />
        <SelectField label="الفئة" value={config.category} options={CATEGORIES} onChange={v => updateConfig("category", v)} />
        <SelectField label="الموقع" value={config.location} options={LOCATIONS} onChange={v => updateConfig("location", v)} />
        <SelectField label="نوع التأشيرة" value={config.visa_type} options={VISA_TYPES} onChange={v => updateConfig("visa_type", v)} />
        <Field label="النوع الفرعي (اختياري)" value={config.visa_sub_type} onChange={v => updateConfig("visa_sub_type", v)} placeholder="اتركه فارغاً" />
      </Section>
      <Section title="الملء التلقائي" icon="📝">
        <Toggle label="ملء النموذج تلقائياً" checked={config.auto_fill_visa_form} onChange={v => updateConfig("auto_fill_visa_form", v)} desc="يملأ نموذج اختيار التأشيرة عند التشغيل" />
      </Section>
    </div>
  );
}

function LogsPage({ logs, logRef, setLogs }) {
  const [filter, setFilter] = useState("ALL");
  const filtered = filter === "ALL" ? logs : logs.filter(l => l.level === filter);
  return (
    <div style={styles.logsWrap}>
      <div style={styles.logsToolbar}>
        {["ALL", "INFO", "WARNING", "ERROR", "SUCCESS"].map(f => (
          <button key={f} style={{ ...styles.filterBtn, ...(filter === f ? styles.filterBtnActive : {}) }} onClick={() => setFilter(f)}>
            {f === "ALL" ? "الكل" : f}
          </button>
        ))}
        <button style={styles.clearBtn} onClick={() => setLogs([])}>🗑 مسح</button>
      </div>
      <div ref={logRef} style={styles.fullLog}>
        {filtered.map((l, i) => (
          <div key={i} style={styles.logLine}>
            <span style={styles.logTime}>{l.time}</span>
            <span style={{ ...styles.logLevel, color: logColor(l.level) }}>{l.level && l.level.padEnd(7)}</span>
            <span style={styles.logMsg}>{l.msg}</span>
          </div>
        ))}
        {filtered.length === 0 && <div style={styles.emptyLog}>لا توجد سجلات</div>}
      </div>
    </div>
  );
}

function Section({ title, icon, children }) {
  return (
    <div style={styles.section}>
      <h3 style={styles.sectionTitle}><span>{icon}</span> {title}</h3>
      <div style={styles.sectionBody}>{children}</div>
    </div>
  );
}

function Field({ label, value, onChange, type = "text", placeholder, required, suffix }) {
  return (
    <div style={styles.field}>
      <label style={styles.fieldLabel}>{label} {required && <span style={{color:"#ef4444"}}>*</span>}</label>
      <div style={styles.inputWrap}>
        <input style={styles.input} type={type} value={value == null ? "" : value} onChange={e => onChange(e.target.value)} placeholder={placeholder} dir="ltr" />
        {suffix}
      </div>
    </div>
  );
}

function Toggle({ label, desc, checked, onChange }) {
  return (
    <div style={styles.toggleWrap} onClick={() => onChange(!checked)}>
      <div style={styles.toggleInfo}>
        <span style={styles.toggleLabel}>{label}</span>
        {desc && <span style={styles.toggleDesc}>{desc}</span>}
      </div>
      <div style={{ ...styles.toggle, background: checked ? "#10b981" : "#374151" }}>
        <div style={{ ...styles.toggleDot, transform: checked ? "translateX(20px)" : "translateX(2px)" }} />
      </div>
    </div>
  );
}

function SelectField({ label, value, options, onChange }) {
  return (
    <div style={styles.field}>
      <label style={styles.fieldLabel}>{label}</label>
      <select style={styles.select} value={value} onChange={e => onChange(e.target.value)}>
        {options.map(o => <option key={o} value={o}>{o}</option>)}
      </select>
    </div>
  );
}

function logColor(level) {
  return level === "ERROR" ? "#ef4444"
       : level === "WARNING" ? "#f59e0b"
       : level === "SUCCESS" ? "#10b981"
       : "#8892a4";
}

const globalCSS = `
  @import url('https://fonts.googleapis.com/css2?family=Noto+Kufi+Arabic:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
  * { box-sizing: border-box; margin: 0; padding: 0; }
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #0f0f1a; }
  ::-webkit-scrollbar-thumb { background: #2a2a3e; border-radius: 3px; }
  input[type=range] { -webkit-appearance: none; width: 100%; height: 6px; border-radius: 3px; background: #1e293b; outline: none; }
  input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 18px; height: 18px; border-radius: 50%; background: #3b82f6; cursor: pointer; }
  @keyframes pulse { 0%, 100% { opacity: 0.4; } 50% { opacity: 1; } }
  @keyframes slideIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
  @keyframes toastIn { from { opacity: 0; transform: translateX(-50%) translateY(-20px); } to { opacity: 1; transform: translateX(-50%) translateY(0); } }
`;

const styles = {
  root: { display: "flex", height: "100vh", direction: "rtl", fontFamily: "'Noto Kufi Arabic', sans-serif", background: "#0a0a14", color: "#e0e7ff", overflow: "hidden" },
  offlineBanner: { position: "fixed", top: 0, left: 0, right: 0, zIndex: 9999, background: "linear-gradient(90deg, #dc2626, #b91c1c)", color: "#fff", padding: "8px 20px", fontSize: 13, textAlign: "center", fontFamily: "'Noto Kufi Arabic', sans-serif", direction: "rtl" },
  codeInline: { background: "#00000033", padding: "2px 8px", borderRadius: 4, fontFamily: "'JetBrains Mono'", fontSize: 12, direction: "ltr", display: "inline-block", margin: "0 6px" },
  toast: { position: "fixed", top: 20, left: "50%", zIndex: 10000, padding: "12px 24px", borderRadius: 10, fontSize: 13, fontWeight: 600, fontFamily: "'Noto Kufi Arabic'", boxShadow: "0 10px 40px #0005", animation: "toastIn 0.3s ease", transform: "translateX(-50%)" },
  toast_info: { background: "#1e40af", color: "#dbeafe" },
  toast_success: { background: "#065f46", color: "#d1fae5" },
  toast_warning: { background: "#92400e", color: "#fef3c7" },
  toast_error: { background: "#991b1b", color: "#fee2e2" },
  sidebar: { width: 240, background: "#0f0f1a", borderLeft: "1px solid #1a1a2e", display: "flex", flexDirection: "column", transition: "width 0.25s ease", flexShrink: 0, overflow: "hidden" },
  sidebarClosed: { width: 60 },
  sidebarHeader: { display: "flex", alignItems: "center", justifyContent: "space-between", padding: "16px 12px", borderBottom: "1px solid #1a1a2e" },
  logoBlock: { display: "flex", alignItems: "center", gap: 10 },
  logoIcon: { width: 34, height: 34, borderRadius: 8, background: "linear-gradient(135deg, #3b82f6, #8b5cf6)", display: "flex", alignItems: "center", justifyContent: "center", fontFamily: "'JetBrains Mono'", fontWeight: 800, fontSize: 16, color: "#fff", flexShrink: 0 },
  logoText: { fontWeight: 700, fontSize: 14, color: "#e0e7ff", whiteSpace: "nowrap" },
  toggleBtn: { background: "none", border: "none", color: "#64748b", cursor: "pointer", fontSize: 12, padding: 4 },
  nav: { display: "flex", flexDirection: "column", gap: 2, padding: "12px 8px", flex: 1 },
  navItem: { display: "flex", alignItems: "center", gap: 10, padding: "10px 12px", borderRadius: 8, border: "none", background: "transparent", color: "#8892a4", cursor: "pointer", fontSize: 13, fontFamily: "inherit", transition: "all 0.15s", textAlign: "right", direction: "rtl" },
  navItemActive: { background: "#1a1a2e", color: "#e0e7ff" },
  navIcon: { fontSize: 17, flexShrink: 0, width: 22, textAlign: "center" },
  navLabel: { whiteSpace: "nowrap" },
  sidebarFooter: { padding: "12px 14px", borderTop: "1px solid #1a1a2e" },
  stateChip: { display: "flex", alignItems: "center", gap: 8, padding: "8px 10px", borderRadius: 8, background: "#1a1a2e" },
  stateDot: { width: 8, height: 8, borderRadius: "50%", flexShrink: 0, animation: "pulse 2s infinite" },
  stateLabel: { fontSize: 11, color: "#8892a4" },
  main: { flex: 1, display: "flex", flexDirection: "column", overflow: "hidden" },
  topBar: { display: "flex", justifyContent: "space-between", alignItems: "center", padding: "16px 28px", borderBottom: "1px solid #1a1a2e", background: "#0f0f1a" },
  pageTitle: { fontSize: 20, fontWeight: 700, color: "#e0e7ff" },
  topActions: { display: "flex", gap: 10 },
  startBtn: { display: "flex", alignItems: "center", gap: 8, padding: "10px 24px", borderRadius: 10, border: "none", background: "linear-gradient(135deg, #10b981, #059669)", color: "#fff", fontFamily: "inherit", fontSize: 14, fontWeight: 600, cursor: "pointer", boxShadow: "0 0 20px #10b98133" },
  stopBtn: { display: "flex", alignItems: "center", gap: 8, padding: "10px 24px", borderRadius: 10, border: "none", background: "linear-gradient(135deg, #ef4444, #dc2626)", color: "#fff", fontFamily: "inherit", fontSize: 14, fontWeight: 600, cursor: "pointer", boxShadow: "0 0 20px #ef444433" },
  content: { flex: 1, overflow: "auto", padding: 24 },
  dashGrid: { display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 16, animation: "slideIn 0.3s ease" },
  card: { background: "#12121e", borderRadius: 14, border: "1px solid #1e1e30", padding: 20, position: "relative", overflow: "hidden" },
  statusCard: { padding: 0 },
  statusInner: { display: "flex", justifyContent: "space-between", alignItems: "center", padding: "20px 24px", flexWrap: "wrap", gap: 16 },
  statusBadge: { display: "flex", alignItems: "center", gap: 14, padding: "12px 20px", borderRadius: 12, border: "2px solid" },
  statusIcon: { fontSize: 28 },
  statusLabel: { fontSize: 18, fontWeight: 700 },
  statusLabelEn: { fontSize: 11, color: "#8892a4", fontFamily: "'JetBrains Mono'" },
  statusMeta: { display: "flex", alignItems: "center", gap: 20 },
  metaItem: { display: "flex", flexDirection: "column", alignItems: "center", gap: 4 },
  metaValue: { fontSize: 16, fontWeight: 700, color: "#e0e7ff", fontFamily: "'JetBrains Mono'" },
  metaLabel: { fontSize: 11, color: "#64748b" },
  metaDivider: { width: 1, height: 32, background: "#2a2a3e" },
  pulseBar: { height: 3, animation: "pulse 2s infinite" },
  statCard: { display: "flex", alignItems: "center", gap: 14 },
  statIcon: { width: 44, height: 44, borderRadius: 10, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 20, flexShrink: 0 },
  statInfo: { flex: 1 },
  statValue: { fontSize: 24, fontWeight: 800, fontFamily: "'JetBrains Mono'" },
  statLabel: { fontSize: 12, color: "#64748b", marginTop: 2 },
  cardTitle: { fontSize: 14, fontWeight: 600, color: "#8892a4", marginBottom: 14, paddingBottom: 10, borderBottom: "1px solid #1e1e30" },
  configGrid: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 },
  configRow: { display: "flex", justifyContent: "space-between", padding: "6px 10px", borderRadius: 6, background: "#0f0f1a" },
  configKey: { fontSize: 12, color: "#64748b" },
  configVal: { fontSize: 12, color: "#e0e7ff", fontFamily: "'JetBrains Mono'", direction: "ltr", textAlign: "left" },
  miniLog: { maxHeight: 200, overflow: "auto", borderRadius: 8, background: "#0a0a14", padding: 10, fontFamily: "'JetBrains Mono'", fontSize: 11 },
  logLine: { display: "flex", gap: 8, padding: "3px 0", borderBottom: "1px solid #1a1a2e08", direction: "ltr", textAlign: "left" },
  logTime: { color: "#475569", flexShrink: 0, width: 65 },
  logLevel: { flexShrink: 0, width: 55, fontWeight: 600 },
  logMsg: { color: "#94a3b8", wordBreak: "break-all" },
  emptyLog: { color: "#475569", textAlign: "center", padding: 24, fontSize: 13, fontFamily: "'Noto Kufi Arabic'" },
  stateFlow: { display: "flex", flexWrap: "wrap", gap: 10, justifyContent: "center" },
  stateNode: { display: "flex", flexDirection: "column", alignItems: "center", gap: 6, padding: "10px 16px", borderRadius: 10, border: "2px solid", minWidth: 90, transition: "all 0.3s ease" },
  stateNodeIcon: { fontSize: 20 },
  stateNodeLabel: { fontSize: 11, fontWeight: 600, textAlign: "center" },
  settingsWrap: { display: "flex", flexDirection: "column", gap: 20, maxWidth: 720, animation: "slideIn 0.3s ease" },
  savedRow: { display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 },
  savedNote: { color: "#10b981", fontSize: 12, fontWeight: 600 },
  section: { background: "#12121e", borderRadius: 14, border: "1px solid #1e1e30", overflow: "hidden" },
  sectionTitle: { fontSize: 15, fontWeight: 700, color: "#e0e7ff", padding: "16px 20px", borderBottom: "1px solid #1e1e30", display: "flex", alignItems: "center", gap: 10 },
  sectionBody: { padding: "16px 20px", display: "flex", flexDirection: "column", gap: 14 },
  field: { display: "flex", flexDirection: "column", gap: 6, flex: 1 },
  fieldLabel: { fontSize: 12, fontWeight: 600, color: "#8892a4" },
  fieldRow: { display: "flex", gap: 14 },
  inputWrap: { display: "flex", alignItems: "center", background: "#0a0a14", borderRadius: 8, border: "1px solid #1e1e30", overflow: "hidden" },
  input: { flex: 1, padding: "10px 14px", background: "transparent", border: "none", color: "#e0e7ff", fontSize: 13, fontFamily: "'JetBrains Mono'", outline: "none", direction: "ltr" },
  select: { padding: "10px 14px", background: "#0a0a14", border: "1px solid #1e1e30", borderRadius: 8, color: "#e0e7ff", fontSize: 13, fontFamily: "inherit", outline: "none", cursor: "pointer", width: "100%" },
  eyeBtn: { background: "none", border: "none", cursor: "pointer", fontSize: 16, padding: "0 12px", color: "#64748b" },
  toggleWrap: { display: "flex", justifyContent: "space-between", alignItems: "center", padding: "10px 14px", borderRadius: 10, background: "#0a0a14", cursor: "pointer", border: "1px solid #1e1e30" },
  toggleInfo: { display: "flex", flexDirection: "column", gap: 4, flex: 1 },
  toggleLabel: { fontSize: 13, fontWeight: 600, color: "#e0e7ff" },
  toggleDesc: { fontSize: 11, color: "#64748b", lineHeight: 1.5 },
  toggle: { width: 44, height: 24, borderRadius: 12, position: "relative", transition: "background 0.2s", flexShrink: 0, marginRight: 12 },
  toggleDot: { width: 20, height: 20, borderRadius: "50%", background: "#fff", position: "absolute", top: 2, transition: "transform 0.2s" },
  resetBtn: { padding: "8px 16px", borderRadius: 8, border: "none", background: "#ef4444", color: "#fff", fontSize: 12, fontFamily: "inherit", fontWeight: 600, cursor: "pointer" },
  testBtn: { padding: "10px 18px", borderRadius: 8, border: "none", background: "linear-gradient(135deg, #3b82f6, #2563eb)", color: "#fff", fontSize: 13, fontFamily: "inherit", fontWeight: 600, cursor: "pointer", alignSelf: "flex-start" },
  logsWrap: { display: "flex", flexDirection: "column", gap: 12, height: "100%", animation: "slideIn 0.3s ease" },
  logsToolbar: { display: "flex", gap: 8, alignItems: "center" },
  filterBtn: { padding: "8px 16px", borderRadius: 8, border: "1px solid #1e1e30", background: "#12121e", color: "#8892a4", fontFamily: "inherit", fontSize: 12, cursor: "pointer", fontWeight: 600 },
  filterBtnActive: { background: "#1e1e30", color: "#e0e7ff", borderColor: "#3b82f6" },
  clearBtn: { marginRight: "auto", padding: "8px 16px", borderRadius: 8, border: "1px solid #1e1e30", background: "#12121e", color: "#ef4444", fontFamily: "inherit", fontSize: 12, cursor: "pointer", fontWeight: 600 },
  fullLog: { flex: 1, overflow: "auto", borderRadius: 10, background: "#0a0a14", border: "1px solid #1e1e30", padding: 14, fontFamily: "'JetBrains Mono'", fontSize: 12, minHeight: 400 },
};