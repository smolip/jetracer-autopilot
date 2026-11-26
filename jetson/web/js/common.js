// Společné: přepínání záložek, dotazy na API, pravidelný stav z Jetsonu.
const $ = (id) => document.getElementById(id);
const App = { tab: null, status: null, listeners: { status: [], tab: [] } };

App.on = (ev, fn) => App.listeners[ev].push(fn);
App.emit = (ev, arg) => App.listeners[ev].forEach((fn) => { try { fn(arg); } catch (e) { console.error(e); } });

async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", body: JSON.stringify(body), headers: { "Content-Type": "application/json" } };
  const r = await fetch(path, opt);
  const d = await r.json().catch(() => ({}));
  if (!r.ok || d.ok === false) throw new Error(d.msg || ("HTTP " + r.status));
  return d;
}

function esc(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function setBar(id, frac) {
  $(id).style.width = Math.round(Math.max(0, Math.min(1, frac || 0)) * 100) + "%";
}

// stavová hláška: ikona + text (barva nikdy sama)
function statusBox(kind, text) {
  const icon = { good: "✓", warning: "!", critical: "✕", info: "i" }[kind] || "i";
  return '<div class="status ' + kind + '"><span class="icon">' + icon + "</span><span>" + text + "</span></div>";
}

function chip(id, kind, text) {
  const el = $(id);
  el.querySelector(".dot").className = "dot " + (kind || "");
  el.querySelector("span:last-child").textContent = text;
}

function fmtTime(t) {
  const d = new Date(t * 1000);
  return d.toLocaleDateString("cs-CZ") + " " + d.toLocaleTimeString("cs-CZ", { hour: "2-digit", minute: "2-digit" });
}

function fmtDur(s) {
  if (s == null) return "";
  s = Math.round(s);
  return s >= 60 ? Math.floor(s / 60) + " min " + (s % 60) + " s" : s + " s";
}

// --- záložky ---------------------------------------------------------------------
function showTab() {
  const tab = (location.hash || "#jizda").slice(1);
  const name = document.getElementById(tab) ? tab : "jizda";
  if (name === App.tab) return;
  App.tab = name;
  document.querySelectorAll("main > section").forEach((s) => s.classList.toggle("active", s.id === name));
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("active", a.dataset.tab === name));
  App.emit("tab", name);
  pollStatus();
}
window.addEventListener("hashchange", showTab);

// --- stav ------------------------------------------------------------------------
let lastStatusOk = 0;
async function pollStatus() {
  try {
    const st = await api("/api/status");
    App.status = st;
    lastStatusOk = Date.now();
    chip("chipConn", "good", "Jetson připojen");
    const fl = st.data.floors.find((f) => f.current);
    chip("chipFloor", fl ? "good" : "warning", "Podlaha: " + (fl ? fl.name : "nevybraná"));
    const tr = st.train.trainer;
    chip("chipTrainer", tr && tr.online ? "good" : "", "Trénovací PC: " + (tr && tr.online ? tr.device : "nepřipojeno"));
    App.emit("status", st);
  } catch (e) {
    if (Date.now() - lastStatusOk > 4000) chip("chipConn", "critical", "Jetson neodpovídá");
  }
}
setInterval(() => { if (!document.hidden) pollStatus(); }, 1500);
window.addEventListener("DOMContentLoaded", showTab);
